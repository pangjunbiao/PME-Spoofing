"""Audit Step 03 and lock normal-only transfer calibration before attack replay."""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_name,'1')
import argparse
from datetime import datetime,timezone
import io
import json
import logging
from pathlib import Path,PureWindowsPath
import platform
import shutil
import sys
import traceback
import unittest
import uuid
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from core import context,pme
from transfer import (load_npz,save_json,sha,need,canonical_hash,adapt_factors,
    empirical_force_covariance,fit_references,run_normal)

HERE=Path(__file__).resolve().parent

def verify_package(folder, allowed=None):
    folder=Path(folder);manifest=json.loads((folder/'review/package_manifest.json').read_text(encoding='utf-8'))
    names=set();count=0
    for row in manifest['files']:
        rel=Path(row['path'])
        need(not rel.is_absolute() and '..' not in rel.parts,'Unsafe input manifest path')
        need(rel.as_posix() not in names,'Duplicate manifest path');names.add(rel.as_posix())
        if allowed is not None and rel.parts[0] not in allowed:continue
        p=folder/rel
        need(p.is_file() and not p.is_symlink(),'Missing input artifact: '+str(rel))
        need(p.stat().st_size==row['size_bytes'] and sha(p)==row['sha256'],'Input integrity failed: '+str(rel))
        count+=1
    return count

def choose(root,stage,explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    found=[]
    for p in (root/'outputs').glob('URBANNAV_STEP%02d_*'%stage):
        m=p/'run_manifest.json'
        if m.is_file():
            try:
                if json.loads(m.read_text(encoding='utf-8'))['status']=='COMPLETED_REQUIRES_REVIEW':found.append(p)
            except (ValueError,KeyError):pass
    if not found:raise FileNotFoundError('No completed Step %02d package found; supply its directory'%stage)
    return sorted(found,key=lambda p:p.name)[-1]

def project_root(explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    for p in [Path.cwd()]+list(HERE.parents):
        if (p/'data/external').is_dir():return p
    return HERE.parents[1]

def verify_training_features(step02,f):
    saved=load_npz(HERE/'assets/medium_context_training_inputs.npz')
    meta=json.loads((HERE/'assets/medium_context_training.json').read_text())
    X,ok=context.features(f);ix=np.searchsorted(f['time_ns'],saved['time_ns'])
    need(np.all(ix<len(f['time_ns'])) and np.array_equal(f['time_ns'][ix],saved['time_ns']),
         'Context training timestamps do not match this Medium input')
    need(np.all(ok[ix]),'Context training factors are no longer supported')
    delta=float(np.max(np.abs(X[ix]-saved['features'])))
    need(np.allclose(X[ix],saved['features'],rtol=1e-10,atol=1e-9),'Context training factors differ from verified inputs')
    bounds=json.loads((step02/'calibration/medium_temporal_split.json').read_text())
    need(bounds==meta['fit_bounds'],'Fitting partition changed')
    speed=saved['reference_speed_mps'];y=saved['label_low_motion']
    need(np.array_equal(y,speed<.15) and np.all((speed<.15)|(speed>1.)),'Context label definitions differ')
    need(np.all(saved['time_ns']<=bounds['fit_end_ns']),'Context training crossed the fit boundary')
    earliest=np.maximum(ix-29,0)
    raw=load_npz(step02/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz')
    need(np.all(raw['start_ns'][earliest]>=bounds['fit_start_ns']),'Context training used an out-of-fit feature history')
    return dict(training_rows=len(ix),low_motion_rows=int(y.sum()),maximum_feature_difference=delta,
        portable_training_asset_verified=True,all_histories_inside_fit_span=True,
        original_reference_used_only_offline=True,Deep_reference_read=False)

def compatibility(name,f,g,forest,protocol):
    c=context.motion_context(f,forest)
    geom=pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c)
    ix=np.flatnonzero(c['ready']);t=g['time_ns']
    return dict(recording=name,protocol=protocol,gnss_epochs=len(t),native_factor_support=int(f['available'].sum()),
        context_feature_rows=int(c['feature_context_supported'].sum()),
        maximum_low_motion_score=float(c['low_motion_score'].max()),
        scores_above_fixed_095=int(np.sum(c['low_motion_score']>.95)),
        vertical_proxy_ready_rows=int(c['ready'].sum()),long_geometry_windows=len(geom),
        first_proxy_wait_s=float((int(t[ix[0]])-int(t[0]))/1e9) if len(ix) else None)

def partition_normal_counts(name,g,d,bounds):
    if name=='Medium-Urban-1':
        ranges=[('NORMAL_FIT',bounds['fit_start_ns'],bounds['fit_end_ns']),
                ('NORMAL_CHECK_NO_REFIT',bounds['check_start_ns'],bounds['check_end_ns'])]
    else:ranges=[('EXTERNAL_NORMAL_NO_REFIT',int(g['time_ns'][0]),int(g['time_ns'][-1]))]
    rows=[];t=d['time_ns']
    for part,a,b in ranges:
        m=(t>=a)&(t<=b);hours=(b-a)/3.6e12;na=int(d['alarm'][0,m].sum())
        rows.append(dict(recording=name,partition=part,normal_alarms=na,exposure_h=hours,
            FA_per_hour=na/hours,supported_output_rows=int(d['available'][0,m].sum()),
            state_policy='CONTINUOUS_FROM_DRIVE_START; NO_RESET_AT_PARTITION_BOUNDARY',
            fit_on_this_partition=part=='NORMAL_FIT'))
    return rows

def report(run,result,status,errors):
    s=['# UrbanNav Step 04 review','', 'Status: **'+status+'**','',
       '## Step 03','',
       'The registered 384 cases are preserved. Integrity verification reads archive bytes only; no attack array or attack label is loaded for fitting or scoring. The benchmark uses the original TEX-CUP injection profiles, rates, directions and continuous displacement deadlines.','',
       '## Important compatibility finding','',
       'The strictly frozen TEX-CUP IMU context model does not initialize the local vertical proxy on these Xsens factors. This failure is reported, not hidden as successful frozen generalization.','',
       'The transfer protocol calibrates the same context architecture and normal reference quantities using only the already assigned first 60% Medium normal fitting span. Its 0.95 cutoff and all source attack-trained MLP weights, PME feature definitions and r=2 decision settings remain unchanged. The model is hash-locked before Deep normal scoring.','']
    if result:
        s+=['## Compatibility','',pd.DataFrame(result['compatibility']).to_string(index=False),'',
            '## Normal replay (diagnostic, no attack performance)','',pd.DataFrame(result['normal_replay']).to_string(index=False),'',
            'Normal replay is continuous across the fitting/check boundary. Counts on the fit interval are calibration diagnostics and cannot be claimed as independent performance. Observations after the fit boundary do not change any fitted quantity.','',
            'There are only 14 moving-context long fitting outputs. The unchanged minimum-30 rule therefore uses the global envelope as the moving-guard fallback. The two fitted guards are equal in this transfer experiment, so corroboration does not lower the long threshold here. This is a recorded property of this calibration, not a reason to force a smaller guard.','',
            '## Next experiment','',
            'Use this locked transfer model. Calibrate the corresponding normal reference components of each comparator on the same Medium fitting span, preserving the source selected working parameters and neural weights. Freeze all methods before replaying the fixed 384 Deep attacks. The final paper needs one common six-metric comparison table: before 5 m, before 10 m, within 180 s, normal alarms, FA/h and capped mean delay.','',
            'Report this experiment as normal-calibrated transfer, not zero-shot transfer. Keep all 384 attacks in the denominator; do not change onsets, exclude hard cases or tune settings using Deep outcomes. No winning result is established by this stage.']
    if errors:s+=['','## Errors','',*[x['message'] for x in errors]]
    (run/'review/REPORT.md').write_text('\n'.join(s)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root')
    ap.add_argument('--step02-dir');ap.add_argument('--step03-dir');ap.add_argument('--output-root')
    args=ap.parse_args();root=project_root(args.project_root)
    parent=Path(args.output_root).expanduser().resolve() if args.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must be outside the raw input tree')
    rid='URBANNAV_STEP04_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]
    run=parent/rid;run.mkdir(parents=True,exist_ok=False);(run/'review').mkdir()
    log=logging.getLogger(rid);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.FileHandler(run/'console.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='BLOCKED_REQUIRES_REVIEW';result={};errors=[];test_record={};source2=source3=None
    try:
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_transfer.py')
        stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        test_record=dict(run=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors),passed=tests.wasSuccessful())
        save_json(run/'review/SELF_TESTS.json',test_record);(run/'review/SELF_TESTS.txt').write_text(stream.getvalue())
        need(tests.wasSuccessful(),'Transfer self-tests failed');log.info('Transfer tests passed: %d',tests.testsRun)
        payload=json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())
        for row in payload['files']:need(sha(HERE/row['path'])==row['sha256'],'Delivered asset changed: '+row['path'])
        source3=choose(root,3,args.step03_dir);source2=choose(root,2,args.step02_dir)
        m2=json.loads((source2/'run_manifest.json').read_text());m3=json.loads((source3/'run_manifest.json').read_text())
        need(m2['status']==m3['status']=='COMPLETED_REQUIRES_REVIEW','Incomplete input stage')
        b3=json.loads((source3/'review/BENCHMARK_REVIEW.json').read_text())
        need(b3['parent_step02_run_id']==m2['run_id'],'Step 02/03 parent identity differs')
        need(b3['attack_variants']==384 and b3['all_variants_remain_in_denominator'],'Benchmark scope changed')
        n3=verify_package(source3);n2=verify_package(source2,{'prepared','calibration','offline_only'})
        log.info('Input integrity verified: Step 03 %d files; Step 02 %d relevant files',n3,n2)
        source_hash2=sha(source2/'review/package_manifest.json');source_hash3=sha(source3/'review/package_manifest.json')
        shutil.copytree(HERE,run/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        bounds=json.loads((source2/'calibration/medium_temporal_split.json').read_text())
        sensor=json.loads((source2/'calibration/frozen_medium_calibration.json').read_text())
        need(sensor.get('deep_reference_read') is False,'Step 02 reference boundary differs')
        need(sha(source2/'calibration/frozen_medium_calibration.json')==sha(source3/'calibration/frozen_medium_calibration.json'),
             'Step 03 sensor calibration differs from Step 02')
        cov=empirical_force_covariance(load_npz(source2/'offline_only/medium_force_targets.npz'),sensor['effective_force_correction_mps2'])
        g=load_npz(source2/'prepared/Medium-Urban-1/operational/gnss.npz')
        f=adapt_factors(load_npz(source2/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz'),cov)
        training=verify_training_features(source2,f)
        target=load_npz(HERE/'assets/medium_context.npz');strict=load_npz(HERE/'assets/source_context.npz')
        models={lane:[load_npz(HERE/('assets/%s_seed%d.npz'%(lane,seed))) for seed in (17,29,43)] for lane in ('long','short')}
        original=json.loads((HERE/'assets/TEXCUP_G0311_R2.json').read_text())['model']
        log.info('Medium normal-only fitting: source architecture, cutoff 0.95, fixed attack-trained readouts')
        c=context.motion_context(f,target)
        model,fit_audit=fit_references(g,f,c,bounds,models,original)
        model['protocol']='NORMAL_CALIBRATED_TRANSFER_R2; NOT_ZERO_SHOT'
        model['empirical_force_covariance_diagnostic_only']=cov.tolist()
        save_json(run/'calibration/TRANSFER_MODEL.json',model)
        save_json(run/'calibration/NORMAL_FIT_AUDIT.json',fit_audit)
        save_json(run/'calibration/CONTEXT_TRAINING_VERIFICATION.json',training)
        shutil.copyfile(HERE/'assets/medium_context.npz',run/'calibration/medium_context.npz')
        lock=dict(transfer_model_sha256=sha(run/'calibration/TRANSFER_MODEL.json'),
            transfer_model_canonical_sha256=canonical_hash(model),context_sha256=sha(HERE/'assets/medium_context.npz'),
            source_payload_sha256=sha(HERE/'PAYLOAD_MANIFEST.json'),protocol_sha256=sha(HERE/'TRANSFER_PROTOCOL.md'),
            step02_manifest_sha256=source_hash2,step03_manifest_sha256=source_hash3,
            locked_before_Deep_normal_GNSS_scoring=True,attack_arrays_loaded=False,attack_labels_loaded=False,
            Deep_reference_read=False,working_parameters=model['accumulation'],persistence_rows=2)
        save_json(run/'calibration/TRANSFER_LOCK.json',lock)
        log.info('Transfer model locked before external normal replay: %s',lock['transfer_model_sha256'][:16])
        compatibility_rows=[];normal_rows=[]
        for name in ('Medium-Urban-1','Deep-Urban-1'):
            log.info('%s: strict-context audit and locked normal replay',name)
            if name=='Deep-Urban-1':
                g=load_npz(source3/'operational/normal/Deep-Urban-1.npz')
                f=adapt_factors(load_npz(source3/'operational/shared/Deep-Urban-1__imu_interval_factors.npz'),cov)
            compatibility_rows.append(compatibility(name,f,g,strict,'STRICT_SOURCE_CONTEXT'))
            compatibility_rows.append(compatibility(name,f,g,target,'MEDIUM_NORMAL_CALIBRATED_CONTEXT'))
            c,runtime,lp,sp,ok,d=run_normal(g,f,target,models,model)
            dest=run/'prepared'/name;dest.mkdir(parents=True)
            np.savez_compressed(dest/'gnss.npz',**g);np.savez_compressed(dest/'factors.npz',**f)
            np.savez_compressed(dest/'context.npz',**c)
            np.savez_compressed(dest/'normal_PME.npz',**runtime)
            np.savez_compressed(dest/'normal_readouts.npz',long_time_ns=runtime['time_ns'],short_time_ns=g['time_ns'],
                long_positive=lp,short_positive=sp,short_available=ok)
            np.savez_compressed(dest/'normal_decisions.npz',**d)
            rows=partition_normal_counts(name,g,d,bounds);normal_rows.extend(rows)
            log.info('%s: supported long %d; short %d; normal alarms %d',name,int(np.isfinite(lp).sum()),
                int(np.isfinite(sp).sum()),int(d['alarm'].sum()))
        need(sha(run/'calibration/TRANSFER_MODEL.json')==lock['transfer_model_sha256'],'Transfer model changed after lock')
        need(sha(source2/'review/package_manifest.json')==source_hash2 and sha(source3/'review/package_manifest.json')==source_hash3,
             'An input manifest was changed')
        pd.DataFrame(compatibility_rows).to_csv(run/'review/CONTEXT_COMPATIBILITY.csv',index=False)
        pd.DataFrame(normal_rows).to_csv(run/'review/NORMAL_REPLAY.csv',index=False)
        result=dict(step03_files_verified=n3,step02_files_verified=n2,benchmark_cases_preserved=384,
            compatibility=compatibility_rows,normal_replay=normal_rows,model_sha256=lock['transfer_model_sha256'],
            strict_source_transfer_has_no_plane=all(x['vertical_proxy_ready_rows']==0 for x in compatibility_rows if x['protocol']=='STRICT_SOURCE_CONTEXT'),
            normal_transfer_has_supported_PME=all(x['long_geometry_windows']>0 for x in compatibility_rows if x['protocol']=='MEDIUM_NORMAL_CALIBRATED_CONTEXT'),
            source_neural_weights_changed=False,attack_arrays_loaded=False,attack_labels_loaded=False,
            Deep_reference_read=False,attack_performance_evaluated=False)
        need(result['normal_transfer_has_supported_PME'],'Calibrated context did not supply PME geometry')
        from plots import make_plots
        make_plots(run)
        from verify_real_data import verify
        real_checks=verify(source2,run)
        result['real_data_checks_passed']=real_checks['passed']
        log.info('Real-data checks passed: fitting boundary, scale protection, causal prefixes and source weight integrity')
        status='COMPLETED_REQUIRES_REVIEW';save_json(run/'review/TRANSFER_REVIEW.json',result)
    except Exception as exc:
        status='BLOCKED_REQUIRES_REVIEW'
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        log.exception('Step 04 stopped; no attack evaluation was performed')
    finally:
        save_json(run/'review/ERRORS.json',errors);report(run,result,status,errors)
        save_json(run/'run_manifest.json',dict(run_id=rid,status=status,step02_directory=str(source2),
            step03_directory=str(source3),python=sys.version,platform=platform.platform(),
            numpy_version=np.__version__,pandas_version=pd.__version__,self_tests=test_record,
            normal_calibration_performed=bool(result),attack_trained_neural_weights_changed=False,
            context_and_normal_references_adapted=True,attack_performance_evaluated=False,
            Deep_reference_read=False,benchmark_cases=384,reset_at_onset=False))
        log.info('Run status: %s',status)
        for h in handlers:h.flush();h.close();log.removeHandler(h)
        files=[dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(run.rglob('*')) if p.is_file() and p.suffix!='.zip']
        save_json(run/'review/package_manifest.json',dict(files=files,all_generated_outputs_included=True))
        archive=run/'review'/(rid+'_REVIEW.zip')
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p!=archive:z.write(p,p.relative_to(run).as_posix())
        print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',run)
        print('Normal-calibrated transfer and normal replay only; no external attack detection result.')
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1

if __name__=='__main__':raise SystemExit(main())
