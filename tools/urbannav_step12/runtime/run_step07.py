"""Fit all learned methods on Medium synthetic attacks; locked replay on Deep."""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'third_party'),str(HERE/'proposed')]
import argparse
from datetime import datetime,timezone
import hashlib,io,json,logging,platform,shutil,traceback,unittest,uuid
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
import engine
from engine import load
from baselines import navigation
from core import context,pme,short_physics,readouts
import transfer as proposed
from evaluate import ORDER,NAMES,load_trace,metrics,write_table

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def need(v,message):
    if not bool(v):raise ValueError(message)

def js(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def choose(root,stage,explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    choices=[]
    for p in (root/'outputs').glob('URBANNAV_STEP%02d_*'%stage):
        try:
            m=json.loads((p/'run_manifest.json').read_text())
            if 'COMPLETED' in m['status'] and m.get('exit_code',0)==0:choices.append(p)
        except (OSError,KeyError,ValueError):pass
    if not choices:raise FileNotFoundError('No completed Step %02d folder; use --step%02d-dir PATH'%(stage,stage))
    return sorted(choices,key=lambda p:p.name)[-1]

def verify(folder,only_native=False):
    count=0
    for r in json.loads((folder/'review/package_manifest.json').read_text())['files']:
        rel=Path(r['path']);need(not rel.is_absolute() and '..' not in rel.parts,'Unsafe input manifest path')
        if only_native and rel.name!='imu_native.npz':continue
        p=folder/rel;need(p.is_file() and not p.is_symlink(),'Missing input file: '+str(rel))
        need(p.stat().st_size==r['size_bytes'] and sha(p)==r['sha256'],'Input changed: '+str(rel));count+=1
    return count

def save_trace(path,trace,ids):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    alarm=trace['alarm'];ok=trace['available']
    need(alarm.shape==ok.shape and np.all(~alarm|ok),'An alarm has no supported evidence')
    values=dict(time_ns=trace['time_ns'],stream_ids=np.asarray(ids),shape=np.array(alarm.shape,np.int64),
        alarm_bits=np.packbits(alarm,axis=1,bitorder='little'),available_bits=np.packbits(ok,axis=1,bitorder='little'))
    if 'score' in trace:values['score']=trace['score']
    np.savez_compressed(path,**values)

def native_drive(step1,step2,name,g):
    imu=load(step1/('prepared/%s/operational/imu_native.npz'%name))
    factors=load(step2/('prepared/%s/operational/imu_interval_factors.npz'%name))
    need(np.array_equal(g['time_ns'],factors['time_ns']),'Native factor/GNSS clocks differ')
    imu['factor_support']=factors['valid'].astype(bool)
    startup=json.loads((step2/('prepared/%s/startup_calibration.json'%name)).read_text())
    return imu,factors,startup

def proposed_batch(g,f,c,positions,geom,model,models):
    raw=pme.score_positions(positions,g['time_ns'],geom,model['scale_floors'])
    runtime,lt=pme.scheduled(raw,geom,g['time_ns']);runtime['time_ns']=lt
    inp,lp=readouts.predict_long(models['long'],runtime,model['normal_transform'])
    x,ok=short_physics.features(g,f,c,positions)
    sp=readouts.predict_short(models['short'],x,ok)
    return proposed.replay(inp,runtime['motion_bin'],g['time_ns'],lp,sp,model)

def summarize_report(run,status,result,errors):
    lines=['# UrbanNav external comparison','', 'Status: **'+status+'**','',
        'One Deep-Urban-1 evaluation block; Medium-Urban-1 is normal calibration only.','',
        'All learned detectors are trained on Medium synthetic fitting attacks with fixed architectures/recipes. Deep retains all 384 test cases. This is an exploratory within-UrbanNav cross-drive experiment after inspection of earlier Deep results, not a frozen-weight or blind test.','']
    if result:
        lines+=['## Observed results','',pd.DataFrame(result['table'])[['detector','before5m','before10m','within180s','normal_alarms','FA_per_hour','capped_delay_s']].to_string(index=False),'',
            'The first three counts are out of 384. Normal exposure is one clean Deep replay, approximately 0.42722 h. Delay is the mean over all attacks, capped at 180 s. The before-10-m count can include alarms later than 180 s when the 10 m deadline is later.','',
            '## Interpretation','',
            'These are observations at the locked operating points, not a guarantee that one method wins on every metric. The rows do not claim equal false-alarm rates. Inspect the normal alarms together with detection counts and the paired-clean coincidence diagnostic.','',
            'The proposed guard is fitted by the unchanged minimum-sample/envelope rules on full Medium normal data. Its actual values are saved in calibration/PROPOSED.json. Published rows are input adaptations.','',
            'The 384 variants share one drive and eight onset groups. No claim of 384 independent driving trials is made. Neural fitting uses Medium synthetic attacks; reference calibration uses Medium normal data. Earlier Deep results were inspected before this method-fitting protocol was defined, so this is exploratory and requires a fresh sequence for independent confirmation. No attack case is removed.','',
            '## Files','',
            '`results/URBANNAV_COMPARISON.csv`, `.tex`, `.pdf` and `.png` contain the one-table result. `CASE_METRICS.csv` and `PAIRED_CLEAN_DIAGNOSTICS.csv` support interpretation. Lossless alarm/support traces, all calibration, source weights and provenance are retained.']
    if errors:lines+=['','## Errors','',*[x['message'] for x in errors]]
    (run/'review/REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root');ap.add_argument('--output-root')
    for k in range(1,5):ap.add_argument('--step%02d-dir'%k)
    args=ap.parse_args()
    root=Path(args.project_root).expanduser().resolve() if args.project_root else Path.cwd().resolve()
    if not args.project_root and not (root/'outputs').is_dir():
        for p in HERE.parents:
            if (p/'outputs').is_dir():root=p;break
    parent=Path(args.output_root).expanduser().resolve() if args.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Output directory must be outside raw inputs')
    rid='URBANNAV_STEP07_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]
    run=parent/rid;run.mkdir(parents=True);(run/'review').mkdir()
    log=logging.getLogger(rid);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.FileHandler(run/'console.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='BLOCKED_REQUIRES_REVIEW';result={};errors=[];tests_record={};inputs={}
    try:
        import torch
        torch.set_num_threads(1)
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_step05.py')
        stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        tests_record=dict(run=tests.testsRun,passed=tests.wasSuccessful(),failures=len(tests.failures),errors=len(tests.errors))
        js(run/'review/SELF_TESTS.json',tests_record);(run/'review/SELF_TESTS.txt').write_text(stream.getvalue())
        need(tests.wasSuccessful(),'Comparison tests failed');log.info('Comparison tests passed: %d',tests.testsRun)
        payload=json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())
        for row in payload['files']:need(sha(HERE/row['path'])==row['sha256'],'Delivered source asset changed: '+row['path'])
        dirs={k:choose(root,k,getattr(args,'step%02d_dir'%k)) for k in range(1,5)}
        for k in range(1,5):inputs[str(k)]=dict(directory=str(dirs[k]),verified_files=verify(dirs[k],k==1),manifest_sha256=sha(dirs[k]/'review/package_manifest.json'))
        log.info('All input packages verified; native IMU files only from Step 01, no Deep reference')
        lock4=json.loads((dirs[4]/'calibration/TRANSFER_LOCK.json').read_text())
        need(lock4['step03_manifest_sha256']==inputs['3']['manifest_sha256'],'Step 04/03 binding differs')
        need(lock4['step02_manifest_sha256']==inputs['2']['manifest_sha256'],'Step 04/02 binding differs')
        model= json.loads((dirs[4]/'calibration/TRANSFER_MODEL.json').read_text())
        need(sha(dirs[4]/'calibration/TRANSFER_MODEL.json')==lock4['transfer_model_sha256'],'Step 04 model lock changed')
        need(model['persistence_rows']==2 and model['accumulation']==dict(tau_s=30.,kappa=.25,eta=.5),'Proposed source setting differs')
        for lane in ('long','short'):
            for seed in (17,29,43):
                name='%s_seed%d.npz'%(lane,seed)
                need(sha(HERE/'proposed'/name)==sha(dirs[4]/'source_snapshot/assets'/name),'Source proposed neural weight differs')
        shutil.copytree(HERE,run/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        original_bounds=json.loads((dirs[2]/'calibration/medium_temporal_split.json').read_text())
        bounds=dict(fit_start_ns=original_bounds['fit_start_ns'],fit_end_ns=original_bounds['check_end_ns'],
            common_start_ns=original_bounds['common_start_ns'],common_end_ns=original_bounds['common_end_ns'],
            fraction=1.0,purge_s=original_bounds['purge_s'])
        js(run/'calibration/NORMAL_REFERENCE_BOUNDS.json',bounds)
        medium=load(dirs[2]/'prepared/Medium-Urban-1/operational/gnss.npz')
        imu,raw_factors,startup=native_drive(dirs[1],dirs[2],'Medium-Urban-1',medium)
        log.info('Full Medium normal calibration for all methods; initial normal references; subsequent supervised fitting uses Medium attacks only')
        ff=load(dirs[4]/'prepared/Medium-Urban-1/factors.npz')
        forest=load(dirs[4]/'calibration/medium_context.npz')
        cc=context.motion_context(ff,forest)
        source_models={lane:[load(HERE/('proposed/%s_seed%d.npz'%(lane,seed))) for seed in (17,29,43)] for lane in ('long','short')}
        model,proposed_audit=proposed.fit_references(medium,ff,cc,bounds,source_models,model)
        model['protocol']='FULL_MEDIUM_NORMAL_REFERENCE_TRANSFER_R2; EXPLORATORY_AFTER_INSPECTED_DEEP'
        js(run/'calibration/PROPOSED_NORMAL_FIT_AUDIT.json',proposed_audit)
        log.info('Proposed calibration: %d moving-context normal windows; global %.8g, moving %.8g',proposed_audit['moving_rows'],model['global_guard'],model['moving_guard'])
        raw_ma=engine.ma_native(medium,imu,raw_factors,startup,log.info)
        nets=engine.load_networks()
        cal,hist,audit=engine.calibrate(medium,imu,raw_ma,bounds,nets,log.info)
        js(run/'calibration/BASELINES.json',cal);np.savez_compressed(run/'calibration/PADS_HISTOGRAM.npz',**hist)
        js(run/'calibration/NORMAL_FIT_AUDIT.json',audit)
        js(run/'calibration/PROPOSED.json',model)
        shutil.copyfile(dirs[4]/'calibration/medium_context.npz',run/'calibration/medium_context.npz')
        # Verify that future normal GNSS values cannot change baseline fitting.
        changed={k:v.copy() for k,v in medium.items()};m=medium['time_ns']>bounds['fit_end_ns']
        changed['position_EN_m'][m]+=np.random.default_rng(712).normal(size=(int(m.sum()),2))*1000
        alternative,other_hist,_=engine.calibrate(changed,imu,raw_ma,bounds,nets,lambda *x:None)
        need(json.dumps(alternative,sort_keys=True)==json.dumps(cal,sort_keys=True),'Future Medium data changed calibration')
        for key in hist:np.testing.assert_array_equal(hist[key],other_hist[key])
        js(run/'review/FITTING_BOUNDARY.json',dict(passed=True,later_normal_positions_changed=True,calibration_unchanged=True))
        from target_training import fit_all, update_normal_guards
        log.info('Training all learned methods on Medium synthetic attacks; fixed recipes, no Deep model selection')
        nets,learned=fit_all(medium,raw_factors,ff,cc,bounds,cal,model,imu,run,log.info)
        model,cal,proposed_audit=update_normal_guards(medium,ff,cc,bounds,cal,model,nets,learned,imu)
        model['protocol']='MEDIUM_SYNTHETIC_FIT_DEEP_TEST; EXPLORATORY_AFTER_PRIOR_INSPECTION'
        js(run/'calibration/PROPOSED.json',model);js(run/'calibration/BASELINES.json',cal)
        js(run/'calibration/PROPOSED_NORMAL_FIT_AUDIT.json',proposed_audit)
        frozen={p.relative_to(run/'calibration').as_posix():sha(p) for p in (run/'calibration').rglob('*') if p.is_file()}
        js(run/'calibration/ALL_METHODS_LOCK.json',dict(files=frozen,inputs=inputs,
            protocol_sha256=sha(HERE/'EXPERIMENT_PROTOCOL.md'),source_payload_sha256=sha(HERE/'PAYLOAD_MANIFEST.json'),
            before_external_attack_load=True,Deep_reference_read=False,Medium_synthetic_attack_labels_used_for_fit=True,
            Deep_attack_labels_used_for_fit=False,
            neural_architectures_fixed=True,neural_weights_fitted_on_Medium=True,Deep_attack_outcomes_used_for_numerical_calibration=False,
            prior_Deep_results_inspected=True,calibration_scope_revision_exploratory=True))
        log.info('All nine methods locked; starting external replay without refitting')
        g=load(dirs[3]/'operational/normal/Deep-Urban-1.npz')
        imu_deep,factors_deep,startup_deep=native_drive(dirs[1],dirs[2],'Deep-Urban-1',g)
        ph=engine.physical_for(g,imu_deep,cal['independent_physical'])
        raw_deep=engine.ma_native(g,imu_deep,factors_deep,startup_deep,log.info)
        np.savez_compressed(run/'calibration/MEDIUM_NATIVE_MA.npz',**raw_ma)
        (run/'prepared').mkdir();np.savez_compressed(run/'prepared/DEEP_NATIVE_MA.npz',**raw_deep)
        np.savez_compressed(run/'prepared/DEEP_INDEPENDENT_MOTION.npz',**ph)
        records=pd.read_csv(dirs[3]/'operational_manifest.csv',dtype=str).to_dict('records')
        need(len(records)==385 and records[0]['case_id']=='NORMAL','Operational benchmark population changed')
        ids=[r['case_id'] for r in records];positions=[]
        for row in records:
            a=load(dirs[3]/row['file']);need(set(a)==set(g),'Operational GNSS fields differ')
            for key in g:
                if key!='position_EN_m':np.testing.assert_array_equal(a[key],g[key])
            positions.append(a['position_EN_m'])
        positions=np.stack(positions);need(positions.shape==(385,len(g['time_ns']),2),'Unexpected benchmark shape')
        del imu,raw_factors
        traces={k:dict(time_ns=g['time_ns'],alarm=[],available=[],score=[]) for k in ('CUSUM','EWMA','SR','DIRECT','MLP','CFC','MA')}
        for start in range(0,385,16):
            p=positions[start:start+16]
            batch=engine.independent_replay(g,ph,p,cal,nets)
            batch['MA']=engine.ma_replay(g,raw_deep,p,cal)
            for kind,tr in batch.items():
                for key in ('alarm','available','score'):traces[kind][key].append(tr[key])
            log.info('Independent/classical/neural/MM-VIDC replay: %d/385 streams',min(start+16,385))
        for kind,tr in traces.items():
            for key in ('alarm','available','score'):tr[key]=np.concatenate(tr[key],axis=0)
            save_trace(run/('decisions/%s.npz'%kind),tr,ids)
        del traces
        pads,checks=engine.pads_replay(g,engine.pads_physical(ph),positions,cal,hist,log.info)
        save_trace(run/'decisions/PADS.npz',pads,ids);js(run/'review/PADS_FULL_VS_PREFIX.json',checks);del pads
        f=load(dirs[4]/'prepared/Deep-Urban-1/factors.npz')
        forest=load(dirs[4]/'calibration/medium_context.npz');c=context.motion_context(f,forest)
        geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
        models={lane:[load(run/('calibration/learned/%s_seed%d.npz'%(lane,seed))) for seed in (17,29,43)] for lane in ('long','short')}
        collected=[]
        for start in range(0,385,32):
            collected.append(proposed_batch(g,f,c,positions[start:start+32],geom,model,models))
            log.info('Locked PME-GSD replay: %d/385 streams',min(start+32,385))
        proposal=dict(time_ns=g['time_ns'],alarm=np.concatenate([x['alarm'] for x in collected]),
            available=np.concatenate([x['available'] for x in collected]))
        normal4=load(dirs[4]/'prepared/Deep-Urban-1/normal_decisions.npz')
        js(run/'review/PROPOSED_NORMAL_DIFFERENCE_FROM_STEP04.json',dict(
            old_normal_alarms=int(normal4['alarm'].sum()),new_normal_alarms=int(proposal['alarm'][0].sum()),
            changed_normal_alarm_timestamps=int(np.sum(proposal['alarm'][:1]!=normal4['alarm'])),
            all_methods_received_full_Medium_normal_reference_calibration=True))
        save_trace(run/'decisions/PROPOSED.npz',proposal,ids)
        np.savez_compressed(run/'decisions/PROPOSED_LONG_DIAGNOSTICS.npz',long_time_ns=collected[0]['long_time_ns'],
            stream_ids=np.asarray(ids),decision_score=np.concatenate([x['long_decision_score'] for x in collected]),
            corroboration=np.concatenate([x['corroboration'] for x in collected]))
        # Every operational replay is now saved. Only here read onset/deadline labels.
        case_rows=pd.read_csv(dirs[3]/'offline_only/case_manifest.csv',dtype=str).to_dict('records')
        summaries=[];all_cases=[];paired=[]
        for method in ORDER:
            tr=load_trace(run/('decisions/%s.npz'%method));summary,rows=metrics(tr,case_rows)
            summary=dict(method=method,detector=NAMES[method],**summary);summaries.append(summary)
            all_cases.extend(dict(method=method,**row) for row in rows)
            paired.append({k:summary[k] for k in ('method','before5m','before5m_coincident_clean','normal_alarms','mean_support_first180s')})
            log.info('%s: %d/%d/%d; NA %d; FA/h %.4f; delay %.4fs',NAMES[method],summary['before5m'],
                summary['before10m'],summary['within180s'],summary['normal_alarms'],summary['FA_per_hour'],summary['capped_delay_s'])
        write_table(run/'results',summaries)
        pd.DataFrame(all_cases).to_csv(run/'results/CASE_METRICS.csv',index=False)
        pd.DataFrame(paired).to_csv(run/'results/PAIRED_CLEAN_DIAGNOSTICS.csv',index=False)
        for name,digest in frozen.items():need(sha(run/'calibration'/name)==digest,'Calibration changed after lock')
        result=dict(table=summaries,all_cases_retained=True,case_records=len(all_cases),
            all_methods_frozen_before_attack_load=True,neural_models_fitted_on_Medium_only=True,full_Medium_normal_references=True,
            external_results_previously_inspected=True,confirmatory_blind_generalization_claim=False,
            published_author_runs=False,Deep_reference_read=False,direct_threshold_or_case_selection_from_Deep_outcomes=False)
        js(run/'review/COMPARISON_REVIEW.json',result);status='COMPLETED_REQUIRES_REVIEW'
    except Exception as exc:
        status='BLOCKED_REQUIRES_REVIEW';errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        log.exception('Step 07 stopped; incomplete results must not be used as the final table')
    finally:
        js(run/'review/ERRORS.json',errors);summarize_report(run,status,result,errors)
        import importlib.metadata as md
        versions={}
        for name in ('numpy','pandas','scipy','torch'):
            try:versions[name]=md.version(name)
            except md.PackageNotFoundError:pass
        js(run/'run_manifest.json',dict(run_id=rid,status=status,inputs=inputs,python=sys.version,
            platform=platform.platform(),versions=versions,vendored_ncps_wheel_version='1.0.1',
            self_tests=tests_record,external_comparison_completed=bool(result),Deep_reference_read=False,
            neural_weights_fitted_on_Medium=True,benchmark_cases=384,evaluation_drive='Deep-Urban-1'))
        log.info('Run status: %s',status)
        for h in handlers:h.flush();h.close();log.removeHandler(h)
        files=[dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p))
            for p in sorted(run.rglob('*')) if p.is_file() and p.suffix!='.zip']
        js(run/'review/package_manifest.json',dict(files=files,complete_generated_outputs=True))
        archive=run/'review'/(rid+'_REVIEW.zip')
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p!=archive:z.write(p,p.relative_to(run).as_posix())
        print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',run)
        if status=='COMPLETED_REQUIRES_REVIEW':print('TABLE:',run/'results/URBANNAV_COMPARISON.pdf')
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1

if __name__=='__main__':raise SystemExit(main())
