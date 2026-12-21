"""Recompute the frozen Step-12 paired-fit candidate and its matching comparators.

No model fitting or operating-point selection occurs here. Expected metrics
are read only after all nine replays, for verification, never for detection.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
HERE=ROOT/'runtime'
sys.path[:0]=[str(HERE),str(HERE/'third_party'),str(HERE/'proposed')]
import argparse
import json
import shutil
import traceback
import zipfile
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
import engine
from core import context,pme
from baselines import networks
from evaluate import ORDER,NAMES,load_trace,metrics,write_table
from run_step07 import choose,verify,sha,load,js,need,native_drive,save_trace
from proposed_ops import proposed_batch


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root');ap.add_argument('--output-root')
    for k in range(1,5):ap.add_argument('--step%02d-dir'%k)
    args=ap.parse_args();root=Path(args.project_root).resolve() if args.project_root else Path.cwd().resolve()
    if not (root/'outputs').is_dir() and not args.project_root:
        for parent in HERE.parents:
            if (parent/'outputs').is_dir():root=parent;break
    parent=Path(args.output_root).resolve() if args.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Output must be outside original data')
    rid='U12F_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=parent/rid;run.mkdir(parents=True);(run/'review').mkdir()
    log=[];status='BLOCKED_REQUIRES_REVIEW';errors=[];inputs={};summaries=[]
    def emit(message,*a):
        line=message%a if a else message;print(line,flush=True);log.append(line)
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        bundle=ROOT/'locked';manifest=json.loads((bundle/'BUNDLE_MANIFEST.json').read_text())
        need(sha(HERE/'PAYLOAD_MANIFEST.json')==manifest['source_payload_sha256'],'Core payload manifest differs')
        payload=json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())
        for row in payload['files']:
            need(sha(HERE/row['path'])==row['sha256'],'Tested core source changed: '+row['path'])
        for row in manifest['files']:
            need(sha(bundle/row['path'])==row['sha256'],'Frozen bundle changed: '+row['path'])
        dirs={k:choose(root,k,getattr(args,'step%02d_dir'%k)) for k in range(1,5)}
        for k in range(1,5):
            inputs[str(k)]=dict(directory=str(dirs[k]),verified_files=verify(dirs[k],k==1),
                manifest_sha256=sha(dirs[k]/'review/package_manifest.json'))
            need(inputs[str(k)]['manifest_sha256']==manifest['source_inputs'][str(k)]['manifest_sha256'],
                'Input package differs from tested fit. Use the exact reviewed Step %02d package or run a separately disclosed full fit.'%k)
        for row in manifest['variant_source_files']:
            need(sha(ROOT/row['path'])==row['sha256'],'Paired runtime changed: '+row['path'])
        shutil.copytree(bundle/'calibration',run/'calibration')
        cal=json.loads((run/'calibration/BASELINES.json').read_text());model=json.loads((run/'calibration/PAIRED.json').read_text())
        config=json.loads((HERE/'assets/source_config.json').read_text());selected=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
        nets={kind:[networks.load_model(run/('calibration/learned/%s_seed%d.npz'%(kind,s)),kind,56,
            selected[kind]['profile'],'cpu',config['neural']['dropout']) for s in (17,29,43)] for kind in ('MLP','CFC')}
        learned={lane:[load(run/('calibration/learned/paired_%s_seed%d.npz'%(lane,s))) for s in (17,29,43)] for lane in ('long','short')}
        hist=load(run/'calibration/PADS_HISTOGRAM.npz')
        emit('Frozen model and exact input identities verified; no fitting or threshold selection')
        g=load(dirs[3]/'operational/normal/Deep-Urban-1.npz')
        imu,factors,startup=native_drive(dirs[1],dirs[2],'Deep-Urban-1',g)
        ph=engine.physical_for(g,imu,cal['independent_physical'])
        raw=engine.ma_native(g,imu,factors,startup,emit)
        records=pd.read_csv(dirs[3]/'operational_manifest.csv',dtype=str).to_dict('records')
        need(len(records)==385 and records[0]['case_id']=='NORMAL','Population changed')
        ids=[r['case_id'] for r in records];positions=[]
        for r in records:
            x=load(dirs[3]/r['file'])
            for key in g:
                if key!='position_EN_m':np.testing.assert_array_equal(g[key],x[key])
            positions.append(x['position_EN_m'])
        positions=np.stack(positions)
        traces={k:dict(time_ns=g['time_ns'],alarm=[],available=[],score=[]) for k in ('CUSUM','EWMA','SR','DIRECT','MLP','CFC','MA')}
        for start in range(0,385,16):
            batch=engine.independent_replay(g,ph,positions[start:start+16],cal,nets)
            batch['MA']=engine.ma_replay(g,raw,positions[start:start+16],cal)
            for kind,tr in batch.items():
                for key in ('alarm','available','score'):traces[kind][key].append(tr[key])
            emit('Independent/MM-VIDC replay: %d/385',min(start+16,385))
        for kind,tr in traces.items():
            for key in ('alarm','available','score'):tr[key]=np.concatenate(tr[key])
            save_trace(run/('decisions/%s.npz'%kind),tr,ids)
        del traces
        pads,checks=engine.pads_replay(g,engine.pads_physical(ph),positions,cal,hist,emit)
        save_trace(run/'decisions/PADS.npz',pads,ids);js(run/'review/PADS_FULL_VS_PREFIX.json',checks)
        f=load(dirs[4]/'prepared/Deep-Urban-1/factors.npz');forest=load(dirs[4]/'calibration/medium_context.npz')
        c=context.motion_context(f,forest)
        geometry=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
        collected=[]
        for start in range(0,385,32):
            collected.append(proposed_batch(g,f,c,positions[start:start+32],geometry,model,learned))
            emit('Frozen PME-GSD replay: %d/385',min(start+32,385))
        save_trace(run/'decisions/PROPOSED.npz',dict(time_ns=g['time_ns'],
            alarm=np.concatenate([x['alarm'] for x in collected]),available=np.concatenate([x['available'] for x in collected])),ids)
        # Detection is finished. Labels/expected metrics are offline checks only.
        cases=pd.read_csv(dirs[3]/'offline_only/case_manifest.csv',dtype=str).to_dict('records');detail=[]
        for method in ORDER:
            summary,rows=metrics(load_trace(run/('decisions/%s.npz'%method)),cases)
            summaries.append(dict(method=method,detector=NAMES[method],**summary));detail.extend(dict(method=method,**r) for r in rows)
        write_table(run/'results',summaries);pd.DataFrame(detail).to_csv(run/'results/CASE_METRICS.csv',index=False)
        expected=pd.read_csv(bundle/'EXPECTED_COMPARISON.csv').set_index('method')
        actual=pd.DataFrame(summaries).set_index('method')
        cols=['before5m','before10m','within180s','normal_alarms','before5m_coincident_clean']
        np.testing.assert_array_equal(actual.loc[expected.index,cols].to_numpy(),expected[cols].to_numpy())
        np.testing.assert_allclose(actual.loc[expected.index,['FA_per_hour','capped_delay_s']],expected[['FA_per_hour','capped_delay_s']],rtol=1e-10,atol=1e-8)
        js(run/'review/FROZEN_REPRODUCTION_CHECK.json',dict(passed=True,all_nine_rows_match=True,no_training=True,
            expected_values_used_only_after_detection=True,Deep_reference_read=False))
        status='COMPLETED_REQUIRES_REVIEW'
        emit('All nine observed rows match the delivered expected results')
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        emit('Run stopped: %s',str(exc))
    finally:
        (run/'console.log').write_text('\n'.join(log)+'\n',encoding='utf-8');js(run/'review/ERRORS.json',errors)
        import importlib.metadata as metadata
        versions={name:metadata.version(name) for name in ('numpy','pandas','scipy','torch')}
        js(run/'run_manifest.json',dict(run_id=rid,status=status,inputs=inputs,frozen_replay=True,
            fitted_on_this_run=False,Deep_reference_read=False,benchmark_cases=384,
            python=sys.version,versions=versions))
        (run/'review/REPORT.md').write_text('# Frozen Step-12 paired-fit replay\n\nStatus: '+status+'\n\n'+
            'This recomputes all nine methods from native sensor packages using the delivered paired Medium-fitted model and updated standalone networks. No fitting or threshold selection occurs. '+
            'The underlying Step-12 experiment is exploratory after earlier Deep results were inspected. These are the locked Step-12 operating points; equal external false-alarm rates are not claimed.\n',encoding='utf-8')
        files=[dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(run.rglob('*')) if p.is_file()]
        js(run/'review/package_manifest.json',dict(files=files,complete_generated_outputs=True))
        archive=run/'review'/(rid+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p!=archive:z.write(p,p.relative_to(run).as_posix())
        print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',run)
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
