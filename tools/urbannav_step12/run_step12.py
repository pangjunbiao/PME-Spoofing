"""Fixed paired-fit candidate, matched training cohort for baselines, one Deep replay."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;RUNTIME=HERE/'runtime'
sys.path[:0]=[str(RUNTIME),str(RUNTIME/'proposed'),str(RUNTIME/'third_party')]
import argparse,copy,json,shutil,traceback,zipfile,io,unittest
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
from core import context,pme,readouts,short_physics
import transfer
import engine
from baselines import networks,navigation
from run_step07 import choose,verify,sha,js,need,load,native_drive,save_trace
from evaluate import ORDER,NAMES,load_trace,metrics,write_table
from paired import training_cases,paired_examples
from train import worker
from gsd_filter import replay

SEEDS=(17,29,43)


def prepare(g,raw_factors,f,c,bounds,cal,model,imu,run):
    cache=run/'training_cache';cache.mkdir()
    cases,positions,onsets=training_cases(g,raw_factors,bounds,RUNTIME/'texcup_source_recipe.json')
    js(cache/'cases.json',cases);js(cache/'bounds.json',bounds);onsets.to_csv(cache/'MEDIUM_ONSETS.csv',index=False)
    np.save(cache/'medium_positions.npy',positions)
    geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    lh=[];lo=[];sx=[];so=[];fx=[];av=[];hs=[]
    ph=engine.physical_for(g,imu,cal['independent_physical']);config=json.loads((RUNTIME/'assets/source_config.json').read_text())
    for start in range(0,385,24):
        pos=positions[start:start+24];raw=pme.score_positions(pos,g['time_ns'],geom,model['scale_floors'])
        rt,lt=pme.scheduled(raw,geom,g['time_ns']);rt['time_ns']=lt
        inp=readouts.pack_inputs(rt,model['normal_transform'],'heading_first_protected',True)
        readouts.expose_quality_factors(inp,rt,model['normal_transform']);x,ok=readouts.windows(inp);lh.append(x);lo.append(ok)
        x,ok=short_physics.features(g,f,c,pos);sx.append(x);so.append(ok)
        rep=navigation.residuals(g,ph,pos,config['physical']);fx.append(rep['features']);av.append(rep['available']);hs.append(rep['history_supported'])
        print('Training histories:',min(start+24,385),'/385',flush=True)
    lh=np.concatenate(lh);lo=np.concatenate(lo);sx=np.concatenate(sx);so=np.concatenate(so)
    sh=np.lib.stride_tricks.sliding_window_view(np.pad(sx,((0,0),(12,0),(0,0))),13,axis=1).transpose(0,1,3,2)
    data,la=paired_examples(lh,lo,lt,cases,bounds);np.savez_compressed(cache/'LONG_PAIRS.npz',**data)
    data,sa=paired_examples(sh,so,g['time_ns'],cases,bounds);np.savez_compressed(cache/'SHORT_PAIRS.npz',**data)
    rep=dict(time_ns=g['time_ns'],features=np.concatenate(fx),available=np.concatenate(av),history_supported=np.concatenate(hs))
    fit=(g['time_ns']>=bounds['fit_start_ns'])&(g['time_ns']<=bounds['fit_end_ns']);rep['available'][:,~fit]=False
    np.savez_compressed(cache/'INDEPENDENT_REPRESENTATION.npz',**rep)
    scaler=networks.fit_scaler(rep,cases,8,positive_window='180s');js(cache/'SCALER.json',scaler)
    js(cache/'POPULATION.json',dict(long=la,short=sa,standalone=scaler['population'],training_only=True,
        onset_span_s=(int(onsets.time_ns.max())-int(onsets.time_ns.min()))/1e9,
        minimum_training_followup_s=30.,external_benchmark_followup_s=205.,test_case_population_changed=False))
    return cache


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root');ap.add_argument('--output-root')
    for k in range(1,5):ap.add_argument('--step%02d-dir'%k)
    args=ap.parse_args();root=Path(args.project_root).resolve() if args.project_root else Path.cwd().resolve()
    parent=Path(args.output_root).resolve() if args.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must be outside raw data')
    rid='URBANNAV_STEP12_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=parent/rid;(run/'review').mkdir(parents=True);(run/'calibration').mkdir();status='BLOCKED_REQUIRES_REVIEW';errors=[];inputs={};rows=[]
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_paired.py');stream=io.StringIO()
        result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite);(run/'review/TESTS.txt').write_text(stream.getvalue())
        need(result.wasSuccessful() and result.testsRun>0,'Training/protocol tests failed')
        bundle=RUNTIME/'frozen_step07';binding=json.loads((bundle/'BUNDLE_MANIFEST.json').read_text())
        payload=json.loads((RUNTIME/'PAYLOAD_MANIFEST.json').read_text())
        for item in payload['files']:need(sha(RUNTIME/item['path'])==item['sha256'],'Source core changed: '+item['path'])
        for item in binding['files']:need(sha(bundle/item['path'])==item['sha256'],'Source bundle changed: '+item['path'])
        dirs={k:choose(root,k,getattr(args,'step%02d_dir'%k)) for k in range(1,5)}
        for k,d in dirs.items():
            inputs[str(k)]=dict(directory=str(d),verified_files=verify(d,k==1),manifest_sha256=sha(d/'review/package_manifest.json'))
            need(inputs[str(k)]['manifest_sha256']==binding['source_inputs'][str(k)]['manifest_sha256'],'Reviewed input identity differs for Step %02d'%k)
        shutil.copytree(HERE,run/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        cal=json.loads((bundle/'calibration/BASELINES.json').read_text());source_model=json.loads((bundle/'calibration/PROPOSED.json').read_text())
        hist=load(bundle/'calibration/PADS_HISTOGRAM.npz')
        old=json.loads((dirs[2]/'calibration/medium_temporal_split.json').read_text());bounds=dict(fit_start_ns=old['fit_start_ns'],fit_end_ns=old['check_end_ns'])
        js(run/'calibration/BOUNDS.json',bounds)
        g=load(dirs[2]/'prepared/Medium-Urban-1/operational/gnss.npz');imu,raw,startup=native_drive(dirs[1],dirs[2],'Medium-Urban-1',g)
        f=load(dirs[4]/'prepared/Medium-Urban-1/factors.npz');forest=load(dirs[4]/'calibration/medium_context.npz');c=context.motion_context(f,forest)
        print('Verified original packages; preparing broader Medium-only paired training',flush=True)
        cache=prepare(g,raw,f,c,bounds,cal,source_model,imu,run)
        out=run/'calibration/learned';out.mkdir()
        with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
            tasks=[pool.submit(worker,s,str(cache.resolve()),str(out.resolve()),str(RUNTIME.resolve())) for s in SEEDS]
            for task in as_completed(tasks):print('Completed all six fitted components for seed',task.result(),flush=True)
        learned={mode:{lane:[load(out/('%s_%s_seed%d.npz'%(mode,lane,s))) for s in SEEDS] for lane in ('long','short')} for mode in ('paired','unpaired')}
        models={}
        for mode in learned:
            models[mode],audit=transfer.fit_references(g,f,c,bounds,learned[mode],source_model)
            js(run/('calibration/'+mode.upper()+'.json'),models[mode]);js(run/('review/'+mode.upper()+'_NORMAL_FIT.json'),audit)
        config=json.loads((RUNTIME/'assets/source_config.json').read_text());selected=json.loads((RUNTIME/'assets/SELECTED_NEURAL_MODELS.json').read_text())
        nets={kind:[networks.load_model(out/('%s_seed%d.npz'%(kind,s)),kind,56,selected[kind]['profile'],'cpu',config['neural']['dropout']) for s in SEEDS] for kind in ('MLP','CFC')}
        cal['source_training_scaler']=json.loads((cache/'SCALER.json').read_text())
        rep=navigation.residuals(g,engine.physical_for(g,imu,cal['independent_physical']),g['position_EN_m'][None],config['physical'])
        normal_mask=(g['time_ns']>=bounds['fit_start_ns']+95000000000)&(g['time_ns']<=bounds['fit_end_ns'])
        for kind in nets:
            score=networks.predict(rep,cal['source_training_scaler'],nets[kind],selected[kind]['profile'],config['neural'],'cpu')
            cal['methods'][kind]['guard']=engine.guards_from_normal(score,np.broadcast_to(normal_mask,score.shape))
        js(run/'calibration/BASELINES.json',cal);np.savez_compressed(run/'calibration/PADS_HISTOGRAM.npz',**hist)
        np.savez_compressed(run/'calibration/medium_context.npz',**forest)
        locks={p.relative_to(run/'calibration').as_posix():sha(p) for p in sorted((run/'calibration').rglob('*')) if p.is_file()}
        js(run/'calibration/ALL_METHODS_LOCK.json',dict(files=locks,inputs=inputs,protocol_sha256=sha(HERE/'PROTOCOL.md'),
            locked_before_Deep_attack_load=True,Deep_used_for_fitting=False,Deep_used_for_model_selection=False,
            previous_Deep_outcomes_known=True,main_candidate_fixed='PAIRED_FILTERED',same_training_onset_cohort_for_all_neural_methods=True))
        print('All nine methods and ablations locked. Starting one exploratory Deep replay.',flush=True)
        deep=load(dirs[3]/'operational/normal/Deep-Urban-1.npz');di,dr,ds=native_drive(dirs[1],dirs[2],'Deep-Urban-1',deep)
        ph=engine.physical_for(deep,di,cal['independent_physical']);ma=engine.ma_native(deep,di,dr,ds,print)
        manifest=pd.read_csv(dirs[3]/'operational_manifest.csv',dtype=str).to_dict('records')
        need(len(manifest)==385 and manifest[0]['case_id']=='NORMAL','Benchmark changed')
        ids=[r['case_id'] for r in manifest];positions=[]
        for row in manifest:
            a=load(dirs[3]/row['file'])
            for key in deep:
                if key!='position_EN_m':np.testing.assert_array_equal(a[key],deep[key])
            positions.append(a['position_EN_m'])
        positions=np.stack(positions)
        tr={k:dict(time_ns=deep['time_ns'],alarm=[],available=[],score=[]) for k in ('CUSUM','EWMA','SR','DIRECT','MLP','CFC','MA')}
        for start in range(0,385,16):
            batch=engine.independent_replay(deep,ph,positions[start:start+16],cal,nets)
            batch['MA']=engine.ma_replay(deep,ma,positions[start:start+16],cal)
            for kind,value in batch.items():
                for key in ('alarm','available','score'):tr[kind][key].append(value[key])
            print('Baseline replay:',min(start+16,385),'/385',flush=True)
        for kind,value in tr.items():
            for key in ('alarm','available','score'):value[key]=np.concatenate(value[key])
            save_trace(run/('decisions/'+kind+'.npz'),value,ids)
        del tr
        pads,checks=engine.pads_replay(deep,engine.pads_physical(ph),positions,cal,hist,print)
        save_trace(run/'decisions/PADS.npz',pads,ids);js(run/'review/PADS_PREFIX_CHECK.json',checks)
        df=load(dirs[4]/'prepared/Deep-Urban-1/factors.npz');dc=context.motion_context(df,forest)
        geom=pme.add_noise_geometry(pme.make_geometry(deep['time_ns'],deep['usable'],deep['position_scale_m'],dc))
        specifications=(('PROPOSED','paired',True),('PAIRED_REINFORCEMENT','paired',False),('UNPAIRED_FILTERED','unpaired',True))
        collected={k:[] for k,_,_ in specifications}
        need(models['paired']['scale_floors']==models['unpaired']['scale_floors'],'Long physics differs')
        for start in range(0,385,32):
            pp=positions[start:start+32];raw_score=pme.score_positions(pp,deep['time_ns'],geom,models['paired']['scale_floors'])
            rt,lt=pme.scheduled(raw_score,geom,deep['time_ns']);rt['time_ns']=lt
            sx,so=short_physics.features(deep,df,dc,pp)
            predictions={}
            for mode in ('paired','unpaired'):
                inp,lp=readouts.predict_long(learned[mode]['long'],rt,models[mode]['normal_transform'])
                sp=readouts.predict_short(learned[mode]['short'],sx,so);predictions[mode]=(inp,lp,sp)
            for kind,mode,attenuate in specifications:
                inp,lp,sp=predictions[mode]
                collected[kind].append(replay(inp,rt['motion_bin'],deep['time_ns'],lp,sp,models[mode],attenuate=attenuate))
            print('Paired/unpaired proposed replay:',min(start+32,385),'/385',flush=True)
        for kind,_,_ in specifications:
            parts=collected[kind];save_trace(run/('decisions/'+kind+'.npz'),dict(time_ns=parts[0]['time_ns'],
                alarm=np.concatenate([a['alarm'] for a in parts]),available=np.concatenate([a['available'] for a in parts])),ids)
        # Offline attack labels are opened only after every operational trace is saved.
        cases=pd.read_csv(dirs[3]/'offline_only/case_manifest.csv',dtype=str).to_dict('records');detail=[];ablation=[]
        for kind in (*ORDER,'PAIRED_REINFORCEMENT','UNPAIRED_FILTERED'):
            summary,individual=metrics(load_trace(run/('decisions/'+kind+'.npz')),cases)
            name=NAMES[kind] if kind in NAMES else kind
            record=dict(method=kind,detector=name,**summary)
            if kind in ORDER:rows.append(record)
            if kind in ('PROPOSED','PAIRED_REINFORCEMENT','UNPAIRED_FILTERED'):ablation.append(record)
            detail.extend(dict(method=kind,**r) for r in individual)
        NAMES['PROPOSED']='Proposed (paired-fit variant)'
        for row in rows:
            if row['method']=='PROPOSED':row['detector']=NAMES['PROPOSED']
        write_table(run/'results',rows);pd.DataFrame(ablation).to_csv(run/'results/PROPOSED_ABLATIONS.csv',index=False)
        pd.DataFrame(detail).to_csv(run/'results/CASE_METRICS.csv',index=False)
        expected=pd.read_csv(bundle/'EXPECTED_COMPARISON.csv').set_index('method');actual=pd.DataFrame(rows).set_index('method')
        unchanged=['CUSUM','EWMA','SR','DIRECT','MA','PADS'];cols=['before5m','before10m','within180s','normal_alarms']
        np.testing.assert_array_equal(actual.loc[unchanged,cols].to_numpy(),expected.loc[unchanged,cols].to_numpy())
        for name,value in locks.items():need(sha(run/'calibration'/name)==value,'Fit changed after Deep scoring')
        js(run/'review/LOCK_AND_CLASSICAL_CHECK.json',dict(passed=True,all_fitted_files_unchanged=True,
            six_unchanged_calibration_comparators_match=True,standalone_MLP_CfC_refitted_on_same_broader_cohort=True))
        status='COMPLETED_REQUIRES_REVIEW';print(pd.DataFrame(rows).to_string(index=False),flush=True)
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
    finally:
        js(run/'review/ERRORS.json',errors)
        js(run/'run_manifest.json',dict(run_id=rid,status=status,inputs=inputs,benchmark_cases=384,
            protocol='BROADER_MEDIUM_COHORT_PAIRED_FIT_AND_LEARNED_ATTENUATION_EXPLORATORY',
            main_candidate_fixed_before_Deep='PROPOSED',baseline_weakened=False,test_cases_changed=False,
            Deep_used_for_fitting_or_selection=False,prior_Deep_results_inspected=True))
        text='# One exploratory paired-fit comparison on the original Deep benchmark\n\nStatus: '+status+'\n\n'
        text+='This is a new fitting and decision-rule variant. Every standalone neural comparator uses the same broader fitting-onset cohort. Original data, the 384 Deep attacks, exposure and metric definitions remain unchanged. No independent generalization confirmation is claimed.\n\n'
        if rows:text+=pd.DataFrame(rows).to_string(index=False)+'\n'
        (run/'review/REPORT.md').write_text(text,encoding='utf-8')
        files=[dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(run.rglob('*'))
               if p.is_file() and p.suffix not in ('.zip','.pyc') and '__pycache__' not in p.parts]
        js(run/'review/package_manifest.json',dict(files=files,nested_zip_copies_excluded=True))
        archive=run/'review'/(rid+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p.suffix not in ('.zip','.pyc') and '__pycache__' not in p.parts:z.write(p,p.relative_to(run).as_posix())
        print('STATUS:',status,flush=True);print('REVIEW ZIP:',archive,flush=True);print('RESULTS FOLDER:',run,flush=True)
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
