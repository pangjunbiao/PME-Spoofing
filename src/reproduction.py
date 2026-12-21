"""Named frozen reproduction stage, from saved foundation to emitted alarms.

Expected outputs and offline metadata are used after all operational inference.
They never select a model, threshold, reset, support flag or score.
"""
import json,time,unittest,io
from pathlib import Path
import numpy as np
from src.config import read_config
from src.data.texcup import read_csv,write_csv,require,child
from src.data.operational_loader import load_rtk
from src.utils.provenance import sha256_file,write_json
from src.evidence import pme,short_physics
from src.evidence.mechanism import declared_span_check
from src.models import readouts
from src.training.calibrate import load_frozen
from src.detection import gsd
from src.detection.alarm_events import events

NAME='PME-GSD and Frozen Reference Reproduction'

def npz(path):
    with np.load(str(path),allow_pickle=False) as z:return {k:z[k] for k in z.files}

def reviewed_foundation(root,config,log):
    pin=config['accepted_parent'];directory=root/'outputs'/pin['run_id']
    require(directory.is_dir(),'Accepted foundation run is missing: '+str(directory))
    manifest=directory/'run_manifest.json';package=directory/'review/package_manifest.json'
    require(sha256_file(manifest)==pin['manifest_sha256'],'Accepted foundation run record changed')
    require(sha256_file(package)==pin['package_manifest_sha256'],'Accepted foundation package record changed')
    record=json.loads(manifest.read_text(encoding='utf-8'))
    require(record['status']=='VERIFIED_DATA_AND_CAUSAL_IMU_FOUNDATION_COMPLETED_REQUIRES_REVIEW' and record['exit_code']==0,'Foundation was not completed')
    inventory=json.loads(package.read_text(encoding='utf-8'))
    for row in inventory['files']:
        p=child(directory,row['path']);require(p.is_file() and not p.is_symlink(),'Foundation artifact missing')
        require(p.stat().st_size==row['size_bytes'] and sha256_file(p)==row['sha256'],'Foundation artifact changed: '+row['path'])
    operational=read_csv(directory/'foundation/operational_manifest.csv')
    require(len([r for r in operational if r['case_id']])==config['inference']['required_cases'],'Foundation case count differs')
    for k,row in enumerate(operational):
        p=child(directory,row['file']);require(p.is_file() and not p.is_symlink(),'Missing prepared operational stream: '+str(p))
        require(p.stat().st_size==int(row['bytes']) and sha256_file(p)==row['sha256'],'Prepared operational stream changed: '+row['file'])
        if (k+1)%250==0:log('Verified prepared operational streams %d / %d',k+1,len(operational))
    return directory,dict(stage_name='Verified Data and Causal IMU Foundation',run_id=record['run_id'],manifest_path=str(manifest),manifest_sha256=pin['manifest_sha256'],status=record['status']),operational

def infer_role(parent,role,records,model,nets,output,batch_size,log):
    foundation=parent/'foundation';rid=role['role_id'];g=load_rtk(foundation/'operational/RTK/normal'/(rid+'.npz'))
    factor=npz(foundation/'factors'/(rid+'__1s.npz'));context=npz(foundation/'context'/(rid+'.npz'))
    require(np.array_equal(g['time_ns'],factor['time_ns']) and np.array_equal(g['time_ns'],context['time_ns']),'Foundation clocks differ')
    geometry=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],context))
    require(len(geometry)>0,'No long evidence windows')
    ordered=[r for r in records if r['role_id']==rid and r['case_id']]
    ids=np.asarray([rid]+[r['case_id'] for r in ordered]);specs=[None]+ordered
    full=output/'inference/full';full.mkdir(parents=True,exist_ok=True);parts=[]
    start=time.perf_counter();batch_times=[]
    for a in range(0,len(specs),batch_size):
        loaded=[]
        for row in specs[a:a+batch_size]:
            values=g if row is None else load_rtk(child(parent,row['file']))
            for field in ('time_ns','usable','position_scale_m','receiver_mode'):
                require(np.array_equal(values[field],g[field]),'Geometry inputs differ across prepared streams: '+field)
            loaded.append(values['position_EN_m'])
        positions=np.asarray(loaded)
        raw=pme.score_positions(positions,g['time_ns'],geometry,model['scale_floors'])
        runtime,long_time=pme.scheduled(raw,geometry,g['time_ns']);runtime['time_ns']=long_time
        inputs,long_score=readouts.predict_long(nets['long'],runtime,model['normal_transform'])
        features,support=short_physics.features(g,factor,context,positions)
        short_score=readouts.predict_short(nets['short'],features,support)
        result=gsd.run(g['time_ns'],long_time,inputs,long_score,short_score,runtime['motion_bin'],model)
        # Diagnostic representations are retained with the actual emitted events.
        result['long_evidence']=runtime['heading_first_protected'];result['protected_scale']=runtime['protected_scale']
        result['unfloored_protected_scale']=runtime['bank_error_scale'];result['long_quality']=inputs['quality']
        result['long_standardized']=inputs['z'];result['long_readout']=long_score;result['short_readout']=short_score
        result['short_features']=features;result['stream_ids']=ids[a:a+len(loaded)]
        np.savez_compressed(full/(rid+'__batch_%04d.npz'%a),**result)
        # Keep only report-sized arrays in memory across batches.
        parts.append({k:result[k] for k in ('time_ns','score','alarm','available','ranking_score_pre_shared_holdoff')})
        batch_times.append(dict(role=role['role'],completed_streams=a+len(loaded),total_streams=len(ids),elapsed_s=time.perf_counter()-start))
        log('%s: inferred %d / %d complete histories',role['role'],a+len(loaded),len(ids))
    result={k:parts[0][k] if k=='time_ns' else np.concatenate([p[k] for p in parts]) for k in parts[0]}
    result['stream_ids']=ids
    np.savez_compressed(full/(rid+'__events_and_scores.npz'),**result)
    # All normal diagnostics + deterministic samples; no score-based cherry-picking.
    first=npz(full/(rid+'__batch_0000.npz'))
    sample={k:v if k.endswith('time_ns') else v[:min(3,len(first['stream_ids']))] for k,v in first.items()}
    sample_path=output/'inference/samples'/(rid+'.npz');sample_path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(sample_path,**sample)
    mechanism=declared_span_check(g['position_EN_m'],g['time_ns'],geometry,model['scale_floors'],role['role'])
    return result,mechanism,batch_times

def verification_tests(root,out):
    suite=unittest.TestSuite()
    for name in ('test_alarm_state_rules','test_budget_and_delay_metrics','test_frozen_replay'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
    stream=io.StringIO();r=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/reproduction_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    record=dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),passed=r.wasSuccessful())
    write_json(out/'audit/reproduction_tests.json',record);require(r.wasSuccessful(),'Reproduction verification tests failed')
    return record

def reproduce(root,bundle,out,log):
    config=read_config(root/'configs/method/frozen_reference.yaml')
    require(config['inference']['mode']=='FROZEN_REPLAY_ONLY','Only frozen reproduction is enabled')
    require(type(config['inference']['batch_streams']) is int and 1<=config['inference']['batch_streams']<=64,'batch_streams must be an integer in1..64')
    method=read_config(root/'configs/method/pme_gsd.yaml')
    identity=read_config(root/'configs/method/reproduction_identity.yaml')
    require(identity['mode']=='EXACT_SELECTED_CHECKPOINT_REPLAY' and identity['fresh_training_run'] is False,'Selected-checkpoint execution identity differs')
    require(identity['reference_payload_manifest_sha256']==config['payload_manifest_sha256'],'Selected payload identity differs')
    require(identity['selected_readout_seeds']==[17,29,43],'Selected checkpoint seeds differ')
    write_json(out/'audit/SELECTED_MODEL_IDENTITY.json',identity)
    log('Execution mode: exact selected-checkpoint replay (seeds17,29,43); no fresh training or model selection.')
    metric_config=read_config(root/'configs/evaluation/metrics.yaml')
    require(method['selected_historical_method']=='REFINE_CORROBORATED_GUARD' and method['training'] is False,'Frozen method registration differs')
    require(method['long_window_s']==pme.MOTION_CONFIG['window_s'] and method['long_stride_epochs']==pme.MOTION_CONFIG['output_stride'],'Declared long geometry differs')
    require((method['short_increment_lag_epochs'],method['short_aggregate'],method['velocity_average_epochs'],method['history_rows'],method['persistence_rows'],method['own_and_shared_waiting_s'])==(3,5,2,13,3,60),'Declared frozen timing differs')
    require(method['architecture']==dict(long=[91,4,4,1],short=[169,16,16,1],activation='tanh',replicas=[17,29,43],ensemble='softplus(mean replica logit)'),'Declared frozen architecture differs')
    require(metric_config['error_budgets_m']==[5,10] and metric_config['delay_horizon_s']==180 and metric_config['independent_blind_test'] is False,'Registered metric definitions differ')
    write_json(out/'audit/method_and_metric_contract.json',dict(method=method,metrics=metric_config))
    write_json(out/'audit/frozen_reproduction_registration.json',config)
    parent,parent_record,records=reviewed_foundation(root,config,log)
    write_json(out/'audit/parent_foundation.json',parent_record)
    model,nets=load_frozen(root,config['payload_manifest_sha256'])
    tests=verification_tests(root,out)
    roles=read_csv(parent/'foundation/role_support.csv')
    require([r['role'] for r in roles]==config['inference']['role_order'],'Registered role order differs')
    results={};mechanism=[];timings=[];event_rows=[]
    log('Frozen weights and guards verified. Selected MLP readouts run on CPU NumPy; no package changes or training.')
    for role in roles:
        result,f5,elapsed=infer_role(parent,role,records,model,nets,out,config['inference']['batch_streams'],log)
        results[role['role_id']]=result;mechanism.extend(f5);timings.extend(elapsed)
        event_rows.extend(events(role['role'],result['stream_ids'],result))
        write_csv(out/'audit/F5_declared_span_scale.csv',mechanism)
        write_csv(out/'audit/inference_timing.csv',timings);write_csv(out/'results/ALL_ALARM_EVENTS.csv',event_rows)
    # The operational inference above has finished before the first label read.
    from src.evaluation.labels import load_labels
    from src.evaluation.metrics import case_metrics,summarize,classification
    cases,deadlines=load_labels(parent/'foundation');lookup={c['case_id']:c for c in cases}
    rows=[];normal_counts={};normal_hours={};comparison=[];class_rows=[]
    for role in roles:
        rid=role['role_id'];r=results[rid];t=r['time_ns'];ids=r['stream_ids']
        normal_counts[role['role']]=int(r['alarm'][0].sum())
        normal_hours[role['role']]=(int(role['last_GNSS_ns'])-int(role['first_GNSS_ns']))/1e9/3600.
        rr=[]
        for i,cid in enumerate(ids[1:],1):
            c=lookup[str(cid)];row=case_metrics(t,r['alarm'][i],r['available'][i],c,deadlines);rows.append(row);rr.append(row)
            before=t<=int(c['protocol_onset_ns'])
            require(np.array_equal(r['alarm'][i,before],r['alarm'][0,before]),'Case prefix changed before injection')
            require(np.all(np.diff(t[r['alarm'][i]])>=60000000000),'Shared waiting period violated')
        expected=npz(root/'models/frozen_reference/expected'/(rid+'.npz'))
        require(np.array_equal(expected['time_ns'],t) and np.array_equal(expected['stream_ids'],ids),'Frozen output identity differs')
        atol=config['numeric_tolerance']['atol'];rtol=config['numeric_tolerance']['rtol']
        for i,cid in enumerate(ids):
            a=r['score'][i];b=expected['score'][i];finite=np.isfinite(a)&np.isfinite(b)
            score_difference=float(np.max(np.abs(a[finite]-b[finite]))) if finite.any() else 0.
            comparison.append(dict(role=role['role'],stream_id=str(cid),alarm_mismatches=int(np.count_nonzero(r['alarm'][i]!=expected['alarm'][i])),
              support_mismatches=int(np.count_nonzero(r['available'][i]!=expected['available'][i])),
              score_finite_mask_matches=bool(np.array_equal(np.isfinite(a),np.isfinite(b))),
              maximum_absolute_score_difference=score_difference,
              score_within_tolerance=bool(np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=True))))
        for kind,key in [('PRE_SHARED_HOLDOFF_FIXED_POLICY','ranking_score_pre_shared_holdoff'),('LEGACY_POLICY_CONDITIONED','score')]:
            class_rows.extend(classification(t,r[key],r['alarm'],[lookup[str(v)] for v in ids[1:]],ids,int(role['first_GNSS_ns']),int(role['last_GNSS_ns']),role['role'],kind))
    summary=summarize(rows,normal_counts,normal_hours)
    write_csv(out/'results/CASE_METRICS.csv',rows);write_csv(out/'results/ROLE_COHORT_METRICS.csv',summary)
    write_csv(out/'results/EPISODE_CLASSIFICATION.csv',class_rows);write_csv(out/'audit/frozen_stream_comparison.csv',comparison)
    mismatches=[r for r in comparison if r['alarm_mismatches'] or r['support_mismatches'] or not r['score_finite_mask_matches'] or not r['score_within_tolerance']]
    checks=[]
    for role,want in config['expected'].items():
        actual=next(r for r in summary if r['role']==role and r['cohort']=='ALL')
        values=dict(before5m=actual['before5m'],before10m=actual['before10m'],normal_alarms=actual['normal_alarms'])
        for cohort in ('weak','fast'):values[cohort]=next(r for r in summary if r['role']==role and r['cohort']==cohort)['before5m']
        checks.append(dict(role=role,expected=want,observed=values,passed=want==values))
        log('%s: before 5 m %d / %d; before 10 m %d / %d; normal alarms %d',role,actual['before5m'],actual['cases'],actual['before10m'],actual['cases'],actual['normal_alarms'])
    passed=not mismatches and all(x['passed'] for x in mechanism) and all(x['passed'] for x in checks)
    report=dict(stage_name=NAME,passed=passed,parent_artifact=parent_record,training_run=False,
        operational_inference_recomputed=True,expected_arrays_used_for_inference=False,
        reference_numeric_read=False,detector_inputs_include_onset_or_labels=False,
        inference_backend='CPU_NUMPY_FLOAT64_FROZEN',
        histories_compared=len(comparison),attack_variants=len(rows),stream_regression_failures=len(mismatches),
        F5_checks=len(mechanism),F5_passed=all(x['passed'] for x in mechanism),registered_aggregate_checks=checks,
        independent_blind_test=False,source_normal_exposure_hours=normal_hours,tests=tests,
        interpretation='Frozen implementation reproduction; not fresh fitting, independent validation or SOTA evidence.')
    write_json(out/'audit/F5_mechanism_registration.json',dict(status='EXECUTED',passed=report['F5_passed'],checks=report['F5_checks'],definition=bundle['suite']['experiment_contract']['F5_declared_span_scale_check'],measurements='audit/F5_declared_span_scale.csv'))
    write_json(out/'audit/REPRODUCTION_SUMMARY.json',report)
    (out/'REPORT.md').write_text('# '+NAME+'\n\n'+('REPRODUCED' if passed else 'REQUIRES_REVIEW')+'\n\nFull histories, decisions and diagnostics were recomputed from the accepted prepared inputs. No training or threshold search ran.\n\nSee results/ROLE_COHORT_METRICS.csv and audit/frozen_stream_comparison.csv. Full arrays remain in inference/full/.\n',encoding='utf-8')
    require(passed,'Frozen regression or F5 check differs; inspect saved audit files. No later stage was started.')
    return report
