"""Registered external histories, frozen inference and exhaustive operating sweeps."""
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import numpy as np
from src.config import read_config
from src.utils.provenance import write_json
from src.data.texcup import read_csv,write_csv
from src.data.attack_profiles import distance
from src.evidence import pme,short_physics
from src.evidence.mechanism import declared_span_check
from src.models import readouts
from src.training.calibrate import load_frozen,fit_normal_transform
from src.experiments.external_normal import (load_drive,fit_floors,fit_decision_model,MEDIUM,DEEP)
from src.experiments import policies
from src.detection import gsd
from src.baselines import sequential
from src.baselines.published import pads_o_adapted,metric_fusion
from src.evaluation.conditions import motion_proxy
from src.evaluation.release_metrics import evaluate,curves,deadlines_for
from src.experiments.records import append_csv
from src.experiments.release_support import require,load_npz,save_npz

WORKER=None


def injected_positions(g,cases,recipe):
    positions=np.broadcast_to(g['position_EN_m'],(len(cases),)+g['position_EN_m'].shape).copy()
    direction=recipe['directions_EN']
    for i,c in enumerate(cases):
        age=(g['time_ns']-int(c['protocol_onset_ns']))/1e9
        positions[i]+=distance(age,c['family'],float(c['nominal_plateau_rate_mps']),recipe)[:,None]*np.asarray(direction[c['direction']])
    return positions


def representations(g,f,c,positions,floors,geometry,nets,transform):
    raw=pme.score_positions(positions,g['time_ns'],geometry,floors)
    runtime,lt=pme.scheduled(raw,geometry,g['time_ns']);runtime['time_ns']=lt
    inp,ln=readouts.predict_long(nets['long'],runtime,transform)
    sf,ok=short_physics.features(g,f,c,positions);sn=readouts.predict_short(nets['short'],sf,ok)
    return dict(long_time_ns=lt,short_time_ns=g['time_ns'],long_positive=ln,short_positive=sn,
        input_z=inp['z'],input_quality=inp['quality'],input_available=inp['available'],
        **{'long_'+k:v for k,v in runtime.items() if k!='time_ns'},short_features=sf,short_available=ok)


def unpack(rep):
    inp=dict(time_ns=rep['long_time_ns'],z=rep['input_z'],quality=rep['input_quality'],available=rep['input_available'])
    inp['direction']=np.zeros(inp['z'].shape+(2,))
    return inp


def gaussian_fusion_batch(rep,model):
    # The accepted Gaussian adapter scores one history. Keep that exact adapter
    # and give every counterfactual its own history, including the clean row.
    traces=[]
    for i in range(len(rep['long_heading_first_protected'])):
        one={k:v if k.endswith('time_ns') else v[i:i+1] for k,v in rep.items()}
        traces.append(metric_fusion.run(one,model))
    return {k:traces[0][k] if k=='time_ns' else np.stack([r[k] for r in traces]) for k in traces[0]}


def join(parts):
    return {k:parts[0][k] if k.endswith('time_ns') else np.concatenate([p[k] if i==0 else p[k][1:] for i,p in enumerate(parts)]) for k in parts[0]}


def frozen_policy_calibration(model,diagnostics):
    result={k:copy.deepcopy(diagnostics[k]) for k in ['default','no_quality','persistence_1','persistence_3']}
    result['default'].update(global_guard=model['global_guard'],moving_guard=model['moving_guard'])
    result['persistence_3']['support_cutoff']=model['support_cutoff']
    return result


def calibrated_weight_variant(g,f,c,scale,nets,original,normal_config,cutoff):
    gg=dict(g,position_scale_m=np.full(len(g['time_ns']),scale))
    geometry=pme.add_noise_geometry(pme.make_geometry(gg['time_ns'],gg['usable'],gg['position_scale_m'],c))
    bank=pme.bank_error(gg['position_EN_m'],gg['time_ns'],geometry)[0]
    bins=np.array([w['motion_bin'] for w in geometry]);t=gg['time_ns'][[w['k'] for w in geometry]]
    floors=fit_floors(bank,bins,t<cutoff,normal_config['calibration'])
    raw=pme.score_positions(gg['position_EN_m'],gg['time_ns'],geometry,floors)
    rt,lt=pme.scheduled(raw,geometry,gg['time_ns']);rt['time_ns']=lt
    transform=fit_normal_transform(rt['heading_first_protected'][0],rt['motion_bin'][0],
        rt['available'][0]&(lt<cutoff),rt['persistent_gain_min_eigenvalue'][0],rt['remaining_rms'][0])
    inp,ln=readouts.predict_long(nets['long'],rt,transform)
    sf,ok=short_physics.features(gg,f,c,gg['position_EN_m'][None]);sn=readouts.predict_short(nets['short'],sf,ok)
    model,diag=fit_decision_model(inp,rt['motion_bin'],gg['time_ns'],ln,sn,cutoff,original)
    model.update(scale_floors=floors,normal_transform=transform)
    return model,diag


def prepare_models(root,out,normal_parent,physical,learning,config,log):
    nc=read_config(root/'configs/data/external_normal.yaml')
    frozen_cfg=read_config(root/'configs/method/frozen_reference.yaml')
    original,nets=load_frozen(root,frozen_cfg['payload_manifest_sha256'])
    model=json.loads((normal_parent/'external_normal/calibration/CALIBRATION.json').read_text())
    diag=json.loads((normal_parent/'external_normal/calibration/CALIBRATION_DIAGNOSTICS.json').read_text())
    cutoff=int(diag['calibration_scope']['fit_cutoff_ns'])
    g,f,c=load_drive(physical,MEDIUM,nc['receiver_protocol']);models={1.:(model,diag)}
    for scale in config['weight_sensitivity_scales_m']:
        if scale==1.:continue
        log('Normal-FIT-only receiver-weight sensitivity calibration: %.3g m',scale)
        models[float(scale)]=calibrated_weight_variant(g,f,c,float(scale),nets,original,nc,cutoff)
    rep=load_npz(normal_parent/'external_normal/normal_calibration_drive/NORMAL_PME_REPRESENTATIONS.npz')
    for k,v in load_npz(normal_parent/'external_normal/normal_calibration_drive/READOUTS_AND_DECISION_INPUTS.npz').items():
        if k.startswith('input_'):rep[k]=v
    inp=unpack(rep);mask=inp['time_ns']<cutoff;fit={k:v[mask] if k=='time_ns' else v[:,mask] for k,v in inp.items()}
    source=json.loads((learning/'calibration/COMMON_FIT_SELECTION.json').read_text())['selected']
    rules={}
    for kind,spec in source.items():
        cal,_=sequential.calibrate(fit,spec['parameters'],int(fit['time_ns'][0]))
        rules[kind]=dict(parameters=spec['parameters'],calibration=cal,parameter_source='TEX_CUP_FIT_SELECTED; EXTERNAL_NORMAL_FIT_GUARD_ONLY')
    write_json(out/'calibration/EXTERNAL_FROZEN_VARIANTS.json',dict(
        primary_weight_scale_m=1.,weight_variants={str(k):dict(model=v[0],diagnostics=v[1]) for k,v in models.items()},
        statistical_rules=rules,MLP_manifest_sha256=frozen_cfg['payload_manifest_sha256'],
        fitted_on='MEDIUM_NORMAL_FIT_ONLY',held_reference_or_attack_scores_used=False))
    return models,nets,rules,nc


def pads_initializer(g,motion,settings,model,histograms,recipe):
    global WORKER
    WORKER=(g,motion,settings,model,histograms,recipe)
    from types import SimpleNamespace
    from src.baselines.published.vectorized_loda import score
    # Each spawned worker is single-threaded and only performs inference.
    # Its private read-only LODA adapter uses the verified vectorized algebra.
    pads_o_adapted.loda=SimpleNamespace(score=score)


def pads_chunk(job):
    point,cases=job;g,motion,settings,model,hist,recipe=WORKER
    model=dict(model,raw_guard=float(point['raw_guard']))
    positions=injected_positions(g,cases,recipe);traces=[];elapsed=[]
    for p in positions:
        start=time.perf_counter();traces.append(pads_o_adapted.run(dict(g,position_EN_m=p),motion,settings,model,hist));elapsed.append(time.perf_counter()-start)
    result={k:traces[0][k] if k=='time_ns' else np.stack([r[k] for r in traces]) for k in traces[0]}
    result['profile_history_wall_s']=np.asarray(elapsed)
    return result


def check_vectorized_normal(g,motion,settings,model,histograms,reference):
    """Fail before long sweeps if the fast algebra changes native decisions."""
    from types import SimpleNamespace
    from src.baselines.published.vectorized_loda import score
    previous=pads_o_adapted.loda
    try:
        pads_o_adapted.loda=SimpleNamespace(score=score)
        actual=pads_o_adapted.run(g,motion,settings,model,histograms)
    finally:pads_o_adapted.loda=previous
    maximum=0.
    for key,value in reference.items():
        if value.dtype.kind!='f':require(np.array_equal(value,actual[key]),'Vectorized native PADS decision/state differs: '+key)
        else:
            require(np.allclose(value,actual[key],atol=1e-10,rtol=1e-10,equal_nan=True),'Vectorized PADS numeric trace differs: '+key)
            finite=np.isfinite(value)&np.isfinite(actual[key])
            if finite.any():maximum=max(maximum,float(np.max(np.abs(value[finite]-actual[key][finite]))))
    return maximum


def run_external(root,out,parents,config,cache,prepared,log):
    normal_parent,physical,comparators=parents
    models,nets,rules,nc=prepared
    g,f,c=load_drive(physical,DEEP,nc['receiver_protocol']);bounds=(int(g['time_ns'][0]),int(g['time_ns'][-1]))
    cases=read_csv(normal_parent/'external_normal/registration/ATTACK_CASES_REGISTERED_NOT_GENERATED.csv')
    recipe=read_config(root/'configs/attacks/existing_v1.yaml')['protocol']
    for row in cases:
        row['protocol_onset_ns']=int(row['protocol_onset_ns']);row['nominal_plateau_rate_mps']=float(row['nominal_plateau_rate_mps'])
        row.update(motion_proxy(g['time_ns'],g['position_EN_m'],g['usable'],row['protocol_onset_ns']))
    require(len(cases)==384 and len({x['onset_group_id'] for x in cases})==8,'External registered population differs')
    deadlines=deadlines_for(cases,recipe)
    require(all(v<=bounds[1] for v in deadlines.values()),'Full 10-m follow-up is incomplete')
    write_csv(out/'protocol/EXTERNAL_REGISTERED_CASES.csv',cases)
    ids=np.asarray(['URBANNAV_DEEP_NORMAL']+[x['case_id'] for x in cases]);all_rows=[];summaries=[];sample_rep=None;primary_rep=None
    batch=int(config['representation_batch_streams'])
    for scale,(model,diag) in sorted(models.items()):
        gg=dict(g,position_scale_m=np.full(len(g['time_ns']),scale))
        geom=pme.add_noise_geometry(pme.make_geometry(gg['time_ns'],gg['usable'],gg['position_scale_m'],c))
        parts=[]
        for start in range(0,len(cases),batch):
            subset=cases[start:start+batch];key='EXTERNAL_REP_WEIGHT_%g_BATCH_%04d'%(scale,start)
            rep=cache.get(key)
            if rep is None:
                pos=np.concatenate([gg['position_EN_m'][None],injected_positions(gg,subset,recipe)])
                rep=representations(gg,f,c,pos,model['scale_floors'],geom,nets,model['normal_transform']);cache.put(key,rep)
            parts.append(rep)
            if start%max(batch,64)==0:log('External PME/MLP weight %.3g: %d/%d attack histories',scale,min(start+batch,len(cases)),len(cases))
        rep=join(parts);inp=unpack(rep)
        trace=gsd.run(g['time_ns'],rep['long_time_ns'],inp,rep['long_positive'],rep['short_positive'],rep['long_motion_bin'],model)
        name='PME_GSD_SELECTED' if scale==1. else 'PME_GSD_WEIGHT_%g_M'%scale
        group='PROPOSED_SELECTED' if scale==1. else 'PREDECLARED_WEIGHT_SENSITIVITY'
        rows,metrics,_=evaluate(out,'URBANNAV_DEEP',name,group,'SELECTED_17_29_43',trace,ids,cases,deadlines,recipe,exposure_bounds=bounds)
        all_rows+=rows;summaries+=metrics
        append_csv(out/'results/DETECTION_CURVES.csv',[dict(dataset='URBANNAV_DEEP',method=name,repetition='SELECTED_17_29_43',role='HELD_EVALUATION',**x) for x in curves(rows,recipe)])
        save_npz(out/'inference/full'/name/'DEEP.npz',dict(stream_ids=ids,**trace))
        if scale!=1.:continue
        primary_rep=rep;sample_rep={k:v if k.endswith('time_ns') else v[:3] for k,v in rep.items()}
        save_npz(out/'inference/samples/EXTERNAL_MECHANISM.npz',sample_rep)
        cal=frozen_policy_calibration(model,diag);ln=rep['long_positive']/model['long_guard'];sn=rep['short_positive']/model['short_guard']
        base=policies.run(inp,rep['long_motion_bin'],rep['short_time_ns'],ln,sn,cal,'GSD',True)
        require(np.array_equal(base['alarm'],trace['alarm']),'Canonical selected GSD and unanchored policy alarm mismatch')
        save_npz(out/'inference/samples/EXTERNAL_GSD_STATE.npz',{k:v if k.endswith('time_ns') else v[:3] for k,v in base.items()})
        policies_to_run=['NO_ACCUMULATION','NO_SHORT','NO_LONG','NO_LONG_ASSISTANCE','NO_PERSISTENCE','NO_QUALITY_MODULATION','NO_CORROBORATION','NO_CONTEXT_RELAXATION']
        for policy in policies_to_run:
            rr=policies.run(inp,rep['long_motion_bin'],rep['short_time_ns'],ln,sn,cal,policy)
            nm='GSD_'+policy;ar,mm,_=evaluate(out,'URBANNAV_DEEP',nm,'EXTERNAL_SAME_WEIGHT_ABLATION','SELECTED_17_29_43',rr,ids,cases,deadlines,recipe,exposure_bounds=bounds)
            all_rows+=ar;summaries+=mm;save_npz(out/'inference/full'/nm/'DEEP.npz',dict(stream_ids=ids,**rr))
        for multiplier in config['GSD_long_guard_multipliers']:
            changed=copy.deepcopy(model);changed['global_guard']*=multiplier;changed['moving_guard']*=multiplier
            rr=gsd.run(g['time_ns'],rep['long_time_ns'],inp,rep['long_positive'],rep['short_positive'],rep['long_motion_bin'],changed)
            ar,mm,_=evaluate(out,'URBANNAV_DEEP','GSD_GUARD_X_%g'%multiplier,'REGISTERED_OPERATING_POINT','SELECTED_17_29_43',rr,ids,cases,deadlines,recipe,exposure_bounds=bounds)
            append_csv(out/'results/OPERATING_POINTS.csv',[dict(operating_parameter='LONG_GUARD_MULTIPLIER',operating_value=multiplier,**x) for x in mm]);save_npz(out/'inference/full/operating_points'/('GSD_%g.npz'%multiplier),dict(stream_ids=ids,**rr))
        for kind,spec in rules.items():
            value=sequential.run(inp,spec['parameters'],spec['calibration']['threshold']);score=value['score']/spec['calibration']['threshold']
            rr=dict(time_ns=inp['time_ns'],score=score,ranking_score_pre_shared_holdoff=score.copy(),alarm=value['alarm'],available=inp['available'])
            nm='COMMON_PME_'+kind;ar,mm,_=evaluate(out,'URBANNAV_DEEP',nm,'DECISION_RULE_BASELINE','EXTERNAL_NORMAL_CALIBRATED',rr,ids,cases,deadlines,recipe,exposure_bounds=bounds)
            all_rows+=ar;summaries+=mm;save_npz(out/'inference/full'/nm/'DEEP.npz',dict(stream_ids=ids,**rr))
        f5=declared_span_check(gg['position_EN_m'],gg['time_ns'],geom,model['scale_floors'],'URBANNAV_DEEP_FIXED_DESIGN',out/'audit/F5_external_fixed_design')
        require(all(x['passed'] for x in f5),'External mechanism check failed');write_csv(out/'results/F5_EXTERNAL_DECLARED_SPAN_SCALE.csv',f5)
    # Gaussian normal-fitted fusion, including every registered normal quantile.
    fm=json.loads((comparators/'comparators/gaussian_metric_fusion/MODEL.json').read_text())
    for point in fm['registered_operating_raw_guards']:
        changed=dict(fm,guard=point['raw_guard']);rr=gaussian_fusion_batch(primary_rep,changed);q=point['normal_FIT_quantile']
        ar,mm,_=evaluate(out,'URBANNAV_DEEP','GAUSSIAN_PME_FUSION_Q_%g'%q,'MATCHED_EVIDENCE_FUSION_CONTROL','NORMAL_FIT_FROZEN',rr,ids,cases,deadlines,recipe,exposure_bounds=bounds)
        append_csv(out/'results/OPERATING_POINTS.csv',[dict(operating_parameter='NORMAL_FIT_QUANTILE',operating_value=q,**x) for x in mm])
        if q==1.:
            all_rows+=ar;summaries+=mm;save_npz(out/'inference/full/GAUSSIAN_PME_FUSION/DEEP.npz',dict(stream_ids=ids,**rr))
            append_csv(out/'results/DETECTION_CURVES.csv',[dict(dataset='URBANNAV_DEEP',method='GAUSSIAN_PME_FUSION_Q_1',repetition='NORMAL_FIT_FROZEN',role='HELD_EVALUATION',**x) for x in curves(ar,recipe)])
    # Native PADS feedback is replayed independently at every guard.
    settings=read_config(root/'configs/comparisons/published_execution.yaml')['PADS_O']['settings']
    pm=json.loads((comparators/'comparators/pads_o_adapted/MODEL.json').read_text());hist=load_npz(comparators/'comparators/pads_o_adapted/LODA_MODEL.npz')
    motion=load_npz(comparators/'comparators/onboard_inputs/DEEP_AHRS_MOTION.npz')
    normal={};pending=[];chunks={};points=pm['registered_operating_raw_guards'];equivalence=[]
    for point in points:
        q=point['normal_FIT_quantile'];nm='PADS_O_NATIVE_AHRS_ADAPTED_Q_%g'%q
        nr=pads_o_adapted.run(g,motion,settings,dict(pm,raw_guard=point['raw_guard']),hist)
        difference=check_vectorized_normal(g,motion,settings,dict(pm,raw_guard=point['raw_guard']),hist,nr)
        equivalence.append(dict(normal_FIT_quantile=q,normal_history_decisions_and_state_exact=True,maximum_absolute_float_difference=difference))
        normal[nm]={k:v if k=='time_ns' else v[None] for k,v in nr.items()}
        for start in range(0,len(cases),config['PADS_chunk_cases']):
            key=nm+'_BATCH_%04d'%start;value=cache.get(key)
            if value is None:pending.append((key,nm,start,point,cases[start:start+config['PADS_chunk_cases']]))
            else:chunks[(nm,start)]=value
    write_csv(out/'audit/PADS_VECTORIZED_NORMAL_EQUIVALENCE.csv',equivalence)
    log('PADS native-feedback sweeps: %d missing chunks; %d worker processes; every guard retains its own screening state.',len(pending),config['PADS_workers'])
    if pending:
        with ProcessPoolExecutor(max_workers=config['PADS_workers'],mp_context=multiprocessing.get_context('spawn'),
                initializer=pads_initializer,initargs=(g,motion,settings,pm,hist,recipe)) as pool:
            submitted={pool.submit(pads_chunk,(point,cc)):(key,nm,start) for key,nm,start,point,cc in pending}
            from concurrent.futures import as_completed
            for i,future in enumerate(as_completed(submitted),1):
                key,nm,start=submitted[future];value=future.result();cache.put(key,value);chunks[(nm,start)]=value
                if i%4==0 or i==len(pending):log('PADS completed/reusable chunks %d/%d',i,len(pending))
    for point in points:
        q=point['normal_FIT_quantile'];nm='PADS_O_NATIVE_AHRS_ADAPTED_Q_%g'%q
        parts=[normal[nm]];profiles=[]
        for start in range(0,len(cases),config['PADS_chunk_cases']):
            x=chunks[(nm,start)];profiles.extend(x['profile_history_wall_s'].tolist());parts.append({k:v for k,v in x.items() if k!='profile_history_wall_s'})
        rr={k:parts[0][k] if k=='time_ns' else np.concatenate([x[k] for x in parts]) for k in parts[0]}
        ar,mm,_=evaluate(out,'URBANNAV_DEEP',nm,'PUBLISHED_METHOD_INPUT_ADAPTATION','NORMAL_FIT_FROZEN',rr,ids,cases,deadlines,recipe,exposure_bounds=bounds)
        append_csv(out/'results/OPERATING_POINTS.csv',[dict(operating_parameter='NORMAL_FIT_QUANTILE',operating_value=q,**x) for x in mm])
        if q==1.:
            all_rows+=ar;summaries+=mm
            append_csv(out/'results/DETECTION_CURVES.csv',[dict(dataset='URBANNAV_DEEP',method=nm,repetition='NORMAL_FIT_FROZEN',role='HELD_EVALUATION',**x) for x in curves(ar,recipe)])
        save_npz(out/'inference/full'/nm/'DEEP.npz',dict(stream_ids=ids,**rr))
        append_csv(out/'results/REPLAY_COST.csv',[dict(dataset='URBANNAV_DEEP',method=nm,histories=len(profiles),
            mean_history_wall_s=float(np.mean(profiles)),mean_ms_per_receiver_update=float(np.mean(profiles)*1000/len(g['time_ns'])),
            timing_scope='Full native PADS replay; process concurrency reported; not a per-update worst-case latency bound',workers=config['PADS_workers'])])
    write_csv(out/'results/EXTERNAL_PRIMARY_SUMMARY.csv',summaries)
    for row in summaries:
        if row['cohort']=='ALL':log('EXTERNAL %s: before5m %d/%d; before10m %d; normal alarms %d; FA/h %.5f',row['method'],row['before5m'],row['cases'],row['before10m'],row['normal_alarms'],row['FA_per_hour'])
    return dict(cases=cases,ids=ids,g=g,context=c,rows=all_rows,summary=summaries,primary_representation=primary_rep,recipe=recipe)
