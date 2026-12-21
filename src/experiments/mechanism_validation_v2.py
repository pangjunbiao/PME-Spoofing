"""Actual PME/GSD/evaluator mechanism validation; finalized B stays frozen."""
import argparse,copy,json,logging,platform,sys,traceback,uuid
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from src.evidence import pme
from src.detection import gsd
from src.models import readouts
from src.experiments import policies
from src.experiments.texcup_release import input_for
from src.experiments.texcup_ablations import rebase_inputs,predict_long_bounded
from src.training.calibrate import fit_normal_transform
from src.evaluation.release_metrics import evaluate,deadlines_for
from src.experiments import mechanism_validation_io as io
from src.experiments import mechanism_validation_support as support
from src.experiments.supplementary_r2.layout import candidate_runs

NAME='TEX-CUP_MECHANISM_VALIDATION_R2'
PARAMS=dict(tau_s=30.,kappa=.25,eta=.5,persistence_rows=2)
EXPECTED={'DEVELOPMENT_VALIDATION':(158,266,345,0,58.91949183377604),
          'INSPECTED_CROSS_DAY_CHECK':(175,236,321,0,69.31684768595834)}
DESIGN=dict(parameters=PARAMS,finalized_method_changed=False,independent_road_trials=2,
 numerator='sqrt(max(J0-J1_heading_first,0)); joint J1 logged separately, never substituted',
 paired_summary='Per-case medians over supported windows strictly after onset and before 5 m; then across-case medians/IQRs',
 common_frozen_floor=True,no_onset_reset=True,all_evaluated_attacks=768,
 floor_fit='Original FIT-only examples/weights, long MLP width4, AdamW20 epochs, seeds17/29/43; short components retained',
 example='Inspected cross-day, fourth onset, SMOOTH_RAMP 0.10 m/s EAST; no outcome-based selection',
 normal='Inspected cross-day normal maximum supported heading-first numerator, earliest tie',
 no_counterfactual_global_only_alarm_time=True)

def normal(inp):return {k:v if k=='time_ns' else v[:1] for k,v in inp.items()}

def inputs(data,rep,previous,target):
    return rebase_inputs(input_for(data,rep),data[rep+'__motion_bin'],previous[rep],target)

def equality(a,b):
    for k,v in a.items():
        ok=np.array_equal(v,b[k],equal_nan=True) if v.dtype.kind in 'fc' else np.array_equal(v,b[k])
        io.require(ok,'Logging changed legacy field: '+k)

def accepted(parent,role,trace,ids,variant):
    a=parent.arrays('decisions/'+role+'/'+variant+'.npz');shape=tuple(int(v) for v in a['shape'])
    io.require(shape==trace['alarm'].shape and np.array_equal(ids,a['stream_ids']) and np.array_equal(a['time_ns'],trace['time_ns']),'Accepted stream identities differ')
    for k in ('alarm','available'):
        old=np.unpackbits(a[k+'_bits'],axis=1,count=shape[1],bitorder='little').astype(bool)
        io.require(np.array_equal(old,trace[k]),'Finalized '+variant+' '+k+' differs')
    return dict(role=role,variant=variant,histories=shape[0],alarm_mismatches=0,support_mismatches=0)

def evaluate_stream(out,label,trace,data,cases,recipe,save=True,diagnostics=False):
    return evaluate(out,'TEX_CUP',label,'NORMALIZATION_MECHANISM_CONTROL','FIXED_17_29_43',trace,data['stream_ids'],
        cases,deadlines_for(cases,recipe),recipe,save=save,diagnostics=diagnostics,
        exposure_bounds=(int(data['short_time_ns'][0]),int(data['short_time_ns'][-1])))

def reference(m,role):
    e=EXPECTED[role]
    io.require(tuple(int(m[k]) for k in ('before5m','before10m','detected_180s','normal_alarms'))==e[:4],'Reference counts differ')
    io.require(abs(m['capped_mean_delay_180s']-e[4])<1e-10,'Reference capped delay differs')

def physical(F,L,data,cases,recipe,model,batch,log):
    rid=str(data['stream_ids'][0]);g=F.arrays('foundation/operational/RTK/normal/'+rid+'.npz')
    context=F.arrays('foundation/context/'+rid+'.npz');t=g['time_ns']
    io.require(np.array_equal(t,data['short_time_ns']),'Observation clocks differ')
    geometry=pme.add_noise_geometry(pme.make_geometry(t,g['usable'],g['position_scale_m'],context))
    lookup={c['case_id']:c for c in cases};ordered=[None]+[lookup[str(k)] for k in data['stream_ids'][1:]];chunks=[]
    for start in range(0,len(ordered),batch):
        cc=ordered[start:start+batch];pos=np.broadcast_to(g['position_EN_m'],(len(cc),)+g['position_EN_m'].shape).copy()
        for i,c in enumerate(cc):
            if c is not None:
                age=(t-int(c['protocol_onset_ns']))/1e9
                pos[i]+=io.distance(age,c,recipe)[:,None]*np.asarray(recipe['directions_EN'][c['direction']])
                io.require(np.array_equal(pos[i,age<=0],g['position_EN_m'][age<=0],equal_nan=True),'Injection changed a pre-onset observation')
        raw=pme.score_positions(pos,t,geometry,model['scale_floors'],diagnostics=True)
        if start==0:equality(pme.score_positions(pos,t,geometry,model['scale_floors']),raw)
        rt,clock=pme.scheduled(raw,geometry,t);chunks.append(rt)
        log.info('%s physical histories %d/385; own heading fits, fixed geometry.',cases[0]['role'],start+len(cc))
    rt={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]};rt['time_ns']=clock
    io.require(np.array_equal(clock,data['long_time_ns']) and np.array_equal(rt['available'],data['PROTECTED__available']),'Physical support differs')
    n=rt['heading_first_raw_v2'];f=rt['diag_floor'];ok=rt['available']
    io.require(np.allclose(n[ok],np.sqrt(np.maximum(rt['diag_J0']-rt['diag_J1_heading'],0.))[ok],atol=1e-12,rtol=1e-12),'Common numerator identity failed')
    io.require(np.allclose(rt['bank_error_scale'][ok]**2,(rt['diag_J_perp']/rt['diag_projection_divisor'])[ok],atol=1e-12,rtol=1e-12),'Projection-energy identity failed')
    transforms=L.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')['normal_transforms']
    for rep,v in (('PROTECTED',n/rt['protected_scale']),('ORDINARY',n/rt['null_scale']),('CONTEXT_FIXED',n/f)):
        previous=io.inverse_score(data[rep+'__z'],data[rep+'__motion_bin'],transforms[rep])
        io.require(np.allclose(v[ok],previous[ok],atol=2e-5,rtol=2e-5),'Physical evidence does not reproduce '+rep)
    displacement=np.zeros(n.shape)
    for i,c in enumerate(ordered):
        if c is not None:displacement[i]=io.distance((clock-int(c['protocol_onset_ns']))/1e9,c,recipe)
    return dict(time_ns=clock,stream_ids=data['stream_ids'],available=ok,numerator=n,
        J0=rt['diag_J0'],J1_heading_first=rt['diag_J1_heading'],J1_joint=rt['diag_J1_joint'],J_perp=rt['diag_J_perp'],
        null_heading_rad=rt['diag_null_heading_rad'],joint_heading_rad=rt['profile_heading_rad'],
        ordinary_raw=rt['diag_ordinary_raw'],protected_raw=rt['bank_error_scale'],floor=f,
        ordinary_scale=rt['null_scale'],protected_scale=rt['protected_scale'],ordinary_evidence=n/rt['null_scale'],
        protected_evidence=n/rt['protected_scale'],floor_only_evidence=n/f,
        protected_floor_active=rt['bank_error_scale']<f,ordinary_floor_active=rt['diag_ordinary_raw']<f,
        added_displacement_m=displacement,motion_bin=rt['motion_bin'],remaining_rms=rt['remaining_rms'],
        gain=rt['persistent_gain_min_eigenvalue'],projection_divisor=rt['diag_projection_divisor'],
        noise_projection_rank=rt['noise_projection_rank'],noise_scale_identifiable=rt['noise_scale_identifiable'],normal_rows=rt['normal_rows'],
        context_low_motion_score=context['low_motion_score'][::5],receiver_position_scale_m=g['position_scale_m'][::5])

def floor_input(data,transforms,full,target):
    result=inputs(data,'CONTEXT_FIXED',transforms,target)
    for k in ('quality','gain_factor','fit_factor','direction','available'):result[k]=full[k].copy()
    return result

def fit_floor(root,out,inp,data,cases,recipe,log):
    import torch
    from src.training.fit import examples,fit_one
    from src.experiments.release_support import matrix_hash
    torch.set_num_threads(1)
    w,ok=readouts.windows(inp);endpoint=w[:,:,-1,:].copy();del w
    train,audit=examples(endpoint,inp['time_ns'],ok,data['stream_ids'],cases,deadlines_for(cases,recipe),'LONG')
    directory=out/'fitting/FLOOR_ONLY';directory.mkdir(parents=True,exist_ok=True)
    io.write_csv(directory/'TRAINING_CASE_AUDIT.csv',audit)
    io.save_npz(directory/'FIT_EXAMPLES.npz',dict(x=train[0],y=train[1],sampling_probability=train[2]))
    settings=dict(widths={'MLP_LONG':4},epochs={'MLP_LONG':20},learning_rates={'MLP_LONG':.003},weight_decay={'LONG':1e-4},batch_sizes={'LONG':128},minimum_updates_per_epoch=8,gradient_clip_norm=1.)
    identity=dict(settings=settings,seeds=[17,29,43],torch=str(torch.__version__),numpy=np.__version__,
        training_data_sha256=matrix_hash(dict(x=train[0],y=train[1],probability=train[2])),
        device='cpu',training_dtype='float32',inference_dtype='float64',held_evaluation_used=False,
        sources={k:io.sha(root/k) for k in ('src/training/fit.py','src/models/backbones.py','src/models/readouts.py')})
    token=__import__('hashlib').sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();nets=[]
    for seed in (17,29,43):
        name='seed_%d'%seed;target=directory/(name+'.npz');found=None
        for folder in candidate_runs(root,NAME+'_*'):
            old=folder/'fitting/FLOOR_ONLY'/(name+'.identity.json')
            try:
                record=json.loads(old.read_text());weight=old.with_name(name+'.npz')
                if record['signature']==token and record['weights_sha256']==io.sha(weight):found=(weight,record);break
            except (OSError,KeyError,ValueError):pass
        if found:
            io.atomic_bytes(target,found[0].read_bytes());io.write_json(target.with_suffix('.identity.json'),found[1]);net=io.arrays(target)
            log.info('Floor-only long seed %d: matching completed FIT reused.',seed)
        else:
            log.info('Floor-only long seed %d: width4, 20 fixed epochs; no search.',seed)
            model,meta,history=fit_one('MLP_LONG',seed,train,settings,'cpu',directory/(name+'.pt'),log.info)
            state=model.state_dict();net={}
            for j,layer in enumerate((1,3,5),1):
                net['W%d'%j]=state['network.%d.weight'%layer].detach().cpu().numpy().T.copy()
                net['b%d'%j]=state['network.%d.bias'%layer].detach().cpu().numpy().copy()
            io.save_npz(target,net);io.write_json(target.with_suffix('.identity.json'),dict(signature=token,weights_sha256=io.sha(target),seed=seed,identity=identity))
        io.require(net['W1'].shape==(91,4) and net['W2'].shape==(4,4) and net['W3'].shape==(4,1),'Readout architecture differs')
        nets.append(net)
    io.write_json(directory/'TRAINING_IDENTITY.json',identity)
    return nets

def calibrate_floor(out,inp,bins,st,sn,ln,full,target):
    unique=normal(inp);m=copy.deepcopy(full);m['normal_transform']=target;m['long_guard']=policies.guard(ln[0],unique['available'][0])
    env=policies.envelope(unique,m['accumulation']);valid=np.isfinite(env);io.require(valid.sum()>=30,'Normal FIT support too short')
    peak=max(0.,float(env[valid].max()));h=peak+max(1e-10,1e-9*peak);moving=valid&(bins[0]==0)
    mp=max(0.,float(env[moving].max())) if moving.sum()>=30 else peak
    m.update(global_guard=h,moving_guard=min(h,mp+max(1e-10,1e-9*mp)))
    short=gsd.persist_count(st,sn[:1]/m['short_guard'],2);ix=np.searchsorted(st,inp['time_ns']);v=short[0,ix]
    mask=unique['available'][0]&(bins[0]==0)&np.isfinite(v);values=v[mask] if mask.sum()>=30 else v[np.isfinite(v)]
    io.require(abs(float(np.quantile(values,.9))-full['support_cutoff'])<1e-12,'Unchanged short calibration differs')
    io.save_npz(out/'calibration/FLOOR_ONLY_NORMAL_FIT_TRACE.npz',dict(time_ns=inp['time_ns'],z=unique['z'],quality=unique['quality'],available=unique['available'],restart_envelope=env,long_readout=ln[:1],short_time_ns=st,short_readout=sn[:1],short_persistent=short))
    io.write_json(out/'calibration/FLOOR_ONLY_CALIBRATION_AUDIT.json',dict(unique_normal_FIT_histories=1,held_outcomes_used=False,short_components_unchanged=True,normal_rows=int(valid.sum())))
    return m

def paired_summary(p,cases,recipe,role,rows):
    # The raw paired masks and per-case measurements are formed once in io.summarize.
    return [support.group_summary(rows,role,family) for family in
            ('ALL','SMOOTH_RAMP','SMOOTH_RATE_CHANGE','LINEAR_RAMP_CONTROL')]

def event_log(out,role,label,d,ids):
    cause=d['candidate_source'].copy();li=np.searchsorted(d['time_ns'],d['long_time_ns'])
    cause[:,li]|=4*d['long_gap_reset'].astype(np.uint8);cause[:,li]|=8*d['long_candidate_reset'].astype(np.uint8)
    rows=[]
    for i,k in zip(*np.nonzero(cause)):
        code=int(d['emitted_source'][i,k]);rows.append(dict(partition=role,configuration=label,case_id=str(ids[i]),time_ns=int(d['time_ns'][k]),candidate_source=int(d['candidate_source'][i,k]),emitted=bool(d['alarm'][i,k]),emitting_path={0:'',1:'SHORT',2:'LONG',3:'BOTH'}[code],shared_waiting=bool(d['shared_waiting'][i,k]),initial_or_gap_reset=bool(cause[i,k]&4),long_candidate_reset=bool(cause[i,k]&8)))
    io.write_csv(out/'events'/role/(label+'.csv'),rows)

def main(root,argv=None,output_parent=None):
    parser=argparse.ArgumentParser(description='Actual pipeline diagnostics, three matched normalization controls, finalized B unchanged.')
    parser.add_argument('--batch-size',type=int,default=24);args=parser.parse_args(argv);io.require(1<=args.batch_size<=48,'Invalid batch size')
    root=Path(root).resolve();run=NAME+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_')+uuid.uuid4().hex[:6];out=(Path(output_parent) if output_parent is not None else root/'outputs')/run;out.mkdir(parents=True)
    log=logging.getLogger(run);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(str(out/'run_log.txt'),encoding='utf-8')]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='FAILED_REQUIRES_REVIEW';code=1;parents={}
    try:
        log.info('Actual PME/GSD/evaluator mechanism validation; frozen B/r=2; matching floor-only fits reused, missing fits use the original fixed recipe.');log.info('Results folder: %s',out)
        io.write_json(out/'audit/DECLARED_DESIGN.json',DESIGN)
        binding=json.loads((root/'configs/experiments/supplementary_r2_module_binding.json').read_text())
        for r in binding:io.require(io.sha(root/r['path'])==r['instrumented_sha256'],'Instrumented source changed: '+r['path'])
        io.write_json(out/'audit/MODULE_CHANGE_BINDING.json',binding)
        for k,pin in io.PINS.items():parents[k]=io.Parent(root,pin,log)
        F,L,A,B=(parents[k] for k in ('foundation','learning','backbone','B'))
        cal=B.json('calibration/FROZEN_BEFORE_EVALUATION.json');io.require(cal['parameters']==PARAMS and cal['normal_FIT_only'],'B calibration/configuration changed')
        models=dict(PROPOSED=copy.deepcopy(cal['models']['PROTECTED']),ORDINARY=copy.deepcopy(cal['models']['ORDINARY']))
        transforms=L.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')['normal_transforms']
        recipe=json.loads(L.file('code_snapshot/configs/attacks/existing_v1.yaml').read_text())['protocol']
        fields=('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns')
        catalog=[{k:r[k] for k in fields} for r in F.csv('foundation/offline_only/case_manifest.csv')]
        for c in catalog:c['protocol_onset_ns']=int(c['protocol_onset_ns']);c['nominal_plateau_rate_mps']=float(c['nominal_plateau_rate_mps'])
        roles=F.csv('foundation/role_support.csv');refs=[];regressions=[]
        # Reproduce every finalized history and metric before adding diagnostics or fitting the control.
        for role in io.ROLES:
            row=next(r for r in roles if r['role']==role);cc=[c for c in catalog if c['role']==role]
            data=L.arrays('policy_inputs/'+row['role_id']+'.npz');raw=A.arrays('readouts/'+role+'.npz');inp=inputs(data,'PROTECTED',transforms,models['PROPOSED']['normal_transform'])
            d=gsd.run(data['short_time_ns'],data['long_time_ns'],inp,raw['MLP__PROTECTED'],raw['MLP__SHORT'],data['PROTECTED__motion_bin'],models['PROPOSED'],persistence_count=2)
            regressions.append(accepted(B,role,d,data['stream_ids'],'PME_GSD_FULL'))
            unused,mm,unused_cls=evaluate_stream(out,'PROPOSED',d,data,cc,recipe,save=False);m=next(m for m in mm if m['cohort']=='ALL');reference(m,role);refs.append(m)
            log.info('REFERENCE PASSED %s: %d / %d / %d; normal alarms %d; delay %.8f s.',role,m['before5m'],m['before10m'],m['detected_180s'],m['normal_alarms'],m['capped_mean_delay_180s'])
        io.write_json(out/'audit/REFERENCE_REPRODUCTION_BEFORE_DIAGNOSTICS.json',refs)
        target=copy.deepcopy(transforms['CONTEXT_FIXED'])
        for k in ('gain_scale','remaining_scale'):target[k]=models['PROPOSED']['normal_transform'][k]
        fitrow=next(r for r in roles if r['role']=='DEVELOPMENT_FIT');fitdata=L.arrays('policy_inputs/'+fitrow['role_id']+'.npz');fitraw=A.arrays('readouts/DEVELOPMENT_FIT.npz')
        fitfull=inputs(fitdata,'PROTECTED',transforms,models['PROPOSED']['normal_transform']);fitinp=floor_input(fitdata,transforms,fitfull,target)
        bins=fitdata['CONTEXT_FIXED__motion_bin'];cut=int(fitrow['first_GNSS_ns'])+int(.6*(int(fitrow['last_GNSS_ns'])-int(fitrow['first_GNSS_ns'])))
        mask=fitdata['CONTEXT_FIXED__available'][0]&(fitdata['long_time_ns']<=cut)
        score=io.inverse_score(fitdata['CONTEXT_FIXED__z'],bins,transforms['CONTEXT_FIXED'])[0]
        gain=fitfull['gain_factor'][0];gain=gain/np.maximum(1.-gain,1e-30)*models['PROPOSED']['normal_transform']['gain_scale']
        ff=fitfull['fit_factor'][0];remaining=np.sqrt(np.maximum(1./np.maximum(ff,1e-30)-1.,0.))*models['PROPOSED']['normal_transform']['remaining_scale']
        fitted=fit_normal_transform(score,bins[0],mask,gain,remaining)
        for k in ('centers','scales'):io.require(np.allclose(fitted[k],target[k],atol=1e-10,rtol=1e-9),'Floor-only normal FIT transform differs')
        io.write_json(out/'fitting/FLOOR_ONLY/NORMAL_TRANSFORM_RECHECK.json',dict(retained=target,recalculated=fitted,FIT_only=True))
        original=A.json('code_snapshot/models/frozen_ablation_reference/PROVENANCE.json')
        io.require(original['seeds']==[17,29,43] and original['architecture']==[91,4,4,1],'Original matching recipe differs')
        for k,v in dict(epochs=20,learning_rate=.003,batch_size=128,weight_decay=1e-4,gradient_clip_norm=1.,minimum_updates_per_epoch=8).items():io.require(original['fitting'][k]==v,'Original budget differs: '+k)
        io.write_json(out/'fitting/FLOOR_ONLY/MATCHED_ORIGINAL_RECIPE.json',original)
        nets=fit_floor(root,out,fitinp,fitdata,[c for c in catalog if c['role']=='DEVELOPMENT_FIT'],recipe,log)
        fitpred=predict_long_bounded(nets,fitinp,12)
        models['FLOOR_ONLY']=calibrate_floor(out,fitinp,bins,fitdata['short_time_ns'],fitraw['MLP__SHORT'],fitpred,models['PROPOSED'],target)
        io.write_json(out/'calibration/ALL_MODELS_FROZEN_BEFORE_EVALUATION.json',models)
        allmetrics=[];allcases=[];summaries=[];strata=[];normals=[];logging_checks=[];figures={}
        for role in io.ROLES:
            row=next(r for r in roles if r['role']==role);cc=[c for c in catalog if c['role']==role]
            data=L.arrays('policy_inputs/'+row['role_id']+'.npz');raw=A.arrays('readouts/'+role+'.npz')
            for k in ('stream_ids','short_time_ns','long_time_ns'):io.require(np.array_equal(data[k],raw[k]),'Readout cache ordering differs')
            full=inputs(data,'PROTECTED',transforms,models['PROPOSED']['normal_transform']);ordinary=inputs(data,'ORDINARY',transforms,models['ORDINARY']['normal_transform']);floor=floor_input(data,transforms,full,target)
            p=physical(F,L,data,cc,recipe,models['PROPOSED'],args.batch_size,log);io.save_npz(out/'traces'/role/'PHYSICAL.npz',p)
            rows,unused_groups,ss,nn=io.summarize(p,cc,recipe,role);summaries.extend(paired_summary(p,cc,recipe,role,rows));allcases.extend(rows);strata.extend(ss);normals.append(nn)
            floorpred=predict_long_bounded(nets,floor,12);full_trace=None
            for label,inp,ln in (('PROPOSED',full,raw['MLP__PROTECTED']),('ORDINARY',ordinary,raw['MLP__ORDINARY']),('FLOOR_ONLY',floor,floorpred)):
                plain=gsd.run(data['short_time_ns'],data['long_time_ns'],inp,ln,raw['MLP__SHORT'],data['PROTECTED__motion_bin'],models[label],persistence_count=2)
                d=gsd.run(data['short_time_ns'],data['long_time_ns'],inp,ln,raw['MLP__SHORT'],data['PROTECTED__motion_bin'],models[label],persistence_count=2,diagnostics=True);equality(plain,d)
                logging_checks.append(dict(role=role,variant=label,histories=385,all_legacy_outputs_bitwise_equal=True,physical_first_batch_logging_bitwise_equal=True))
                if label!='FLOOR_ONLY':regressions.append(accepted(B,role,d,data['stream_ids'],'PME_GSD_FULL' if label=='PROPOSED' else 'PME_ORDINARY_SCALE'))
                unused,mm,unused_cls=evaluate_stream(out,label,d,data,cc,recipe,diagnostics=True)
                unused,plain_mm,unused_cls=evaluate_stream(out,label,plain,data,cc,recipe,save=False)
                io.require(mm==plain_mm,'Evaluator logging changed metrics');allmetrics.extend(mm);m=next(m for m in mm if m['cohort']=='ALL')
                if label=='PROPOSED':reference(m,role);full_trace=d
                io.save_npz(out/'traces'/role/(label+'_GSD.npz'),dict(stream_ids=data['stream_ids'],**d));event_log(out,role,label,d,data['stream_ids'])
                log.info('%s | %s: <5m %d/384; <10m %d/384; <=180s %d/384; NA %d; FA/h %.5f; delay %.2f s.',role,label,m['before5m'],m['before10m'],m['detected_180s'],m['normal_alarms'],m['FA_per_hour'],m['capped_mean_delay_180s'])
            figures[role]=dict(physical=p,decision=full_trace,cases=cc,recipe=recipe)
        io.require(len(allcases)==768,'Missing case diagnostics')
        io.write_csv(out/'results/CASE_PAIRED_MECHANISM.csv',allcases);io.write_csv(out/'results/PAIRED_MECHANISM_SUMMARY.csv',summaries);io.write_csv(out/'results/FLOOR_STRATA.csv',strata);io.write_csv(out/'results/UNIQUE_NORMAL_FLOOR_USAGE.csv',normals)
        io.write_json(out/'audit/LOGGING_NONINTERFERENCE.json',logging_checks);io.write_json(out/'audit/ACCEPTED_STREAM_REGRESSIONS.json',regressions)
        from src.experiments.mechanism_validation_plot import make_figure
        io.write_json(out/'audit/EXAMPLE_SELECTION_AND_TIMING.json',make_figure(figures,out))
        support.write_supporting_outputs(out,B,allmetrics,allcases,log)
        support.finish_figure_files(out)
        io.write_json(out/'audit/INPUT_LEDGER.json',{k:v.record() for k,v in parents.items()});io.write_json(out/'environment.json',dict(python=sys.version,numpy=np.__version__,torch=str(__import__('torch').__version__),platform=platform.platform()))
        io.atomic_bytes(out/'REPORT.md',REPORT.encode());status='COMPLETED_REQUIRES_REVIEW';code=0
        log.info('Completed: finalized reference unchanged; 2310 complete history logging comparisons; all 768 attack variants retained.')
    except Exception:
        log.exception('Mechanism validation did not complete. No finalized model artifacts changed.');io.atomic_bytes(out/'ERROR.txt',traceback.format_exc().encode())
    finally:
        io.write_json(out/'run_manifest.json',dict(run_id=run,version='MECHANISM_VALIDATION_R2_FINAL_SUPPORT',status=status,exit_code=code,parameters=PARAMS,finalized_method_changed=False))
        for relative in ('tools/supplementary_r2/run.py','configs/experiments/supplementary_r2_module_binding.json','src/evidence/pme.py','src/detection/gsd.py','src/evaluation/metrics.py','src/evaluation/release_metrics.py','src/experiments/mechanism_validation_v2.py','src/experiments/mechanism_validation_io.py','src/experiments/mechanism_validation_support.py','src/experiments/mechanism_validation_plot.py','src/training/fit.py','src/models/backbones.py','src/models/readouts.py','tests/test_mechanism_validation_v2.py','tests/test_mechanism_support_final.py','tools/supplementary_r2/README_URDU.md'):
            p=root/relative
            if p.is_file():io.atomic_bytes(out/'code_snapshot'/relative,p.read_bytes())
        log.info('Run status: %s',status)
        for h in handlers:h.flush()
        review=io.make_review(out)
        for h in handlers:log.removeHandler(h);h.close()
        if code==0:
            print('PAPER FIGURE:',out/'figures/SCALE_PROTECTION_AND_ALARM_FORMATION_V2.pdf')
            print('MANUSCRIPT FIGURE ALIAS:',out/'figures/MECHANISM_VALIDATION_R2_V2-1.pdf')
            print('PAIRED SUMMARY:',out/'results/PAIRED_SCALE_SUMMARY.csv')
            print('UPDATED ABLATION TABLE:',out/'tables/UPDATED_ABLATION.tex')
        print('REVIEW ZIP VERIFIED:',review);print('RESULTS FOLDER:',out)
    return code

REPORT='''# Scale Protection and Sequential Alarm Formation

The finalized B/r=2 histories and metrics are reproduced before diagnostics. Logging is observational in the actual PME/GSD/evaluator modules, not a separate detector. The protected and official ordinary-scale weights/calibration remain frozen.

J1_heading_first preserves the finalized normal-fit heading rule. J1_joint is logged separately. The same sqrt(max(J0-J1_heading_first,0)) numerator is divided by the ordinary, protected and frozen-floor denominators. Both residual-based scales share the frozen context floor; this matches the official ordinary-scale ablation definition.

Floor-only end-to-end uses matching long readouts fitted on the original fitting partition with the same strict early-positive examples, equal eligible-case weighting, seeds17/29/43, width4 and 20 AdamW epochs. Only affected downstream normalization/readout/decision guards are fitted. Short weights, short threshold/support, physical geometry, drift bank, confirmation count and report handling remain fixed. Training versions are recorded; a new fit under another PyTorch version can differ.

All 768 variants remain in detection denominators. Normal exposure counts each unmodified segment once per configuration. Paired measurements compare each attacked window with the original recording at the same clock. Clean values are offline diagnostics only: headings and post-onset detector states are not forced equal.

Mechanism statistics compare attacked and clean raw scales at identical supported finite windows strictly after onset and before the first continuous 5 m crossing. Each attack contributes the median attacked-minus-clean change; across-attack medians and Q25/Q75 are reported for both raw scales. Floor frequency is first calculated within each attack, then summarized across attacks. Explicitly labeled window-weighted floor frequencies are separate. All evaluated attacks remain in the paired population; attacks without valid paired measurements are reported separately. Quartiles are distribution summaries, not confidence intervals. A flat scale at the floor does not prove projection invariance. These variants reuse two drives, not 768 independent road trials.

The floor-only configuration is appended to the existing six-row combined ablation comparison, retaining all original ablation rows. UPDATED_ABLATION.csv and UPDATED_ABLATION_CASE_METRICS.csv retain all late and missed attacks. PAIRED_SCALE_SUMMARY.csv gives the compact requested median/IQR results; CASE_PAIRED_MECHANISM.csv retains each case measurement. A header-only PAIRED_MEASUREMENTS_UNAVAILABLE.csv means no attack lacked valid paired measurements. Numerical results appear in the console and tables without selecting configurations using evaluation outcomes.

Protected and floor-only evidence coincide when the protected scale is floor-controlled. The floor-only end-to-end control can be competitive, including higher detection counts for some metrics; actual results, normal alarms and capped mean delay are retained without forcing a preferred ranking. Common-numerator diagnostics and matching fitted pipeline comparisons have distinct purposes.

The six-panel figure shows actual pre-decision D_k and active H_k with exact emitted events. No hypothetical global-only alarm time is inferred from a fixed-state reference line. The separate existing GSD-removal ablation tests removing that component; this figure documents its operation and normal transient rejection.
'''
