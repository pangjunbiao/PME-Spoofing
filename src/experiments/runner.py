"""Recipe-aligned ensembles and controls; all fitting uses FIT only."""
import io,json,shutil,unittest,hashlib,gc
from pathlib import Path
import numpy as np
import torch
from src.config import read_config,is_within
from src.data.texcup import read_csv,write_csv,require,child
from src.utils.provenance import sha256_file,write_json
from src.reproduction import reviewed_foundation,npz
from src.training.calibrate import load_frozen
from src.training.fit import examples,fit_one,predict
from src.evaluation.labels import load_labels
from src.experiments.representations import build_role,load_role,subset_normal,fit_normal_models,long_inputs,short_inputs
from src.experiments.specifications import specifications
from src.experiments import policies
from src.experiments.selection import composite,fit_rules,run_rule
from src.experiments.records import record,append_csv
NAME='Learning, Baselines and Matched Controls'
JOBS={'PROTECTED_MLP':('LONG','PROTECTED','MLP_LONG'),'ORDINARY_MLP':('LONG','ORDINARY','MLP_LONG'),'CONTEXT_FIXED_MLP':('LONG','CONTEXT_FIXED','MLP_LONG'),'PROTECTED_CFC':('LONG','PROTECTED','CFC_LONG'),'ORDINARY_CFC':('LONG','ORDINARY','CFC_LONG'),'PROTECTED_GRU':('LONG','PROTECTED','GRU_LONG'),'PHYSICAL_MLP':('SHORT','PHYSICAL','MLP_SHORT'),'MAGNITUDE_MLP':('SHORT','MAGNITUDE','MLP_SHORT')}

def parent_reproduction(root,pin):
    d=root/'outputs'/pin['run_id']
    for n,k in [('run_manifest.json','manifest_sha256'),('review/package_manifest.json','package_manifest_sha256')]:require(sha256_file(d/n)==pin[k],'Accepted reproduction record changed: '+n)
    r=json.loads((d/'run_manifest.json').read_text());require(r['exit_code']==0 and r['status']=='PME_GSD_AND_FROZEN_REFERENCE_REPRODUCTION_COMPLETED_REQUIRES_REVIEW','Parent reproduction is incomplete')
    files=json.loads((d/'review/package_manifest.json').read_text())['files']+json.loads((d/'review/archive_scope.json').read_text())['omitted_inference_array_files']
    for x in files:
        p=child(d,x['path']);require(p.is_file() and not p.is_symlink() and p.stat().st_size==x['size_bytes'] and sha256_file(p)==x['sha256'],'Parent output changed: '+x['path'])
    s=json.loads((d/'audit/REPRODUCTION_SUMMARY.json').read_text());require(s['passed'] and s['F5_passed'] and s['stream_regression_failures']==0,'Parent checks failed')
    return d,dict(stage_name='PME-GSD and Frozen Reference Reproduction',run_id=r['run_id'],manifest_path=str(d/'run_manifest.json'),manifest_sha256=pin['manifest_sha256'],status=r['status'])

def run_tests(out):
    suite=unittest.TestSuite()
    for n in ('test_alarm_state_rules','test_budget_and_delay_metrics','test_causality_and_support','test_information_boundary','test_frozen_replay','test_same_backbone_pairing','test_short_training_recipe','test_short_checkpoint_roundtrip','test_run_logging_shutdown','test_f5_completion_annotation','test_learning_reuse'):suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+n))
    text=io.StringIO();r=unittest.TextTestRunner(stream=text,verbosity=2).run(suite);(out/'audit/learning_tests.txt').write_text(text.getvalue())
    report=dict(tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors),passed=r.wasSuccessful());write_json(out/'audit/learning_tests.json',report);require(r.wasSuccessful(),'Learning verification failed');return report

def long_data(data,norms,floors):return {k:long_inputs(data,k,norms[k],floors) for k in norms}

def fit_rep(root,out,label,seeds,data,cases,deadlines,norms,floors,c,device,cache,log,reuse=None):
    long=long_data(data,norms,floors);normal=subset_normal(data);nl=long_data(normal,norms,floors);nets={};meta={};ns={}
    folder=root/'models/trained'/out.name/label
    require(is_within(folder,root/'models') and not folder.exists(),'Unsafe/existing model destination')
    require(not (root/'models').is_symlink() and not (root/'models/trained').is_symlink(),'Model write path uses a symbolic link')
    for job,(path,rep,kind) in JOBS.items():
        if (path,rep) not in cache:
            if path=='LONG':inp,x,b=long[rep];ok=inp['available'];t=data['long_time_ns']
            else:x,ok=short_inputs(data,rep);t=data['short_time_ns']
            cache[(path,rep)],audit=examples(x,t,ok,data['stream_ids'],cases,deadlines,path);write_csv(out/'fitting'/('TRAINING_POPULATION_'+path+'_'+rep+'.csv'),audit)
        ensemble=[];mm=[]
        for seed in seeds:
            checkpoint=folder/job/('seed_%d.pt'%seed)
            if reuse is not None and path=='LONG':
                net,m,h=reuse.long_model(label,job,kind,seed,cache[(path,rep)],c,checkpoint)
            else:
                net,m,h=fit_one(kind,seed,cache[(path,rep)],c,device,checkpoint,log)
                m['training_reused']=False
                write_json(checkpoint.with_suffix('.json'),m)
            ensemble.append(net);mm.append(m)
            dest=out/'fitting/model_artifacts'/label/job;dest.mkdir(parents=True,exist_ok=True)
            for p in checkpoint.parent.glob('seed_%d.*'%seed):shutil.copyfile(p,dest/p.name)
            append_csv(out/'fitting/TRAINING_LOSS.csv',[dict(repetition=label,job=job,fitting_reused=m['training_reused'],**v) for v in h])
        nets[job]=ensemble
        if path=='LONG':inp,x,b=nl[rep];t=normal['long_time_ns'];ok=inp['available']
        else:x,ok=short_inputs(normal,rep);t=normal['short_time_ns']
        raw=predict(ensemble,x,t,ok,path,c['prediction_batch_size']);h=policies.guard(raw[0],ok[0]);ns[job]=raw/h
        meta[job]=dict(path=path,representation=rep,kind=kind,replicas=mm,neural_guard=h)
        log('%s %s normal guard frozen %.9g',label,job,h)
    calibration={}
    for spec in specifications():
        if spec['policy']=='STATISTICAL':continue
        key=spec['long']+'__'+spec['short']
        if key not in calibration:
            rep=JOBS[spec['long']][1];inp,x,b=nl[rep];calibration[key]=policies.calibration(inp,b,data['short_time_ns'],ns[spec['short']])
    return nets,meta,calibration

def predict_role(data,nets,meta,norms,floors,batch):
    long=long_data(data,norms,floors);scores={}
    for job,(path,rep,kind) in JOBS.items():
        if path=='LONG':inp,x,b=long[rep];t=data['long_time_ns'];ok=inp['available']
        else:x,ok=short_inputs(data,rep);t=data['short_time_ns']
        scores[job]=predict(nets[job],x,t,ok,path,batch)/meta[job]['neural_guard']
    return scores,long

def pairing(label,meta):
    report=[]
    for backbone in ('MLP','CFC'):
        for rep in ('PROTECTED_PHYSICAL','ORDINARY_MAGNITUDE'):
            specs=[s for s in specifications() if s.get('backbone')==backbone and s.get('representation')==rep];fingerprints=[]
            for s in specs:
                h=hashlib.sha256()
                for j in (s['long'],s['short']):
                    for r in meta[j]['replicas']:h.update(r['checkpoint_sha256'].encode())
                fingerprints.append(h.hexdigest())
            require(len(specs)==2 and len(set(fingerprints))==1,'Paired checkpoint identity failed')
            report.append(dict(repetition=label,long_backbone=backbone,representation=rep,methods=[s['name'] for s in specs],identical_weights=True,checkpoint_set_sha256=fingerprints[0]))
    return report

def matched_budget_report(label,meta):
    rows=[]
    for left,right in [('PROTECTED_MLP','ORDINARY_MLP'),('PROTECTED_MLP','CONTEXT_FIXED_MLP'),('PROTECTED_CFC','ORDINARY_CFC'),('PHYSICAL_MLP','MAGNITUDE_MLP')]:
        aa,bb=meta[left]['replicas'],meta[right]['replicas']
        fields=('seed','kind','parameters','epochs','learning_rate','normal_rows','positive_rows','initial_sha256')
        same=len(aa)==len(bb) and all(all(a[k]==b[k] for k in fields) for a,b in zip(aa,bb))
        require(same,'Changed representations do not have matched initial weights/data/fit budgets: '+left+' vs '+right)
        rows.append(dict(repetition=label,left=left,right=right,matched=True,verified_fields=list(fields)))
    return rows

def average(out):
    groups={}
    for r in read_csv(out/'results/ROLE_COHORT_METRICS.csv'):groups.setdefault((r['method'],r['role'],r['cohort']),[]).append(r)
    result=[]
    for key,rr in groups.items():
        require(len(rr)==3,'A registered repetition is missing');r=dict(zip(('method','role','cohort'),key));r.update(repetitions=3,cases_per_repetition=int(rr[0]['cases']),unique_normal_hours=float(rr[0]['normal_hours']))
        for f in ('before5m','before5m_pct','before10m','before10m_pct','capped_mean_delay_180s','FA_per_hour','normal_alarms'):
            v=np.asarray([float(x[f]) for x in rr]);r[f+'_mean']=float(v.mean());r[f+'_sd']=float(v.std(ddof=1))
        result.append(r)
    write_csv(out/'results/REPETITION_SUMMARY.csv',result)

def run_learning(root,bundle,out,log):
    c=read_config(root/'configs/training.yaml');require(c['seed_groups']==[[101,103,107],[211,223,227],[307,311,313]],'Registered seed groups differ')
    require(Path(bundle['resolved_paths']['models'])==(root/'models').resolve(),'Models must remain under project/models')
    for n in ('decision_rules','neural_baselines','ablations','same_backbone'):read_config(root/'configs/comparisons'/(n+'.yaml'))
    require(set(read_config(root/'configs/comparisons/decision_rules.yaml')['grids'])=={'CUSUM','EWMA','SR','SINGLE'},'Required decision-rule grids differ')
    require(type(c['representation_batch_streams']) is int and 1<=c['representation_batch_streams']<=64,'Invalid representation batch size')
    parent,pr=parent_reproduction(root,c['accepted_parent']);write_json(out/'audit/parent_reproduction.json',pr);write_json(out/'audit/learning_registration.json',c)
    write_json(out/'audit/SCORE_STREAMS.json',dict(GSD='max(D/H,persistent normalized short score) before shared holdoff; no display anchors',STANDARD='max(normalized long,normalized short)',LONG_THRESHOLD='normalized long readout',COMMON_PME='native decision statistic divided by its normal-FIT guard',MATCHED_MLP='decision statistic on normal-standardized max(long,short) neural score, divided by native guard',policy_conditioned_scores=True,legacy_stream='after shared holdoff mask',missing_episode_ranking='AUROC unavailable if any episode is all-unscored; episode counts retained'))
    cfg=read_config(root/'configs/method/frozen_reference.yaml');foundation,fr,records=reviewed_foundation(root,cfg,log);frozen,unused=load_frozen(root,cfg['payload_manifest_sha256']);floors=frozen['scale_floors']
    roles=read_csv(foundation/'foundation/role_support.csv');cases,deadlines=load_labels(foundation/'foundation');fit_role=next(r for r in roles if r['role']=='DEVELOPMENT_FIT');fit_cases=[x for x in cases if x['role']=='DEVELOPMENT_FIT'];require(len(fit_cases)==384,'FIT case count differs');tests=run_tests(out)
    events_file=out/'results/ALL_ALARM_EVENTS.csv';events_file.parent.mkdir(parents=True,exist_ok=True)
    events_file.write_text('repetition,method,comparison_group,role,stream_id,alarm_time_ns\n',encoding='utf-8-sig')
    torch.set_num_threads(1)
    try:torch.set_num_interop_threads(1)
    except RuntimeError:pass
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    request=bundle['project']['execution']['device'];device=('cuda:0' if torch.cuda.is_available() else 'cpu') if request=='auto' else request
    if device.startswith('cuda'):require(torch.cuda.is_available(),'Requested CUDA is unavailable')
    reuse_config=read_config(root/'configs/experiments/learning_reuse.yaml');reuse=None
    if reuse_config['enabled']:
        require(reuse_config['reuse_long_checkpoints'] and reuse_config['reuse_operational_representations'] and reuse_config['fit_short_readouts_again'],'Unsupported partial reuse recipe')
        from src.experiments.reuse import LearningReuse
        reuse=LearningReuse(root,out,reuse_config['source'],c,fr,log)
        reuse.check_representations()
        log('Recipe-aligned run: reuse 54 long checkpoints and 51 feature batches; fit 18 short NumPy float64 MLPs on CPU. All inference uses CPU float64.')
    else:log('Full recomputation requested. Long training device %s; short recipe and all inference use CPU float64.',device)
    files={};rid=fit_role['role_id']
    if reuse is None:files[rid],f5=build_role(foundation,fit_role,records,floors,out,c['representation_batch_streams'],log)
    else:files[rid]=reuse.role_files(rid);f5=reuse.verify_mechanism(roles)
    write_csv(out/'audit/F5_declared_span_scale.csv',f5)
    fit=load_role(files[rid]);norms=fit_normal_models(fit,fit_role,floors) if reuse is None else reuse.normal_transforms();write_json(out/'calibration/normal_transforms.json',norms)
    grids=read_config(root/'configs/comparisons/decision_rules.yaml')['grids']
    common,trials=fit_rules(long_data(fit,norms,floors)['PROTECTED'][0],fit['stream_ids'],fit_cases,deadlines,grids,log) if reuse is None else reuse.common_selection()
    write_json(out/'calibration/COMMON_FIT_SELECTION.json',dict(selected=common,trials=trials,reused_unchanged_fit_selection=reuse is not None))
    cache={};all_nets={};all_meta={};cals={};matched={};paired=[];matched_budgets=[];ledger={}
    for i,seeds in enumerate(c['seed_groups'],1):
        label='REPETITION_%d'%i;nets,meta,cal=fit_rep(root,out,label,seeds,fit,fit_cases,deadlines,norms,floors,c,device,cache,log,reuse)
        scores,unused=predict_role(fit,nets,meta,norms,floors,c['prediction_batch_size']);cp,model=composite(fit['short_time_ns'],scores['PHYSICAL_MLP'],fit['long_time_ns'],scores['PROTECTED_MLP']);selected,trials=fit_rules(cp,fit['stream_ids'],fit_cases,deadlines,grids,log)
        matched[label]=dict(selected=selected,transform=model);all_nets[label]=nets;all_meta[label]=meta;cals[label]=cal;paired+=pairing(label,meta);matched_budgets+=matched_budget_report(label,meta)
        ledger[label]=dict(seeds=seeds,models=meta,GSD_calibration=cal,matched_selection=matched[label]);write_json(out/'calibration'/(label+'_FIT_SELECTION.json'),dict(selected=selected,trials=trials,transform=model))
        p=out/'fitting/FIT_predictions';p.mkdir(parents=True,exist_ok=True);np.savez_compressed(p/(label+'.npz'),**scores)
    del cache;gc.collect();lock=out/'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json';write_json(lock,dict(repetitions=ledger,normal_transforms=norms,common_rules=common,specifications=specifications(),held_results_used=False));lock_hash=sha256_file(lock);write_json(out/'audit/SAME_BACKBONE_PAIRING.json',paired);write_json(out/'audit/MATCHED_TRAINING_BUDGETS.json',matched_budgets)
    from src.evaluation.conditions import annotate
    cases,proxy_audit=annotate(foundation/'foundation',cases);write_csv(out/'audit/ONSET_MOTION_PROXY.csv',proxy_audit)
    totals=[]
    for role in roles:
        rid=role['role_id'];cc=[x for x in cases if x['role_id']==rid]
        if rid not in files:
            if reuse is None:
                files[rid],more=build_role(foundation,role,records,floors,out,c['representation_batch_streams'],log);f5+=more;write_csv(out/'audit/F5_declared_span_scale.csv',f5)
            else:files[rid]=reuse.role_files(rid)
        data=fit if role['role']=='DEVELOPMENT_FIT' else load_role(files[rid])
        policy_cache=out/'policy_inputs';policy_cache.mkdir(exist_ok=True)
        policy_data={k:np.asarray(data[k]) for k in ('long_time_ns','short_time_ns','stream_ids')}
        for rep,(inp,unused,bins) in long_data(data,norms,floors).items():
            policy_data[rep+'__motion_bin']=bins
            for k,v in inp.items():
                if isinstance(v,np.ndarray):policy_data[rep+'__'+k]=v
        np.savez_compressed(policy_cache/(rid+'.npz'),**policy_data)
        for label,nets in all_nets.items():
            if role['role']=='DEVELOPMENT_FIT':scores=npz(out/'fitting/FIT_predictions'/(label+'.npz'));long=long_data(data,norms,floors)
            else:scores,long=predict_role(data,nets,all_meta[label],norms,floors,c['prediction_batch_size'])
            prediction_folder=out/'predictions'/label;prediction_folder.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(prediction_folder/(rid+'.npz'),**scores)
            cp,unused=composite(data['short_time_ns'],scores['PHYSICAL_MLP'],data['long_time_ns'],scores['PROTECTED_MLP'],matched[label]['transform'])
            for spec in specifications():
                lp,sp=spec['long'],spec['short'];inp,x,b=long[JOBS[lp][1]]
                if spec['policy']=='STATISTICAL':r=run_rule(long['PROTECTED'][0] if spec['input']=='COMMON_PME' else cp,common[spec['kind']] if spec['input']=='COMMON_PME' else matched[label]['selected'][spec['kind']])
                else:r=policies.run(inp,b,data['short_time_ns'],scores[lp],scores[sp],cals[label][lp+'__'+sp],spec['policy'],spec['name']=='PME_GSD_MLP')
                row=record(out,label,spec,role,data['stream_ids'],r,cc,deadlines);totals.append(row);log('%s %s %s: before5m %d/%d; before10m %d; normal alarms %d; FA/h %.5f',role['role'],label,spec['name'],row['before5m'],row['cases'],row['before10m'],row['normal_alarms'],row['FA_per_hour'])
        require(sha256_file(lock)==lock_hash,'Fitted ledger changed during held replay')
        if role['role']!='DEVELOPMENT_FIT':del data;gc.collect()
    average(out);reference=out/'results/frozen_reference';reference.mkdir(parents=True,exist_ok=True)
    for n in ('CASE_METRICS.csv','ROLE_COHORT_METRICS.csv','EPISODE_CLASSIFICATION.csv'):shutil.copyfile(parent/'results'/n,reference/n)
    required=3*len(roles)*len(specifications());require(len(totals)==required and len(f5)==81 and all(r['passed'] for r in f5),'Required experiment coverage/F5 incomplete')
    write_json(out/'audit/F5_mechanism_registration.json',dict(
        status='EXECUTED_PASSED',
        definition=bundle['suite']['experiment_contract']['F5_declared_span_scale_check'],
        checks=len(f5),passed=True,
        measurements='audit/F5_declared_span_scale.csv',
        fixed_design_matrices='audit/F5_fixed_design/',
        computation_mode='RECOMPUTED_OPERATIONAL_DESIGNS' if reuse is None else 'VERIFIED_SAVED_MATRIX_RECHECK',
        source_run_id=None if reuse is None else reuse.origin['run_id']))
    present=sum(len(v['replicas']) for m in all_meta.values() for v in m.values());reused=0 if reuse is None else reuse.reused_models
    require(present==72 and reused==(0 if reuse is None else 54),'Model coverage/reuse incomplete')
    if reuse is not None:require(len(reuse.reused_representations)==51,'Feature reuse coverage incomplete')
    summary=dict(stage_name=NAME,parent_artifact=pr,foundation_artifact=fr,passed=True,training_run=True,repetitions=3,seed_groups=c['seed_groups'],models_fitted=present-reused,models_reused=reused,models_present=present,methods_per_repetition=len(specifications()),role_method_repetition_records=len(totals),required_records=required,same_backbone_pairs=len(paired),omitted_required_trials=0,F5_checks=len(f5),F5_passed=True,tests=tests,training_device='cpu' if reuse is not None else device,short_training_backend=c['short_training_backend'],reuse_source=None if reuse is None else reuse.origin,calibration_ledger_sha256=lock_hash,all_fitted_before_held_replay=True,independent_blind_test=False,interpretation='Recipe-aligned short readouts with unchanged long checkpoints when reuse is enabled. All comparisons are replayed; selected frozen reference remains separate. No published-SOTA or independent external validation claim.')
    write_json(out/'audit/LEARNING_SUMMARY.json',summary);(out/'REPORT.md').write_text('# '+NAME+'\n\nAll registered models, controls and repetitions completed. See results/REPETITION_SUMMARY.csv and audit/SAME_BACKBONE_PAIRING.json. Selected frozen reference remains separate under results/frozen_reference/. Fresh training repetitions may differ from that selected checkpoint; retain every repetition.\n');return summary
