"""Competitive baseline development, then frozen cross-day replay.

DEVELOPMENT_FIT supplies physical calibration and training gradients.
DEVELOPMENT_VALIDATION selects profiles/checkpoints/guards. Cross-day data
never enter selection. Original PME-GSD and all historical outputs stay frozen.
"""
import ast,io,json,shutil,sys,unittest
from pathlib import Path
import numpy as np
from src.config import read_config,canonical_hash
from src.data.texcup import write_csv
from src.utils.provenance import write_json,sha256_file
from src.experiments.records import append_csv
from src.evaluation.release_metrics import evaluate,deadlines_for,curves
from src.independent import navigation as nav,statistics as stats,networks
from src.independent.io import load_inputs,positions
METHODS=('DIRECT','CUSUM','EWMA','SR','MLP','CFC')
FORBIDDEN=('src.imu','src.evidence','src.detection','src.models','src.training')


def independence_check(root):
    files=[]
    for p in sorted((Path(root)/'src/independent').glob('*.py')):
        names=[]
        for n in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
            if isinstance(n,ast.Import):names.extend(x.name for x in n.names)
            elif isinstance(n,ast.ImportFrom):names.append(n.module or '')
        if any(any(s==x or s.startswith(x+'.') for x in FORBIDDEN) for s in names):raise ValueError('Proposed module dependency in '+str(p))
        files.append(dict(path=p.relative_to(root).as_posix(),sha256=sha256_file(p),imports=names))
    return dict(passed=True,files=files,proposed_modules_or_weights_used=False,active_baseline_implementation='STANDARD_BASELINES_V3; frozen classical controls plus standalone MLP/CfC')


def verification(out):
    text=io.StringIO();r=unittest.TextTestRunner(stream=text,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_independent_detectors'));(out/'audit/competitive_tests.txt').write_text(text.getvalue(),encoding='utf-8');record=dict(passed=r.wasSuccessful(),tests_run=r.testsRun,failures=len(r.failures),errors=len(r.errors));write_json(out/'audit/competitive_tests.json',record)
    if not r.wasSuccessful():raise ValueError('Competitive baseline verification failed')
    return record


def as_cases(dataset,recipe):
    cases=[dict(r,protocol_onset_ns=int(r['protocol_onset_ns']),nominal_plateau_rate_mps=float(r['nominal_plateau_rate_mps'])) for r in dataset['cases']];deadlines=deadlines_for(cases,recipe)
    for c in cases:
        for b in (5,10):c['deadline%dm_ns'%b]=deadlines[(c['case_id'],b)]
    if max(deadlines.values())>int(dataset['g']['time_ns'][-1]):raise ValueError('Full 10-m follow-up is required')
    return cases,deadlines


def representation(dataset,cal,recipe):
    g=dataset['g'];ph=nav.physical(g,dataset['imu'],cal);return nav.residuals(g,ph,positions(g,dataset['cases'],recipe),cal['settings'])


def normal_only(rep):
    return dict(time_ns=rep['time_ns'],features=rep['features'][:1],available=rep['available'][:1],history_supported=rep['history_supported'][:1],groups={k:{n:v[:1] for n,v in obj.items()} for k,obj in rep.get('groups',{}).items()})


def evaluate_trace(out,method,group,trace,dataset,deadlines,recipe,save=False):
    ids=np.asarray(['NORMAL']+[c['case_id'] for c in dataset['cases']]);g=dataset['g'];return evaluate(out,'TEX_CUP',method,group,'PREDECLARED_THREE_SEED_ENSEMBLE' if method in ('MLP','CFC') else 'FIXED_STATISTICAL',trace,ids,dataset['cases'],deadlines,recipe,save=save,exposure_bounds=(int(g['time_ns'][0]),int(g['time_ns'][-1])))


def metric_key(metrics):
    m=next(r for r in metrics if r['cohort']=='ALL');return (-int(m['before5m']),-int(m['before10m']),float(m['capped_mean_delay_180s']))


def store_trace(out,method,label,tr,ids):
    from src.independent.report import save_npz
    save_npz(out/'inference/full'/method/(label+'.npz'),dict(stream_ids=ids,**tr));ix=np.unique([0,1,min(193,len(ids)-1),len(ids)-1]);sample={k:v if k=='time_ns' else v[ix] for k,v in tr.items()};save_npz(out/'inference/samples'/method/(label+'.npz'),dict(stream_ids=ids[ix],**sample))



def _core_signature(root,config,scaler,parents,bindings,device):
    import torch
    from importlib.metadata import version
    files={p.name:sha256_file(p) for p in (Path(root)/'src/independent').glob('*.py')}
    return canonical_hash(dict(version=config['version'],config=config,scaler=scaler,files=files,parents={k:{n:x for n,x in v.record.items() if n!='used_artifacts'} for k,v in parents.items()},bindings=bindings,torch=torch.__version__,ncps=version('ncps'),numpy=np.__version__,python=list(sys.version_info[:3]),device=str(device)))


def model_job(root,out,kind,profile,seed,fit_rep,fit_cases,val_rep,val_cases,scaler,config,identity,device,log,fixed_epochs=None):
    folder=out/'baselines'/('search' if fixed_epochs is None else 'models')/kind;folder.mkdir(parents=True,exist_ok=True);stem='H%d_W%d_seed%d'%(profile['history_rows'],profile['hidden_width'],seed);path=folder/(stem+'.npz');record_path=folder/(stem+'_COMPLETE.json');signature=canonical_hash(dict(base=identity,kind=kind,profile=profile,seed=seed,fixed_epochs=fixed_epochs));relative=record_path.relative_to(out).as_posix()
    for old in sorted((Path(root)/'outputs').glob('INDEPENDENT_DETECTOR_COMPARISONS_*/'+relative),reverse=True):
        if old==record_path:continue
        try:
            rec=json.loads(old.read_text(encoding='utf-8'))
            if rec['signature']!=signature or rec['version']!=config['version']:continue
            if not rec['files'] or any(sha256_file(old.parent/r['name'])!=r['sha256'] for r in rec['files']):continue
            for r in rec['files']:shutil.copyfile(old.parent/r['name'],folder/r['name'])
            model=networks.load_model(path,kind,len(nav.FEATURE_NAMES),profile,device,config['neural']['dropout']);write_json(record_path,rec);log('Reused exact-signature V3 %s %s.',kind,stem);return model,rec['fit_record'],True
        except (ValueError,OSError,KeyError):continue
    model,rec=networks.fit(kind,fit_rep,fit_cases,val_rep,val_cases,scaler,profile,config['neural'],seed,path,device,log,fixed_epochs);files=[path]+[folder/r['checkpoint'] for r in rec['checkpoint_bank']];write_json(record_path,dict(version=config['version'],signature=signature,checkpoint=path.name,files=[dict(name=p.name,sha256=sha256_file(p)) for p in files],fit_record=rec));return model,rec,False


def guard_candidates(fit_time,fit_score,val_time,val_score,config):
    f=fit_score[np.isfinite(fit_score)];v=val_score[np.isfinite(val_score)]
    if not len(f) or not len(v):raise ValueError('No supported normal neural scores')
    candidates=[]
    for q in config['normal_quantiles']:
        value=float(np.quantile(f,q));h=value+max(1e-6,abs(value)*1e-6);candidates.append(dict(rule='FIT_Q_'+str(q),guard=h))
    value=max(float(f.max()),float(v.max()));candidates.append(dict(rule='NORMAL_ENVELOPE',guard=value+max(1e-6,abs(value)*1e-6)))
    rate=config['development_normal_budget_per_hour'];fh=(int(fit_time[-1])-int(fit_time[0]))/3.6e12;vh=(int(val_time[-1])-int(val_time[0]))/3.6e12
    for c in candidates:
        fa=int(stats.trace(fit_time,fit_score[None],c['guard'])['alarm'].sum());va=int(stats.trace(val_time,val_score[None],c['guard'])['alarm'].sum());c.update(FIT_normal_alarms=fa,validation_normal_alarms=va,FIT_hours=fh,validation_hours=vh,normal_budget_per_hour=rate,eligible=fa<=int(np.floor(rate*fh)) and va<=int(np.floor(rate*vh)))
    return candidates


def operating_choice(out,kind,fit_score,val_score,fit_time,val_dataset,deadlines,recipe,config):
    rows=[];best=None;winner=None
    for c in guard_candidates(fit_time,fit_score[0],val_dataset['g']['time_ns'],val_score[0],config):
        if not c['eligible']:
            rows.append(dict(method=kind,**c,before5m='',before10m='',detected_180s='',delay_s=''));continue
        tr=stats.trace(val_dataset['g']['time_ns'],val_score,c['guard']);_,mm,_=evaluate_trace(out,kind,'NEURAL_DEVELOPMENT_SELECTION',tr,val_dataset,deadlines,recipe);m=next(r for r in mm if r['cohort']=='ALL');row=dict(method=kind,**c,before5m=m['before5m'],before10m=m['before10m'],detected_180s=m['detected_180s'],delay_s=m['capped_mean_delay_180s']);rows.append(row);key=(-int(m['before5m']),-int(m['before10m']),-int(m['detected_180s']),float(m['capped_mean_delay_180s']),int(m['normal_alarms']),-c['guard'])
        if best is None or key<best:best=key;winner=row
    if winner is None:raise ValueError('No eligible normal-budget operating point')
    return winner,best,rows



def architecture_key(event_key,checkpoint):
    # Raw guard magnitudes are comparable only within one model's score scale.
    return event_key[:-1]+(checkpoint['validation_loss'],checkpoint['parameters'],checkpoint['epoch'])


def select_neural(root,out,fit_rep,fit_cases,val_rep,val_dataset,deadlines,recipe,scaler,config,identity,device,log):
    selected={};ensembles={};grid=[];fitting={};fitted=0;reused=0;fit_normal=normal_only(fit_rep)
    for kind in ('MLP','CFC'):
        best=None;choice=None
        for profile in config['neural']['search']:
            _,record,cached=model_job(root,out,kind,profile,config['neural']['search_seed'],fit_rep,fit_cases,val_rep,val_dataset['cases'],scaler,config,identity,device,log);fitted+=int(not cached);reused+=int(cached);folder=out/'baselines/search'/kind
            for checkpoint in record['checkpoint_bank']:
                model=networks.load_model(folder/checkpoint['checkpoint'],kind,len(nav.FEATURE_NAMES),profile,device,config['neural']['dropout']);vs=networks.predict(val_rep,scaler,[model],profile,config['neural'],device);fs=networks.predict(fit_normal,scaler,[model],profile,config['neural'],device);op,key,rows=operating_choice(out,kind,fs,vs,fit_rep['time_ns'],val_dataset,deadlines,recipe,config['neural']);grid.extend(dict(**r,**profile,epoch=checkpoint['epoch'],validation_loss=checkpoint['validation_loss']) for r in rows);key=architecture_key(key,checkpoint)
                log('%s H%d W%d epoch %d: development before5m %d/%d; detected180 %d; normal alarms %d.',kind,profile['history_rows'],profile['hidden_width'],checkpoint['epoch'],op['before5m'],len(val_dataset['cases']),op['detected_180s'],op['validation_normal_alarms'])
                if best is None or key<best:best=key;choice=(profile,checkpoint,model)
        profile,checkpoint,first=choice;epoch=checkpoint['epoch'];write_json(out/'calibration'/(kind+'_ARCHITECTURE_FROZEN_BEFORE_ENSEMBLE.json'),dict(profile=profile,selected_epoch=epoch,search_seed=config['neural']['search_seed'],criterion='Development event detection within declared normal budgets; no cross-day',ensemble_architecture_reselection=False));models=[];members=[]
        for seed in config['neural']['ensemble_seeds']:
            if seed==config['neural']['search_seed']:model=first
            else:
                model,rec,cached=model_job(root,out,kind,profile,seed,fit_rep,fit_cases,None,None,scaler,config,identity,device,log,epoch);fitted+=int(not cached);reused+=int(cached)
            models.append(model);dest=out/'baselines/models'/kind/(kind+'_seed'+str(seed)+'.npz');size=networks.save_model(dest,model);members.append(dict(seed=seed,checkpoint=dest.name,sha256=sha256_file(dest),epochs=epoch,**size))
        vs,vi=networks.predict(val_rep,scaler,models,profile,config['neural'],device,True);fs,fi=networks.predict(fit_normal,scaler,models,profile,config['neural'],device,True);op,_,rows=operating_choice(out,kind,fs,vs,fit_rep['time_ns'],val_dataset,deadlines,recipe,config['neural']);write_csv(out/'calibration'/(kind+'_ENSEMBLE_NORMAL_GUARDS.csv'),rows);seed_guards=[]
        for a,b in zip(fi,vi):
            # Apply the ensemble's selected normal-only rule; no best-seed selection.
            rec=next(c for c in guard_candidates(fit_rep['time_ns'],a[0],val_dataset['g']['time_ns'],b[0],config['neural']) if c['rule']==op['rule']);seed_guards.append(rec['guard'])
        selected[kind]=dict(profile=profile,selected_epoch=epoch,persistence=1,guard=op['guard'],guard_rule=op['rule'],normal_calibration=op,seed_guards=seed_guards,members=members);ensembles[kind]=models;fitting[kind]=dict(members=members,profile=profile);write_json(out/'baselines/models'/kind/'ENSEMBLE_COMPLETE.json',selected[kind]);log('Frozen %s: H%d W%d, epoch %d, guard %s; all three seeds retained.',kind,profile['history_rows'],profile['hidden_width'],epoch,op['rule'])
    write_csv(out/'calibration/NEURAL_VALIDATION_GRID.csv',grid);write_json(out/'calibration/SELECTED_NEURAL_MODELS.json',selected);return selected,ensembles,fitting,fitted,reused


def coerce_cases(rows):
    output=[]
    for r in rows:
        a=dict(r)
        for k,v in r.items():
            if k.startswith(('before','strict_before','detected_')) or k=='pre_onset_alarm':a[k]=str(v).lower() in ('true','1')
            elif k in ('full_followup_delay_s','capped_delay_180s','added_displacement_at_alarm_m','first180s_supported_fraction'):a[k]=None if v=='' else float(v)
        output.append(a)
    return output


def run_independent(root,bundle,out,log):
    import torch
    from src.independent.io import load_cached_features
    from src.independent.report import write_events,report_tables,reference_evaluation
    config=read_config(Path(root)/'configs/experiments/independent_detectors.yaml')
    if config['version']!='STANDARD_BASELINES_V3' or config['methods']!=list(METHODS):raise ValueError('Standard V3 configuration differs')
    log('Stage 7 activity: %s. Reuse frozen classical comparisons; fit standalone MLP/CfC only.',config['activity_name']);source=independence_check(root);tests=verification(out);requested=bundle['project']['execution']['device'];device=('cuda:0' if torch.cuda.is_available() else 'cpu') if requested=='auto' else requested
    if str(device).startswith('cuda') and not torch.cuda.is_available():raise ValueError('Requested GPU unavailable')
    datasets,parents,bindings=load_inputs(root,config,log);write_json(out/'audit/INPUT_BINDINGS.json',dict(bindings=bindings,parents={k:p.record for k,p in parents.items()},reference_labels_read=False,proposed_modules_or_weights_used=False));recipe=read_config(Path(root)/'configs/attacks/existing_v1.yaml')['protocol'];deadlines={}
    for d in datasets:d['cases'],deadlines[d['role']]=as_cases(d,recipe)
    fit=next(d for d in datasets if d['role']==config['training_role']);val=next(d for d in datasets if d['role']==config['selection_role']);fr=load_cached_features(root,parents['parent'],fit,log);vr=load_cached_features(root,parents['parent'],val,log);scaler=networks.fit_scaler(fr,fit['cases'],config['neural']['minimum_supported_history_rows'],config['neural']['positive_window']);write_json(out/'calibration/NEURAL_TRAINING_SCALER.json',scaler);identity=_core_signature(root,config,scaler,parents,bindings,device);neural,models,fitting,fitted,reused=select_neural(root,out,fr,fit['cases'],vr,val,deadlines[val['role']],recipe,scaler,config,identity,device,log);classical=parents['parent'].json('calibration/SELECTED_CLASSICAL_MODELS.json','FROZEN_STATISTICAL_MODELS_UNCHANGED');chosen=dict(classical=classical,neural=neural);write_json(out/'calibration/BASELINE_CALIBRATION.json',chosen)
    frozen=out/'protocol/FROZEN_BEFORE_CROSS_DAY.json';write_json(frozen,dict(version=config['version'],config=config,training_identity=identity,calibration_sha256=sha256_file(out/'calibration/BASELINE_CALIBRATION.json'),cross_day_used_for_selection=False,development_validation_used=True,proposed_method_changed=False,neural_training_positive_window='SUPPORTED_POST_ONSET_THROUGH_180_SECONDS',role_interpretation='Development extension; cross-day was already inspected historically; no new blind test'));ledger_hash=sha256_file(frozen)
    # Previously reviewed statistical results are reused only after new neural selection is frozen.
    old_cases=parents['parent'].csv('results/PRIMARY_CASE_METRICS.csv','FROZEN_CLASSICAL_RESULTS_AFTER_SELECTION');all_cases=coerce_cases([r for r in old_cases if r['method'] in stats.METHODS]);summaries=[r for r in parents['parent'].csv('results/PRIMARY_ROLE_METRICS.csv') if r['method'] in stats.METHODS];coverage=[r for r in parents['parent'].csv('results/SUPPORT_COVERAGE.csv') if r['method'] in stats.METHODS];ops=[r for r in parents['parent'].csv('results/OPERATING_POINTS.csv') if r['base_method'] in stats.METHODS];append_csv(out/'results/OPERATING_POINTS.csv',ops)
    for filename in ('EPISODE_CLASSIFICATION.csv','BY_CONDITION.csv','DETECTION_CURVES.csv'):
        frozen_rows=parents['parent'].csv('results/'+filename,'FROZEN_CLASSICAL_AUXILIARY_RESULTS')
        frozen_rows=[r for r in frozen_rows if r['method'].split('_GUARD_X_')[0] in stats.METHODS]
        append_csv(out/('results/'+filename),frozen_rows)
    old_events=parents['parent'].csv('results/ALL_EMITTED_EVENTS.csv');old_events=[r for r in old_events if r['method'].split('_GUARD_X_')[0] in stats.METHODS];append_csv(out/'results/ALL_EMITTED_EVENTS.csv',old_events);events=len(old_events);new_runs=0
    write_json(out/'audit/CLASSICAL_REUSE.json',dict(source=parents['parent'].record['run_id'],methods=list(stats.METHODS),case_rows=len(all_cases),retrained=False,retuned=False,Direct_table_name='Single-window; current-window discrepancy threshold, no sequential accumulation'))
    for m in summaries:
        if m['cohort']=='ALL':log('REUSED %s %s: before5m %s/%s; before10m %s/%s; within180s %s/%s; normal alarms %s; FA/h %.5f.',m['role'],'Single-window' if m['method']=='DIRECT' else m['method'],m['before5m'],m['cases'],m['before10m'],m['cases'],m['detected_180s'],m['cases'],m['normal_alarms'],float(m['FA_per_hour']))
    for dataset in datasets:
        label={'DEVELOPMENT_FIT':'FIT','DEVELOPMENT_VALIDATION':'DEVELOPMENT','INSPECTED_CROSS_DAY_CHECK':'CROSS_DAY'}[dataset['role']];rep=fr if dataset['role']==fit['role'] else vr if dataset['role']==val['role'] else load_cached_features(root,parents['parent'],dataset,log);ids=np.asarray(['NORMAL']+[c['case_id'] for c in dataset['cases']])
        for method in ('MLP','CFC'):
            rec=neural[method];score,individual=networks.predict(rep,scaler,models[method],rec['profile'],config['neural'],device,True)
            for mult in config['guard_multipliers']:
                tr=stats.trace(rep['time_ns'],score,rec['guard']*mult);primary=mult==1.;name=method if primary else method+'_GUARD_X_'+str(mult);rr,mm,_=evaluate_trace(out,name,'STANDALONE_NEURAL' if primary else 'REGISTERED_GUARD_SENSITIVITY',tr,dataset,deadlines[dataset['role']],recipe,True);append_csv(out/'results/OPERATING_POINTS.csv',[dict(base_method=method,guard_multiplier=mult,**m) for m in mm]);store_trace(out,name,label,tr,ids);events+=write_events(out,name,label,tr,ids)
                if primary:
                    new_runs+=1;all_cases+=rr;summaries+=mm;m=next(m for m in mm if m['cohort']=='ALL');coverage.append(dict(role=dataset['role'],method=method,unique_normal_hours=m['normal_hours'],decision_support_fraction=float(tr['available'][0].mean()),normal_alarms=m['normal_alarms']));append_csv(out/'results/DETECTION_CURVES.csv',[dict(method=method,role=dataset['role'],**r) for r in curves(rr,recipe)]);log('%s %s: before5m %d/%d; before10m %d/%d; within180s %d/%d; normal alarms %d; FA/h %.5f.',dataset['role'],method,m['before5m'],m['cases'],m['before10m'],m['cases'],m['detected_180s'],m['cases'],m['normal_alarms'],m['FA_per_hour'])
            for seed,raw,guard in zip(config['neural']['ensemble_seeds'],individual,rec['seed_guards']):
                tr=stats.trace(rep['time_ns'],raw,guard);name=method+'_SEED_'+str(seed);rr,mm,_=evaluate_trace(out,name,'SEED_ROBUSTNESS',tr,dataset,deadlines[dataset['role']],recipe);append_csv(out/'results/ROBUSTNESS_BY_SEED_CASES.csv',rr);append_csv(out/'results/ROBUSTNESS_BY_SEED_COUNTS.csv',mm)
    if new_runs!=6 or len(all_cases)!=6*sum(len(d['cases']) for d in datasets):raise ValueError('Complete baseline population missing')
    write_csv(out/'results/PRIMARY_CASE_METRICS.csv',all_cases);write_csv(out/'results/PRIMARY_ROLE_METRICS.csv',summaries);write_csv(out/'results/SUPPORT_COVERAGE.csv',coverage);write_json(out/'audit/OPERATIONAL_INFERENCE_COMPLETED.json',dict(completed=True,primary_runs=18,new_runs=6,reused_runs=12,primary_case_records=len(all_cases),reference_values_not_used=True,protocol_sha256=ledger_hash));ref=reference_evaluation(root,out,parents,all_cases,recipe,log)
    proposed=parents['selected'].csv('tables/MAIN_INDEPENDENT_COMPARISON_COUNTS.csv','ORIGINAL_SELECTED_METHOD_WITH_180_SECOND_COUNTS');count=report_tables(out,summaries,proposed,config,chosen,fitting)
    if sha256_file(frozen)!=ledger_hash:raise ValueError('Frozen protocol changed')
    for r in source['files']:
        if sha256_file(Path(root)/r['path'])!=r['sha256']:raise ValueError('Active baseline source changed')
    bad=[m for m in sys.modules if any(m==x or m.startswith(x+'.') for x in FORBIDDEN)]
    if bad:raise ValueError('Proposed module loaded by baseline: '+str(bad))
    write_json(out/'audit/BASELINE_INDEPENDENCE.json',dict(source,runtime_proposed_modules_loaded=bad));summary=dict(version=config['version'],stage_number=7,activity_name=config['activity_name'],passed=True,tests=tests,methods=list(METHODS),primary_method_role_runs=18,newly_replayed_runs=6,reused_statistical_runs=12,primary_case_records=len(all_cases),operating_point_runs=126,new_neural_models_fitted=fitted,own_models_reused=reused,deployed_neural_members=6,emitted_primary_and_operating_events=events,comparison_table_rows=count,reference_evaluation=ref,proposed_method_changed=False,UrbanNav_rerun=False,cross_day_used_for_selection=False,development_validation_used_for_selection=True,blind_test_claim=False,scientific_scope=config['scientific_scope'],parent_artifact={k:v for k,v in parents['parent'].record.items() if k!='used_artifacts'},next_stage_started=False);write_json(out/'audit/COMPETITIVE_BASELINE_SUMMARY.json',summary);write_json(out/'audit/FINAL_INPUT_BINDINGS.json',{k:p.record for k,p in parents.items()});log('Standard V3 baseline comparison completed; original method and frozen statistical results preserved.');return summary
