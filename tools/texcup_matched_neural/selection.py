"""Original standalone development selection, with early-positive config.
Extracted functions retain the accepted grid, training and event priorities.
Only imports and exact-signature resume discovery are adapted to this folder.
"""
import json, shutil
from pathlib import Path
import numpy as np
from .reference import navigation as nav, statistics as stats, networks
from .common import canonical_hash, write_json, write_csv, sha256_file
from .evaluation import evaluate_trace

def normal_only(rep):
    return dict(time_ns=rep['time_ns'],features=rep['features'][:1],available=rep['available'][:1],history_supported=rep['history_supported'][:1],groups={k:{n:v[:1] for n,v in obj.items()} for k,obj in rep.get('groups',{}).items()})

def model_job(root,out,kind,profile,seed,fit_rep,fit_cases,val_rep,val_cases,scaler,config,identity,device,log,fixed_epochs=None):
    folder=out/'baselines'/('search' if fixed_epochs is None else 'models')/kind;folder.mkdir(parents=True,exist_ok=True);stem='H%d_W%d_seed%d'%(profile['history_rows'],profile['hidden_width'],seed);path=folder/(stem+'.npz');record_path=folder/(stem+'_COMPLETE.json');signature=canonical_hash(dict(base=identity,kind=kind,profile=profile,seed=seed,fixed_epochs=fixed_epochs));relative=record_path.relative_to(out).as_posix()
    for old in sorted((Path(root)/'outputs').glob('TEXCUP_MATCHED_NEURAL_R2_*/'+relative),reverse=True):
        if old==record_path:continue
        try:
            rec=json.loads(old.read_text(encoding='utf-8'))
            if rec['signature']!=signature or rec['version']!=config['version']:continue
            if not rec['files'] or any(sha256_file(old.parent/r['name'])!=r['sha256'] for r in rec['files']):continue
            for r in rec['files']:shutil.copyfile(old.parent/r['name'],folder/r['name'])
            model=networks.load_model(path,kind,len(nav.FEATURE_NAMES),profile,device,config['neural']['dropout']);write_json(record_path,rec);log('Reused exact-signature early-positive %s %s.',kind,stem);return model,rec['fit_record'],True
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
