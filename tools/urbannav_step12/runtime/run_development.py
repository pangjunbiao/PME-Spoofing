"""Chronological Medium-only development of the Step-07 proposed detector.

No Deep file is numerically loaded. All four candidates are retained. Original
Step-07 baselines are untouched. A failed development screen stops the pipeline.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key,'1')
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'third_party'),str(HERE/'proposed')]
import argparse
import copy
import hashlib
import json
import math
import shutil
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from datetime import datetime,timezone
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import ExtraTreesClassifier
from core import context,pme,short_physics,readouts
import transfer as proposed
from build_attacks import eligible_onsets,select_onsets,inject_positions,deadline_ns
from target_training import example_population
from run_step07 import choose,verify,sha,js,need,load

NS=1000000000
SEEDS=(17,29,43)


def subset(a,mask):
    return {k:v[mask] for k,v in a.items()}


def export_forest(model):
    if not np.array_equal(model.classes_,[0,1]):raise ValueError('Both motion classes are required')
    size=max(e.tree_.node_count for e in model.estimators_);n=len(model.estimators_)
    out={k:np.full((n,size),-1,np.int32) for k in ('left','right','feature')}
    out['threshold']=np.zeros((n,size));out['probability']=np.zeros((n,size));out['max_depth']=np.array(8,np.int64)
    for i,est in enumerate(model.estimators_):
        tr=est.tree_;m=tr.node_count
        out['left'][i,:m]=tr.children_left;out['right'][i,:m]=tr.children_right
        out['feature'][i,:m]=tr.feature;out['threshold'][i,:m]=tr.threshold
        value=tr.value[:,0];out['probability'][i,:m]=value[:,1]/value.sum(1)
    return out


def fit_sensor(step2,step4,bounds,run):
    """Refit every supervised sensor preparation quantity before development."""
    target=load(step2/'offline_only/medium_force_targets.npz')
    use=(target['start_ns']>=bounds['fit_start_ns'])&(target['end_ns']<=bounds['fit_end_ns'])
    dt=target['duration_s'][use]
    X=(target['force_correction_jacobian_s'][use]/dt[:,None,None]).reshape(-1,3)
    y=((target['beta_raw_mps'][use]-target['beta_reference_mps'][use])/dt[:,None]).reshape(-1)
    need(len(dt)>=100 and np.linalg.matrix_rank(X)==3,'Insufficient fitting-only force targets')
    bf=np.linalg.solve(X.T@X+1e-6*np.eye(3),X.T@y)
    residual=(target['beta_raw_mps'][use]-target['force_correction_jacobian_s'][use]@bf-target['beta_reference_mps'][use])/dt[:,None]
    covariance=residual.T@residual/len(residual)
    g=load(step2/'prepared/Medium-Urban-1/operational/gnss.npz')
    quality=pd.read_csv(step2/'offline_only/medium_quality_fit_and_check.csv',dtype={'time_ns':'int64'})
    q=quality[(quality.time_ns>=bounds['fit_start_ns'])&(quality.time_ns<=bounds['fit_end_ns'])]
    e=q[['residual_east_m','residual_north_m']].to_numpy();kappa=float(np.sqrt(np.mean(np.sum(e*e,axis=1)/q.hdop.to_numpy()**2)))
    g['position_scale_m']=np.maximum(.02,kappa*g['hdop'])
    raw=load(step2/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz')
    raw['beta_corrected_mps']=raw['beta_raw_mps']-raw['force_correction_jacobian_s']@bf
    factors=proposed.adapt_factors(raw,covariance)
    features,supported=context.features(factors)
    saved=load(step4/'source_snapshot/assets/medium_context_training_inputs.npz')
    ix=np.searchsorted(factors['time_ns'],saved['time_ns'])
    m=(saved['time_ns']>=bounds['fit_start_ns'])&(saved['time_ns']<=bounds['fit_end_ns'])
    m &= supported[ix]
    earliest=np.maximum(ix-29,0)
    m &= raw['start_ns'][earliest]>=bounds['fit_start_ns']
    tx=features[ix[m]];ty=saved['label_low_motion'][m].astype(int)
    need(len(ty)>=100 and len(np.unique(ty))==2,'Insufficient fitting-only motion classes')
    forest=ExtraTreesClassifier(n_estimators=200,max_depth=8,min_samples_leaf=8,
        class_weight='balanced',random_state=712,n_jobs=1).fit(tx,ty)
    exported=export_forest(forest)
    np.testing.assert_allclose(context.predict_forest(tx,exported),forest.predict_proba(tx)[:,1],rtol=1e-12,atol=1e-12)
    dest=run/'calibration';dest.mkdir()
    np.savez_compressed(dest/'context.npz',**exported)
    js(dest/'SENSOR_FIT.json',dict(force_correction_mps2=bf.tolist(),force_covariance=covariance.tolist(),
        force_fit_intervals=len(dt),hdop_multiplier=kappa,quality_fit_rows=len(q),context_rows=len(ty),
        context_low_motion_rows=int(ty.sum()),bounds=bounds,
        future_development_targets_used=False,Deep_used=False,forest_export_verified=True))
    return g,raw,factors,exported


def cases_for(g,raw,bounds,role):
    recipe=json.loads((HERE/'texcup_source_recipe.json').read_text())['protocol']
    q=eligible_onsets(g,raw,dict(minimum_supported_prehistory_s=120.,maximum_gnss_factor_interval_s=2.5),205.)
    if role=='FIT':
        q=q[(q.time_ns>=bounds['fit_start_ns'])&(q.time_ns<=bounds['fit_end_ns']-205*NS)]
    else:
        q=q[(q.time_ns>=bounds['development_start_ns']+120*NS)&(q.time_ns<=bounds['development_end_ns']-205*NS)]
    selected=select_onsets(q.reset_index(drop=True),8)
    positions=[g['position_EN_m']];cases=[]
    for onset in selected.to_dict('records'):
        on=int(onset['time_ns'])
        for family in recipe['families']:
            for rate in recipe['plateau_rates_mps']:
                for direction,vector in recipe['directions_EN'].items():
                    attacked,_,_=inject_positions(g,on,family,rate,vector,recipe)
                    d5,_=deadline_ns(on,5.,family,rate,recipe);d10,_=deadline_ns(on,10.,family,rate,recipe)
                    cases.append(dict(case_id='%s_%06d'%(role,len(cases)+1),onset_group_id=int(onset['onset_group_index']),
                        recording='Medium-Urban-1',protocol_onset_ns=on,deadline5m_ns=d5,deadline10m_ns=d10,
                        family=family,rate_mps=rate,direction=direction))
                    positions.append(attacked['position_EN_m'])
    need(len(cases)==384,'Changed development case population')
    return cases,np.stack(positions),selected


def representations(g,f,c,positions,floors,transform):
    geometry=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    runtime_parts={};hist=[];support=[];sx=[];so=[];inp_parts={}
    for start in range(0,len(positions),32):
        raw=pme.score_positions(positions[start:start+32],g['time_ns'],geometry,floors)
        rt,lt=pme.scheduled(raw,geometry,g['time_ns']);rt['time_ns']=lt
        inp=readouts.pack_inputs(rt,transform,'heading_first_protected',True)
        readouts.expose_quality_factors(inp,rt,transform);x,ok=readouts.windows(inp)
        short,short_ok=short_physics.features(g,f,c,positions[start:start+32])
        hist.append(x);support.append(ok);sx.append(short);so.append(short_ok)
        for k,v in rt.items():
            if k!='time_ns':runtime_parts.setdefault(k,[]).append(v)
        for k,v in inp.items():
            if k!='time_ns':inp_parts.setdefault(k,[]).append(v)
    runtime={k:np.concatenate(v) for k,v in runtime_parts.items()};runtime['time_ns']=lt
    inputs={k:np.concatenate(v) for k,v in inp_parts.items()};inputs['time_ns']=lt
    return np.concatenate(hist),np.concatenate(support),np.concatenate(sx),np.concatenate(so),runtime,inputs


class Model(nn.Module):
    def __init__(self,lane,width):
        super().__init__();dim=91 if lane=='long' else 169
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(dim,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        if lane=='short':
            for layer in self.network:
                if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,0.,layer.in_features**-.5);nn.init.zeros_(layer.bias)
    def forward(self,x):return self.network(x).squeeze(-1)


def fit_network(lane,width,seed,cache,dest):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);data=load(cache/(lane.upper()+'_EXAMPLES.npz'))
    model=Model(lane,width);epochs=20 if lane=='long' else 8;batch=128 if lane=='long' else 256
    opt=torch.optim.AdamW(model.parameters(),lr=.003 if lane=='long' else .001,weight_decay=.0001 if lane=='long' else .001)
    steps=max(8,int(math.ceil(len(data['y'])/batch)));history=[]
    for epoch in range(1,epochs+1):
        losses=[]
        for _ in range(steps):
            ix=rng.choice(len(data['y']),batch,replace=True,p=data['p'])
            xx=torch.from_numpy(np.ascontiguousarray(data['x'][ix]));yy=torch.from_numpy(data['y'][ix])
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(xx),yy)
            need(torch.isfinite(loss),'Nonfinite development training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses))))
    model.double().eval();layers=[model.network[i] for i in (1,3,5)];arrays={}
    for i,layer in enumerate(layers,1):arrays['W%d'%i]=layer.weight.detach().numpy().T.copy();arrays['b%d'%i]=layer.bias.detach().numpy().copy()
    stem='%s_w%d_seed%d'%(lane,width,seed);np.savez_compressed(dest/(stem+'.npz'),**arrays)
    probe=data['x'][:23].astype(float)
    with torch.no_grad():expected=np.logaddexp(0.,model(torch.from_numpy(probe)).numpy())
    np.testing.assert_allclose(readouts.predict([arrays],probe[None])[0],expected,rtol=1e-12,atol=1e-12)
    pd.DataFrame(history).to_csv(dest/(stem+'_LOSS.csv'),index=False)
    js(dest/(stem+'_TRAINING.json'),dict(lane=lane,width=width,seed=seed,epochs=epochs,examples=len(data['y']),
        fit_recording='Medium-Urban-1',fit_endpoint_ns=json.loads((cache/'bounds.json').read_text())['fit_end_ns'],
        development_used=False,Deep_used=False,all_epochs_fixed=True,numpy_export_checked=True))
    print('Fitted %s width %d seed %d, last loss %.6f'%(lane,width,seed,history[-1]['loss']),flush=True)


def worker(seed,cache,dest):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    for lane,width in [('long',4),('long',16),('short',16)]:fit_network(lane,width,seed,Path(cache),Path(dest))
    return seed


def evaluate(decisions,cases,bounds):
    t=decisions['time_ns'];alarms=decisions['alarm'];start=bounds['development_start_ns'];end=bounds['development_end_ns']
    normal=(t>=start)&(t<=end);hours=(end-start)/3.6e12;na=int(alarms[0,normal].sum())
    counts=np.zeros(3,int);delays=[];details=[]
    for i,c in enumerate(cases,1):
        on=c['protocol_onset_ns'];pre=t<=on
        need(np.array_equal(alarms[i,pre],alarms[0,pre]),'Changed pre-onset decisions')
        reported=t[alarms[i]&(t>on)&(t<=end)];first=int(reported[0]) if len(reported) else None
        delay=(first-on)/1e9 if first is not None else 180.
        b5=first is not None and first<c['deadline5m_ns'];b10=first is not None and first<c['deadline10m_ns']
        b180=first is not None and delay<=180.
        counts+=np.array([b5,b10,b180]);delays.append(min(delay,180.))
        details.append(dict(case_id=c['case_id'],onset_group_id=c['onset_group_id'],before5m=b5,before10m=b10,
            within180s=b180,capped_delay_s=min(delay,180.),first_alarm_ns=first))
    return dict(before5m=int(counts[0]),before10m=int(counts[1]),within180s=int(counts[2]),normal_alarms=na,
        FA_per_hour=na/hours,normal_exposure_h=hours,capped_delay_s=float(np.mean(delays)),
        permitted_normal_reports=int(np.floor(5*hours)),eligible=na<=int(np.floor(5*hours))),details


def ordering(r):
    return (r['before5m'],r['before10m'],r['within180s'],-r['capped_delay_s'])


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root');ap.add_argument('--output-root')
    for k in (1,2,4):ap.add_argument('--step%02d-dir'%k)
    args=ap.parse_args();root=Path(args.project_root).resolve() if args.project_root else Path.cwd().resolve()
    if not args.project_root and not (root/'outputs').is_dir():
        for parent in HERE.parents:
            if (parent/'outputs').is_dir():root=parent;break
    output=Path(args.output_root).resolve() if args.output_root else root/'outputs'
    try:output.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must not be written into raw inputs')
    rid='URBANNAV_STEP09_DEV_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=output/rid;run.mkdir(parents=True);(run/'review').mkdir()
    errors=[];rows=[];inputs={};selection={};status='BLOCKED_REQUIRES_REVIEW'
    try:
        torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
        dirs={k:choose(root,k,getattr(args,'step%02d_dir'%k)) for k in (1,2,4)}
        for k,d in dirs.items():inputs[str(k)]=dict(directory=str(d),files_verified=verify(d,k==1),manifest_sha256=sha(d/'review/package_manifest.json'))
        print('Verified source stages 01,02,04; no Deep arrays loaded',flush=True)
        shutil.copytree(HERE,run/'source_snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        old=json.loads((dirs[2]/'calibration/medium_temporal_split.json').read_text());start=old['common_start_ns']
        bounds=dict(fit_start_ns=start+10*NS,fit_end_ns=start+350*NS,
            development_start_ns=start+410*NS,development_end_ns=old['common_end_ns']-10*NS,purge_s=60)
        js(run/'BOUNDS.json',bounds)
        g,raw,f,forest=fit_sensor(dirs[2],dirs[4],bounds,run)
        train_mask=g['time_ns']<=bounds['fit_end_ns'];gt=subset(g,train_mask);ft=subset(f,train_mask);rt=subset(raw,train_mask)
        ct=context.motion_context(ft,forest)
        print('Fitting-only IMU context ready rows:',int(ct['ready'].sum()),flush=True)
        source={lane:[load(HERE/('proposed/%s_seed%d.npz'%(lane,s))) for s in SEEDS] for lane in ('long','short')}
        initial,audit=proposed.fit_references(gt,ft,ct,bounds,source,dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5)))
        js(run/'calibration/INITIAL_REFERENCES.json',initial);js(run/'review/INITIAL_REFERENCE_AUDIT.json',audit)
        cases,pos,onsets=cases_for(gt,rt,bounds,'FIT');onsets.to_csv(run/'review/FIT_ONSETS.csv',index=False)
        hist,ok,sx,so,runtime,inp=representations(gt,ft,ct,pos,initial['scale_floors'],initial['normal_transform'])
        le,la=example_population(hist,ok,runtime['time_ns'],cases,bounds)
        sh=np.lib.stride_tricks.sliding_window_view(np.pad(sx,((0,0),(12,0),(0,0))),13,axis=1).transpose(0,1,3,2)
        se,sa=example_population(sh,so,gt['time_ns'],cases,bounds)
        cache=run/'training_cache';cache.mkdir();js(cache/'bounds.json',bounds);js(cache/'cases.json',cases)
        js(cache/'POPULATION.json',dict(long=la,short=sa,fitting_endpoint_ns=bounds['fit_end_ns'],future_development_used=False))
        np.savez_compressed(cache/'LONG_EXAMPLES.npz',**le);np.savez_compressed(cache/'SHORT_EXAMPLES.npz',**se)
        learned=run/'learned';learned.mkdir()
        with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
            tasks=[pool.submit(worker,s,str(cache.resolve()),str(learned.resolve())) for s in SEEDS]
            for task in as_completed(tasks):print('Completed development seed',task.result(),flush=True)
        short=[load(learned/('short_w16_seed%d.npz'%s)) for s in SEEDS]
        all_models={};reference_hashes={}
        for width in (4,16):
            long=[load(learned/('long_w%d_seed%d.npz'%(width,s))) for s in SEEDS]
            for tau in (30.,60.):
                model,fit_audit=proposed.fit_references(gt,ft,ct,bounds,dict(long=long,short=short),dict(accumulation=dict(tau_s=tau,kappa=.25,eta=.5)))
                key='w%d_tau%d'%(width,tau);js(run/('calibration/'+key+'.json'),model)
                reference_hashes[key]=sha(run/('calibration/'+key+'.json'));all_models[key]=(width,tau,model,long)
        js(run/'calibration/DEVELOPMENT_FIT_LOCK.json',dict(reference_hashes=reference_hashes,
            neural_hashes={p.name:sha(p) for p in learned.glob('*.npz')},bounds=bounds,
            locked_before_development_attack_scoring=True,Deep_used=False))
        print('All four candidates locked before later-block scoring',flush=True)
        c=context.motion_context(f,forest);dev_cases,dev_pos,onsets=cases_for(g,raw,bounds,'DEV')
        onsets.to_csv(run/'review/DEVELOPMENT_ONSETS.csv',index=False);js(run/'review/DEVELOPMENT_CASES.json',dev_cases)
        # All candidates share the same physical features/normal transform.
        hist,ok,sx,so,runtime,inp=representations(g,f,c,dev_pos,initial['scale_floors'],initial['normal_transform'])
        sp=readouts.predict_short(short,sx,so);lp={}
        for key,(width,tau,model,long) in all_models.items():
            if width not in lp:lp[width]=readouts.predict(long,hist);lp[width][~ok]=np.nan
            decision=proposed.replay(inp,runtime['motion_bin'],g['time_ns'],lp[width],sp,model)
            result,detail=evaluate(decision,dev_cases,bounds);result.update(candidate=key,width=width,tau_s=tau)
            rows.append(result);pd.DataFrame(detail).to_csv(run/('review/'+key+'_CASES.csv'),index=False)
            np.savez_compressed(run/('review/'+key+'_DECISIONS.npz'),time_ns=decision['time_ns'],
                alarm=decision['alarm'],available=decision['available'])
            print(key,result,flush=True)
        reference=next(r for r in rows if r['candidate']=='w4_tau30');eligible=[r for r in rows if r['eligible']]
        best=max(eligible,key=lambda r:ordering(r)+(-r['width'],-r['tau_s'])) if eligible else None
        accept=best is not None and best['candidate']!='w4_tau30' and (not reference['eligible'] or ordering(best)>ordering(reference))
        selection=dict(accepted_new_candidate=accept,selected=best,reference=reference,
            action='REFIT_SELECTED_CANDIDATE_ON_FULL_MEDIUM_BEFORE_ONE_EXPLORATORY_DEEP_REPLAY' if accept else 'RETAIN_STEP07; NO_NEW_DEEP_REPLAY',
            reason='Non-reference candidate passed the registered development criterion' if accept else 'No admissible non-reference improvement under the registered development screen',
            Deep_used=False,baseline_changed=False)
        pd.DataFrame(rows).to_csv(run/'DEVELOPMENT_RESULTS.csv',index=False);js(run/'SELECTION.json',selection)
        for key,h in reference_hashes.items():need(sha(run/('calibration/'+key+'.json'))==h,'Model changed during development scoring')
        status='COMPLETED_REQUIRES_REVIEW'
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
    finally:
        js(run/'review/ERRORS.json',errors)
        js(run/'run_manifest.json',dict(run_id=rid,status=status,inputs=inputs,Deep_arrays_read=False,
            baseline_changed=False,development_completed=bool(rows),selection=selection,python=sys.version))
        report=['# Step-07 chronological development','', 'Status: '+status,'',
            'No baseline was weakened and no Deep sensor/attack array was numerically read. All candidates and failures are retained.']
        if rows:report+=['',pd.DataFrame(rows).to_string(index=False),'',selection['action'],'',selection['reason']]
        report+=['','The full source sensor calibration, context forest and normal references were refitted within the fitting block. Monitoring carries causal IMU context; later development uses one drive with correlated synthetic variants, not independent driving trials.','',
            'A new dataset should be chosen for compatible sensors and a declared independent evaluation protocol, not for whether the proposed method wins. Original Step-07 external results remain unchanged.']
        (run/'review/REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        files=[dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(run.rglob('*')) if p.is_file()]
        js(run/'review/package_manifest.json',dict(files=files,all_outputs=True))
        archive=run/'review'/(rid+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p!=archive:z.write(p,p.relative_to(run).as_posix())
        print('STATUS:',status);print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',run)
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
