"""Normal-only calibration and causal r=2 replay. No attack/onset inputs."""
from pathlib import Path
import hashlib
import json
import numpy as np
from core import context, pme, short_physics, readouts
from core.gsd_state import QBAState
from core.normal_transform import fit_normal_transform

def need(ok, message):
    if not bool(ok):
        raise ValueError(message)

def load_npz(path):
    with np.load(path, allow_pickle=False) as a:
        return {k:a[k] for k in a.files}

def save_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def adapt_factors(f, covariance):
    """Lossless field adapter; corrected beta and rotation are not recomputed."""
    t=f['time_ns'];n=len(t);h=f['duration_s']
    need(t.dtype==np.int64 and np.all(np.diff(t)>0),'Invalid factor clock')
    need(np.array_equal(f['start_ns'][1:],t[:-1]),'Nonconsecutive factor anchors')
    good=f['valid'].astype(bool)
    need(np.all(f['latest_used_sample_ns'][good]<=t[good]),'Future IMU measurement used')
    need(np.all(f['latest_used_available_ns'][good]<=t[good]),'Future IMU availability used')
    return dict(time_ns=t.copy(),anchor_index=np.maximum(np.arange(n)-1,0),
        actual_duration_s=h.copy(),beta_corrected_mps=f['beta_corrected_mps'].copy(),
        delta_R=f['delta_rotation'].copy(),available=good,
        uncertainty_region_shape_m2ps2=h[:,None,None]**2*np.asarray(covariance)[None])

def context_fit_mask(f, X_support, reference_time, speed, reference_valid, bounds):
    t=f['time_ns'];ii=np.searchsorted(reference_time,t);jj=np.minimum(ii,len(reference_time)-1)
    exact=(ii<len(reference_time))&(reference_time[jj]==t)
    y=speed[jj]
    earliest=np.maximum(np.arange(len(t))-29,0)
    mask=(X_support & exact & reference_valid[jj] & np.isfinite(y) &
          (f['start_ns'][earliest]>=bounds['fit_start_ns']) &
          (t<=bounds['fit_end_ns']) & ((y<.15)|(y>1.)))
    return mask,y

def empirical_force_covariance(targets, force_bias):
    h=targets['duration_s'];fit=targets['is_fit'].astype(bool)
    r=(targets['beta_raw_mps']-np.einsum('nij,j->ni',targets['force_correction_jacobian_s'],force_bias)
       -targets['beta_reference_mps'])/h[:,None]
    r=r[fit]
    need(len(r)>=30 and np.isfinite(r).all(),'Insufficient normal force residuals')
    return r.T@r/len(r)

def long_representation(g, c, floors):
    geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    need(len(geom)>0,'No supported PME geometry; do not invent a fallback')
    raw=pme.score_positions(g['position_EN_m'],g['time_ns'],geom,floors)
    runtime,lt=pme.scheduled(raw,geom,g['time_ns']);runtime['time_ns']=lt
    return runtime,geom

def fit_floors(g,c,bounds):
    geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    mask=np.array([(int(g['time_ns'][w['a']])>=bounds['fit_start_ns'] and
                    int(g['time_ns'][w['k']])<=bounds['fit_end_ns']) for w in geom])
    geom_fit=[w for w,m in zip(geom,mask) if m]
    need(len(geom_fit)>=30,'Insufficient normal fitting geometry')
    x=pme.bank_error(g['position_EN_m'],g['time_ns'],geom_fit)[0]
    bins=np.array([w['motion_bin'] for w in geom_fit])
    need(np.isfinite(x).all(),'Nonfinite fitting residual scale')
    overall=max(float(np.median(x)),1e-8)
    floors=[];counts=[]
    for b in range(3):
        v=x[bins==b];counts.append(len(v))
        floors.append(overall if len(v)<30 else max(float(np.median(v)),1e-8))
    return dict(overall=overall,by_motion_bin=floors,minimum_per_bin=30,
        training_windows=len(x),training_windows_by_bin=counts,
        fallback='global normal fitting median when bin count is below 30'),geom

def persistence(t,s,count=2):
    need(isinstance(count,int) and count>0,'Invalid persistence')
    out=np.full_like(s,np.nan)
    for k in range(count-1,len(t)):
        if count>1 and np.any(np.diff(t[k-count+1:k+1])>1500000000):continue
        v=s[:,k-count+1:k+1];ok=np.isfinite(v).all(axis=1)
        out[ok,k]=np.min(v[ok],axis=1)
    return out

def normal_guard(v,ok):
    x=np.asarray(v)[np.asarray(ok,bool)&np.isfinite(v)]
    need(len(x)>=30,'Insufficient normal fitting readout values')
    peak=max(0.,float(x.max()))
    return peak+max(1e-8,1e-7*peak)

def normal_envelope(inp,params):
    t=inp['time_ns'];n=len(t);state=QBAState(n,params,np.inf)
    env=np.full(n,np.nan);indices=np.arange(n)
    for k,tt in enumerate((t-t[0])/1e9):
        state.clear(indices==k);state.last[k]=np.nan
        s,_,_=state.update(tt,np.full(n,inp['z'][0,k]),
            (indices<=k)&inp['available'][0,k],np.full(n,inp['quality'][0,k]))
        v=s[:k+1][np.isfinite(s[:k+1])]
        if len(v):env[k]=v.max()
    return env

def fit_references(g,f,c,bounds,models,source_model):
    floors,geometry=fit_floors(g,c,bounds)
    raw=pme.score_positions(g['position_EN_m'],g['time_ns'],geometry,floors)
    runtime,lt=pme.scheduled(raw,geometry,g['time_ns']);runtime['time_ns']=lt
    eligible=np.array([(int(g['time_ns'][w['a']])>=bounds['fit_start_ns'] and
         int(g['time_ns'][w['k']])<=bounds['fit_end_ns']) for w in geometry])
    mask=np.zeros(len(lt),bool);slots=np.searchsorted(lt,g['time_ns'][[w['k'] for w in geometry]])
    mask[slots]=eligible
    transform=fit_normal_transform(runtime['heading_first_protected'][0],runtime['motion_bin'][0],
        mask,runtime['persistent_gain_min_eigenvalue'][0],runtime['remaining_rms'][0])
    inp,long_positive=readouts.predict_long(models['long'],runtime,transform)
    x,ok=short_physics.features(g,f,c,g['position_EN_m'][None])
    short_positive=readouts.predict_short(models['short'],x,ok)
    lm=(lt>=bounds['fit_start_ns']+120000000000)&(lt<=bounds['fit_end_ns'])
    sm=(g['time_ns']>=bounds['fit_start_ns']+30000000000)&(g['time_ns']<=bounds['fit_end_ns'])
    fit_inp={k:v[lm] if k=='time_ns' else v[:,lm] for k,v in inp.items()}
    lg=normal_guard(long_positive[:,lm],fit_inp['available'])
    sg=normal_guard(short_positive[:,sm],np.isfinite(short_positive[:,sm]))
    env=normal_envelope(fit_inp,source_model['accumulation']);valid=np.isfinite(env)
    need(valid.sum()>=30,'Insufficient normal fitting accumulation support')
    peak=max(0.,float(env[valid].max()));H=peak+max(1e-10,1e-9*peak)
    bins=runtime['motion_bin'][:,lm];moving=valid&(bins[0]==0)
    mp=max(0.,float(env[moving].max())) if moving.sum()>=30 else peak
    Hmov=min(H,mp+max(1e-10,1e-9*mp))
    st=g['time_ns'][sm];persist=persistence(st,short_positive[:,sm]/sg,2)
    ix=np.searchsorted(st,fit_inp['time_ns'])
    need(np.all(ix<len(st)) and np.array_equal(st[ix],fit_inp['time_ns']),'Fitting clocks differ')
    p=persist[0,ix];paired=fit_inp['available'][0]&(bins[0]==0)&np.isfinite(p)
    values=p[paired] if paired.sum()>=30 else p[np.isfinite(p)]
    need(len(values)>0,'No normal paired short support')
    cutoff=float(np.quantile(values,.9));need(0<cutoff<1,'Invalid normal support cutoff')
    model=dict(scale_floors=floors,normal_transform=transform,long_guard=lg,short_guard=sg,
        global_guard=H,moving_guard=Hmov,support_cutoff=cutoff,
        accumulation=dict(source_model['accumulation']),persistence_rows=2,
        context_low_motion_cutoff=.95,waiting_s=60.,shared_report_s=60.)
    audit=dict(normal_transform_rows=transform['fitting_rows'],long_guard_rows=int(np.isfinite(long_positive[:,lm]).sum()),
        short_guard_rows=int(np.isfinite(short_positive[:,sm]).sum()),
        accumulation_rows=int(valid.sum()),moving_rows=int(moving.sum()),paired_rows=len(values),
        support_quantile=.9,fitting_start_ns=bounds['fit_start_ns'],fitting_end_ns=bounds['fit_end_ns'],
        deep_used=False,attack_used=False,attack_trained_readout_weights_changed=False,
        future_false_alarm_guarantee=False)
    return model,audit

def path_candidates(t,s):
    alarm=np.zeros(s.shape,bool);until=np.full(len(s),-np.inf)
    for k,tt in enumerate((t-t[0])/1e9):
        a=np.isfinite(s[:,k])&(s[:,k]>1.)&(tt>=until)
        alarm[:,k]=a;until[a]=tt+60.
    return alarm

def replay(inp,bins,short_time,long_positive,short_positive,model):
    lt=inp['time_ns'];ix=np.searchsorted(short_time,lt)
    need(np.all(ix<len(short_time)) and np.array_equal(short_time[ix],lt),'Corroboration clock mismatch')
    ln=long_positive/model['long_guard'];sn=short_positive/model['short_guard']
    p=persistence(short_time,sn,2)
    permit=(bins==0)&np.isfinite(p[:,ix])&(p[:,ix]>model['support_cutoff'])
    guards=np.where(permit,model['moving_guard'],model['global_guard'])
    state=QBAState(len(ln),model['accumulation'],np.inf);until=np.full(len(ln),-np.inf)
    lc=np.zeros(ln.shape,bool);lo=np.zeros(ln.shape,bool);score=np.full(ln.shape,np.nan)
    for k,tt in enumerate((lt-lt[0])/1e9):
        state.until[:]=until
        s,_,ready=state.update(tt,inp['z'][:,k],inp['available'][:,k],inp['quality'][:,k])
        value=(s/guards[:,k])*np.maximum(1.,ln[:,k]);a=ready&(value>1.)
        lc[:,k]=a;lo[:,k]=np.isfinite(value);score[:,k]=value
        until[a]=tt+60.;state.clear(a)
    sc=path_candidates(short_time,p);t=np.union1d(short_time,lt)
    si=np.searchsorted(t,short_time);li=np.searchsorted(t,lt)
    candidate=np.zeros((len(ln),len(t)),bool);available=np.zeros_like(candidate)
    candidate[:,si]=sc;candidate[:,li]|=lc
    available[:,si]=np.isfinite(p);available[:,li]|=lo
    alarm=np.zeros_like(candidate);until=np.full(len(ln),-np.inf)
    for k,tt in enumerate((t-t[0])/1e9):
        a=candidate[:,k]&(tt>=until);alarm[:,k]=a;until[a]=tt+60.
    return dict(time_ns=t,alarm=alarm,available=available,long_time_ns=lt,
        long_candidate=lc,long_available=lo,long_decision_score=score,
        short_persistent=p,long_guard=guards,corroboration=permit)

def run_normal(g,f,forest,models,model):
    c=context.motion_context(f,forest)
    runtime,geom=long_representation(g,c,model['scale_floors'])
    inp,lp=readouts.predict_long(models['long'],runtime,model['normal_transform'])
    x,ok=short_physics.features(g,f,c,g['position_EN_m'][None])
    sp=readouts.predict_short(models['short'],x,ok)
    decisions=replay(inp,runtime['motion_bin'],g['time_ns'],lp,sp,model)
    return c,runtime,lp,sp,ok,decisions
