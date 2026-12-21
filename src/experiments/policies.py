"""Normal-FIT calibration and operational GSD controls. No labels at inference."""
import numpy as np
from src.detection.gsd import QBAState
from src.baselines.neural import threshold_rule
PARAMS=dict(tau_s=30.,kappa=.25,eta=.5)
def persistence(t,s,count=3):
    out=np.full_like(s,np.nan)
    for k in range(count-1,len(t)):
        if count>1 and np.any(np.diff(t[k-count+1:k+1])>1500000000):continue
        v=s[:,k-count+1:k+1];ok=np.isfinite(v).all(axis=1);out[ok,k]=np.min(v[ok],axis=1)
    return out

def guard(v,ok):
    x=np.asarray(v)[np.asarray(ok,bool)&np.isfinite(v)]
    if len(x)<30:raise ValueError('Insufficient supported normal-FIT guard calibration')
    peak=max(0.,float(x.max()));return peak+max(1e-8,1e-7*peak)

def envelope(inp,params):
    t=inp['time_ns'];n=len(t);state=QBAState(n,params,np.inf);env=np.full(n,np.nan)
    for k,tt in enumerate((t-t[0])/1e9):
        state.clear(np.arange(n)==k);state.last[k]=np.nan
        s,_,_=state.update(tt,np.full(n,inp['z'][0,k]),(np.arange(n)<=k)&inp['available'][0,k],np.full(n,inp['quality'][0,k]))
        v=s[:k+1][np.isfinite(s[:k+1])]
        if len(v):env[k]=v.max()
    return env

def calibration(inp,bins,st,short):
    ix=np.searchsorted(st,inp['time_ns'])
    if not np.array_equal(st[ix],inp['time_ns']):raise ValueError('Calibration clock mismatch')
    result={}
    for label,eta in [('default',.5),('no_quality',1.)]:
        e=envelope(inp,dict(PARAMS,eta=eta));valid=np.isfinite(e);peak=max(0.,float(e[valid].max()));h=peak+max(1e-10,1e-9*peak)
        m=valid&(bins[0]==0);v=e[m];mp=max(0.,float(v.max())) if len(v)>=30 else peak
        result[label]=dict(global_guard=h,moving_guard=min(h,mp+max(1e-10,1e-9*mp)),normal_rows=int(valid.sum()),moving_rows=int(m.sum()),future_FA_guarantee=False)
    for count in (1,3):
        p=persistence(st,short,count)[0,ix];m=inp['available'][0]&(bins[0]==0)&np.isfinite(p);v=p[m]
        if len(v)<30:v=p[np.isfinite(p)]
        if not len(v):raise ValueError('No paired normal short scores')
        q=float(np.quantile(v,.9))
        if not 0<q<1:raise ValueError('Invalid normal support cutoff')
        result['persistence_'+str(count)]=dict(support_cutoff=q,paired_rows=len(v),quantile=.9)
    return result

def relay(st,ss,lt,ls,la,short_enabled=True):
    t=np.union1d(st,lt);shape=(len(ls),len(t));raw=np.full(shape,np.nan);candidate=np.zeros(shape,bool);ok=np.zeros(shape,bool);si=np.searchsorted(t,st);li=np.searchsorted(t,lt)
    if short_enabled:
        er=threshold_rule(st,ss);raw[:,si]=ss;candidate[:,si]=er['alarm'];ok[:,si]=np.isfinite(ss)
    raw[:,li]=np.fmax(raw[:,li],ls);candidate[:,li]|=la;ok[:,li]|=np.isfinite(ls)
    alarm=np.zeros(shape,bool);until=np.full(len(ls),-np.inf);legacy=raw.copy()
    for k,tt in enumerate((t-t[0])/1e9):
        cool=tt<until;legacy[cool,k]=np.nan;a=candidate[:,k]&~cool;alarm[:,k]=a;until[a]=tt+60.
    return dict(time_ns=t,score=legacy,ranking_score_pre_shared_holdoff=raw,alarm=alarm,available=ok,candidate=candidate)

def run(inp,bins,st,ln,sn,cal,policy='GSD',diagnostics=False):
    lt=inp['time_ns'];ix=np.searchsorted(st,lt)
    if not np.array_equal(st[ix],lt):raise ValueError('Corroboration clock mismatch')
    p=persistence(st,sn,1 if policy=='NO_PERSISTENCE' else 3);c=cal['no_quality' if policy=='NO_QUALITY_MODULATION' else 'default'];h=np.full(ln.shape,c['global_guard'])
    q=cal['persistence_1' if policy=='NO_PERSISTENCE' else 'persistence_3']['support_cutoff']
    permit=(bins==0) if policy=='NO_CORROBORATION' else ((bins==0)&np.isfinite(p[:,ix])&(p[:,ix]>q))
    if policy not in ('NO_SHORT','NO_CONTEXT_RELAXATION'):h[permit]=c['moving_guard']
    if policy=='NO_LONG':return threshold_rule(st,p)
    if policy in ('STANDARD','NO_ACCUMULATION','LONG_THRESHOLD'):
        lr=threshold_rule(lt,ln)
        if policy=='LONG_THRESHOLD':return lr
        return relay(st,sn if policy=='STANDARD' else p,lt,ln,lr['alarm'])
    state=QBAState(len(ln),dict(PARAMS,eta=1. if policy=='NO_QUALITY_MODULATION' else .5),np.inf);until=np.full(len(ln),-np.inf);score=np.full(ln.shape,np.nan);alarm=np.zeros(ln.shape,bool)
    A=np.full_like(score,np.nan) if diagnostics else None;S=np.full_like(score,np.nan) if diagnostics else None
    for k,tt in enumerate((lt-lt[0])/1e9):
        state.until[:]=until;s,_,ok=state.update(tt,inp['z'][:,k],inp['available'][:,k],inp['quality'][:,k]);v=(s/h[:,k])*(1. if policy=='NO_LONG_ASSISTANCE' else np.maximum(1.,ln[:,k]));a=ok&(v>1.)
        if diagnostics:A[:,k]=state.A;S[:,k]=s
        until[a]=tt+60.;state.clear(a);score[:,k]=v;alarm[:,k]=a
    r=relay(st,p,lt,score,alarm,policy!='NO_SHORT')
    if diagnostics:r.update(long_time_ns=lt,long_score=score,long_guard=h,long_accumulation=A,long_quality_score=S,short_persistent=p,corroboration=permit)
    return r
