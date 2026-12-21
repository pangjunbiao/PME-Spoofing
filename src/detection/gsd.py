"""Frozen GSD states. No onset, labels or reference enter these rules."""
import numpy as np
class QBAState:
 def __init__(self,n,params,threshold=np.inf):
  self.n=n;self.params=dict(params);self.threshold=float(threshold)
  self.A=np.zeros(n);self.mass=np.zeros(n);self.quality_mass=np.zeros(n)
  self.last=np.full(n,np.nan);self.until=np.full(n,-np.inf);self.previous=None
  self.record_diagnostics=False;self.diagnostic=None
 def clear(self,mask):
  self.A[mask]=0.;self.mass[mask]=0.;self.quality_mass[mask]=0.
 def update(self,time_s,z,available,quality):
  t=float(time_s)
  if self.previous is not None and t<=self.previous:raise ValueError('Clock must strictly increase')
  dt=5. if self.previous is None else t-self.previous;self.previous=t
  before=self.A.copy() if self.record_diagnostics else None
  z=np.asarray(z,float);ok=np.asarray(available,bool)&np.isfinite(z)
  age=np.where(np.isfinite(self.last),t-self.last,0.)
  reset_mask=(age>15.)|~np.isfinite(self.last)
  self.clear(reset_mask);self.last[ok]=t
  ready=ok&(t>=self.until);self.clear(t<self.until)
  alpha=1. if self.params.get('no_leak',False) else np.exp(-dt/self.params['tau_s'])
  self.A*=alpha;self.mass*=alpha;self.quality_mass*=alpha
  u=z-self.params['kappa']
  if not self.params.get('no_clip',False):u=np.clip(u,-3.,3.)
  w=min(dt,5.)/60.;inc=w*np.maximum(u,0.)
  gamma=np.clip(np.nan_to_num(quality,nan=0.,posinf=0.,neginf=0.),0.,1.)
  self.A[ready]=np.maximum(0.,self.A[ready]+w*u[ready])
  self.mass[ready]+=inc[ready];self.quality_mass[ready]+=inc[ready]*gamma[ready]
  qbar=np.clip(self.quality_mass/np.maximum(self.mass,1e-30),0.,1.)
  eta=self.params['eta'];s=np.full(self.n,np.nan)
  s[ready]=(self.A*(eta+(1.-eta)*qbar))[ready]
  if self.record_diagnostics:
   self.diagnostic=dict(A_before_update=before,A_pre_decision=self.A.copy(),mass=self.mass.copy(),
    quality_mass=self.quality_mass.copy(),qbar=qbar.copy(),gap_reset=reset_mask.copy(),
    waiting=t<self.until,wait_until_s=self.until.copy(),quality_weighted=s.copy())
  alarm=ready&(s>self.threshold);self.until[alarm]=t+60.;self.clear(alarm)
  return s,alarm,ready
def assisted(inp,neural,threshold,neural_guard,params,beta=1.,diagnostics=False):
    n=len(inp['z']);t=(inp['time_ns']-inp['time_ns'][0])/1e9
    state=QBAState(n,params,np.inf);until=np.full(n,-np.inf)
    score=np.full_like(neural,np.nan,dtype=float);alarm=np.zeros_like(neural,bool);ready=np.zeros_like(alarm)
    state.record_diagnostics=diagnostics;extra={}
    if diagnostics:
        for key in ('A_before_update','A_pre_decision','mass','quality_mass','qbar','wait_until_s','quality_weighted','D'):extra[key]=np.full_like(neural,np.nan,dtype=float)
        for key in ('gap_reset','waiting','candidate_reset'):extra[key]=np.zeros(neural.shape,bool)
    for k,tt in enumerate(t):
        state.until[:]=until
        q,_,ok=state.update(tt,inp['z'][:,k],inp['available'][:,k],inp['quality'][:,k])
        h=threshold[:,k] if np.ndim(threshold)==2 else threshold
        unnormalized=q.copy() if diagnostics else None
        q=q/h;nn=neural[:,k]/neural_guard
        f=q*np.maximum(1.,nn)**beta
        a=ok&(f>1.)
        if diagnostics:
            for key in state.diagnostic:extra[key][:,k]=state.diagnostic[key]
            extra['D'][:,k]=unnormalized*np.maximum(1.,nn)**beta;extra['candidate_reset'][:,k]=a
        until[a]=tt+60.;state.clear(a)
        score[:,k]=f;alarm[:,k]=a;ready[:,k]=ok
    return dict(score=score,alarm=alarm,ready=ready,available=inp['available'],**({'diagnostics':extra} if diagnostics else {}))

def anchored(score,anchor):return (score-anchor)/(1.-anchor)
def persist_three(t,score):
    out=np.full_like(score,np.nan)
    for k in range(2,len(t)):
        if np.any(np.diff(t[k-2:k+1])>1.5e9):continue
        v=score[:,k-2:k+1];good=np.isfinite(v).all(axis=1)
        out[good,k]=np.min(v[good],axis=1)
    return out

def relay(et,es,lt,ls,la,diagnostics=False):
    er=alarm_rule(et,es,diagnostics=diagnostics);t=np.union1d(et,lt);ei=np.searchsorted(t,et);li=np.searchsorted(t,lt);shape=(len(es),len(t))
    score=np.full(shape,np.nan);candidate=np.zeros(shape,bool);available=np.zeros(shape,bool)
    score[:,ei]=es;available[:,ei]=np.isfinite(es);candidate[:,ei]=er['alarm']
    score[:,li]=np.fmax(score[:,li],ls);available[:,li]|=np.isfinite(ls);candidate[:,li]|=la
    alarm=np.zeros(shape,bool);until=np.full(len(es),-np.inf)
    if diagnostics:
        source=np.zeros(shape,np.uint8);source[:,ei]=er['alarm'].astype(np.uint8);source[:,li]|=2*la.astype(np.uint8)
        waiting=np.zeros(shape,bool);until_log=np.full(shape,np.nan)
    for k,tt in enumerate((t-t[0])/1e9):
        cool=tt<until;score[cool,k]=np.nan
        if diagnostics:waiting[:,k]=cool;until_log[:,k]=until
        a=candidate[:,k]&~cool;alarm[:,k]=a;until[a]=tt+60.
    result=dict(score=score,alarm=alarm,available=available)
    if diagnostics:result.update(candidate_source=source,emitted_source=np.where(alarm,source,0).astype(np.uint8),shared_waiting=waiting,
     shared_wait_until_s=until_log,short_candidate=er['alarm'],short_waiting=er['waiting'],short_wait_until_s=er['wait_until_s'])
    return t,result

def alarm_rule(time_ns,score,diagnostics=False):
    alarm=np.zeros(score.shape,bool);until=np.full(len(score),-np.inf)
    if diagnostics:waiting=np.zeros(score.shape,bool);until_log=np.full(score.shape,np.nan)
    for k,tt in enumerate((time_ns-time_ns[0])/1e9):
        if diagnostics:waiting[:,k]=tt<until;until_log[:,k]=until
        a=np.isfinite(score[:,k])&(score[:,k]>1.)&(tt>=until)
        alarm[:,k]=a;until[a]=tt+60.
    return dict(alarm=alarm,**(dict(waiting=waiting,wait_until_s=until_log) if diagnostics else {}))

def persist_count(t,score,count):
    if type(count) is not int or count<1:raise ValueError('Invalid confirmation count')
    if count==3:return persist_three(t,score)
    out=np.full_like(score,np.nan)
    for k in range(count-1,len(t)):
        if count>1 and np.any(np.diff(t[k-count+1:k+1])>1.5e9):continue
        v=score[:,k-count+1:k+1];good=np.isfinite(v).all(axis=1);out[good,k]=np.min(v[good],axis=1)
    return out

def run(short_time,long_time,inputs,long_readout,short_readout,bins,model,persistence_count=3,diagnostics=False):
    short=persist_count(short_time,short_readout/model['short_guard'],persistence_count)
    ix=np.searchsorted(short_time,long_time)
    if np.any(ix>=len(short_time)) or not np.array_equal(short_time[ix],long_time):
        raise ValueError('Long/short clock mismatch')
    moving=(np.nan_to_num(bins,nan=0.).astype(int)==0) if persistence_count==3 else (np.asarray(bins)==0)
    corroboration=moving&np.isfinite(short[:,ix])&(short[:,ix]>model['support_cutoff'])
    guard=np.where(corroboration,model['moving_guard'],model['global_guard'])
    lr=assisted(inputs,long_readout,guard,model['long_guard'],model['accumulation'],diagnostics=diagnostics)
    ls=anchored(lr['score'],model['anchors']['long']);ss=anchored(short,model['anchors']['short'])
    t,result=relay(short_time,ss,long_time,ls,lr['alarm'],diagnostics=diagnostics)
    # Preserve a policy-conditioned legacy score for exact historical comparison.
    # Also retain the score before the shared relay masks it for future metrics.
    raw=ss.copy();raw[:,ix]=np.fmax(raw[:,ix],ls)
    result['ranking_score_pre_shared_holdoff']=raw
    result.update(time_ns=t,long_time_ns=long_time,long_score=lr['score'],
                  long_candidate=lr['alarm'],long_ready=lr['ready'],long_guard=guard,
                  corroboration=corroboration,short_persistent=short)
    if diagnostics:
        result.update({'long_'+key:value for key,value in lr['diagnostics'].items()})
        result.update(long_input_z=inputs['z'].copy(),long_input_quality=inputs['quality'].copy(),long_input_available=inputs['available'].copy(),
         long_neural_factor=np.maximum(1.,long_readout/model['long_guard']),short_time_ns=short_time,short_readout=short_readout.copy(),long_readout=long_readout.copy())
    return result
