"""Unchanged QBAState extracted from the verified source; no r=3 wrapper."""
import numpy as np
class QBAState:
 def __init__(self,n,params,threshold=np.inf):
  self.n=n;self.params=dict(params);self.threshold=float(threshold)
  self.A=np.zeros(n);self.mass=np.zeros(n);self.quality_mass=np.zeros(n)
  self.last=np.full(n,np.nan);self.until=np.full(n,-np.inf);self.previous=None
 def clear(self,mask):
  self.A[mask]=0.;self.mass[mask]=0.;self.quality_mass[mask]=0.
 def update(self,time_s,z,available,quality):
  t=float(time_s)
  if self.previous is not None and t<=self.previous:raise ValueError('Clock must strictly increase')
  dt=5. if self.previous is None else t-self.previous;self.previous=t
  z=np.asarray(z,float);ok=np.asarray(available,bool)&np.isfinite(z)
  age=np.where(np.isfinite(self.last),t-self.last,0.)
  self.clear((age>15.)|~np.isfinite(self.last));self.last[ok]=t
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
  alarm=ready&(s>self.threshold);self.until[alarm]=t+60.;self.clear(alarm)
  return s,alarm,ready
