"""Established common-evidence decision policies; no labels at inference."""
import numpy as np
class SequentialRule:
    """Batch of independent streams; one update at a time. Strict alarm edges.
    Initial state zero. One edge triggers a 60 s refractory interval. The state
    remains zero during it. Unsupported time is UNKNOWN, never declared benign.
    """
    def __init__(self,n,parameters,threshold=np.inf,cooldown_s=60.,gap_s=15.):
        self.n=n;self.p=dict(parameters);self.h=float(threshold)
        self.cooldown_s=float(cooldown_s);self.gap_s=float(gap_s)
        self.a=np.zeros(n);self.v=np.zeros((n,2));self.mass=np.zeros(n)
        self.last_support=np.full(n,np.nan);self.until=np.full(n,-np.inf);self.previous=None

    def clear(self,m):
        self.a[m]=0.;self.v[m]=0.;self.mass[m]=0.

    def update(self,time_s,z,available,direction=None,quality=None):
        t=float(time_s)
        if self.previous is not None and t<=self.previous: raise ValueError('Timestamps must strictly increase')
        dt=5. if self.previous is None else t-self.previous
        self.previous=t
        z=np.asarray(z,float);ok=np.asarray(available,bool)&np.isfinite(z)
        age=np.where(np.isfinite(self.last_support),t-self.last_support,0.)
        self.clear((age>self.gap_s)|(~np.isfinite(self.last_support)))
        self.last_support[ok]=t
        ready=ok&(t>=self.until)
        self.clear(t<self.until)
        kind=self.p['kind']; score=np.full(self.n,np.nan)
        if kind in ('CWSE','SCALAR_LEAKY'):
            decay=np.exp(-dt/self.p['tau_s']);self.a*=decay;self.v*=decay;self.mass*=decay
            u=np.clip(z-self.p['kappa'],-3.,3.)
            w=min(dt,5.)/60.
            self.a[ready]=np.maximum(0.,self.a[ready]+w*u[ready])
            pos=w*np.maximum(u,0.)
            if direction is None: direction=np.zeros((self.n,2))
            if quality is None: quality=np.zeros(self.n)
            self.v[ready]+=pos[ready,None]*np.clip(quality[ready,None],0.,1.)*direction[ready]
            self.mass[ready]+=pos[ready]
            coherence=np.clip(np.linalg.norm(self.v,axis=1)/np.maximum(self.mass,1e-30),0.,1.)
            eta=self.p.get('eta',1.) if kind=='CWSE' else 1.
            score[ready]=(self.a*(eta+(1.-eta)*coherence))[ready]
        elif kind=='CUSUM':
            self.a[ready]=np.maximum(0.,self.a[ready]+z[ready]-self.p['kappa'])
            score[ready]=self.a[ready]
        elif kind=='EWMA':
            lam=1.-(1.-self.p['lambda'])**(dt/5.)
            self.a[ready]=(1.-lam)*self.a[ready]+lam*z[ready]
            score[ready]=self.a[ready]
        elif kind=='SR':
            # a=log(R+1), stable for unbounded R. z is not assumed actually Gaussian.
            delta=self.p['delta']
            l=delta*np.where(ok,z,0.)-.5*delta**2
            new=np.logaddexp(0.,self.a+l)
            self.a[ready]=new[ready];score[ready]=self.a[ready]
        elif kind=='SINGLE': score[ready]=z[ready]
        else: raise ValueError('Unknown decision rule')
        edge=ready&(score>self.h)
        self.until[edge]=t+self.cooldown_s;self.clear(edge)
        return score,edge,ready

def run(inputs,parameters,threshold=np.inf,indices=None,save_scores=True):
    z=inputs['z'];ids=np.arange(z.shape[0]) if indices is None else np.asarray(indices,int)
    engine=SequentialRule(len(ids),parameters,threshold)
    t=(inputs['time_ns']-inputs['time_ns'][0]).astype(float)/1e9
    scores=np.full((len(ids),len(t)),np.nan) if save_scores else None
    alarms=np.zeros((len(ids),len(t)),bool);ready=np.zeros_like(alarms)
    for k,tt in enumerate(t):
        s,e,r=engine.update(tt,z[ids,k],inputs['available'][ids,k],inputs['direction'][ids,k],inputs['quality'][ids,k])
        if save_scores:scores[:,k]=s
        alarms[:,k]=e;ready[:,k]=r
    return dict(score=scores,alarm=alarms,ready=ready)

def restart_envelope(inputs,parameters,index=0):
    """Exact finite-record envelope over every possible zero-state restart.
    O(N^2) offline, O(1) deployed state. No attack or future reference inputs.
    """
    n=len(inputs['time_ns']);engine=SequentialRule(n,parameters)
    t=(inputs['time_ns']-inputs['time_ns'][0]).astype(float)/1e9
    result=np.full(n,np.nan)
    for k,tt in enumerate(t):
        ready=np.arange(n)<=k
        # New restart path is exactly zero immediately before current update.
        engine.clear(np.arange(n)==k)
        engine.last_support[k]=np.nan
        s,_,_=engine.update(tt,np.repeat(inputs['z'][index,k],n),ready&inputs['available'][index,k],
             np.repeat(inputs['direction'][index,k][None,:],n,axis=0),np.repeat(inputs['quality'][index,k],n))
        finite=s[:k+1][np.isfinite(s[:k+1])]
        if len(finite):result[k]=float(np.max(finite))
    return result

def calibrate(inputs,parameters,start_ns,index=0):
    env=restart_envelope(inputs,parameters,index)
    m=(inputs['time_ns']>=int(start_ns))&np.isfinite(env)
    if m.sum()<30:raise ValueError('Insufficient calibration support')
    peak=max(float(np.max(env[m])),0.)
    h=peak+max(1e-10,abs(peak)*1e-9)
    return dict(threshold=h,calibration_windows=int(m.sum()),maximum_restart_envelope=peak,
                threshold_rule='maximum finite normal calibration restart envelope plus strict margin',
                future_false_alarm_guarantee=False),env
