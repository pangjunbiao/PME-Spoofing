"""Disclosed decision variant: the long readout can attenuate positive accumulation.

The normal-only guards and all timing/state rules remain the source rules.
This is a method change, not an implementation correction.
"""
from transfer import np,QBAState,persistence,path_candidates,need

def replay(inp,bins,short_time,long_positive,short_positive,model,attenuate=False):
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
        multiplier=np.maximum(0.,ln[:,k]) if attenuate else np.maximum(1.,ln[:,k])
        value=(s/guards[:,k])*multiplier;a=ready&(value>1.)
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
