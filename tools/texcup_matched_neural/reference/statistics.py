"""Classical monitors and normal-time-block false-alarm calibration.

Table names describe detector families. Input definitions, selected windows,
confirmation lengths and working-likelihood parameters are saved separately.
"""
import numpy as np
METHODS=('DIRECT','CUSUM','EWMA','SR')

def confirmed(raw,available,time_ns,persistence):
    p=int(persistence);out=np.full_like(raw,np.nan,dtype=float)
    for k in range(p-1,len(time_ns)):
        if p>1 and np.any(np.diff(time_ns[k-p+1:k+1])>2_500_000_000):continue
        ok=np.all(available[:,k-p+1:k+1],axis=1)&np.isfinite(raw[:,k-p+1:k+1]).all(1);out[ok,k]=np.min(raw[ok,k-p+1:k+1],axis=1)
    return out

def statistic(rep,kind,parameter,persistence=1,threshold=None):
    z=np.asarray(rep['innovation'],float)
    if kind in ('CUSUM','SR'):z=np.clip(z,-8.,8.)
    ok=rep['available'];t=rep['time_ns'];b,n,d=z.shape;raw=np.full((b,n),np.nan);score=np.full((b,n),np.nan);candidate=np.zeros((b,n),bool);c=np.zeros((b,2*d));ew=np.zeros(b);lr=np.full(b,-np.inf);last=np.full(b,-1,np.int64);ring=np.full((b,int(persistence)),np.nan)
    directions=np.r_[np.eye(d),-np.eye(d)];par=float(parameter)
    if par<=0 or (kind=='EWMA' and par>1) or (kind=='SR' and par<=1):raise ValueError('Invalid working parameter')
    if threshold is not None and (not np.isfinite(threshold) or threshold<=0):raise ValueError('Invalid positive guard')
    for k,now in enumerate(t):
        active=ok[:,k]&np.isfinite(z[:,k]).all(1);reset=active&(last>=0)&(now-last>5_000_000_000);c[reset]=0;ew[reset]=0;lr[reset]=-np.inf;ring[reset]=np.nan;energy=np.sum(z[:,k]**2,axis=1)
        if kind=='DIRECT':s=energy/d
        elif kind=='CUSUM':
            ll=par*(z[:,k]@directions.T)-par**2/2;c[active]=np.maximum(0,c[active]+ll[active]);s=c.max(1)
        elif kind=='EWMA':ew[active]=(1-par)*ew[active]+par*energy[active]/d;s=ew.copy()
        elif kind=='SR':
            ll=-d*np.log(par)/2+.5*(1-1/par)*energy;lr[active]=np.logaddexp(0.,lr[active])+ll[active];s=np.logaddexp(0.,lr)
        else:raise ValueError('Unknown detector '+kind)
        raw[active,k]=s[active];ring=np.roll(ring,-1,axis=1);ring[:,-1]=np.where(active,s,np.nan)
        contiguous=(k>=persistence-1 and (persistence==1 or np.all(np.diff(t[k-persistence+1:k+1])<=2_500_000_000)))
        good=np.isfinite(ring).all(1)&active if contiguous else np.zeros(b,bool);score[good,k]=ring[good].min(1);last[active]=now
        if threshold is not None:
            hit=good&(score[:,k]>threshold);candidate[hit,k]=True
            if kind=='CUSUM':c[hit]=0;ring[hit]=np.nan
            if kind=='SR':lr[hit]=-np.inf;ring[hit]=np.nan
    return score,candidate

def reports(t,candidate,wait_s=60.):
    alarm=np.zeros_like(candidate,bool);last=np.full(len(candidate),np.iinfo(np.int64).min//2,np.int64)
    for k,now in enumerate(t):
        emit=candidate[:,k]&(now-last>=int(wait_s*1e9));alarm[emit,k]=True;last[emit]=now
    return alarm

def trace(t,score,guard,wait_s=60.,candidate=None):
    ratio=score/float(guard);candidate=np.isfinite(ratio)&(ratio>1) if candidate is None else candidate
    return dict(time_ns=t,score=ratio,ranking_score_pre_shared_holdoff=ratio.copy(),raw_candidate=candidate,alarm=reports(t,candidate,wait_s),available=np.isfinite(ratio))

def run(rep,kind,parameter,persistence,guard):
    score,candidate=statistic(rep,kind,parameter,persistence,guard);return trace(rep['time_ns'],score,guard,candidate=candidate)

def normal_guard(fit_time,fit_score,val_time,val_score,budget_per_hour):
    """Permit at most floor(budget * FIT hours) occupied 60-s normal blocks.

    The unreset envelope dominates reset CUSUM/SR. Thresholding all but the
    permitted largest blocks bounds observed FIT reports, not future FA/h.
    Validation is required to have zero observed normal reports.
    """
    fit_score=np.asarray(fit_score,float);val_score=np.asarray(val_score,float);fv=fit_score[np.isfinite(fit_score)];vv=val_score[np.isfinite(val_score)]
    if not len(fv) or not len(vv):raise ValueError('No supported normal calibration/validation scores')
    hours=(int(fit_time[-1])-int(fit_time[0]))/1e9/3600;allowed=int(np.floor(budget_per_hour*hours));blocks=(fit_time-int(fit_time[0]))//60_000_000_000;maxima=[]
    for block in np.unique(blocks):
        x=fit_score[blocks==block];x=x[np.isfinite(x)]
        if len(x):maxima.append(float(x.max()))
    maxima=sorted(maxima,reverse=True);fit_level=maxima[min(allowed,len(maxima)-1)];level=max(fit_level,float(vv.max()),0.)
    guard=level+max(1e-6,abs(level)*1e-6)
    return guard,dict(FIT_hours=hours,FIT_event_budget=allowed,FIT_time_block_guard=fit_level,validation_normal_maximum=float(vv.max()),primary_normal_budget_per_hour=budget_per_hour,validation_normal_alarm_target=0,guarantee='Observed normal histories only; no future false-alarm bound')
