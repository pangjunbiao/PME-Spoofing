"""Causal PADS-O architecture with an explicit native-AHRS input adaptation.

Liu & Papadimitratos, IoTJ 2025, DOI 10.1109/JIOT.2025.3581443:
motion-constrained polynomial -> GP residual variance -> temporal Gaussian
fusion -> LODA -> screening feedback. Unreported numerical choices and
onboard input construction are declared in the execution configuration.
No PME/GSD scores, low-motion predictor or reference trajectory enters run().
"""
import numpy as np
from src.baselines.published.pads_core import constrained_polynomial, fuse_gaussians
from src.baselines.published import loda


def report_alarms(time_ns,candidate,wait_s=60.):
    t=np.asarray(time_ns,np.int64);out=np.zeros(len(t),bool);until=-10**30
    for i in range(len(t)):
        if candidate[i] and int(t[i])>=until:
            out[i]=True;until=int(t[i])+int(wait_s*1e9)
    return out


def variance_prediction(times,query,length_s,nugget):
    """Unit-amplitude ordinary-kriging variance (equation 10)."""
    t=np.asarray(times,np.int64);n=len(t)
    if n<2:return 1.+nugget
    rel=(t-int(query))/1e9
    K=np.exp(-.5*((rel[:,None]-rel[None,:])/length_s)**2)+np.eye(n)*nugget
    cross=np.exp(-.5*(rel/length_s)**2)
    invc=np.linalg.solve(K,cross);inv1=np.linalg.solve(K,np.ones(n))
    weights=invc+inv1*(1.-invc.sum())/inv1.sum()
    return max(0.,float(weights@K@weights-2*weights@cross+1.+nugget))


def run(g,motion,settings,model=None,histograms=None):
    """All inputs are one current/past operational stream.

    model=None is an unscreened normal calibration pass. With a model, native
    screening uses every candidate, including reports suppressed by cooldown.
    Polynomial fits include the current sample, under the paper's endpoint
    constraint. A missing accepted history falls back to the motion prediction,
    not to a reference or an untested historical raw position.
    """
    t=np.asarray(g['time_ns'],np.int64);p=np.asarray(g['position_EN_m'],float)
    if not np.array_equal(t,motion['time_ns']):raise ValueError('PADS motion/receiver clocks differ')
    if len(t)<3 or np.any(np.diff(t)<=0):raise ValueError('Ordered PADS stream required')
    n=len(t);features=np.full((n,4),np.nan);residual=np.full((n,2),np.nan)
    innovation=np.full((n,2),np.nan);mu=np.full((n,2),np.nan);variance=np.full((n,2),np.nan)
    raw=np.full(n,np.nan);normalized=np.full(n,np.nan);available=np.zeros(n,bool)
    reject=np.zeros(n,bool);motion_only=np.zeros(n,bool);last_accepted=np.full(n,-1,np.int64)
    w=float(settings['window_s']);maximum=int(settings['maximum_window_points']);degree=int(settings['polynomial_degree'])
    # Finite loose bounds implement the preliminary unconstrained normal fit.
    eps=np.full(2,1e12) if model is None else np.asarray(model['endpoint_tolerance_m'])
    gp=(dict(length_s=5.,nugget=.1,amplitude_m2=[1.,1.]) if model is None else model['GP'])
    floor=float(settings['minimum_sigma_m'])**2
    positions=[];errors=[];intervals=[];state=None;accepted_index=-1
    for k in range(n):
        good=bool(g['usable'][k] and motion['available'][k] and np.isfinite(p[k]).all())
        if not good:
            positions=[];errors=[];intervals=[];state=None;accepted_index=-1;continue
        if state is None:
            state=dict(time=int(t[k]),position=p[k].copy(),velocity=np.zeros(2),
                acceleration=motion['acceleration_EN_mps2'][k].copy(),start=int(t[k]),accepted_time=int(t[k]))
            positions=[(int(t[k]),p[k].copy())];accepted_index=k;last_accepted[k]=k;continue
        dt=(int(t[k])-state['time'])/1e9
        if not 0<dt<=2.5:raise ValueError('Unsupported PADS interval must be marked unavailable')
        predicted=state['position']+state['velocity']*dt+.5*state['acceleration']*dt**2
        innovation[k]=p[k]-predicted
        past=[(tt,x) for tt,x in positions if int(t[k])-tt<=int(w*1e9)][-(maximum-1):]
        points=past+[(int(t[k]),p[k])]
        if len(points)>=degree+1:
            tt=np.array([x[0] for x in points],np.int64);yy=np.array([x[1] for x in points])
            age=(tt-int(t[k]))/1e9;weights=np.exp(-settings['local_kernel_kappa']*age**2)
            try:
                estimate=constrained_polynomial(age,yy,weights,predicted,eps,degree)['endpoint']
            except (ValueError,np.linalg.LinAlgError):
                estimate=predicted.copy();motion_only[k]=True
        else:estimate=predicted.copy();motion_only[k]=True
        residual[k]=estimate-p[k]
        history=[(tt,x) for tt,x in errors if int(t[k])-tt<=int(w*1e9)][-maximum:]
        factor=variance_prediction([x[0] for x in history],int(t[k]),gp['length_s'],gp['nugget'])
        vv=np.maximum(np.asarray(gp['amplitude_m2'])*factor,floor)
        if motion_only[k]:
            unanchored=(int(t[k])-state['accepted_time'])/1e9
            vv=vv+(float(settings['motion_only_acceleration_sigma_mps2'])*unanchored**2/2.)**2
        old=[x for x in intervals if int(t[k])-x[0]<=int(w*1e9)][-(maximum-1):]
        current=old+[(int(t[k]),estimate,vv)]
        means=np.array([x[1] for x in current])[None];vars_=np.array([x[2] for x in current])[None]
        age=np.array([(x[0]-int(t[k]))/1e9 for x in current]);weight=np.exp(-settings['local_kernel_kappa']*age**2)
        weight=(weight/weight.sum())[None]
        fused=fuse_gaussians(means,vars_,weight);mu[k]=fused['mean'];variance[k]=fused['diagonal_variance']
        valid=(int(t[k])-state['start'])/1e9>=w and len(history)>=settings['minimum_residual_history']
        if valid:
            features[k]=np.r_[np.sqrt(np.maximum(variance[k],floor)),mu[k]-p[k]]
            available[k]=True
            if model is not None and histograms is not None:
                raw[k]=loda.score(histograms,features[k])
                normalized[k]=(raw[k]-model['score_origin'])/(model['raw_guard']-model['score_origin'])
                reject[k]=raw[k]>model['raw_guard']
        if reject[k]:
            state['position']=predicted;state['velocity']=state['velocity']+state['acceleration']*dt
            # Rejected raw GNSS and its residual/CI do not enter future histories.
        else:
            previous_time,previous_position=positions[-1]
            elapsed=(int(t[k])-previous_time)/1e9
            state['velocity']=(p[k]-previous_position)/elapsed
            state['position']=p[k].copy();state['accepted_time']=int(t[k]);accepted_index=k
            positions.append((int(t[k]),p[k].copy()));positions=positions[-maximum:]
            errors.append((int(t[k]),residual[k].copy()));errors=errors[-maximum:]
            intervals.append((int(t[k]),estimate.copy(),vv.copy()));intervals=intervals[-maximum:]
        state['time']=int(t[k]);state['acceleration']=motion['acceleration_EN_mps2'][k].copy()
        last_accepted[k]=accepted_index
    alarm=report_alarms(t,reject,settings['report_wait_s'])
    return dict(time_ns=t,features=features,residual_EN_m=residual,motion_innovation_EN_m=innovation,
        fused_mean_EN_m=mu,fused_variance_m2=variance,raw_anomaly_score=raw,score=normalized,
        available=available,candidate=reject,alarm=alarm,screening_rejected=reject,
        motion_only=motion_only,last_accepted_index=last_accepted,
        ranking_score_pre_shared_holdoff=normalized.copy())


def fit(g,motion,cutoff_ns,settings):
    fit_mask=np.asarray(g['time_ns'])<int(cutoff_ns)
    # Physically truncate before fitting; even incidental future features cannot
    # enter tolerance, covariance, kernel selection, histograms or the guard.
    gg={k:np.asarray(v)[fit_mask] for k,v in g.items()}
    mm={k:np.asarray(v)[fit_mask] for k,v in motion.items()}
    preliminary=run(gg,mm,settings)
    valid=np.isfinite(preliminary['motion_innovation_EN_m']).all(1)
    if valid.sum()<60:raise ValueError('Insufficient normal-FIT PADS motion calibration')
    eps=np.maximum(np.quantile(np.abs(preliminary['motion_innovation_EN_m'][valid]),settings['endpoint_tolerance_quantile'],axis=0),settings['minimum_tolerance_m'])
    # GP uncertainty belongs to the motion-constrained residual (equations
    # 5--8), rather than to the preliminary unconstrained curve.
    constrained_model=dict(endpoint_tolerance_m=eps.tolist(),
        GP=dict(length_s=5.,nugget=.1,amplitude_m2=[1.,1.]),raw_guard=float('inf'),score_origin=0.)
    constrained=run(gg,mm,settings,constrained_model,None)
    res=constrained['residual_EN_m'];finite=np.isfinite(res).all(1);indices=np.flatnonzero(finite)
    # Inner chronological split is inside normal FIT, never the separate CHECK.
    inner=max(30,int(.6*len(indices)));train=indices[:inner];validation=indices[inner:]
    amp=np.maximum(np.var(res[train],axis=0),settings['minimum_sigma_m']**2)
    trials=[];best=None
    for length in settings['GP_length_grid_s']:
        for nugget in settings['GP_nugget_grid']:
            values=[]
            for k in validation:
                previous=indices[indices<k][-settings['maximum_window_points']:]
                if len(previous)<settings['minimum_residual_history']:continue
                times=gg['time_ns'][previous];query=int(gg['time_ns'][k]);rr=(times-query)/1e9
                K=np.exp(-.5*((rr[:,None]-rr[None,:])/length)**2)+np.eye(len(rr))*nugget
                cc=np.exp(-.5*(rr/length)**2);a=np.linalg.solve(K,cc);one=np.linalg.solve(K,np.ones(len(rr)))
                weights=a+one*(1.-a.sum())/one.sum();prediction=weights@res[previous]
                factor=variance_prediction(times,query,length,nugget);var=np.maximum(amp*factor,settings['minimum_sigma_m']**2)
                values.append(float(np.mean(np.log(var)+(res[k]-prediction)**2/var)))
            if not values:raise ValueError('PADS inner normal-FIT GP validation unavailable')
            value=float(np.mean(values));trials.append(dict(length_s=length,nugget=nugget,normal_FIT_validation_NLL=value,rows=len(values)))
            if best is None or value<best[0]:best=(value,length,nugget)
    amplitude=np.maximum(np.var(res[finite],axis=0),settings['minimum_sigma_m']**2)
    model=dict(endpoint_tolerance_m=eps.tolist(),GP=dict(length_s=best[1],nugget=best[2],amplitude_m2=amplitude.tolist()),
        raw_guard=float('inf'),score_origin=0.)
    # The fixed GP/tolerance pass has no screening because the guard is infinite.
    training=run(gg,mm,settings,model,None);eligible=training['available']
    hist,metadata=loda.fit(training['features'][eligible],settings['seed'],settings['LODA_minimum_projections'],settings['LODA_maximum_projections'],settings['LODA_convergence_tolerance'])
    scores=loda.score(hist,training['features'][eligible]);maximum=float(scores.max());minimum=float(scores.min())
    model['raw_guard']=maximum+max(1e-8,1e-7*abs(maximum))
    model['score_origin']=minimum-max(1e-6,1e-7*abs(minimum))
    model['registered_operating_raw_guards']=[dict(normal_FIT_quantile=float(q),
        raw_guard=model['raw_guard'] if q==1. else float(np.quantile(scores,q)))
        for q in settings['operating_score_quantiles']]
    model.update(fit_cutoff_ns=int(cutoff_ns),normal_training_rows=int(eligible.sum()),
        family='PADS_O_NATIVE_AHRS_INPUT_ADAPTED',faithful_author_reproduction=False,
        LODA=metadata,held_reference_used=False,held_results_used=False)
    return model,hist,trials
