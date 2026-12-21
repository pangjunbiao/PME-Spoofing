"""Empirical Gaussian PME-metric fusion control; not an RF-detector reproduction.

The unrestricted Gaussian mean-shift GLRT is a quadratic Mahalanobis score.
Only its metric-combination principle is used. Original RF distributions and
their theoretical false-alert guarantees are not claimed for these PME inputs.
"""
import numpy as np
from src.baselines.published.pads_o_adapted import report_alarms


def features(representation):
    lt=representation['long_time_ns'];st=representation['short_time_ns'];ix=np.searchsorted(st,lt)
    if np.any(ix>=len(st)) or not np.array_equal(st[ix],lt):raise ValueError('Paired metric clocks differ')
    e=representation['long_heading_first_protected'][0]
    x=representation['short_features'][0,ix]
    X=np.c_[np.log1p(np.maximum(e,0.)),x[:,8],x[:,9]]
    ok=representation['long_available'][0]&representation['short_available'][0,ix]&np.isfinite(X).all(1)
    return lt,X,ok


def fit(representation,cutoff_ns,ridge_fraction=.01,operating_quantiles=(.9,.95,.975,.99,1.)):
    t,X,ok=features(representation);mask=ok&(t<int(cutoff_ns));v=X[mask]
    if len(v)<30:raise ValueError('Insufficient paired normal-FIT metric vectors')
    center=np.mean(v,axis=0);scale=np.maximum(np.std(v,axis=0),1e-6);Z=(v-center)/scale
    cov=np.cov(Z,rowvar=False)+np.eye(3)*ridge_fraction
    precision=np.linalg.inv(cov);score=np.einsum('ni,ij,nj->n',Z,precision,Z)
    peak=float(score.max());guard=peak+max(1e-8,1e-7*peak)
    return dict(center=center.tolist(),scale=scale.tolist(),precision=precision.tolist(),guard=guard,
        fit_rows=len(v),fit_cutoff_ns=int(cutoff_ns),ridge_fraction=ridge_fraction,
        registered_operating_raw_guards=[dict(normal_FIT_quantile=float(q),
            raw_guard=guard if q==1. else float(np.quantile(score,q))) for q in operating_quantiles],
        family='GAUSSIAN_PME_METRIC_FUSION_CONTROL',original_RF_method_reproduced=False,
        theoretical_false_alarm_bound=False,held_results_used=False)


def run(representation,model):
    t,X,ok=features(representation);Z=(X-np.asarray(model['center']))/np.asarray(model['scale'])
    score=np.einsum('ni,ij,nj->n',Z,np.asarray(model['precision']),Z)/model['guard'];score[~ok]=np.nan
    candidate=ok&(score>1.);alarm=report_alarms(t,candidate)
    return dict(time_ns=t,features=X,score=score,ranking_score_pre_shared_holdoff=score.copy(),
        available=ok,candidate=candidate,alarm=alarm)
