"""Vectorize the accepted histogram algebra; retain its model and edge rule.

No fitting or thresholds change. Projection reductions use the same four-input
order. Cumulative summation preserves the original projection-addition order.
"""
import numpy as np


def score(model,X):
    X=np.asarray(X,float);single=X.ndim==1
    if single:X=X[None]
    if X.ndim!=2 or X.shape[1]!=len(model['center']) or not np.isfinite(X).all():raise ValueError('Finite fitted-dimension feature rows required')
    Z=(X-model['center'])/model['scale'];result=np.empty(len(X),float)
    v=model['projections'];edges=model['edges'];pdf=model['density'];bins=model['bins'];rr=np.arange(len(bins))
    for i,z in enumerate(Z):
        projected=np.sum(z[None,:]*v,axis=1)
        delta=np.abs(projected[:,None]-edges);delta[~np.isfinite(edges)]=np.inf
        nearest=edges[rr,np.argmin(delta,axis=1)]
        tolerance=64*np.finfo(float).eps*np.maximum(1.,np.maximum(np.abs(projected),np.abs(nearest)))
        projected=np.where(np.abs(projected-nearest)<=tolerance,nearest,projected)
        ix=np.sum(projected[:,None]>=edges,axis=1)-1
        ix=np.where(projected==edges[rr,bins],bins-1,ix)
        valid=(ix>=0)&(ix<bins);density=np.full(len(bins),1e-12)
        density[valid]=np.maximum(pdf[rr[valid],ix[valid]],1e-12)
        result[i]=np.cumsum(-np.log(density))[-1]/len(bins)
    return float(result[0]) if single else result
