"""NumPy LODA: sparse projections, penalized histogram bins, convergence.

Independent implementation of Pevny (2016), DOI 10.1007/s10994-015-5521-0.
Finite min/max ensemble bounds and an empty-density floor are disclosed
implementation choices; no author-code or distribution-free claim is made.
"""
import numpy as np


def histogram(values):
    x=np.asarray(values,float);n=len(x)
    if n<30 or not np.isfinite(x).all():raise ValueError('Finite normal training values required')
    low,high=float(x.min()),float(x.max())
    # Standardized near-constant channels must not learn floating-point noise.
    if high-low<1e-6:
        return np.array([low-.5,high+.5]),np.array([1.]),1
    maximum=max(1,int(n/max(np.log(n),1.)));best=None
    for bins in range(1,maximum+1):
        counts,edges=np.histogram(x,bins=bins,range=(low,high));positive=counts>0
        criterion=float(np.sum(counts[positive]*np.log(bins*counts[positive]/n))-(bins-1+np.log(bins)**2.5))
        if best is None or criterion>best[0]:best=(criterion,counts,edges,bins)
    _,counts,edges,bins=best
    return edges,counts/(n*np.diff(edges)),bins


def projected_nll(x,edges,density,floor=1e-12):
    v=np.asarray(x,float)
    # Equivalent linear-algebra backends can differ by a few rounding units.
    # Snap only those values indistinguishable from a stored bin edge. Without
    # this, a rounded training minimum can acquire the outside-support floor,
    # creating a false screening event and changing the subsequent history.
    insertion=np.searchsorted(edges,v,side='left')
    lower=edges[np.clip(insertion-1,0,len(edges)-1)]
    upper=edges[np.clip(insertion,0,len(edges)-1)]
    nearest=np.where(np.abs(v-lower)<=np.abs(v-upper),lower,upper)
    tolerance=np.maximum(64*np.finfo(float).eps*np.maximum(1.,np.maximum(np.abs(v),np.abs(nearest))),1e-9*np.min(np.diff(edges)))
    v=np.where(np.abs(v-nearest)<=tolerance,nearest,v)
    ix=np.searchsorted(edges,v,side='right')-1
    ix=np.where(v==edges[-1],len(density)-1,ix)
    valid=(ix>=0)&(ix<len(density));p=np.full(v.shape,float(floor))
    p[valid]=np.maximum(density[ix[valid]],floor)
    return -np.log(p)


def fit(X,seed=712,minimum=32,maximum=512,tolerance=.01):
    X=np.asarray(X,float)
    if X.ndim!=2 or len(X)<30 or not np.isfinite(X).all():raise ValueError('Finite normal-FIT feature matrix required')
    center=np.median(X,axis=0);spread=np.std(X,axis=0)
    scale=np.maximum(spread,1e-6);Z=(X-center)/scale
    rng=np.random.RandomState(seed);d=X.shape[1];nonzero=max(1,int(np.ceil(np.sqrt(d))))
    projections=[];edges=[];density=[];counts=[];mean=None;first_change=None;ratio=None
    for k in range(maximum):
        v=np.zeros(d);ix=rng.choice(d,nonzero,replace=False);v[ix]=rng.normal(size=nonzero)
        # Fixed per-row reduction avoids BLAS batch/vector rounding differences
        # that can move an identical training sample across a histogram edge.
        projected=np.sum(Z*v[None,:],axis=1)
        edge,pdf,b=histogram(projected);score=projected_nll(projected,edge,pdf)
        new=score if mean is None else (mean*k+score)/(k+1)
        if mean is not None:
            change=float(np.mean(np.abs(new-mean)))
            if first_change is None:first_change=max(change,1e-12)
            ratio=change/first_change
        projections.append(v);edges.append(edge);density.append(pdf);counts.append(b);mean=new
        if k+1>=minimum and ratio is not None and ratio<=tolerance:break
    width=max(counts);ee=np.full((len(counts),width+1),np.nan);dd=np.zeros((len(counts),width))
    for i,b in enumerate(counts):ee[i,:b+1]=edges[i];dd[i,:b]=density[i]
    model=dict(center=center,scale=scale,projections=np.asarray(projections),edges=ee,density=dd,bins=np.asarray(counts,np.int32))
    metadata=dict(normal_rows=len(X),dimensions=d,projections=len(counts),minimum_projections=minimum,
        maximum_projections=maximum,convergence_ratio=ratio,convergence_tolerance=tolerance,
        computational_cap_reached=len(counts)==maximum,random_seed=seed,
        bin_rule='Birge-Rozenholc penalized likelihood; search 1..floor(n/log(n))',
        density_floor=1e-12,histogram_edge_roundoff_multiplier=64,
        scope='Normal-FIT only; fixed during monitoring.')
    return model,metadata


def score(model,X):
    X=np.asarray(X,float);single=X.ndim==1
    if single:X=X[None]
    if X.ndim!=2 or X.shape[1]!=len(model['center']) or not np.isfinite(X).all():raise ValueError('Finite fitted-dimension feature rows required')
    Z=(X-model['center'])/model['scale'];out=np.zeros(len(X))
    for v,edge,pdf,b in zip(model['projections'],model['edges'],model['density'],model['bins']):
        out+=projected_nll(np.sum(Z*v[None,:],axis=1),edge[:int(b)+1],pdf[:int(b)])
    result=out/len(model['bins'])
    return float(result[0]) if single else result
