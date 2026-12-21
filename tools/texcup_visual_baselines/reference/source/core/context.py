"""Frozen IMU-only context; no GNSS numerical inputs or online labels."""
import numpy as np
CONFIG={"low_motion_score_cut":0.95}

def need(condition,message):
    if not bool(condition): raise ValueError(message)

def features(factor):
    """Only current/past M1 factors. No GNSS numerical values or quality."""
    n=len(factor['time_ns']); h=np.maximum(factor['actual_duration_s'],1e-5)
    beta=np.nan_to_num(factor['beta_corrected_mps']/h[:,None])
    R=factor['delta_R']
    omega=np.c_[R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]]/h[:,None]/2
    base=np.nan_to_num(np.c_[beta,omega,np.linalg.norm(beta,axis=1),np.linalg.norm(omega,axis=1)])
    cols=[base]
    for size in [3,10,30]:
        hist=np.vstack([np.repeat(base[:1],size-1,axis=0),base])
        S=np.r_[np.zeros((1,base.shape[1])),np.cumsum(hist,axis=0)]
        S2=np.r_[np.zeros((1,base.shape[1])),np.cumsum(hist**2,axis=0)]
        avg=(S[size:]-S[:-size])/size
        var=np.maximum(0.,(S2[size:]-S2[:-size])/size-avg**2)
        cols.extend([avg,np.sqrt(var),base-avg])
    valid=np.asarray(factor['available'],bool).copy()
    # A feature context never crosses missing/nonconsecutive factor support.
    consecutive=valid & (factor['anchor_index']==np.maximum(np.arange(n)-1,0))
    prefix=np.r_[0,np.cumsum(~consecutive)]
    a=np.maximum(np.arange(n)-29,0)
    context=(np.arange(n)>=29)&((prefix[np.arange(n)+1]-prefix[a])==0)
    return np.concatenate(cols,axis=1),context

def predict_forest(X,model):
    """Portable exported ExtraTrees probabilities; a score, not confidence."""
    X=np.asarray(X,np.float32); total=np.zeros(len(X))
    for tree in range(model['left'].shape[0]):
        node=np.zeros(len(X),np.int32)
        for _ in range(int(model['max_depth'])+2):
            left=model['left'][tree,node]; active=left>=0
            if not active.any(): break
            ix=np.flatnonzero(active); current=node[ix]
            goleft=X[ix,model['feature'][tree,current]]<=model['threshold'][tree,current]
            node[ix]=np.where(goleft,model['left'][tree,current],model['right'][tree,current])
        total+=model['probability'][tree,node]
    return total/model['left'].shape[0]

def motion_context(factor,model):
    t=np.asarray(factor['time_ns'],np.int64);n=len(t)
    need(n>0 and np.all(np.diff(t)>0),'Ordered factor timestamps required')
    X,supported=features(factor); score=predict_forest(X,model);score[~supported]=0.
    R=np.zeros((n,3,3));R[0]=np.eye(3);segment=np.zeros(n,np.int32)
    up=np.full((n,3),np.nan);ready=np.zeros(n,bool);latest=np.full(n,-1,np.int64)
    axis_max=np.full(n,np.nan)
    current=None; context_time=-1
    for k in range(1,n):
        good=bool(factor['available'][k]) and int(factor['anchor_index'][k])==k-1
        if not good:
            segment[k]=segment[k-1]+1;R[k]=np.eye(3);current=None;context_time=-1
        else:
            segment[k]=segment[k-1];R[k]=R[k-1]@factor['delta_R'][k]
            U=factor['uncertainty_region_shape_m2ps2'][k]
            if np.isfinite(U).all():axis_max[k]=np.sqrt(max(0.,float(np.linalg.eigvalsh(U).max())))
        if k>=5 and segment[k-5]==segment[k] and np.min(score[k-5:k+1])>CONFIG['low_motion_score_cut']:
            ix=np.arange(k-4,k+1);h=factor['actual_duration_s'][ix]
            g=np.einsum('nij,nj->ni',R[ix],factor['beta_corrected_mps'][ix]/h[:,None]).mean(0)
            norm=np.linalg.norm(g)
            if np.isfinite(norm) and norm>1.:
                current=g/norm;context_time=int(t[k])
        if current is not None:
            up[k]=current;ready[k]=True;latest[k]=context_time
    return dict(time_ns=t,R=R,segment=segment,up=up,ready=ready,
        low_motion_score=score,feature_context_supported=supported,
        gravity_context_time_ns=latest,m1_largest_region_axis_mps=axis_max)
