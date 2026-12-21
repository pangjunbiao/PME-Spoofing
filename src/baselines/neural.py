"""Standalone neural threshold policy. No GSD accumulation or short corroboration."""
import numpy as np
def threshold_rule(t,score,threshold=1.):
    finite=np.isfinite(score);alarm=np.zeros(score.shape,bool);until=np.full(len(score),-np.inf);ready=np.zeros_like(alarm)
    for k,tt in enumerate((t-t[0])/1e9):
        ok=finite[:,k]&(tt>=until);a=ok&(score[:,k]>threshold);alarm[:,k]=a;ready[:,k]=ok;until[a]=tt+60.
    s=np.where(ready,score/threshold,np.nan)
    return dict(time_ns=t,score=s,ranking_score_pre_shared_holdoff=s.copy(),alarm=alarm,available=finite)
