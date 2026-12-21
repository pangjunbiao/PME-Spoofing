import numpy as np
from .native import NS


def trace(t,score,guard,wait_s=60.):
    score=np.asarray(score);ratio=score/float(guard)
    candidate=np.isfinite(ratio)&(ratio>1.);alarm=np.zeros_like(candidate)
    last=np.full(len(score),-(1<<62),np.int64)
    for k,now in enumerate(t):
        emit=candidate[:,k]&(now-last>=int(wait_s*NS));alarm[emit,k]=True;last[emit]=now
    return dict(time_ns=t,score=ratio,raw_candidate=candidate,alarm=alarm,available=np.isfinite(ratio))
