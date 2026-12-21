"""Short-window IMU factors only. No absolute velocity, detector, reference or GNSS values.
Established exact held-sample integration reused from the checked earlier implementation.
"""
import math
import numpy as np
NS=1000000000

def need(condition, message):
    if not bool(condition):
        raise ValueError(message)

def skew(w):
    x,y,z = w
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])

def zoh_matrices(omega, h):
    """Exact Exp, integral Exp, double integral Exp for held omega.

    J1 = integral_0^h Exp(skew(omega)*s) ds.
    J2 = integral_0^h (h-s)*Exp(skew(omega)*s) ds.
    """
    v = np.asarray(omega, float)*h
    theta2 = float(v@v)
    if theta2 < 1e-6:
        s = 1-theta2/6+theta2**2/120-theta2**3/5040
        c1 = .5-theta2/24+theta2**2/720-theta2**3/40320
        c2 = 1/6-theta2/120+theta2**2/5040-theta2**3/362880
        c3 = 1/24-theta2/720+theta2**2/40320-theta2**3/3628800
    else:
        theta = math.sqrt(theta2)
        s = math.sin(theta)/theta
        c1 = (1-math.cos(theta))/theta2
        c2 = (theta-math.sin(theta))/(theta2*theta)
        c3 = (.5*theta2+math.cos(theta)-1)/(theta2**2)
    K = skew(v); K2 = K@K; I = np.eye(3)
    return I+s*K+c1*K2, h*(I+c1*K+c2*K2), h*h*(.5*I+c2*K+c3*K2)

def causal_prefix(times, force, gyro, flags, queries, first, stop, gyro_zero,
                  hold_s=.02, force_history_s=1., min_force_samples=80, log=None):
    """IMU-only prefix, restarted at the declared role boundary.

    Zero-order hold uses only the latest already measured sample. Expiration is
    based on its age, never on a future gap duration. Broken intervals restart a
    segment; across-segment factors are unavailable. No sensor values are filled.
    V/P have force plus three unit-bias columns; this gives an exact constant
    accelerometer-bias Jacobian under the held angular-rate model.
    """
    t = np.asarray(times, np.int64); q = np.asarray(queries, np.int64)
    need(np.all(np.diff(t)>0) and np.all(np.diff(q)>0), 'Ordered unique times required')
    need(0<=first<stop<=len(t) and int(t[first])<=int(q[0]), 'No permitted past IMU at role start')
    need(np.asarray(force).shape==(len(t),3) and np.asarray(gyro).shape==(len(t),3), 'Bad IMU shape')
    hold = int(round(hold_s*NS)); n = len(q)
    Rq=np.full((n,3,3),np.nan);Vq=np.full((n,3,4),np.nan);Pq=np.full((n,3,4),np.nan)
    seg=np.full(n,-1,np.int32);good_q=np.zeros(n,bool);latest=np.full(n,-1,np.int64)
    omega_q=np.full((n,3),np.nan);bin_max=np.zeros(n)
    R=np.eye(3);V=np.zeros((3,4));P=np.zeros((3,4));i=first;now=int(t[i])
    sid=0;broken=False;last_log=first;interval_max=0.
    while i+1<stop and t[i+1]<=now:i+=1
    for j,qt in enumerate(q):
        qt=int(qt)
        while now<qt:
            valid=bool((int(flags[i])&31)==0 and np.isfinite(force[i]).all() and np.isfinite(gyro[i]).all())
            expiry=int(t[i])+hold
            nxt=int(t[i+1]) if i+1<stop else qt+hold+1
            end=min(qt,nxt)
            if valid and not broken and now<expiry:
                end=min(end,expiry)
                h=(end-now)/NS
                w=np.asarray(gyro[i])-gyro_zero
                E,J1,J2=zoh_matrices(w,h)
                payload=np.column_stack((force[i],np.eye(3)))
                A1=R@J1@payload;A2=R@J2@payload
                P=P+V*h+A2;V=V+A1;R=R@E
                interval_max=max(interval_max,float(np.linalg.norm(force[i])))
                now=end
            else:
                broken=True;now=end
            if i+1<stop and now==int(t[i+1]):
                i+=1
                valid_new=bool((int(flags[i])&31)==0 and np.isfinite(force[i]).all() and np.isfinite(gyro[i]).all())
                if broken and valid_new:
                    sid+=1;R=np.eye(3);V.fill(0);P.fill(0);broken=False
                if not valid_new:broken=True
                if i-last_log>=100000:
                    if log:log('  Native causal integration %d / %d'%(i-first,stop-first))
                    last_log=i
        valid=bool((int(flags[i])&31)==0 and np.isfinite(force[i]).all() and np.isfinite(gyro[i]).all())
        latest[j]=int(t[i]);age=qt-int(t[i])
        if valid and not broken and 0<=age<=hold:
            Rq[j]=R;Vq[j]=V;Pq[j]=P;seg[j]=sid;good_q[j]=True
            omega_q[j]=gyro[i]-gyro_zero
        bin_max[j]=max(interval_max,float(np.linalg.norm(force[i])) if valid else 0.)
        interval_max=0.
    # A causal force-direction PROXY only; never a true-gravity/stop assertion.
    eligible=((np.asarray(flags)&31)==0)&np.isfinite(force).all(axis=1)
    values=np.where(eligible[:,None],force,0.)
    sums=np.vstack((np.zeros((1,3)),np.cumsum(values,axis=0)))
    counts=np.r_[0,np.cumsum(eligible.astype(np.int64))]
    hi=np.searchsorted(t,q,side='right');lo=np.searchsorted(t,q-int(force_history_s*NS),side='left')
    lo=np.maximum(lo,first);hi=np.minimum(hi,stop)
    count=counts[hi]-counts[lo]
    means=np.full((n,3),np.nan);m=count>=min_force_samples
    means[m]=(sums[hi[m]]-sums[lo[m]])/count[m,None]
    return dict(time_ns=q.copy(),R=Rq,V=Vq,P=Pq,segment=seg,available=good_q,
                latest_IMU_ns=latest,omega=omega_q,force_proxy=means,force_proxy_samples=count,
                interval_force_max=bin_max)


def interval_factors(prefix, model, horizon_s=1.):
    q=prefix["time_ns"]
    anchor=np.searchsorted(q,q-int(round(horizon_s*NS)),side="right")-1
    aa=np.maximum(anchor,0); h=(q-q[aa])/NS
    valid=(anchor>=0)&(h>0)&(h<=horizon_s+1.5)&prefix["available"]&prefix["available"][aa]&(prefix["segment"]==prefix["segment"][aa])
    beta=np.einsum("nri,nr->ni",prefix["R"][aa],prefix["V"][:,:,0]-prefix["V"][aa,:,0])
    J=np.einsum("nri,nrj->nij",prefix["R"][aa],prefix["V"][:,:,1:]-prefix["V"][aa,:,1:])
    dR=np.einsum("nri,nrj->nij",prefix["R"][aa],prefix["R"])
    corrected=beta-np.einsum("nij,j->ni",J,np.asarray(model["bias"])); corrected[~valid]=np.nan
    return dict(time_ns=q.copy(),anchor_index=aa,actual_duration_s=h,beta_raw_mps=beta,beta_corrected_mps=corrected,bias_response_J_seconds=J,delta_R=dR,available=valid,uncertainty_region_shape_m2ps2=h[:,None,None]**2*model["quantile"]**2*np.asarray(model["cov"]))
