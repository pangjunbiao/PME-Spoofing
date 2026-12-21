"""Ma Eqs. (5),(10)-(14), with explicit colored-PVT-noise GLS adaptation.

The previous iid derivative-noise adapter is retired. In this implementation
full three-dimensional gyro rotations are propagated across each finite window.
All orders are variants of one source, not separate published methods.
"""
import numpy as np
from scipy.linalg import solve_triangular
from .native import heading, initial_rotation, rotate, NS


def observation_windows(g, raw, p, cal, cfg, M):
    v,vg,course=heading(g,p,raw,cfg);b,n=v.shape[:2]
    out=np.full((b,n,2*M),np.nan)
    add=np.asarray(cal['body_force_add_mps2'])
    beta=raw['beta']+np.einsum('nij,j->ni',raw['Jv'],add)
    for k in range(M+2,n):
        a=k-M
        if not (np.all(raw['available'][a+1:k+1]) and np.all(vg[a:k+1])
                and np.all(np.diff(g['time_ns'][a-2:k+1])==NS)):
            continue
        ids=np.flatnonzero(np.isfinite(course[:,a]))
        if not len(ids):continue
        R=initial_rotation(raw['up'][a],course[ids,a],cal)
        values=[]
        for j in range(a+1,k+1):
            pred=np.einsum('bij,j->bi',R,beta[j])[:,:2]
            err=v[ids,j]-v[ids,j-1]-pred
            # Anchor-vehicle frame: same covariance representation for all
            # directions; isotropic receiver variance is rotation invariant.
            values.append(rotate(err,-course[ids,a]))
            R=R@raw['dR'][j]
        out[ids,k]=np.stack(values,axis=1).reshape(len(ids),2*M)
    return out


def derivative_matrix(M):
    # Delta of backward-quadratic endpoint velocities. Every coefficient is
    # explicit, including the induced shared-position temporal correlations.
    B=np.zeros((M,M+3))
    for i in range(M):B[i,i:i+4]=[-.5,2.5,-3.5,1.5]
    return B


def gnss_covariance(g,k,M):
    a=k-M-2
    variance=np.asarray(g['position_scale_m'][a:k+1])**2/2.
    B=derivative_matrix(M)
    return np.kron((B*variance[None])@B.T,np.eye(2))


def fit_covariance(g, observations, M, cfg):
    x=observations[0];good=np.isfinite(x).all(axis=1)
    X=x[good]
    if len(X)<max(100,4*2*M):raise ValueError('Insufficient normal FIT windows for covariance')
    center=X.mean(0);C=np.cov(X,rowvar=False)
    VG=sum(gnss_covariance(g,int(k),M) for k in np.flatnonzero(good))/len(X)
    # Separate the known position-difference covariance from the empirical
    # residual covariance. Eigenvalue truncation makes the remainder PSD;
    # fixed shrinkage and a numerical floor are recorded, never tuned on attacks.
    rest=(C-VG+C.T-VG.T)/2.;eig,U=np.linalg.eigh(rest)
    rest=(U*np.maximum(eig,cfg['covariance_floor']))@U.T
    shrink=cfg['covariance_shrinkage']
    rest=(1-shrink)*rest+shrink*np.diag(np.diag(rest))
    return dict(center=center.tolist(),inertial_model_covariance=rest.tolist(),
                normal_fit_windows=len(X),shrinkage=shrink,
                negative_raw_eigenvalues=int(np.sum(eig<0)),
                raw_min_eigenvalue=float(eig.min()),
                interpretation='Colored and heteroscedastic PVT adaptation; no real-data chi-square/CFAR guarantee')


def statistics(g, observations, calibration, M, orders):
    x=observations; b,n=x.shape[:2]
    CI=np.asarray(calibration['inertial_model_covariance']);center=np.asarray(calibration['center'])
    scores={o:np.full((b,n),np.nan) for o in orders}
    tt=np.linspace(-1,1,M)
    H={o:np.kron(np.vander(tt,o+1,increasing=True),np.eye(2)) for o in orders}
    for k in range(M+2,n):
        good=np.isfinite(x[:,k]).all(axis=1)
        if not good.any():continue
        C=CI+gnss_covariance(g,k,M)
        L=np.linalg.cholesky((C+C.T)/2.)
        Z=solve_triangular(L,(x[good,k]-center).T,lower=True).T
        for order in orders:
            design=solve_triangular(L,H[order],lower=True)
            Q=np.linalg.qr(design,mode='reduced')[0]
            scores[order][good,k]=np.sum((Z@Q)**2,axis=1)
    return scores
