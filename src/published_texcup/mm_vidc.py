"""Ma, Lu and Li, NAVIGATION 2026, DOI 10.33012/navi.789, Eq.5--16.

Disclosed PVT adapter: matched interval-average increments, horizontal joint
testing, and normal-FIT GLS covariance for correlated position differences.
No original chi-square/CFAR guarantee is imported. Orders 1/2 are variants
of ONE published approach, not two independent SOTA papers.
"""
from functools import lru_cache
import numpy as np
from src.independent.navigation import rotate
from src.published_texcup.motion import velocity, heading_offsets


def windows(g, physical, positions, rows=10, minimum_speed=.5):
    v, vg = velocity(g, positions); offset = heading_offsets(g, positions, physical, minimum_speed)
    b, n, _ = v.shape; result = np.full((b, n, rows, 2), np.nan)
    dv = np.zeros_like(v); dv[:, 2:] = np.diff(v[:, 1:], axis=1)
    adt = physical['acceleration_local_mps2']*physical['dt_s'][:, None]
    # A position secant is an average, not endpoint velocity. For constant
    # acceleration within each interval the matching increment is this half sum.
    change = np.zeros((n, 2)); change[2:] = .5*(adt[1:-1]+adt[2:])
    good = vg & physical['available']
    for k in range(rows+1, n):
        anchor = k-rows
        if not np.all(good[anchor:k+1]) or physical['segment'][anchor] != physical['segment'][k]: continue
        ok = np.isfinite(offset[:, anchor])
        if not ok.any(): continue
        heading = offset[ok, anchor]+physical['interval_heading_rad'][anchor]
        observed = rotate(dv[ok, anchor+1:k+1], -heading[:, None])
        inertial = rotate(change[anchor+1:k+1], -physical['interval_heading_rad'][anchor])
        result[ok, k] = observed-inertial[None]
    return result


def covariance_fit(normal_windows, shrinkage=.1):
    x = normal_windows[0].reshape(len(normal_windows[0]), -1); x = x[np.isfinite(x).all(1)]
    if len(x) < max(100, 5*x.shape[1]): raise ValueError('Too few normal-FIT VIDC windows')
    cov = np.atleast_2d(np.cov(x, rowvar=False)); diagonal = np.maximum(np.diag(cov), 1e-6)
    cov = (1-shrinkage)*cov+shrinkage*np.diag(diagonal)
    cov += np.eye(len(diagonal))*max(1e-9, float(np.mean(diagonal))*1e-6)
    return dict(center=np.mean(x, axis=0).tolist(), cholesky=np.linalg.cholesky(cov).tolist(),
        normal_rows=len(x), dimensions=x.shape[1], shrinkage=shrinkage,
        theoretical_false_alarm_guarantee=False)


def statistic(time_ns, observations, covariance, order):
    x = np.asarray(observations, float); b, n, m, d = x.shape
    if d != 2 or (order is not None and not 0 <= order < m-1): raise ValueError('Invalid model order')
    center = np.asarray(covariance['center']); chol = np.asarray(covariance['cholesky'])
    inv = np.linalg.solve(chol, np.eye(len(chol))); score = np.full((b, n), np.nan)
    @lru_cache(maxsize=128)
    def basis(ages):
        t = np.asarray(ages, float)/1e9; t = (t-t.mean())/max(float(np.ptp(t)), 1e-9)
        design = np.kron(np.vander(t, order+1, increasing=True), np.eye(2))
        q, r = np.linalg.qr(inv@design, mode='reduced')
        if np.linalg.matrix_rank(r) != design.shape[1]: raise ValueError('Rank deficient polynomial')
        return q
    for k in range(m+1, n):
        good = np.isfinite(x[:, k]).all(axis=(1, 2))
        if not good.any(): continue
        z = (x[good, k].reshape(-1, 2*m)-center)@inv.T
        if order is not None:
            ages = tuple(int(v)-int(time_ns[k]) for v in time_ns[k-m+1:k+1]); z = z@basis(ages)
        score[good, k] = np.sum(z*z, axis=1)
    return score
