"""Camera-motion adaptation of protected fit evidence, with fixed geometry.

GNSS horizontal increments are aligned to metric 3-D visual increments by
a rectangular orthogonal fit. The protected scale removes the declared
temporal drift responses before its own independent alignment fit.
"""
from __future__ import annotations
import numpy as np


def orthogonal_fit(x, y):
    """Map two GNSS coordinates into 3-D with orthonormal rows."""
    u, _, vt = np.linalg.svd(np.swapaxes(x, -1, -2) @ y, full_matrices=False)
    return u @ vt


def projector(a):
    if a.shape[1] == 0:
        return np.eye(len(a)), 0
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    rank = int(np.sum(s > max(a.shape) * np.finfo(float).eps * max(1., s[0])))
    return np.eye(len(a)) - u[:, :rank] @ u[:, :rank].T, rank


def smooth_displacement(u):
    u = np.asarray(u, float)
    a = np.clip(u / 10., 0., 1.)
    return np.where(u <= 0, 0., np.where(u < 10., 10.*(a**3-.5*a**4), u-5.))


def window_geometry(times_ns, sigma, visual_velocity, rotations, regularizer=2.):
    t = (np.asarray(times_ns, np.int64) - int(times_ns[0])) / 1e9
    dt = np.diff(t)
    m = len(dt)
    if m < 18 or np.any(dt <= 0) or np.any(dt > 2.5):
        raise ValueError('Unsupported observation window')
    w = 1. / np.maximum(np.asarray(sigma, float), 1e-4)
    # The temporal span includes all rotation-increment components. A fixed
    # quadratic penalty constrains these nuisance coefficients in both fits.
    nuisance = (np.diff(rotations, axis=0) / dt[:, None, None]).reshape(m, 9)
    N = np.vstack((nuisance * w[:, None], regularizer * np.eye(9)))
    PN, _ = projector(N)
    columns = [np.ones(m)]
    for frac in (.2, .4, .6, .8):
        onset = frac * t[-1]
        columns.append(np.diff(smooth_displacement(t-onset)) / dt)
    for frac in (.35, .65):
        columns.append(np.diff(np.maximum(t-frac*t[-1], 0.)) / dt)
    H = np.column_stack(columns)
    G = np.vstack((H*w[:, None], np.zeros((9, H.shape[1]))))
    PA, rank = projector(np.column_stack((N, G)))
    Y = np.vstack((visual_velocity*w[:, None], np.zeros((9, 3))))
    projected_bank = PN @ G
    energy = np.sum(projected_bank**2, axis=0)
    return dict(w=w, PN=PN, PA=PA, G=G, Y=Y, YN=PN@Y,
                projected_bank=projected_bank, bank_energy=energy,
                divisor=max(1, 3*(m+9-rank)-3), intervals=m)


def protected_fit(gnss_velocity, geometry, floor=1e-8):
    X = np.asarray(gnss_velocity, float)
    single = X.ndim == 2
    if single:
        X = X[None]
    batches = len(X)
    X = np.concatenate((X*geometry['w'][None, :, None], np.zeros((batches, 9, 2))), axis=1)
    XN = np.einsum('ij,bjd->bid', geometry['PN'], X)
    YN = np.broadcast_to(geometry['YN'], (batches, *geometry['YN'].shape))
    alignment = orthogonal_fit(XN, YN)
    residual = XN @ alignment - YN
    J0 = np.sum(residual**2, axis=(1, 2))
    correlations = np.einsum('ik,bid->bkd', geometry['projected_bank'], residual)
    gains = np.sum(correlations**2, axis=2) / np.maximum(geometry['bank_energy'][None], 1e-20)
    gains[:, geometry['bank_energy'] < 1e-16] = 0.
    selected = np.argmax(gains, axis=1)
    gain = gains[np.arange(batches), selected]
    XP = np.einsum('ij,bjd->bid', geometry['PA'], X)
    YP = np.broadcast_to(geometry['PA'] @ geometry['Y'], (batches, *geometry['Y'].shape))
    protected_alignment = orthogonal_fit(XP, YP)
    projected_residual = XP @ protected_alignment - YP
    Jperp = np.sum(projected_residual**2, axis=(1, 2))
    unfloored = np.sqrt(np.maximum(Jperp, 0.) / geometry['divisor'])
    scale = np.maximum(float(floor), unfloored)
    d_camera = correlations[:, 0] / max(1e-20, geometry['bank_energy'][0])
    d_gnss = np.einsum('bi,bji->bj', d_camera, alignment)
    result = dict(evidence=np.sqrt(np.maximum(gain, 0.))/scale,
                  J0=J0, J1=np.maximum(J0-gain, 0.), Jperp=Jperp,
                  scale=scale, unfloored=unfloored, direction=d_gnss,
                  geometry=np.full(batches, geometry['bank_energy'][0]),
                  remaining=np.sqrt(np.maximum(J0-gain, 0.) / max(1, 3*geometry['intervals'])))
    return {k: v[0] for k, v in result.items()} if single else result


SHORT_FEATURE_NAMES = [
    'log_mean_normalized_velocity_residual', 'log_max_normalized_velocity_residual',
    'log_RMS_normalized_velocity_residual', 'log_median_normalized_velocity_residual',
    'signed_speed_difference', 'normalized_speed_difference',
    'log_motion_change_disagreement', 'log_visual_motion_change',
    'log_GNSS_motion_change', 'log_receiver_velocity_scale',
    'visual_support_fraction', 'visual_inlier_fraction', 'log_visual_speed',
]


def short_features(gnss_velocity, visual_velocity, sigma, inlier_fraction):
    """Past/current five-interval physical comparison; no headings supplied."""
    X = np.asarray(gnss_velocity, float)
    if X.ndim == 2:
        X = X[None]
    Y = np.broadcast_to(visual_velocity, (len(X), *visual_velocity.shape))
    L = orthogonal_fit(X, Y)
    errors = np.linalg.norm(X @ L - Y, axis=2) / np.maximum(sigma[None], 1e-4)
    vs = np.linalg.norm(visual_velocity, axis=1)
    gs = np.linalg.norm(X, axis=2)
    dvx = X[:, -2:].mean(1) - X[:, :2].mean(1)
    dvy = Y[:, -2:].mean(1) - Y[:, :2].mean(1)
    mismatch = np.linalg.norm(np.einsum('bi,bij->bj', dvx, L)-dvy, axis=1)
    sig = max(float(np.mean(sigma)), 1e-4)
    features = np.column_stack((
        np.log1p(errors.mean(1)), np.log1p(errors.max(1)),
        np.log1p(np.sqrt(np.mean(errors**2, axis=1))), np.log1p(np.median(errors, axis=1)),
        (gs.mean(1)-vs.mean()) / max(1., vs.mean()), (gs.mean(1)-vs.mean())/sig,
        np.log1p(mismatch/sig), np.log1p(np.linalg.norm(dvy, axis=1)),
        np.log1p(np.linalg.norm(dvx, axis=1)), np.full(len(X), np.log1p(sig)),
        np.ones(len(X)), np.full(len(X), np.mean(inlier_fraction)),
        np.full(len(X), np.log1p(vs.mean())),
    ))
    return np.clip(features, -20., 20.).astype(np.float32)
