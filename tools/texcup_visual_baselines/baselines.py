"""Independent GNSS--VO baselines; no PME, IMU, labels or reference inputs.

PTC is a detector/alignment adapter of Song et al. (2022), not a
reproduction of their visual front end or full navigation optimizer.
"""
from __future__ import annotations

import numpy as np
import source_cusum


def _batch_positions(positions):
    x = np.asarray(positions, dtype=float)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[2] != 2:
        raise ValueError('Horizontal GNSS positions must have shape [cases, epochs, 2]')
    return x


def _orthogonal_rows(gnss, camera):
    """Exact metric 2-D -> 3-D Procrustes fit, without a scale coefficient."""
    cross = np.swapaxes(gnss, -1, -2) @ camera
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return u @ vt


def point_support(g, camera):
    t = np.asarray(g['time_ns'], np.int64)
    receipt = np.asarray(camera['available_ns'], np.int64)
    ok = (np.asarray(g['usable'], bool) & np.asarray(camera['supported'], bool)
          & np.isfinite(camera['position']).all(axis=1)
          & (receipt >= t) & (receipt <= int(t[-1]))
          & (receipt - t <= 1_100_000_000))
    if np.any(np.diff(receipt) <= 0):
        raise ValueError('Ordered one-to-one receipt timestamps are required')
    return ok


def velocity_innovations(g, camera, positions, horizon):
    """Current discrepancy evaluated with a rotation fitted to PAST intervals."""
    x = _batch_positions(positions)
    n = len(g['time_ns']); h = int(horizon)
    if x.shape[1] != n or h < 2:
        raise ValueError('Bad stream size or horizon')
    dt = np.diff(g['time_ns']) / 1e9
    gv = np.full_like(x, np.nan)
    gv[:, 1:] = np.diff(x, axis=1) / dt[None, :, None]
    vv = np.asarray(camera['velocity'], float)
    base = point_support(g, camera)
    interval = (base & np.asarray(camera['interval_supported'], bool)
                & np.isfinite(vv).all(1))
    interval[0] = False
    interval[1:] &= (base[:-1] & (dt > 0) & (dt <= 2.5)
                     & (camera['segment'][1:] == camera['segment'][:-1]))
    residual = np.full_like(x, np.nan)
    ok = np.zeros((len(x), n), bool)
    sigma = np.full(n, np.nan)
    sigma[1:] = np.maximum(0.03, np.sqrt(
        np.asarray(g['position_scale_m'])[1:] ** 2
        + np.asarray(g['position_scale_m'])[:-1] ** 2) / dt)
    for k in range(h + 1, n):
        if not interval[k - h:k + 1].all():
            continue
        if np.any(camera['segment'][k - h:k + 1] != camera['segment'][k]):
            continue
        past_g = gv[:, k - h:k]
        past_v = np.broadcast_to(vv[k - h:k], (len(x), h, 3))
        finite = np.isfinite(past_g).all(axis=(1, 2)) & np.isfinite(gv[:, k]).all(1)
        if not finite.any():
            continue
        q = _orthogonal_rows(past_g[finite], past_v[finite])
        predicted = np.einsum('d,bjd->bj', vv[k], q)
        residual[finite, k] = (gv[finite, k] - predicted) / sigma[k]
        ok[finite, k] = True
    return dict(time_ns=np.asarray(camera['available_ns'], np.int64),
                measurement_ns=np.asarray(g['time_ns'], np.int64),
                residual=residual, available=ok)


def fit_whitener(residual, available):
    a = np.asarray(residual, float)[np.asarray(available, bool)]
    if len(a) < 30 or not np.isfinite(a).all():
        raise ValueError('At least 30 supported normal innovations required')
    centre = np.median(a, axis=0)
    spread = np.maximum.reduce((1.4826 * np.median(np.abs(a - centre), axis=0),
                                np.std(a, axis=0) / 4., np.full(2, 1e-3)))
    z = np.clip((a - centre) / spread, -12., 12.)
    cov = np.cov(z, rowvar=False)
    cov = 0.9 * cov + 0.1 * np.eye(2)
    value, vector = np.linalg.eigh(cov)
    whitening = (vector / np.sqrt(np.maximum(value, 1e-6))[None]) @ vector.T
    return dict(centre=centre.tolist(), spread=spread.tolist(),
                whitening=whitening.tolist(), normal_rows=len(a))


def whiten(rep, calibration):
    z = ((rep['residual'] - np.asarray(calibration['centre']))
         / np.asarray(calibration['spread'])) @ np.asarray(calibration['whitening'])
    return dict(time_ns=rep['time_ns'], innovation=z, available=rep['available'])


def fit_cusum_guard(rep, parameter, persistence):
    score, _ = source_cusum.statistic(rep, 'CUSUM', parameter, persistence)
    finite = score[np.isfinite(score)]
    if not len(finite):
        raise ValueError('No finite normal CUSUM scores')
    level = float(np.max(finite))
    return level + max(1e-6, abs(level) * 1e-6)


def cusum_trace(g, camera, positions, model, representation=None):
    rep = velocity_innovations(g, camera, positions, model['horizon']) if representation is None else representation
    z = whiten(rep, model['normalization'])
    trace = source_cusum.run(z, 'CUSUM', model['mean_shift'], model['confirmation'], model['guard'])
    trace['measurement_ns'] = rep['measurement_ns']
    trace['innovation'] = z['innovation']
    return trace


def _alignment(gnss, camera):
    """Map EN into camera coordinates; inverse projection predicts EN.

    The row-orthogonal fit minimizes ||(G-Gbar) Q - (V-Vbar)||^2.
    Fitting an arbitrary 3x2 projection by the reverse SVD is NOT used.
    """
    gm = gnss.mean(axis=1)
    vm = camera.mean(axis=1)
    q = _orthogonal_rows(gnss - gm[:, None], camera - vm[:, None])
    return q, gm, vm


def _reports(t, candidate):
    return source_cusum.reports(t, candidate, wait_s=60.)


def ptc_trace(g, camera, positions, model):
    """Causal detector-only PTC-SLM adapter, evaluated at actual receipt time.

    Current verification always uses the PREVIOUS accepted-data alignment.
    Rejected GNSS fixes never enter alignment fitting. Report suppression
    never changes rejection decisions. W is a trailing count of supported
    consecutive innovations; its output is NOT backdated to its start.
    """
    x = _batch_positions(positions)
    b, n, _ = x.shape
    h = int(model['alignment_rows']); w = int(model['cumulative_rows'])
    ed = float(model['instant_threshold_m']); es = float(model['sum_threshold_m'])
    if h < 3 or w < 1 or ed <= 0 or es <= 0:
        raise ValueError('Invalid PTC parameters')
    t = np.asarray(camera['available_ns'], np.int64)
    base = point_support(g, camera)
    buf_g = np.zeros((b, h, 2)); buf_v = np.zeros((b, h, 3))
    count = np.zeros(b, int); ptr = np.zeros(b, int)
    q = np.zeros((b, 2, 3)); gm = np.zeros((b, 2)); vm = np.zeros((b, 3))
    residual_ring = np.full((b, w), np.nan)
    available = np.zeros((b, n), bool); accepted = np.zeros((b, n), bool)
    candidate = np.zeros((b, n), bool); error = np.full((b, n), np.nan)
    accumulated = np.full((b, n), np.nan); prediction = np.full((b, n, 2), np.nan)
    accepted_count = np.zeros((b, n), np.int16)
    instant_hit = np.zeros((b, n), bool); cumulative_hit = np.zeros((b, n), bool)
    active_segment = None
    for k in range(n):
        if not base[k]:
            residual_ring[:] = np.nan
            accepted_count[:, k] = count
            continue
        seg = int(camera['segment'][k])
        if seg != active_segment:
            count[:] = 0; ptr[:] = 0; residual_ring[:] = np.nan
            active_segment = seg
        finite = np.isfinite(x[:, k]).all(1)
        initialized = finite & (count >= h)
        initializing = finite & ~initialized
        if initialized.any():
            idx = np.flatnonzero(initialized)
            pred = np.einsum('bd,bjd->bj', camera['position'][k] - vm[idx], q[idx]) + gm[idx]
            r = np.linalg.norm(x[idx, k] - pred, axis=1)
            prediction[idx, k] = pred; error[idx, k] = r
            residual_ring[idx] = np.roll(residual_ring[idx], -1, axis=1)
            residual_ring[idx, -1] = r
            full = np.isfinite(residual_ring[idx]).all(1)
            total = np.where(full, residual_ring[idx].sum(1), np.nan)
            accumulated[idx, k] = total
            instant_hit[idx, k] = r > ed
            cumulative_hit[idx, k] = full & (total > es)
            candidate[idx, k] = instant_hit[idx, k] | cumulative_hit[idx, k]
            available[idx, k] = True
        good = initializing | (initialized & ~candidate[:, k])
        ids = np.flatnonzero(good)
        accepted[ids, k] = True
        if len(ids):
            buf_g[ids, ptr[ids]] = x[ids, k]
            buf_v[ids, ptr[ids]] = camera['position'][k]
            ptr[ids] = (ptr[ids] + 1) % h
            count[ids] = np.minimum(h, count[ids] + 1)
            update = ids[count[ids] >= h]
            if len(update):
                q[update], gm[update], vm[update] = _alignment(buf_g[update], buf_v[update])
        accepted_count[:, k] = count
    ratio = np.fmax(error / ed, accumulated / es)
    ratio[~available] = np.nan
    return dict(time_ns=t, measurement_ns=np.asarray(g['time_ns'], np.int64),
                available=available, alarm=_reports(t, candidate),
                raw_candidate=candidate, score=ratio,
                instant_error_m=error, cumulative_error_m=accumulated,
                instant_hit=instant_hit, cumulative_hit=cumulative_hit,
                accepted_for_alignment=accepted, alignment_row_count=accepted_count,
                previous_alignment_prediction_EN_m=prediction)


def fit_ptc(g, camera, alignment_rows, cumulative_rows):
    """Observed-normal zero-alarm calibration; no attack labels required."""
    model = dict(alignment_rows=int(alignment_rows), cumulative_rows=int(cumulative_rows),
                 instant_threshold_m=float('inf'), sum_threshold_m=float('inf'))
    normal = ptc_trace(g, camera, g['position_EN_m'], model)
    r = normal['instant_error_m'][0]
    good = np.isfinite(r)
    if good.sum() < 30:
        raise ValueError('Insufficient supported normal PTC innovations')
    sigma_g = float(np.median(np.asarray(g['position_scale_m'])[good]))
    sigma_diff = float(np.sqrt(np.mean(r[good] ** 2) / 2.))
    sigma_v = float(np.sqrt(max(sigma_diff ** 2 - sigma_g ** 2, 1e-8)))
    base_ed = max(3. * (sigma_g + sigma_v), 1e-6)
    base_es = max(cumulative_rows * sigma_v, 1e-6)
    sums = normal['cumulative_error_m'][0]
    values = sums[np.isfinite(sums)]
    if not len(values):
        raise ValueError('No complete normal cumulative window')
    multiplier = max(float(r[good].max()) / base_ed, float(values.max()) / base_es, 1e-6)
    multiplier = multiplier * (1. + 1e-6) + 1e-8
    model.update(instant_threshold_m=base_ed * multiplier,
                 sum_threshold_m=base_es * multiplier,
                 normal_sigma_G_m=sigma_g, normal_effective_sigma_V_m=sigma_v,
                 normal_sigma_difference_m=sigma_diff,
                 normal_multiplier=multiplier,
                 normal_supported_innovations=int(good.sum()),
                 normal_max_error_m=float(r[good].max()), normal_max_sum_m=float(values.max()))
    closed = ptc_trace(g, camera, g['position_EN_m'], model)
    if closed['raw_candidate'].any() or closed['alarm'].any():
        raise AssertionError('Closed-loop normal calibration is inconsistent')
    return model
