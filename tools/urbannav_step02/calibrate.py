"""Normal-only UrbanNav sensor calibration; no detector and no attack fitting.

RFU means x right, y forward, z up. Reference data are offline targets.
Only Medium-Urban-1 may supply those targets. Deep reference is never opened.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

NS = 1_000_000_000


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    (data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)).to_csv(path, index=False, float_format='%.15g')


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def stats(values):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(count=0)
    return dict(count=int(len(a)), median=float(np.median(a)),
                rms=float(np.sqrt(np.mean(a*a))), p95=float(np.quantile(a, .95)),
                maximum=float(np.max(a)))


def rfu_to_local_enu(roll_deg, pitch_deg, heading_deg):
    """Same DCM as the dataset authors' convert_novatel_to_pose.py.

    Heading is clockwise from north; roll is about +y; pitch about +x.
    This is Rz(-heading) Rx(pitch) Ry(roll), not a ZYX yaw-pitch-roll map.
    """
    angles = np.column_stack([-np.atleast_1d(heading_deg),
                              np.atleast_1d(pitch_deg), np.atleast_1d(roll_deg)])
    return Rotation.from_euler('ZXY', angles, degrees=True).as_matrix()


def ecef_to_enu_rotation(lat_deg, lon_deg):
    lat, lon = np.broadcast_arrays(np.deg2rad(np.atleast_1d(lat_deg)),
                                  np.deg2rad(np.atleast_1d(lon_deg)))
    sa, ca, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.stack([np.stack([-so, co, np.zeros_like(so)], axis=-1),
                     np.stack([-sa*co, -sa*so, ca], axis=-1),
                     np.stack([ca*co, ca*so, sa], axis=-1)], axis=-2)


def body_rotations_in_fixed_enu(ref, frame):
    r_local = rfu_to_local_enu(ref.roll_deg, ref.pitch_deg, ref.heading_deg)
    r0 = ecef_to_enu_rotation(frame['latitude_deg'], frame['longitude_deg'])[0]
    rl = ecef_to_enu_rotation(ref.latitude_deg, ref.longitude_deg)
    local_to_fixed = r0[None] @ np.swapaxes(rl, 1, 2)
    return local_to_fixed @ r_local, local_to_fixed[:, :, 2]


def inverse_transform(t):
    t = np.asarray(t, float)
    out = np.eye(4)
    out[:3, :3] = t[:3, :3].T
    out[:3, 3] = -t[:3, :3].T @ t[:3, 3]
    return out


def resolve_geometry(parsed):
    """Resolve the published FROM-first TO-second names explicitly.

    ANTENNA_T_IMU maps antenna coordinates into the native IMU frame.
    body_T_SPAN maps the IMU body into SPAN coordinates and must be inverted.
    The authors' LiDAR-to-SPAN z=+0.42 m corroborates +0.28 + +0.14.
    """
    m = parsed['matrices']
    ant_to_imu = np.asarray(m['ANTENNA_T_IMU'], float)
    imu_to_span = np.asarray(m['body_T_SPAN'], float)
    span_to_imu = inverse_transform(imu_to_span)
    if not np.allclose(ant_to_imu[:3, :3], np.eye(3), atol=1e-8):
        raise ValueError('A new antenna/IMU rotation requires explicit review')
    if not np.allclose(span_to_imu[:3, :3], np.eye(3), atol=1e-8):
        raise ValueError('A new SPAN/IMU mounting rotation requires explicit review')
    if 'CENTER_LiDAR_T_IMU' in m:
        lidar_to_span = imu_to_span @ np.asarray(m['CENTER_LiDAR_T_IMU'], float)
        if not np.allclose(lidar_to_span[:3, 3], [0, 0, .42], atol=1e-8):
            raise ValueError('Published LiDAR/SPAN transform-chain cross-check failed')
    r_ant = ant_to_imu[:3, 3]
    r_span = span_to_imu[:3, 3]
    return dict(antenna_origin_in_imu_m=r_ant.tolist(),
                span_origin_in_imu_m=r_span.tolist(),
                span_to_imu_displacement_rfu_m=(-r_span).tolist(),
                span_to_antenna_displacement_rfu_m=(r_ant-r_span).tolist(),
                native_imu_to_reference_body_rotation=np.eye(3).tolist(),
                native_forward_axis=[0., 1., 0.], native_right_axis=[1., 0., 0.],
                matrix_names_mean='FROM_FIRST_FRAME_TO_SECOND_FRAME_AS_PUBLISHED',
                lidar_to_span_chain_crosscheck_m=[0., 0., .42],
                note='Use directions, not a generic interpretation of the matrix names')


def split_bounds(gnss_t, imu_t, reference_t, cfg):
    start = max(int(gnss_t[0]), int(imu_t[0]), int(reference_t[0]))
    end = min(int(gnss_t[-1]), int(imu_t[-1]), int(reference_t[-1]))
    boundary = start + int((end-start)*cfg['normal_fit_fraction'])
    purge = round(cfg['boundary_purge_s']*NS)
    if boundary-purge <= start+purge or boundary+purge >= end-purge:
        raise ValueError('Insufficient duration for purged normal fit and check')
    return dict(common_start_ns=start, common_end_ns=end, boundary_ns=boundary,
                fit_start_ns=start+purge, fit_end_ns=boundary-purge,
                check_start_ns=boundary+purge, check_end_ns=end-purge,
                fraction=cfg['normal_fit_fraction'], purge_s=cfg['boundary_purge_s'])


def startup_correction(imu, cfg):
    t = imu['time_ns']
    first = int(np.flatnonzero(imu['valid'])[0])
    a = int(t[first]); b = a + round(cfg['startup_duration_s']*NS)
    ix = np.flatnonzero((t >= a) & (t < b) & (imu['available_time_ns'] <= b))
    if len(ix) < cfg['startup_minimum_samples'] or not imu['valid'][ix].all():
        raise ValueError('Trusted IMU startup prefix lacks valid support')
    if np.any(np.diff(t[ix]) > round(cfg['maximum_imu_hold_s']*NS)):
        raise ValueError('A support break crosses the trusted startup prefix')
    # Time weighting matches the held-sample integration convention.
    right = np.minimum(np.r_[t[ix[1:]], b], t[ix]+round(cfg['maximum_imu_hold_s']*NS))
    dt = (right-t[ix])/NS
    if abs(float(dt.sum())-cfg['startup_duration_s']) > 1e-9:
        raise ValueError('Trusted startup prefix does not have complete causal support')
    gyro = imu['gyro_radps'][ix]; force = imu['force_mps2'][ix]
    bg = np.average(gyro, axis=0, weights=dt)
    sd = np.sqrt(np.average((gyro-bg)**2, axis=0, weights=dt))
    fn = np.linalg.norm(force, axis=1)
    fnmean = float(np.average(fn, weights=dt))
    fnstd = float(np.sqrt(np.average((fn-fnmean)**2, weights=dt)))
    lo, hi = cfg['startup_force_norm_range_mps2']
    gates = dict(mean_gyro=bool(np.linalg.norm(bg) <= cfg['startup_max_mean_gyro_norm_radps']),
                 gyro_variation=bool(np.max(sd) <= cfg['startup_max_axis_gyro_std_radps']),
                 force_norm=bool(lo <= fnmean <= hi),
                 force_variation=bool(fnstd <= cfg['startup_max_force_norm_std_mps2']))
    if not all(gates.values()):
        raise ValueError('IMU-only startup plausibility gates failed: '+str(gates))
    return bg, dict(start_ns=a, calibration_available_ns=b, duration_s=float(dt.sum()),
                    samples=int(len(ix)), correction_radps=bg.tolist(),
                    axis_gyro_std_radps=sd.tolist(), mean_force_norm_mps2=fnmean,
                    force_norm_std_mps2=fnstd, gates=gates,
                    trusted_prefix_assumption=True,
                    gate_is_certified_standstill=False,
                    inputs='NATIVE_IMU_ONLY; NO GNSS OR REFERENCE SPEED')


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def rotation_integral(omega, duration):
    """Exact integral of exp([omega]x s) under a held angular rate."""
    w = np.asarray(omega, float); dt = float(duration)
    wnorm = float(np.linalg.norm(w)); theta = wnorm*dt
    z = skew(w*dt)
    if abs(theta) < 1e-4:
        aa = .5-theta*theta/24+theta**4/720
        bb = 1/6-theta*theta/120+theta**4/5040
    else:
        aa = (1-np.cos(theta))/(theta*theta)
        bb = (theta-np.sin(theta))/(theta**3)
    return dt*(np.eye(3)+aa*z+bb*(z@z))


class FactorIntegrator:
    def __init__(self, imu, bg, hold_s, available_after_ns):
        self.imu = imu; self.bg = np.asarray(bg, float)
        self.hold_ns = round(hold_s*NS); self.available_after_ns = int(available_after_ns)
        t = imu['time_ns']
        dt = np.minimum(np.r_[np.diff(t), self.hold_ns], self.hold_ns)/NS
        v = (imu['gyro_radps']-self.bg)*dt[:, None]
        self.E = Rotation.from_rotvec(v).as_matrix()
        theta = np.linalg.norm(v, axis=1)
        aa = np.empty_like(theta); bb = np.empty_like(theta)
        small = theta < 1e-4
        aa[small] = .5-theta[small]**2/24+theta[small]**4/720
        bb[small] = 1/6-theta[small]**2/120+theta[small]**4/5040
        aa[~small] = (1-np.cos(theta[~small]))/theta[~small]**2
        bb[~small] = (theta[~small]-np.sin(theta[~small]))/theta[~small]**3
        z = np.zeros((len(t), 3, 3)); z[:, 0, 1] = -v[:, 2]; z[:, 0, 2] = v[:, 1]
        z[:, 1, 0] = v[:, 2]; z[:, 1, 2] = -v[:, 0]; z[:, 2, 0] = -v[:, 1]; z[:, 2, 1] = v[:, 0]
        self.C = dt[:, None, None]*(np.eye(3)[None]+aa[:, None, None]*z+bb[:, None, None]*(z@z))
        self.Cf = np.einsum('nij,nj->ni', self.C, imu['force_mps2'])
        self.full_dt_ns = np.r_[np.diff(t), self.hold_ns].clip(max=self.hold_ns)

    def factor(self, a, b):
        a, b = int(a), int(b)
        if b <= a or a < self.available_after_ns:
            return None
        imu = self.imu; t = imu['time_ns']
        lo = max(0, int(np.searchsorted(t, a-self.hold_ns, side='left')))
        hi = int(np.searchsorted(t, b, side='left'))
        ix = np.arange(lo, hi)
        ix = ix[imu['available_time_ns'][ix] <= b]
        if not len(ix): return None
        ts = t[ix]
        starts = np.maximum(ts, a)
        ends = np.minimum(np.r_[ts[1:], b], np.minimum(ts+self.hold_ns, b))
        active = ends > starts
        ix, starts, ends = ix[active], starts[active], ends[active]
        if not len(ix) or not imu['valid'][ix].all() or int(np.sum(ends-starts)) != b-a:
            return None
        if starts[0] != a or ends[-1] != b or np.any(starts[1:] != ends[:-1]):
            return None
        r = np.eye(3); beta = np.zeros(3); jmat = np.zeros((3, 3))
        for k, left, right in zip(ix, starts, ends):
            d = int(right-left)
            if left == t[k] and d == self.full_dt_ns[k]:
                e, c, cf = self.E[k], self.C[k], self.Cf[k]
            else:
                omega = imu['gyro_radps'][k]-self.bg
                e = Rotation.from_rotvec(omega*(d/NS)).as_matrix()
                c = rotation_integral(omega, d/NS)
                cf = c @ imu['force_mps2'][k]
            beta += r @ cf
            jmat += r @ c
            r = r @ e
        return dict(start_ns=a, end_ns=b, duration_s=(b-a)/NS,
                    delta_rotation=r, beta_raw_mps=beta, force_correction_jacobian_s=jmat,
                    native_samples=int(len(ix)), latest_used_sample_ns=int(t[ix[-1]]),
                    latest_used_available_ns=int(imu['available_time_ns'][ix].max()),
                    maximum_sample_age_ns=int(np.max(ends-t[ix])))


def reference_target_state(ref, frame, geometry):
    t = ref.time_ns.to_numpy(np.int64)
    rotations, up = body_rotations_in_fixed_enu(ref, frame)
    # Angular velocity of the reference body relative to fixed Earth axes.
    # Centred differences are offline targets only, never a monitoring input.
    omega = np.zeros((len(t), 3))
    for k in range(len(t)):
        a, b = max(0, k-1), min(len(t)-1, k+1)
        omega_fixed = Rotation.from_matrix(rotations[b] @ rotations[a].T).as_rotvec()/((int(t[b])-int(t[a]))/NS)
        omega[k] = rotations[k].T @ omega_fixed
    vbody = ref[['velocity_body_x_mps', 'velocity_body_y_mps', 'velocity_body_z_mps']].to_numpy(float)
    v_span = np.einsum('nij,nj->ni', rotations, vbody)
    r_imu_from_span = np.asarray(geometry['span_to_imu_displacement_rfu_m'])
    v_imu = v_span + np.einsum('nij,nj->ni', rotations, np.cross(omega, r_imu_from_span))
    p_span = ref[['east_m', 'north_m', 'up_m']].to_numpy(float)
    p_ant = p_span + np.einsum('nij,j->ni', rotations, np.asarray(geometry['span_to_antenna_displacement_rfu_m']))
    return dict(time_ns=t, rotations=rotations, up=up, velocity_span_mps=v_span,
                velocity_imu_mps=v_imu, position_antenna_m=p_ant,
                omega_rfu_radps=omega, valid=ref.valid.to_numpy(bool))


class ReferenceInterpolator:
    """Bounded offline interpolation, with no extrapolation or clock fitting."""
    def __init__(self, state, maximum_gap_s):
        self.state = state; self.t = state['time_ns']; self.origin = int(self.t[0])
        self.sec = (self.t-self.origin)/NS; self.max_gap_ns = round(maximum_gap_s*NS)
        self.slerp = Slerp(self.sec, Rotation.from_matrix(state['rotations']))

    def at(self, query_ns):
        q = int(query_ns); t = self.t
        i = int(np.searchsorted(t, q))
        if i < len(t) and int(t[i]) == q:
            if not self.state['valid'][i]: return None
            a = b = i; weight = 0.
        else:
            if i == 0 or i == len(t): return None
            a, b = i-1, i
            if t[b]-t[a] > self.max_gap_ns or not self.state['valid'][[a, b]].all(): return None
            weight = (q-int(t[a]))/int(t[b]-t[a])
        value = {k: (1-weight)*self.state[k][a]+weight*self.state[k][b]
                 for k in ['velocity_imu_mps', 'position_antenna_m', 'up']}
        value['up'] /= np.linalg.norm(value['up'])
        value['rotation'] = self.slerp([(q-self.origin)/NS]).as_matrix()[0]
        return value


def frame_diagnostics(ref, state, bounds, cfg):
    t = state['time_ns']; duration = np.diff(t)/NS
    position = ref[['east_m', 'north_m', 'up_m']].to_numpy(float)
    v_fd = np.diff(position, axis=0)/duration[:, None]
    v_mid = .5*(state['velocity_span_mps'][1:]+state['velocity_span_mps'][:-1])
    use = ((t[:-1] >= bounds['fit_start_ns']) & (t[1:] <= bounds['fit_end_ns']) &
           (duration <= cfg['maximum_reference_gap_s']) &
           (np.linalg.norm(v_mid[:, :2], axis=1) >= cfg['frame_check_min_speed_mps']) &
           state['valid'][:-1] & state['valid'][1:])
    err = np.linalg.norm(v_fd-v_mid, axis=1)
    s = stats(err[use])
    passed = (s['count'] >= cfg['frame_check_minimum_intervals'] and
              s['median'] <= cfg['frame_check_max_median_velocity_error_mps'] and
              s['p95'] <= cfg['frame_check_max_p95_velocity_error_mps'])
    if not passed: raise ValueError('Reference attitude/velocity/position consistency check failed: '+str(s))
    # This is a convention check, not a fitted spatial or temporal alignment.
    return dict(passed=True, moving_velocity_consistency_mps=s,
                fitted_rotation_or_clock_shift=False,
                reference_convention='Rz(-heading) Rx(pitch) Ry(roll), RFU -> local ENU; then fixed ENU')


def fit_force_correction(records, ridge):
    x = np.concatenate([r['force_correction_jacobian_s']/r['duration_s'] for r in records], axis=0)
    y = np.concatenate([(r['beta_raw_mps']-r['beta_reference_mps'])/r['duration_s'] for r in records])
    xtx = x.T @ x
    if np.linalg.matrix_rank(x) < 3:
        raise ValueError('Force correction is not identifiable in all three sensor axes')
    bf = np.linalg.solve(xtx+ridge*np.eye(3), x.T @ y)
    return bf, dict(intervals=len(records), rank=int(np.linalg.matrix_rank(x)),
                    condition_number=float(np.linalg.cond(xtx+ridge*np.eye(3))),
                    duration_normalized=True, ridge=ridge)


def make_fit_records(gnss_t, integrator, reference, bounds, cfg, log):
    out = []
    for horizon in cfg['force_fit_horizons_s']:
        log.info('Medium normal calibration/check: forming %s s force factors', horizon)
        for b in gnss_t:
            b = int(b); a = b-round(horizon*NS)
            partition = ('FIT' if a >= bounds['fit_start_ns'] and b <= bounds['fit_end_ns'] else
                         'NORMAL_CHECK' if a >= bounds['check_start_ns'] and b <= bounds['check_end_ns'] else None)
            if partition is None: continue
            # Exact requested interval lengths; no fit interval crosses the purge.
            fa = reference.at(a); fb = reference.at(b)
            if fa is None or fb is None: continue
            factor = integrator.factor(a, b)
            if factor is None: continue
            target = fa['rotation'].T @ (fb['velocity_imu_mps']-fa['velocity_imu_mps']+
                      cfg['gravity_mps2']*factor['duration_s']*fa['up'])
            factor['beta_reference_mps'] = target; factor['partition'] = partition
            factor['nominal_horizon_s'] = horizon
            out.append(factor)
    return out


def force_rows(records, bf):
    rows = []
    for r in records:
        h = r['duration_s']
        before = (r['beta_raw_mps']-r['beta_reference_mps'])/h
        after = before-r['force_correction_jacobian_s']@bf/h
        rows.append(dict(start_ns=r['start_ns'], end_ns=r['end_ns'], duration_s=h,
                         nominal_horizon_s=r['nominal_horizon_s'], partition=r['partition'],
                         before_error_norm_mps2=float(np.linalg.norm(before)),
                         after_error_norm_mps2=float(np.linalg.norm(after)),
                         before_x_mps2=before[0], before_y_mps2=before[1], before_z_mps2=before[2],
                         after_x_mps2=after[0], after_y_mps2=after[1], after_z_mps2=after[2]))
    return pd.DataFrame(rows)


def fit_hdop_multiplier(residual_xy, hdop, eligible):
    r = np.asarray(residual_xy, float); h = np.asarray(hdop, float)
    use = np.asarray(eligible, bool) & np.isfinite(r).all(axis=1) & np.isfinite(h) & (h > 0)
    if not use.any(): raise ValueError('No eligible HDOP calibration targets')
    # No mean removal: a persistent normal offset contributes to the RMS.
    scale = float(np.sqrt(np.mean(np.sum(r[use]**2, axis=1)/(h[use]**2))))
    if not np.isfinite(scale) or scale <= 0: raise ValueError('Invalid fitted HDOP multiplier')
    return scale, use


def apply_quality_scale(hdop, usable, multiplier, floor):
    h = np.asarray(hdop, float)
    valid = np.asarray(usable, bool) & np.isfinite(h) & (h > 0)
    sigma = np.full(len(h), np.nan)
    sigma[valid] = np.maximum(floor, multiplier*h[valid])
    return sigma, valid


def quality_calibration(gnss, reference, bounds, cfg):
    t = gnss['time_ns']; p = gnss['position_EN_m']
    predicted = np.full_like(p, np.nan)
    for k, tk in enumerate(t):
        ref = reference.at(tk)
        if ref is not None: predicted[k] = ref['position_antenna_m'][:2]
    residual = p-predicted
    fit = ((t >= bounds['fit_start_ns']) & (t <= bounds['fit_end_ns']) & gnss['usable'])
    kappa, eligible = fit_hdop_multiplier(residual, gnss['hdop'], fit)
    if int(eligible.sum()) < cfg['minimum_quality_fit_epochs']:
        raise ValueError('Insufficient normal fitting epochs for receiver-scale calibration')
    sigma, runtime_valid = apply_quality_scale(gnss['hdop'], gnss['usable'], kappa, cfg['position_scale_floor_m'])
    rms_error = np.linalg.norm(residual, axis=1)
    partition = np.full(len(t), 'PURGED_OR_OUTSIDE', dtype=object)
    partition[eligible] = 'FIT'
    check = ((t >= bounds['check_start_ns']) & (t <= bounds['check_end_ns']) &
             runtime_valid & np.isfinite(residual).all(axis=1))
    partition[check] = 'NORMAL_CHECK'
    rows = pd.DataFrame(dict(time_ns=t, partition=partition,
            reference_antenna_east_m=predicted[:, 0], reference_antenna_north_m=predicted[:, 1],
            residual_east_m=residual[:, 0], residual_north_m=residual[:, 1],
            horizontal_reference_relative_error_m=rms_error, hdop=gnss['hdop'],
            position_scale_m=sigma, normalized_horizontal_error=rms_error/sigma))
    summary = dict(multiplier_m_per_hdop=kappa, normal_fit_epochs=int(eligible.sum()),
        normal_check_epochs=int(check.sum()), position_floor_m=cfg['position_scale_floor_m'],
        fit_error_m=stats(rms_error[eligible]), check_error_m=stats(rms_error[check]),
        fit_normalized_error=stats((rms_error/sigma)[eligible]),
        check_normalized_error=stats((rms_error/sigma)[check]),
        estimator='sqrt(mean(||receiver_EN-reference_antenna_EN||^2 / HDOP^2))',
        centering_or_position_correction=False,
        meaning='Empirical horizontal RMS scale relative to the offline reference; not receiver-reported SD or a confidence bound',
        reference_quality_filter='NONE: all finite reference records retained; quality codes preserved in source',
        deep_reference_or_attack_outcomes_used=False)
    return kappa, rows, summary


def operational_factors(gnss, integrator, bf, log, recording):
    t = gnss['time_ns']; n = len(t)
    out = dict(time_ns=t.copy(), start_ns=np.r_[t[0], t[:-1]],
               duration_s=np.r_[0., np.diff(t)/NS], valid=np.zeros(n, bool),
               delta_rotation=np.full((n, 3, 3), np.nan),
               beta_raw_mps=np.full((n, 3), np.nan), beta_corrected_mps=np.full((n, 3), np.nan),
               force_correction_jacobian_s=np.full((n, 3, 3), np.nan),
               latest_used_sample_ns=np.full(n, -1, np.int64),
               latest_used_available_ns=np.full(n, -1, np.int64),
               segment_id=np.full(n, -1, np.int64))
    segment = -1; previously_valid = False
    for k in range(1, n):
        if not gnss['interval_usable'][k]:
            previously_valid = False; continue
        f = integrator.factor(t[k-1], t[k])
        if f is None:
            previously_valid = False; continue
        if not previously_valid: segment += 1
        out['valid'][k] = True; out['segment_id'][k] = segment
        for key in ['delta_rotation', 'beta_raw_mps', 'force_correction_jacobian_s',
                    'latest_used_sample_ns', 'latest_used_available_ns']:
            out[key][k] = f[key]
        out['beta_corrected_mps'][k] = f['beta_raw_mps']-f['force_correction_jacobian_s']@bf
        previously_valid = True
    log.info('%s: %d supported causal force/rotation factors', recording, int(out['valid'].sum()))
    return out


def plots(out, qrows, frows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=Path(out)/'plots'; dest.mkdir(parents=True, exist_ok=True)
    q=qrows[qrows.partition!='PURGED_OR_OUTSIDE']
    t=(q.time_ns-q.time_ns.iloc[0])/NS
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True)
    ax[0].plot(t,q.horizontal_reference_relative_error_m,lw=.8,label='Normal receiver/reference error')
    ax[0].plot(t,q.position_scale_m,lw=1,label='Frozen HDOP-based RMS scale')
    ax[0].set_ylabel('Horizontal distance (m)');ax[0].legend(fontsize=8)
    ax[1].plot(t,q.normalized_horizontal_error,lw=.8);ax[1].set_ylabel('Error / scale')
    ax[1].set_xlabel('Seconds from first retained normal calibration epoch')
    fit=q[q.partition=='FIT'];check=q[q.partition=='NORMAL_CHECK']
    if len(fit) and len(check):
        left=(int(fit.time_ns.max())-int(q.time_ns.iloc[0]))/NS
        right=(int(check.time_ns.min())-int(q.time_ns.iloc[0]))/NS
        for a in ax:
            a.axvspan(left,right,color='grey',alpha=.18)
            a.axvline(left,lw=.6,color='grey',ls='--');a.axvline(right,lw=.6,color='grey',ls='--')
        ax[0].text(.02,.96,'Normal fitting',transform=ax[0].transAxes,va='top',fontsize=9)
        ax[0].text(.72,.96,'Later normal check',transform=ax[0].transAxes,va='top',fontsize=9)
    for a in ax:a.grid(alpha=.2)
    fig.tight_layout();fig.savefig(dest/'medium_quality_normal_check.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    labels=[]; before=[]; after=[]
    for part in ['FIT','NORMAL_CHECK']:
        for horizon in sorted(frows.nominal_horizon_s.unique()):
            f=frows[(frows.partition==part)&(frows.nominal_horizon_s==horizon)]
            labels.append(part.replace('NORMAL_','')+' '+str(horizon)+' s')
            before.append(np.sqrt(np.mean(f.before_error_norm_mps2**2)))
            after.append(np.sqrt(np.mean(f.after_error_norm_mps2**2)))
    x=np.arange(len(labels));ax.bar(x-.18,before,.36,label='Before force correction');ax.bar(x+.18,after,.36,label='After frozen correction')
    ax.set_xticks(x);ax.set_xticklabels(labels,rotation=20,ha='right',fontsize=8)
    ax.set_ylabel('Duration-normalized force-target RMS (m/s²)');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(dest/'medium_force_normal_check.png',dpi=150);plt.close(fig)


def run_calibration(step01, out, cfg, log):
    step01=Path(step01);out=Path(out)
    manifest=json.loads((step01/'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='COMPLETED_REQUIRES_REVIEW' or manifest.get('attacks_generated') or manifest.get('detector_fitted'):
        raise ValueError('Step 02 requires the completed, attack-free step-01 package')
    if cfg['calibration_recording']!='Medium-Urban-1' or cfg['external_recording']!='Deep-Urban-1':
        raise ValueError('Changing calibration/evaluation roles requires a separate protocol')
    source_manifest=json.loads((step01/'review/package_manifest.json').read_text(encoding='utf-8'))
    source_digests={}; excluded_deep_offline=[]
    for entry in source_manifest['files']:
        relative=Path(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe step-01 manifest path')
        if relative.parts[:3] == ('prepared',cfg['external_recording'],'offline_only'):
            # Do not even open external reference targets for integrity checks.
            # Their manifest entries are retained as provenance, not consumed.
            excluded_deep_offline.append(relative.as_posix())
            continue
        path=step01/relative
        if not path.is_file() or sha256(path)!=entry['sha256']:raise ValueError('Changed step-01 file: '+str(relative))
        source_digests[relative.as_posix()]=entry['sha256']
    log.info('Step-01 integrity verified: %d files',len(source_digests))
    caldir=step01/'prepared'/cfg['calibration_recording']
    g=load_npz(caldir/'operational/gnss.npz'); imu=load_npz(caldir/'operational/imu_native.npz')
    frame=json.loads((caldir/'operational/frame.json').read_text())
    parsed=json.loads((caldir/'calibration/parsed_extrinsics.json').read_text())
    geometry=resolve_geometry(parsed)
    # The only reference read in the entire calibration path is this Medium file.
    ref=pd.read_csv(caldir/'offline_only/reference_navigation.csv',dtype={'time_ns':'int64'})
    state=reference_target_state(ref,frame,geometry)
    bounds=split_bounds(g['time_ns'],imu['time_ns'],state['time_ns'],cfg)
    fdiag=frame_diagnostics(ref,state,bounds,cfg)
    reference=ReferenceInterpolator(state,cfg['maximum_reference_gap_s'])
    bg,startup=startup_correction(imu,cfg)
    integrator=FactorIntegrator(imu,bg,cfg['maximum_imu_hold_s'],startup['calibration_available_ns'])
    records=make_fit_records(g['time_ns'],integrator,reference,bounds,cfg,log)
    fitting=[x for x in records if x['partition']=='FIT']
    if len(fitting)<cfg['minimum_force_fit_intervals']:raise ValueError('Insufficient force-calibration factors')
    bf,force_fit=fit_force_correction(fitting,cfg['force_fit_ridge'])
    if np.linalg.norm(bf)>cfg['maximum_effective_force_correction_norm_mps2']:
        raise ValueError('Implausibly large force correction; review sensor-frame conventions')
    frows=force_rows(records,bf)
    force_summary={}
    for part in ['FIT','NORMAL_CHECK']:
        mask=frows.partition==part
        force_summary[part]=dict(before_mps2=stats(frows.loc[mask,'before_error_norm_mps2']),
                                  after_mps2=stats(frows.loc[mask,'after_error_norm_mps2']))
    kappa,qrows,qsummary=quality_calibration(g,reference,bounds,cfg)
    frozen=dict(schema_version=1,calibration_recording=cfg['calibration_recording'],
        fit_bounds=bounds, effective_force_correction_mps2=bf.tolist(),force_fit=force_fit,
        geometry=geometry, quality=qsummary,gravity_mps2=cfg['gravity_mps2'],
        source_step01_run_id=manifest['run_id'],
        source_step01_manifest_sha256=sha256(step01/'review/package_manifest.json'),
        protocol='NORMAL_CALIBRATED_SENSOR_TRANSFER_WITH_SOURCE_DETECTOR_STILL_FROZEN',
        deep_reference_read=False,detector_weights_or_guards_changed=False,
        warning='These are sensor-calibration parameters, not proof of detector generalization or zero-shot transfer')
    frozen_path=out/'calibration/frozen_medium_calibration.json'
    write_json(frozen_path,frozen)
    frozen_hash=sha256(frozen_path)
    write_json(out/'calibration/frame_conventions.json',dict(geometry=geometry,validation=fdiag))
    write_json(out/'calibration/medium_temporal_split.json',bounds)
    write_csv(out/'offline_only/medium_quality_fit_and_check.csv',qrows)
    write_csv(out/'offline_only/medium_force_fit_and_check.csv',frows)
    target_arrays={key:np.asarray([r[key] for r in records]) for key in
                   ['start_ns','end_ns','duration_s','delta_rotation','beta_raw_mps',
                    'force_correction_jacobian_s','beta_reference_mps']}
    target_arrays['is_fit']=np.asarray([r['partition']=='FIT' for r in records],bool)
    (out/'offline_only').mkdir(exist_ok=True)
    np.savez_compressed(out/'offline_only/medium_force_targets.npz',**target_arrays)
    recording_summaries=[]
    # Shared calibration is frozen above, before the external stream is loaded.
    for name in cfg['recordings']:
        src=step01/'prepared'/name; dest=out/'prepared'/name/'operational';dest.mkdir(parents=True,exist_ok=True)
        if name==cfg['calibration_recording']:
            gnss=g;current_imu=imu;current_integrator=integrator;current_startup=startup
        else:
            gnss=load_npz(src/'operational/gnss.npz');current_imu=load_npz(src/'operational/imu_native.npz')
            current_geo=resolve_geometry(json.loads((src/'calibration/parsed_extrinsics.json').read_text()))
            if current_geo!=geometry:raise ValueError('External sensor geometry differs; shared correction cannot silently be reused')
            current_bg,current_startup=startup_correction(current_imu,cfg)
            current_integrator=FactorIntegrator(current_imu,current_bg,cfg['maximum_imu_hold_s'],current_startup['calibration_available_ns'])
        scale,quality_usable=apply_quality_scale(gnss['hdop'],gnss['usable'],kappa,cfg['position_scale_floor_m'])
        exported={k:v.copy() for k,v in gnss.items()}
        exported['position_scale_m']=scale;exported['receiver_mode']=gnss['fix_quality'].copy()
        exported['quality_scale_available']=quality_usable
        exported['usable']=gnss['usable']&quality_usable
        factors=operational_factors(gnss,current_integrator,bf,log,name)
        # Reference data are never copied into the operational interface.
        if any(any(word in k.lower() for word in ['reference','attack','label']) for k in exported):
            raise ValueError('Offline information entered operational GNSS export')
        if not np.array_equal(exported['position_EN_m'],gnss['position_EN_m'],equal_nan=True):
            raise ValueError('Receiver positions changed')
        valid=factors['valid']
        if np.any(factors['latest_used_available_ns'][valid]>factors['time_ns'][valid]):
            raise ValueError('A factor used an unavailable future observation')
        if not np.allclose(np.linalg.det(factors['delta_rotation'][valid]),1.,atol=2e-8):
            raise ValueError('Integrated rotations left SO(3)')
        np.savez_compressed(dest/'gnss.npz',**exported)
        write_csv(dest/'gnss.csv',dict(time_ns=gnss['time_ns'],east_m=gnss['position_EN_m'][:,0],
                 north_m=gnss['position_EN_m'][:,1],hdop=gnss['hdop'],position_scale_m=scale,
                 receiver_mode=exported['receiver_mode'],usable=exported['usable']))
        np.savez_compressed(dest/'imu_interval_factors.npz',**factors)
        write_json(dest/'frame.json',json.loads((src/'operational/frame.json').read_text()))
        write_json(out/'prepared'/name/'startup_calibration.json',current_startup)
        write_json(out/'prepared'/name/'provenance.json',dict(step01_prepared_directory=str(src.resolve()),
            frozen_calibration_sha256=frozen_hash,native_imu_source_sha256=source_digests['prepared/'+name+'/operational/imu_native.npz'],
            original_receiver_positions_unchanged=True,deep_reference_read=False,
            force_factor_units='m/s; integrated specific force retains gravity',
            rotation_mapping='sensor at interval end -> sensor at interval start',
            sensor_forward_axis_rfu=[0.,1.,0.],sensor_right_axis_rfu=[1.,0.,0.]))
        recording_summaries.append(dict(recording=name,gnss_epochs=len(gnss['time_ns']),
            calibrated_quality_epochs=int(quality_usable.sum()),valid_imu_factors=int(valid.sum()),
            startup_correction_radps=current_startup['correction_radps'],
            shared_force_correction_mps2=bf.tolist(),shared_hdop_multiplier=kappa,
            position_scale_m=stats(scale),frozen_calibration_sha256=frozen_hash,
            reference_used_for_this_recording=(name==cfg['calibration_recording'])))
        if sha256(frozen_path)!=frozen_hash:raise ValueError('Frozen calibration changed during external application')
    # The source tree must remain byte-identical, including the offline reference.
    for relative,digest in source_digests.items():
        if sha256(step01/relative)!=digest:raise ValueError('Input changed during calibration: '+relative)
    plots(out,qrows,frows)
    result=dict(status='COMPLETED_REQUIRES_REVIEW',frame_validation=fdiag,
        medium_split=bounds,quality_calibration=qsummary,force_correction_mps2=bf.tolist(),
        force_fit=force_fit,force_fit_and_normal_check=force_summary,recordings=recording_summaries,
        original_step01_files_unchanged=True,verified_source_files=len(source_digests),
        excluded_external_offline_files=excluded_deep_offline,deep_reference_read=False,
        detector_fitted_or_evaluated=False,attacks_generated=False,
        detector_ready=False,next_stage='Review calibration; then reuse the registered attack protocol and frozen source detector')
    write_json(out/'review/CALIBRATION_REVIEW.json',result)
    write_csv(out/'review/RECORDING_SUMMARY.csv',recording_summaries)
    return result
