"""Independent six-axis/PVT adapter. No proposed representation is used.

Normal-FIT GNSS/IMU calibrate mounting, force offset and a conventional
lever arm. IMU-only startup initializes tilt and gyro correction per drive.
Native samples are reduced causally to receiver intervals; this is a
disclosed approximation of the papers' native attitude/motion interface.
"""
import numpy as np
from src.independent import navigation as nav


def reduce(g, imu, calibration):
    cal = dict(calibration)
    cal.update(nav.startup(imu, cal['settings']['startup_s']))
    ph = nav.physical(g, imu, cal)
    dt = np.r_[0., np.diff(g['time_ns']).astype(float)/1e9]
    yaw = np.zeros(len(dt)); middle = np.zeros(len(dt))
    for k in range(1, len(dt)):
        if ph['available'][k]:
            middle[k] = yaw[k-1]+.5*ph['body'][k, 2]*dt[k]
            yaw[k] = yaw[k-1]+ph['body'][k, 2]*dt[k]
    return dict(time_ns=g['time_ns'].copy(), dt_s=dt,
        available=ph['available'].copy(), segment=ph['segment'].copy(),
        body_acceleration_mps2=ph['body'][:, :2].copy(),
        acceleration_local_mps2=ph['acceleration_local'].copy(),
        relative_yaw_rad=yaw, interval_heading_rad=middle)


def velocity(g, positions):
    """Interval-average velocity from the actual position stream, not Doppler."""
    p = np.asarray(positions, float)
    if p.ndim == 2: p = p[None]
    if p.shape[1:] != (len(g['time_ns']), 2): raise ValueError('PVT shape differs')
    dt = np.r_[1., np.diff(g['time_ns']).astype(float)/1e9]
    out = np.zeros_like(p); out[:, 1:] = np.diff(p, axis=1)/dt[None, 1:, None]
    good = np.r_[False, g['usable'][1:] & g['usable'][:-1] & (dt[1:] > 0) & (dt[1:] <= 2.5)]
    return out, good


def heading_offsets(g, positions, physical, minimum_speed=.5):
    v, good = velocity(g, positions); b, n, _ = v.shape
    offset = np.full((b, n), np.nan); last = np.full(b, np.nan)
    for k in range(n):
        if k == 0 or physical['segment'][k] != physical['segment'][k-1]: last[:] = np.nan
        moving = good[k] & physical['available'][k] & (np.linalg.norm(v[:, k], axis=1) >= minimum_speed)
        last[moving] = np.arctan2(v[moving, k, 1], v[moving, k, 0])-physical['interval_heading_rad'][k]
        offset[:, k] = last
    return offset
