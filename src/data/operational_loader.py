"""Explicit operational schemas. This module cannot locate labels or reference data."""
from pathlib import Path
import numpy as np

RTK_FIELDS = frozenset({'time_ns','position_EN_m','usable','position_scale_m','receiver_mode'})


def validate_rtk(values):
    if set(values)!=RTK_FIELDS:
        raise ValueError('Operational GNSS fields differ: '+str(sorted(set(values)^RTK_FIELDS)))
    t=values['time_ns']; n=len(t)
    if t.dtype!=np.int64 or t.ndim!=1 or n<2 or not np.all(np.diff(t)>0):
        raise ValueError('GNSS timestamps must be ordered int64 nanoseconds')
    if values['position_EN_m'].shape!=(n,2): raise ValueError('Horizontal positions require (N,2) metres')
    for key in RTK_FIELDS-{'time_ns','position_EN_m'}:
        if values[key].shape!=(n,): raise ValueError('GNSS shape mismatch: '+key)
    good=values['usable'].astype(bool)
    if not np.isfinite(values['position_EN_m'][good]).all(): raise ValueError('Supported GNSS position is not finite')
    if not np.all(np.isfinite(values['position_scale_m'][good]) & (values['position_scale_m'][good]>0)):
        raise ValueError('Supported GNSS quality scale must be positive and finite')
    return values


def load_rtk(path):
    with np.load(str(Path(path)),allow_pickle=False) as arrays:
        return validate_rtk({k:arrays[k] for k in arrays.files})


def load_imu(path):
    with np.load(str(Path(path)),allow_pickle=False) as arrays:
        t=arrays['time_utc_ns']; raw=arrays['raw_numeric_fields']; flags=arrays['row_flags']
    if t.dtype!=np.int64 or t.ndim!=1 or not np.all(np.diff(t)>0): raise ValueError('Bad native IMU time axis')
    if raw.ndim!=2 or raw.shape[0]!=len(t) or raw.shape[1]<9 or flags.shape!=t.shape:
        raise ValueError('Native IMU schema mismatch')
    return dict(time_ns=t,force_mps2=raw[:,3:6],gyro_radps=raw[:,6:9],row_flags=flags)
