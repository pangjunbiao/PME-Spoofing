"""Camera evidence, fitting inputs and unchanged reinforcement-only GSD rules."""
from __future__ import annotations
from pathlib import Path
import sys
import numpy as np
from visual_evidence import window_geometry, protected_fit, short_features

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'source'))
from core import normal_transform, readouts
from transfer import normal_guard, normal_envelope, persistence, replay


def physical_representation(g, camera, positions, floors=None):
    positions = np.asarray(positions)
    if positions.ndim == 2:
        positions = positions[None]
    t = g['time_ns']
    B, n = positions.shape[:2]
    dt = np.diff(t)/1e9
    velocity = np.full_like(positions, np.nan)
    velocity[:, 1:] = np.diff(positions, axis=1)/dt[None, :, None]
    sigma = np.r_[np.nan, np.sqrt(g['position_scale_m'][1:]**2+g['position_scale_m'][:-1]**2)/dt]
    valid = camera['interval_supported'] & g['usable'] & np.r_[False, g['usable'][:-1]]
    bins = np.full(n, 2, int)
    for k in range(n):
        a = max(1, k-4)
        if valid[a:k+1].all() and k >= 5:
            bins[k] = 0 if np.median(np.linalg.norm(camera['velocity'][a:k+1], axis=1)) >= .3 else 1
    slots = np.arange(0, n, 5)
    L = len(slots)
    runtime = {key: np.full((B, L), np.nan) for key in (
        'heading_first_protected','bank_error_scale','protected_scale','remaining_rms',
        'plugin_persistent_rate_E_mps','plugin_persistent_rate_N_mps','persistent_gain_min_eigenvalue')}
    runtime['available'] = np.zeros((B, L), bool)
    runtime['motion_bin'] = np.broadcast_to(bins[slots], (B, L)).copy()
    runtime['time_ns'] = camera['available_ns'][slots]
    short = np.zeros((B, n, 13), np.float32)
    supported = np.zeros((B, n), bool)
    for k in range(5, n):
        a = k-4
        if valid[a:k+1].all() and (t[k]-t[a-1]) <= 7000000000:
            short[:, k] = short_features(velocity[:, a:k+1],camera['velocity'][a:k+1],sigma[a:k+1],camera['quality'][a:k+1])
            supported[:, k] = True
    for column, k in enumerate(slots):
        a = int(np.searchsorted(t, t[k]-30000000000))
        if k-a < 18 or not valid[a+1:k+1].all():
            continue
        try:
            geo = window_geometry(t[a:k+1],sigma[a+1:k+1],camera['velocity'][a+1:k+1],camera['rotation'][a:k+1])
        except ValueError:
            continue
        floor = 1e-8 if floors is None else floors['by_motion_bin'][int(bins[k])]
        result = protected_fit(velocity[:, a+1:k+1],geo,floor)
        runtime['heading_first_protected'][:, column] = result['evidence']
        runtime['bank_error_scale'][:, column] = result['unfloored']
        runtime['protected_scale'][:, column] = result['scale']
        runtime['remaining_rms'][:, column] = result['remaining']
        runtime['plugin_persistent_rate_E_mps'][:, column] = result['direction'][:, 0]
        runtime['plugin_persistent_rate_N_mps'][:, column] = result['direction'][:, 1]
        runtime['persistent_gain_min_eigenvalue'][:, column] = result['geometry']
        runtime['available'][:, column] = np.isfinite(result['evidence'])
    return runtime, short, supported


def fit_physical_calibration(g, camera):
    raw, _, _ = physical_representation(g,camera,g['position_EN_m'])
    values=raw['bank_error_scale'][0];ok=np.isfinite(values)
    if ok.sum()<30:
        raise RuntimeError('Only %d supported normal long windows; need 30 for camera calibration'%ok.sum())
    overall=max(1e-8,float(np.median(values[ok])))
    floors=dict(overall=overall,by_motion_bin=[],normal_windows=int(ok.sum()))
    for context in range(3):
        rows=ok&(raw['motion_bin'][0]==context)
        floors['by_motion_bin'].append(max(1e-8,float(np.median(values[rows]))) if rows.sum()>=30 else overall)
    raw, _, _=physical_representation(g,camera,g['position_EN_m'],floors)
    transform=normal_transform.fit_normal_transform(raw['heading_first_protected'][0],raw['motion_bin'][0],
        raw['available'][0],raw['persistent_gain_min_eigenvalue'][0],raw['remaining_rms'][0])
    return dict(scale_floors=floors,normal_transform=transform)


def histories(runtime, short, supported, transform):
    inputs=readouts.pack_inputs(runtime,transform,'heading_first_protected',True)
    readouts.expose_quality_factors(inputs,runtime,transform)
    long_history,long_ok=readouts.windows(inputs)
    padded=np.pad(short,((0,0),(12,0),(0,0)))
    short_history=np.lib.stride_tricks.sliding_window_view(padded,13,axis=1).transpose(0,1,3,2)
    return inputs,long_history,long_ok,short_history,supported


def fit_guards(g,camera,model,nets,accumulation):
    runtime,x,ok=physical_representation(g,camera,g['position_EN_m'],model['scale_floors'])
    inp,lp=readouts.predict_long(nets['long'],runtime,model['normal_transform'])
    sp=readouts.predict_short(nets['short'],x,ok)
    lt=runtime['time_ns'];st=camera['available_ns']
    lm=lt>=int(st[0])+120000000000
    sm=st>=int(st[0])+30000000000
    fit_inputs={k:v[lm] if k=='time_ns' else v[:,lm] for k,v in inp.items()}
    lg=normal_guard(lp[:,lm],fit_inputs['available'])
    sg=normal_guard(sp[:,sm],np.isfinite(sp[:,sm]))
    envelope=normal_envelope(fit_inputs,accumulation)
    valid=np.isfinite(envelope)
    if valid.sum()<30:
        raise RuntimeError('Insufficient supported camera accumulation calibration')
    peak=max(0.,float(envelope[valid].max()))
    global_guard=peak+max(1e-10,1e-9*peak)
    moving=valid&(runtime['motion_bin'][0,lm]==0)
    mp=max(0.,float(envelope[moving].max())) if moving.sum()>=30 else peak
    moving_guard=min(global_guard,mp+max(1e-10,1e-9*mp))
    p=persistence(st,sp/sg,2)
    ix=np.searchsorted(st,lt[lm])
    paired=fit_inputs['available'][0]&(runtime['motion_bin'][0,lm]==0)&np.isfinite(p[0,ix])
    values=p[0,ix][paired] if paired.sum()>=30 else p[0,ix][np.isfinite(p[0,ix])]
    if not len(values):
        raise RuntimeError('No supported short persistence calibration')
    cutoff=float(np.quantile(values,.9))
    if not 0<cutoff<1:
        raise RuntimeError('Invalid normal-only corroboration cutoff')
    return dict(model,long_guard=lg,short_guard=sg,global_guard=global_guard,
                moving_guard=moving_guard,support_cutoff=cutoff,accumulation=accumulation,
                persistence_rows=2,waiting_s=60.,shared_report_s=60.,
                calibration_counts=dict(long_reference=int(np.isfinite(lp[:,lm]).sum()),
                    short_reference=int(np.isfinite(sp[:,sm]).sum()),accumulation=int(valid.sum()),
                    moving=int(moving.sum()),corroboration=int(len(values))))


def detect_camera(g,camera,positions,model,nets):
    runtime,x,ok=physical_representation(g,camera,positions,model['scale_floors'])
    inputs,lp=readouts.predict_long(nets['long'],runtime,model['normal_transform'])
    sp=readouts.predict_short(nets['short'],x,ok)
    return replay(inputs,runtime['motion_bin'],camera['available_ns'],lp,sp,model)
