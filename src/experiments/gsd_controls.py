"""Stateful GSD operating points and two single-guard interventions.

The operating multiplier changes emitted-alarm thresholds only. It does not
change neural normalization, short corroboration or the fitted physical model.
"""
from pathlib import Path
import numpy as np

from src.detection.gsd import QBAState
from src.experiments.policies import persistence
from src.experiments.release_support import require, save_npz, load_npz

GUARD_MODES = ('CORROBORATED', 'ALWAYS_GLOBAL', 'CONTEXT_ONLY')


def operating_grid():
    broad = [float(2. ** (k / 2.)) for k in range(-6, 7)]
    near_primary = [round(.5 + .1 * k, 1) for k in range(16)]
    return sorted(set(broad + near_primary))


def _validate_multiplier(value):
    value = float(value)
    require(np.isfinite(value) and value > 0., 'Alarm multiplier must be finite and positive')
    return value


def path_candidates(time_ns, score, threshold):
    """Each path retains its own waiting period, even if a report is suppressed."""
    finite = np.isfinite(score); alarm = np.zeros(score.shape, bool)
    until = np.full(len(score), -np.inf)
    for k, tt in enumerate((time_ns - time_ns[0]) / 1e9):
        emit = finite[:, k] & (score[:, k] > threshold) & (tt >= until)
        alarm[:, k] = emit; until[emit] = tt + 60.
    return alarm


def combine(short_time, short_candidate, short_available,
            long_time, long_candidate, long_available):
    time = np.union1d(short_time, long_time)
    si = np.searchsorted(time, short_time); li = np.searchsorted(time, long_time)
    shape = (len(short_candidate), len(time))
    candidate = np.zeros(shape, bool); available = np.zeros(shape, bool)
    candidate[:, si] = short_candidate; candidate[:, li] |= long_candidate
    available[:, si] = short_available; available[:, li] |= long_available
    alarm = np.zeros(shape, bool); until = np.full(shape[0], -np.inf)
    for k, tt in enumerate((time - time[0]) / 1e9):
        emit = candidate[:, k] & (tt >= until)
        alarm[:, k] = emit; until[emit] = tt + 60.
    return dict(time_ns=time, alarm=alarm, available=available)


def choose_guards(bins, persistent_short, long_indices, model, mode):
    require(mode in GUARD_MODES, 'Unknown guard intervention')
    moving = np.nan_to_num(bins, nan=0.).astype(int) == 0
    if mode == 'ALWAYS_GLOBAL':
        permit = np.zeros(bins.shape, bool)
    elif mode == 'CONTEXT_ONLY':
        permit = moving
    else:
        recent = persistent_short[:, long_indices]
        permit = moving & np.isfinite(recent) & (recent > model['support_cutoff'])
    guard = np.where(permit, model['moving_guard'], model['global_guard'])
    return guard, permit


def run_gsd(inputs, bins, short_time, long_normalized, short_normalized,
            model, multiplier=1., guard_mode='CORROBORATED', diagnostic=False):
    multiplier = _validate_multiplier(multiplier)
    require(0 < model['moving_guard'] <= model['global_guard'], 'Invalid frozen guard ordering')
    long_time = inputs['time_ns']; ix = np.searchsorted(short_time, long_time)
    require(np.all(ix < len(short_time)) and np.array_equal(short_time[ix], long_time),
            'Long/short corroboration clocks differ')
    # This score and its support cutoff stay in the ORIGINAL normalization.
    persistent = persistence(short_time, short_normalized, 3)
    guard, permit = choose_guards(bins, persistent, ix, model, guard_mode)
    state = QBAState(len(long_normalized), model['accumulation'], np.inf)
    until = np.full(len(long_normalized), -np.inf)
    candidate = np.zeros(long_normalized.shape, bool)
    available = np.zeros(long_normalized.shape, bool)
    if diagnostic:
        accumulation = np.full(long_normalized.shape, np.nan)
        quality_score = np.full(long_normalized.shape, np.nan)
    for k, tt in enumerate((long_time - long_time[0]) / 1e9):
        state.until[:] = until
        score, unused, ready = state.update(tt, inputs['z'][:, k],
                                          inputs['available'][:, k], inputs['quality'][:, k])
        score = score * np.maximum(1., long_normalized[:, k]) / guard[:, k]
        emit = ready & (score > multiplier)
        candidate[:, k] = emit; available[:, k] = np.isfinite(score)
        if diagnostic:
            accumulation[:, k] = state.A; quality_score[:, k] = score
        until[emit] = tt + 60.; state.clear(emit)
    result = combine(short_time, path_candidates(short_time, persistent, multiplier),
                     np.isfinite(persistent), long_time, candidate, available)
    if diagnostic:
        result.update(long_time_ns=long_time, long_guard=guard, corroboration=permit,
                      long_candidate=candidate, long_accumulation=accumulation,
                      long_assisted_score=quality_score, short_persistent=persistent)
    return result


def run_direct(long_time, short_time, long_normalized, short_normalized, multiplier=1.):
    multiplier = _validate_multiplier(multiplier)
    return combine(short_time, path_candidates(short_time, short_normalized, multiplier),
                   np.isfinite(short_normalized), long_time,
                   path_candidates(long_time, long_normalized, multiplier), np.isfinite(long_normalized))


def save_decisions(path, result, ids):
    """Lossless small archives keep every case's alarms AND missing support."""
    alarm = result['alarm']; available = result['available']
    require(alarm.shape == available.shape and alarm.ndim == 2, 'Decision shapes differ')
    require(np.all(~alarm | available), 'Unsupported emitted alarm')
    save_npz(path, dict(time_ns=result['time_ns'], stream_ids=np.asarray(ids),
        shape=np.asarray(alarm.shape, np.int64),
        alarm_bits=np.packbits(alarm, axis=1, bitorder='little'),
        available_bits=np.packbits(available, axis=1, bitorder='little')))


def load_decisions(path):
    data = load_npz(path); shape = tuple(int(x) for x in data['shape'])
    require(len(shape) == 2 and shape[1] == len(data['time_ns']) and shape[0] == len(data['stream_ids']),
            'Packed decision dimensions differ')
    result = dict(time_ns=data['time_ns'])
    for field in ('alarm', 'available'):
        result[field] = np.unpackbits(data[field + '_bits'], axis=1, count=shape[1],
                                     bitorder='little').astype(bool)
        require(result[field].shape == shape, 'Packed decision data are incomplete')
    return data['stream_ids'], result


def select_fit_budget_points(rows, multipliers, budgets):
    """Normal-FIT-only selection; never assume reset-based curves are monotone."""
    result = []
    for method in ('GSD', 'DIRECT'):
        current = [r for r in rows if r['method'] == method]
        require(sorted(r['multiplier'] for r in current) == sorted(multipliers),
                'Normal calibration grid is incomplete or duplicated')
        for budget in budgets:
            allowed = [r for r in current if r['normal_alarms'] <= budget]
            require(bool(allowed), 'No declared grid point meets a normal-FIT budget')
            chosen = min(allowed, key=lambda r: r['multiplier'])
            result.append(dict(method=method, FIT_alarm_budget=int(budget),
                FIT_normal_hours=chosen['normal_hours'], FIT_normal_alarms=chosen['normal_alarms'],
                multiplier=chosen['multiplier'],
                selection='Smallest declared multiplier meeting the unique normal-FIT alarm budget',
                held_results_used=False, future_false_alarm_guarantee=False))
    return result
