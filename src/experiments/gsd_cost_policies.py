"""Guard-only interventions using the unchanged actual GSD primitives."""
import numpy as np
from src.detection import gsd
from src.experiments.gsd_controls import run_direct

RULES = ('GLOBAL', 'CONTEXT_ONLY', 'CORROBORATED', 'DIRECT')


def guard_matrix(bins, persistent, short_time, long_time, model, rule, multiplier):
    if rule not in RULES[:3]:
        raise ValueError('Unknown long guard policy')
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Guard multiplier must be finite and positive')
    ix = np.searchsorted(short_time, long_time)
    if np.any(ix >= len(short_time)) or not np.array_equal(short_time[ix], long_time):
        raise ValueError('Corroboration requires exact matching timestamps')
    moving = np.asarray(bins) == 0  # Unknown context cannot authorize a lower r=2 guard.
    if rule == 'GLOBAL':
        permit = np.zeros(bins.shape, bool)
    elif rule == 'CONTEXT_ONLY':
        permit = moving
    else:
        recent = persistent[:, ix]
        permit = moving & np.isfinite(recent) & (recent > model['support_cutoff'])
    return np.where(permit, model['moving_guard'], model['global_guard'])*multiplier, permit


def replay(prepared, model, rule, multiplier=1., diagnostics=False):
    """Complete causal replay. No onset, attack labels or reference input."""
    if rule not in RULES:
        raise ValueError('Unknown decision rule')
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('Threshold multiplier must be finite and positive')
    inp = prepared['inputs'];st = prepared['short_time'];lt = inp['time_ns']
    ln, sn = prepared['long_readout'], prepared['short_readout']
    if rule == 'DIRECT':
        return run_direct(lt, st, ln/model['long_guard'], sn/model['short_guard'], multiplier)
    persistent = gsd.persist_count(st, sn/model['short_guard'], 2)
    guard, permit = guard_matrix(prepared['bins'], persistent, st, lt, model, rule, multiplier)
    # These are the actual official state update, candidate resets, path waiting
    # periods and shared relay; only the guard matrix varies between A--C.
    long = gsd.assisted(inp, ln, guard, model['long_guard'], model['accumulation'], diagnostics=diagnostics)
    ss = gsd.anchored(persistent, model['anchors']['short'])
    ls = gsd.anchored(long['score'], model['anchors']['long'])
    clock, result = gsd.relay(st, ss, lt, ls, long['alarm'], diagnostics=diagnostics)
    result['time_ns'] = clock
    if diagnostics:
        result.update(short_persistent=persistent, long_guard=guard, corroboration=permit,
                      long_candidate=long['alarm'], long_score=long['score'],
                      long_diagnostics=long['diagnostics'])
    return result
