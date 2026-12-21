"""Independent verification oracle: unchanged source G0311 r=2 functions."""
import numpy as np
from core.gsd_state import QBAState
from transfer import persistence
def require(ok,message):
    if not bool(ok):raise ValueError(message)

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

def replay(prepared, model, count):
    """Causal decision engine: its arguments contain no case labels or onset."""
    inputs = prepared['inputs']; bins = prepared['bins']; st = prepared['short_time']
    lt = inputs['time_ns']; ln = prepared['long_normalized']; sn = prepared['short_normalized']
    require(ln.shape == inputs['z'].shape == inputs['quality'].shape == bins.shape,
            'Long sensitivity inputs have different shapes')
    ix = np.searchsorted(st, lt)
    require(np.all(ix < len(st)) and np.array_equal(st[ix], lt), 'Corroboration clocks differ')
    short = persistence(st, sn, count)
    permit = (bins == 0) & np.isfinite(short[:, ix]) & (short[:, ix] > model['support_cutoff'])
    guard = np.where(permit, model['moving_guard'], model['global_guard'])
    require(0. < model['moving_guard'] <= model['global_guard'], 'Invalid long guards')
    state = QBAState(len(ln), model['accumulation'], np.inf)
    until = np.full(len(ln), -np.inf)
    candidate = np.zeros(ln.shape, bool); available = np.zeros(ln.shape, bool)
    for k, tt in enumerate((lt-lt[0])/1e9):
        state.until[:] = until
        score, _, ready = state.update(tt, inputs['z'][:, k], inputs['available'][:, k],
                                       inputs['quality'][:, k])
        score = (score/guard[:, k])*np.maximum(1., ln[:, k])
        emit = ready & (score > 1.)
        candidate[:, k] = emit; available[:, k] = np.isfinite(score)
        until[emit] = tt+60.; state.clear(emit)
    # Both the short decision and corroboration use the same varied count.
    return combine(st, path_candidates(st, short, 1.), np.isfinite(short),
                   lt, candidate, available)
