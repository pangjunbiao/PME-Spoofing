"""Liu and Papadimitratos, IoTJ 2025, DOI 10.1109/JIOT.2025.3581443.

PADS-O architecture: constrained regression (5--7), GP uncertainty (8--11),
temporal fusion (12), LODA (17), and screening feedback (Algorithm 1).
Six-axis tilt/relative yaw plus past ACCEPTED GNSS course replace independent
orientation. This substantive input adaptation is not an author reproduction.
"""
import copy
from collections import OrderedDict
import numpy as np
from .native import rotate
from . import legacy_loda as loda


class Kernels:
    def __init__(self, settings):
        self.s = settings; self.polynomials = OrderedDict(); self.gps = OrderedDict()

    @staticmethod
    def remember(cache, key, factory):
        if key in cache:
            cache.move_to_end(key); return cache[key]
        result = factory()
        if len(cache) >= 4096: cache.popitem(last=False)
        cache[key] = result; return result

    def endpoint_weights(self, ages):
        def calculate():
            t = np.asarray(ages, float)/1e9
            X = np.vander((t-t[-1])/max(float(t[-1]-t[0]), 1e-9), self.s['polynomial_degree']+1, increasing=True)
            w = np.exp(-self.s['local_kernel_kappa']*t*t); H = X.T@(w[:, None]*X)
            if np.linalg.matrix_rank(H) < X.shape[1]: return None
            return np.linalg.solve(H, X.T*w[None])[0]
        return self.remember(self.polynomials, tuple(ages), calculate)

    def gp_weights(self, ages, length, nugget):
        def calculate():
            t = np.asarray(ages, float)/1e9
            if len(t) < 2: return np.zeros(len(t)), 1.+nugget
            K = np.exp(-.5*((t[:, None]-t[None])/length)**2)+np.eye(len(t))*nugget
            c = np.exp(-.5*(t/length)**2); a = np.linalg.solve(K, c); one = np.linalg.solve(K, np.ones(len(t)))
            weights = a+one*(1.-a.sum())/one.sum()
            return weights, max(0., float(weights@K@weights-2*weights@c+1.+nugget))
        return self.remember(self.gps, (tuple(ages), float(length), float(nugget)), calculate)


class FastLODA:
    """Vectorized equi-width histograms with the existing fixed edge rule."""
    def __init__(self, hist):
        self.h = hist; self.rows = np.arange(len(hist['bins']))
        self.low = hist['edges'][:, 0]; self.high = hist['edges'][self.rows, hist['bins']]

    def __call__(self, x):
        h = self.h; z = (np.asarray(x)-h['center'])/h['scale']
        v = np.sum(z[None]*h['projections'], axis=1)
        scaled = (v-self.low)/(self.high-self.low)*h['bins']
        near_index = np.clip(np.rint(scaled).astype(int), 0, h['bins'])
        edge = h['edges'][self.rows, near_index]
        width=(self.high-self.low)/h['bins']
        tol = np.maximum(64*np.finfo(float).eps*np.maximum(1., np.maximum(np.abs(v), np.abs(edge))),1e-9*width)
        snap = np.abs(v-edge) <= tol
        ix = np.floor(np.clip(scaled, -1, h['bins']+1)).astype(int)
        ix = np.where(snap, near_index, ix)
        ix = np.where(snap & (near_index == h['bins']), h['bins']-1, ix)
        valid = (ix >= 0) & (ix < h['bins']); density = np.full(len(ix), 1e-12)
        density[valid] = np.maximum(h['density'][self.rows[valid], ix[valid]], 1e-12)
        return float(np.cumsum(-np.log(density))[-1]/len(ix))


def empty_state():
    return dict(last_time=None, position=None, velocity=np.zeros(2), acceleration=np.zeros(2),
        yaw_offset=None, start_time=None, accepted_time=None, accepted_position=None,
        accepted_index=-1, positions=[], errors=[], intervals=[], ready=False, report_until=-10**30)


def output_arrays(n):
    r = {k: np.full(n, np.nan) for k in ('score', 'raw_score')}
    r.update({k: np.zeros(n, bool) for k in ('available', 'candidate', 'alarm', 'motion_only', 'anchor_expired')})
    r.update(features=np.full((n, 4), np.nan), last_accepted_index=np.full(n, -1, np.int64))
    return r


def run(g, physical, settings, model=None, histogram=None, cache=None,
        start=0, initial_state=None, prefix=None, checkpoint_indices=()):
    """One operational stream only; no onset, labels or reference argument.

    Prefix scheduling uses identical observed inputs and preserves the complete
    state. Rejected positions/residuals/CIs never enter accepted histories.
    """
    t = g['time_ns']; p = g['position_EN_m']; n = len(t)
    if not np.array_equal(t, physical['time_ns']): raise ValueError('PADS clocks differ')
    result = output_arrays(n)
    if prefix is not None:
        for key in result: result[key][:start] = prefix[key][:start]
    state = empty_state() if initial_state is None else copy.deepcopy(initial_state)
    cache = Kernels(settings) if cache is None else cache
    scorer = None if histogram is None else FastLODA(histogram)
    if model is None:
        model = dict(endpoint_tolerance_m=[1e12, 1e12], GP=dict(length_s=5., nugget=.2, amplitude_m2=[1., 1.]), raw_guard=1e100, score_origin=0.)
    eps = np.asarray(model['endpoint_tolerance_m']); gp = model['GP']
    floor = settings['minimum_sigma_m']**2; w_ns = int(settings['window_s']*1e9)
    maximum = settings['maximum_window_points']; checkpoints = {}; wanted = set(checkpoint_indices)
    screening = settings.get('screening_feedback', True)
    maximum_anchor_age = settings.get('maximum_accepted_anchor_age_s', settings['window_s'])
    innovation = np.full((n, 2), np.nan); residual = np.full((n, 2), np.nan)
    for k in range(start, n):
        if k in wanted: checkpoints[k] = copy.deepcopy(state)
        now = int(t[k]); good = bool(g['usable'][k] and physical['available'][k] and np.isfinite(p[k]).all())
        if not good or (state['last_time'] is not None and not 0 < now-state['last_time'] <= 2_500_000_000):
            until = state['report_until']; state = empty_state(); state['report_until'] = until
            if not good: continue
        if state['last_time'] is None:
            state.update(last_time=now, position=p[k].copy(), start_time=now, accepted_time=now,
                accepted_position=p[k].copy(), accepted_index=k, positions=[(now, p[k].copy())])
            result['last_accepted_index'][k] = k; continue
        dt = (now-state['last_time'])/1e9
        # At time now the complete IMU interval ending now has been observed.
        # Use its mean acceleration, rotated with the PREVIOUS accepted yaw
        # anchor. Holding the preceding interval here creates an avoidable
        # one-interval acceleration lag. The receiver-level constant-mean
        # acceleration approximation itself remains a disclosed input adapter.
        current_acc = np.zeros(2) if state['yaw_offset'] is None else rotate(physical['acceleration_local_mps2'][k], state['yaw_offset'])
        predicted = state['position']+state['velocity']*dt+.5*current_acc*dt*dt
        # A six-axis receiver-level adapter cannot claim indefinitely valid
        # absolute navigation after screening has removed all position anchors.
        # Keep it unavailable until an actual support-segment restart. Do not
        # silently re-admit a previously rejected position as a trusted anchor.
        expired = screening and (now-state['accepted_time'])/1e9 > maximum_anchor_age
        result['anchor_expired'][k] = expired
        if expired:
            state['position'] = predicted
            state['velocity'] += current_acc*dt
            state['last_time'] = now
            result['last_accepted_index'][k] = state['accepted_index']
            continue
        innovation[k] = p[k]-predicted
        points = [(tt, x) for tt, x in state['positions'] if now-tt <= w_ns][-(maximum-1):]+[(now, p[k])]
        endpoint = None
        if len(points) >= settings['polynomial_degree']+1:
            weights = cache.endpoint_weights(tuple(tt-now for tt, _ in points))
            if weights is not None: endpoint = np.clip(weights@np.array([x for _, x in points]), predicted-eps, predicted+eps)
        motion_only = endpoint is None
        if motion_only: endpoint = predicted.copy()
        result['motion_only'][k] = motion_only; residual[k] = endpoint-p[k]
        history = [(tt, x) for tt, x in state['errors'] if now-tt <= w_ns][-maximum:]
        _, factor = cache.gp_weights(tuple(tt-now for tt, _ in history), gp['length_s'], gp['nugget'])
        var = np.maximum(np.asarray(gp['amplitude_m2'])*factor, floor)
        if motion_only:
            age = (now-state['accepted_time'])/1e9
            var = var+(settings['motion_only_acceleration_sigma_mps2']*age*age/2.)**2
        current = [(tt, x, v) for tt, x, v in state['intervals'] if now-tt <= w_ns][-(maximum-1):]+[(now, endpoint, var)]
        age = np.array([(tt-now)/1e9 for tt, _, _ in current]); ww = np.exp(-settings['local_kernel_kappa']*age*age); ww /= ww.sum()
        mean = ww@np.array([x for _, x, _ in current]); vv = (ww*ww)@np.array([v for _, _, v in current])
        supported = state['yaw_offset'] is not None and now-state['start_time'] >= w_ns and (len(history) >= settings['minimum_residual_history'] or state['ready'])
        reject = False
        if supported:
            state['ready'] = True
            feature = np.r_[np.sqrt(np.maximum(vv, floor)), mean-p[k]]
            result['features'][k] = feature; result['available'][k] = True
            if scorer is not None:
                raw = scorer(feature); result['raw_score'][k] = raw
                result['score'][k] = (raw-model['score_origin'])/(model['raw_guard']-model['score_origin'])
                reject = raw > model['raw_guard']; result['candidate'][k] = reject
                if reject and now >= state['report_until']:
                    result['alarm'][k] = True; state['report_until'] = now+int(settings['report_wait_s']*1e9)
        if reject and screening:
            state['position'] = predicted; state['velocity'] = state['velocity']+current_acc*dt
        else:
            elapsed = (now-state['accepted_time'])/1e9; secant = (p[k]-state['accepted_position'])/elapsed
            if np.linalg.norm(secant) >= settings['heading_min_speed_mps']:
                state['yaw_offset'] = float(np.arctan2(secant[1], secant[0])-physical['interval_heading_rad'][k])
            if state['yaw_offset'] is not None:
                acc = rotate(physical['acceleration_local_mps2'][k], state['yaw_offset'])
                state['velocity'] = secant+.5*acc*elapsed if elapsed <= 2.5 else state['velocity']+current_acc*dt
            else: state['velocity'] = secant
            state.update(position=p[k].copy(), accepted_time=now, accepted_position=p[k].copy(), accepted_index=k)
            state['positions'] = (state['positions']+[(now, p[k].copy())])[-maximum:]
            state['errors'] = (state['errors']+[(now, residual[k].copy())])[-maximum:]
            state['intervals'] = (state['intervals']+[(now, endpoint.copy(), var.copy())])[-maximum:]
        state['acceleration'] = np.zeros(2) if state['yaw_offset'] is None else rotate(physical['acceleration_local_mps2'][k], state['yaw_offset'])
        state['last_time'] = now; result['last_accepted_index'][k] = state['accepted_index']
    result.update(time_ns=t.copy(), innovation=innovation, residual=residual)
    return result, checkpoints


def fit(g, physical, settings):
    """Only a normal-FIT stream; four GP choices inside a chronological split."""
    cache = Kernels(settings); loose, _ = run(g, physical, settings, cache=cache)
    ok = np.isfinite(loose['innovation']).all(1)
    if ok.sum() < 100: raise ValueError('Too few normal-FIT PADS intervals')
    eps = np.maximum(np.quantile(np.abs(loose['innovation'][ok]), .99, axis=0), .25)
    model = dict(endpoint_tolerance_m=eps.tolist(), raw_guard=1e100, score_origin=0., GP=dict(length_s=5., nugget=.2, amplitude_m2=[1., 1.]))
    constrained, _ = run(g, physical, settings, model, cache=cache)
    residual = constrained['residual']; indices = np.flatnonzero(np.isfinite(residual).all(1))
    cut = max(60, int(.6*len(indices))); amp = np.maximum(np.var(residual[indices[:cut]], axis=0), settings['minimum_sigma_m']**2)
    trials = []
    for length in settings['GP_length_grid_s']:
        for nugget in settings['GP_nugget_grid']:
            losses = []
            for j in range(cut, len(indices)):
                k = indices[j]; past = indices[:j][-settings['maximum_window_points']:]
                past = past[g['time_ns'][k]-g['time_ns'][past] <= int(settings['window_s']*1e9)]
                if len(past) < settings['minimum_residual_history']: continue
                weights, factor = cache.gp_weights(tuple(int(g['time_ns'][i])-int(g['time_ns'][k]) for i in past), length, nugget)
                mean = weights@residual[past]; var = np.maximum(amp*factor, settings['minimum_sigma_m']**2)
                losses.append(float(np.mean(np.log(var)+(residual[k]-mean)**2/var)))
            if not losses: raise ValueError('No normal-FIT GP validation support')
            trials.append(dict(length_s=length, nugget=nugget, normal_inner_check_NLL=float(np.mean(losses))))
    best = min(trials, key=lambda v: v['normal_inner_check_NLL'])
    model['GP'] = dict(length_s=best['length_s'], nugget=best['nugget'], amplitude_m2=np.maximum(np.var(residual[indices], axis=0), settings['minimum_sigma_m']**2).tolist())
    training, _ = run(g, physical, settings, model, cache=cache); features = training['features'][training['available']]
    hist, metadata = loda.fit(features, settings['seed'], settings['LODA_minimum_projections'], settings['LODA_maximum_projections'], settings['LODA_convergence_tolerance'])
    scorer = FastLODA(hist); scores = np.array([scorer(x) for x in features]); level = float(scores.max())
    model.update(raw_guard=level+max(1e-8, 1e-7*abs(level)), score_origin=float(scores.min())-max(1e-6, 1e-7*abs(float(scores.min()))), normal_rows=len(features), LODA=metadata, faithful_author_reproduction=False,
        screening_feedback=bool(settings.get('screening_feedback', True)), input_adapter='SIX_AXIS_PVT_PAST_COURSE')
    return model, hist, trials
