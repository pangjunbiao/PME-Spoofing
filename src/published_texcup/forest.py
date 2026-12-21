"""Independent supervised control, not a reproduction of a published detector.

Own GNSS/IMU navigation residuals are shared with the independent classical
front end. No PME factor, protected scale, GSD state or proposed weights enter.
Only fit() receives offline synthetic labels. predict() receives sensor-derived
features and a fixed model. One declared forest is fitted, without a grid.
"""
import numpy as np


def features(rep, history_rows=13):
    """Current, trailing mean and standard deviation; no future observations."""
    h = int(history_rows)
    if h < 1:
        raise ValueError('History must be positive')
    x = np.asarray(rep['features'], np.float64)
    b, n, d = x.shape
    supported = np.asarray(rep['history_supported'], bool)
    good = supported & np.isfinite(x).all(2)
    clean = np.where(good[..., None], x, 0.)
    cs = np.concatenate([np.zeros((b, 1, d)), np.cumsum(clean, axis=1)], axis=1)
    ss = np.concatenate([np.zeros((b, 1, d)), np.cumsum(clean*clean, axis=1)], axis=1)
    cnt = np.concatenate([np.zeros((b, 1), int), np.cumsum(good, axis=1)], axis=1)
    out = np.zeros((b, n, 3*d), np.float32)
    available = np.zeros((b, n), bool)
    gaps = np.r_[0, np.cumsum(np.diff(rep['time_ns']) > 2_500_000_000)]
    if n >= h:
        mean = (cs[:, h:]-cs[:, :-h])/h
        var = np.maximum(0., (ss[:, h:]-ss[:, :-h])/h-mean*mean)
        out[:, h-1:] = np.concatenate([clean[:, h-1:], mean, np.sqrt(var)], axis=2)
        available[:, h-1:] = ((cnt[:, h:]-cnt[:, :-h]) == h) & rep['available'][:, h-1:]
        available[:, h-1:] &= (gaps[h-1:]-gaps[:n-h+1] == 0)
    return out, available


def training_rows(rep, cases, deadlines, settings, allow_empty_positives=False):
    """Unique normal history; equal positive mass per eligible FIT case."""
    x, available = features(rep, settings['history_rows'])
    if len(cases)+1 != len(x):
        raise ValueError('FIT population differs')
    normal = np.flatnonzero(available[0])
    if len(normal) < 100:
        raise ValueError('Too little normal FIT support for forest')
    xx = [x[0, normal]]; yy = [np.zeros(len(normal), int)]
    indices = [(0, int(k)) for k in normal]; positives = []
    for i, case in enumerate(cases, 1):
        onset = int(case['protocol_onset_ns'])
        end = min(onset+180_000_000_000, int(deadlines[(case['case_id'], 5)]))
        rows = np.flatnonzero(available[i] & (rep['time_ns'] > onset) & (rep['time_ns'] < end))
        if len(rows) > settings['maximum_positive_rows_per_case']:
            take = np.linspace(0, len(rows)-1, settings['maximum_positive_rows_per_case']).astype(int)
            rows = rows[take]
        if len(rows):
            positives.append((i, rows))
    if not positives and not allow_empty_positives:
        raise ValueError('No supported early positive FIT rows')
    weights = [np.full(len(normal), .5/len(normal))]
    for i, rows in positives:
        xx.append(x[i, rows]); yy.append(np.ones(len(rows), int))
        weights.append(np.full(len(rows), .5/(len(positives)*len(rows))))
        indices.extend((i, int(k)) for k in rows)
    return (np.concatenate(xx), np.concatenate(yy), np.concatenate(weights),
            np.asarray(indices, np.int64), available)


def fit(rep, cases, deadlines, settings):
    x, y, _, indices, _ = training_rows(rep, cases, deadlines, settings)
    return fit_rows(x, y, indices, settings)


def fit_rows(x, y, indices, settings):
    """The runner assembles these FIT rows in bounded-memory case batches."""
    from sklearn.ensemble import RandomForestClassifier
    import sklearn
    if not np.any(y == 1) or not np.any(y == 0):
        raise ValueError('Forest training requires both supported classes')
    weights = np.zeros(len(y), float)
    weights[y == 0] = .5/(y == 0).sum()
    groups, counts = np.unique(indices[y == 1, 0], return_counts=True)
    for group, count in zip(groups, counts):
        weights[(y == 1) & (indices[:, 0] == group)] = .5/(len(groups)*count)
    estimator = RandomForestClassifier(n_estimators=settings['trees'],
        max_depth=settings['maximum_depth'], min_samples_leaf=settings['minimum_leaf_rows'],
        max_features='sqrt', bootstrap=True, random_state=settings['seed'],
        n_jobs=settings['jobs'], class_weight=None)
    estimator.fit(x, y, sample_weight=weights)
    arrays = export(estimator)
    record = dict(sklearn_version=sklearn.__version__, settings=settings,
        normal_rows=int((y == 0).sum()), positive_rows=int((y == 1).sum()),
        eligible_FIT_cases=int(len(np.unique(indices[y == 1, 0]))),
        normal_mass=float(weights[y == 0].sum()), attack_mass=float(weights[y == 1].sum()),
        input_channels=int(x.shape[1]), fitted_trees=len(estimator.estimators_),
        total_tree_nodes=int(sum(t.tree_.node_count for t in estimator.estimators_)),
        architecture_search=False, evaluation_roles_used=False,
        label_window='Strictly after onset and before min(5-m crossing, onset+180 s)',
        probability_interpretation='Uncalibrated forest score; not an attack posterior',
        source_claim='Standard independent random-forest control, not a SOTA author reproduction')
    return estimator, arrays, record, indices


def export(estimator):
    """Non-pickle checkpoint; probabilities follow sklearn weighted leaves."""
    counts = [t.tree_.node_count for t in estimator.estimators_]
    offsets = np.r_[0, np.cumsum(counts)].astype(np.int64)
    return dict(offsets=offsets,
        left=np.concatenate([t.tree_.children_left for t in estimator.estimators_]),
        right=np.concatenate([t.tree_.children_right for t in estimator.estimators_]),
        feature=np.concatenate([t.tree_.feature for t in estimator.estimators_]),
        threshold=np.concatenate([t.tree_.threshold for t in estimator.estimators_]),
        positive=np.concatenate([t.tree_.value[:, 0, 1]/t.tree_.value[:, 0].sum(1) for t in estimator.estimators_]),
        input_channels=np.asarray(estimator.n_features_in_, np.int64))


def array_predict(model, x):
    """Portable checkpoint verifier; the run uses sklearn's fast tree engine."""
    x = np.asarray(x, np.float32)
    if x.shape[1] != int(model['input_channels']):
        raise ValueError('Forest channel schema differs')
    score = np.zeros(len(x))
    for base in model['offsets'][:-1]:
        node = np.full(len(x), int(base), np.int64)
        while True:
            active = model['left'][node] >= 0
            if not active.any():
                break
            ids = np.flatnonzero(active); nodes = node[ids]
            left = x[ids, model['feature'][nodes]] <= model['threshold'][nodes]
            node[ids] = int(base)+np.where(left, model['left'][nodes], model['right'][nodes])
        score += model['positive'][node]
    return score/(len(model['offsets'])-1)


def predict(rep, estimator, settings):
    x, available = features(rep, settings['history_rows'])
    score = np.full(available.shape, np.nan)
    flat = x.reshape(-1, x.shape[-1]); ids = np.flatnonzero(available.ravel())
    for a in range(0, len(ids), settings['prediction_batch_rows']):
        selected = ids[a:a+settings['prediction_batch_rows']]
        score.ravel()[selected] = estimator.predict_proba(flat[selected])[:, 1]
    return score
