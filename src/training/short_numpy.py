"""Original selected short-MLP recipe: NumPy initialization and float64 Adam.

The six learned arrays use the original names/orientation. FIT examples and
weights are supplied by the separate target builder; no held data is read.
"""
import math
import numpy as np


def initialize(seed, features=13, history=13, width=16):
    rng = np.random.default_rng(seed)
    sizes = (history * features, width, width, 1)
    net = {}
    for j, (a, b) in enumerate(zip(sizes[:-1], sizes[1:]), 1):
        net['W%d' % j] = rng.normal(0., 1. / np.sqrt(a), size=(a, b))
        net['b%d' % j] = np.zeros(b)
    return net


def forward(net, x):
    flat = x.reshape(len(x), -1).astype(float)
    h1 = np.tanh(flat @ net['W1'] + net['b1'])
    h2 = np.tanh(h1 @ net['W2'] + net['b2'])
    return (h2 @ net['W3'] + net['b3'])[:, 0], (flat, h1, h2)


def gradients(net, x, y):
    z, (flat, h1, h2) = forward(net, x)
    sigmoid = np.exp(-np.logaddexp(0., -z))
    d = ((sigmoid - y) / len(y))[:, None]
    grad = {'W3': h2.T @ d, 'b3': d.sum(axis=0)}
    d2 = (d @ net['W3'].T) * (1. - h2 * h2)
    grad.update(W2=h1.T @ d2, b2=d2.sum(axis=0))
    d1 = (d2 @ net['W2'].T) * (1. - h1 * h1)
    grad.update(W1=flat.T @ d1, b1=d1.sum(axis=0))
    return float(np.mean(np.logaddexp(0., z) - y * z)), grad


def train(seed, examples, epochs=8, learning_rate=.001, weight_decay=.001,
          batch_size=256, minimum_updates=8, clip_norm=1., log=None):
    x, y, weights = examples
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float).copy()
    weights /= weights.sum()
    if x.ndim != 3 or x.shape[1:] != (13, 13):
        raise ValueError('The selected short MLP requires 13 x 13 inputs')
    if not (np.isfinite(x).all() and np.isfinite(y).all() and
            np.isfinite(weights).all() and (weights >= 0).all()):
        raise ValueError('Nonfinite short training examples')
    rng = np.random.default_rng(seed)
    net = initialize(seed)
    initial = {k: v.copy() for k, v in net.items()}
    mom = {k: np.zeros_like(v) for k, v in net.items()}
    var = {k: np.zeros_like(v) for k, v in net.items()}
    step = 0
    updates = max(minimum_updates, int(math.ceil(len(y) / batch_size)))
    history = []
    for epoch in range(1, epochs + 1):
        losses = []
        for _ in range(updates):
            ix = rng.choice(len(y), size=batch_size, replace=True, p=weights)
            loss, grad = gradients(net, x[ix], y[ix])
            if not math.isfinite(loss):
                raise ValueError('Nonfinite original-recipe short loss')
            step += 1
            norm = np.sqrt(sum(np.sum(v * v) for v in grad.values()))
            factor = min(1., clip_norm / max(norm, 1e-12))
            for key in net:
                gg = grad[key] * factor
                mom[key] = .9 * mom[key] + .1 * gg
                var[key] = .999 * var[key] + .001 * gg * gg
                net[key] *= 1. - learning_rate * weight_decay
                net[key] -= learning_rate * (mom[key] / (1. - .9 ** step)) / (
                    np.sqrt(var[key] / (1. - .999 ** step)) + 1e-8)
            losses.append(loss)
        row = dict(kind='MLP_SHORT', seed=seed, epoch=epoch,
                   mean_loss=float(np.mean(losses)), updates=updates)
        history.append(row)
        if log:
            log('Fitting MLP_SHORT seed %d epoch %d/%d loss %.6f (original NumPy float64 recipe)',
                seed, epoch, epochs, row['mean_loss'])
    return net, initial, history
