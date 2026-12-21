"""CfC inference for the published default cell; no labels or fitting here.

Long and short histories use their original, different gap/time conventions.
The NumPy equations are checked against ncps.torch.CfCCell in the tests.
"""
import numpy as np
from src.models import readouts


def check_weights(net, inputs, width):
    shapes = {'cell.backbone.0.weight': (width, inputs + width),
              'cell.backbone.0.bias': (width,), 'head.weight': (1, width), 'head.bias': (1,)}
    for layer in ('ff1', 'ff2', 'time_a', 'time_b'):
        shapes['cell.' + layer + '.weight'] = (width, width)
        shapes['cell.' + layer + '.bias'] = (width,)
    if set(net) != set(shapes) or any(net[k].shape != shape or not np.isfinite(net[k]).all()
                                     for k, shape in shapes.items()):
        raise ValueError('Incomplete, nonfinite or incompatible CfC weights')


def affine(x, net, name):
    return x @ net[name + '.weight'].T + net[name + '.bias']


def logits(net, x, path):
    x = np.asarray(x, np.float64)
    width = len(net['cell.ff1.bias']); h = np.zeros((len(x), width)); age = np.zeros((len(x), 1))
    for k in range(x.shape[1]):
        current = x[:, k]
        if path == 'LONG':
            dt = current[:, 3:4] * 5.; ok = current[:, 2:3] > .5
            age += dt; h = np.where((age > 15.) | (current[:, 4:5] > .5), 0., h)
            step = np.maximum(dt / 5., .001)
        elif path == 'SHORT':
            ok = current[:, 6:7] > .5; step = np.clip(current[:, 7:8], .001, 5.)
        else:
            raise ValueError('Unknown CfC path')
        z = np.tanh(affine(np.concatenate([current, h], axis=1), net, 'cell.backbone.0'))
        a = np.tanh(affine(z, net, 'cell.ff1')); b = np.tanh(affine(z, net, 'cell.ff2'))
        gate_logit = affine(z, net, 'cell.time_a') * step + affine(z, net, 'cell.time_b')
        gate = np.exp(-np.logaddexp(0., -gate_logit))
        candidate = a * (1. - gate) + b * gate
        if path == 'LONG':
            h = np.where(ok, candidate, h * np.exp(-dt / 30.)); age = np.where(ok, 0., age)
        else:
            h = np.where(ok, candidate, 0.)
    return affine(h, net, 'head')[:, 0]


def ensemble(nets, histories, path, batch=2048):
    shape = histories.shape[:2]; flat = histories.reshape((-1,) + histories.shape[-2:])
    values = np.empty(len(flat), np.float64)
    for a in range(0, len(flat), batch):
        part = flat[a:a+batch]
        values[a:a+len(part)] = np.logaddexp(0., np.mean([logits(n, part, path) for n in nets], axis=0))
    return values.reshape(shape)


def predict_long(nets, inputs, stream_batch=12):
    values = np.full(inputs['z'].shape, np.nan)
    for a in range(0, len(values), stream_batch):
        sub = {k: v if k == 'time_ns' else v[a:a+stream_batch] for k, v in inputs.items()}
        w, ok = readouts.windows(sub); v = ensemble(nets, w, 'LONG'); v[~ok] = np.nan
        values[a:a+len(v)] = v
    return values


def predict_short(nets, features, supported):
    result = np.full(supported.shape, np.nan)
    for i in range(len(features)):
        x = np.pad(features[i:i+1], ((0, 0), (12, 0), (0, 0)))
        w = np.lib.stride_tricks.sliding_window_view(x, 13, axis=1).transpose(0, 1, 3, 2)
        result[i] = ensemble(nets, w, 'SHORT')[0]
    result[~supported] = np.nan
    return result
