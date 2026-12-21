"""Accepted sensitivity replay/calibration functions, preserved without equation changes.
Source: GNSS_TEXCUP_PARAMETER_SENSITIVITY_V1; see REFERENCE_BINDING.json.
"""
import copy

import io

import json

import os

import tempfile

import time

import unittest

from pathlib import Path

import numpy as np

from src.config import read_config, canonical_hash

from src.data.texcup import write_csv

from src.detection.gsd import QBAState

from src.experiments.policies import persistence

from src.experiments.gsd_controls import combine, path_candidates, load_decisions

from src.experiments.texcup_ablations import rebase_inputs

from src.experiments.texcup_release import input_for

from src.experiments.backbone_effect import evaluate_decisions

from src.experiments.release_support import require, load_npz

from src.independent.io import Reviewed

from src.training.calibrate import load_frozen

from src.utils.provenance import write_json, sha256_file, _replace_with_retry

DEFAULTS = dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=3)

def check_parameters(values):
    require(set(values) == set(DEFAULTS), 'Unknown or missing sensitivity parameter')
    require(np.isfinite(values['tau_s']) and values['tau_s'] > 0., 'Invalid memory time')
    require(np.isfinite(values['kappa']) and values['kappa'] >= 0., 'Invalid evidence margin')
    require(np.isfinite(values['eta']) and 0. < values['eta'] <= 1., 'Invalid quality floor')
    n = values['persistence_rows']
    require(type(n) is int and 1 <= n <= 10, 'Persistence must be a positive integer')

def model_for(original, values):
    check_parameters(values)
    model = copy.deepcopy(original)
    model['accumulation'].update({k: values[k] for k in ('tau_s', 'kappa', 'eta')})
    return model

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

def normal_envelope(inputs, params):
    """Same zero-state-restart envelope as the original normal calibration."""
    require(inputs['z'].shape[0] == 1, 'Calibration accepts one unique normal stream only')
    t = inputs['time_ns']; n = len(t); state = QBAState(n, params, np.inf)
    result = np.full(n, np.nan); indices = np.arange(n)
    for k, tt in enumerate((t-t[0])/1e9):
        state.clear(indices == k); state.last[k] = np.nan
        s, _, _ = state.update(tt, np.full(n, inputs['z'][0, k]),
            (indices <= k) & inputs['available'][0, k], np.full(n, inputs['quality'][0, k]))
        valid = s[:k+1][np.isfinite(s[:k+1])]
        if len(valid):
            result[k] = valid.max()
    return result

def calibrate(normal, original, values, quantile=.9):
    """Only normal-FIT inputs/readouts; no attack or evaluation metadata accepted."""
    require(normal['inputs']['z'].shape[0] == normal['bins'].shape[0]
            == normal['short_normalized'].shape[0] == 1, 'Non-normal calibration population')
    model = model_for(original, values)
    env = normal_envelope(normal['inputs'], model['accumulation']); finite = np.isfinite(env)
    require(finite.sum() >= 30, 'Insufficient normal-FIT accumulation support')
    peak = max(0., float(env[finite].max())); h = peak+max(1e-10, 1e-9*peak)
    moving = finite & (normal['bins'][0] == 0)
    mp = max(0., float(env[moving].max())) if moving.sum() >= 30 else peak
    hm = min(h, mp+max(1e-10, 1e-9*mp))
    st = normal['short_time']; lt = normal['inputs']['time_ns']; ix = np.searchsorted(st, lt)
    require(np.all(ix < len(st)) and np.array_equal(st[ix], lt), 'Normal calibration clocks differ')
    persistent = persistence(st, normal['short_normalized'], values['persistence_rows'])[0, ix]
    mask = normal['inputs']['available'][0] & (normal['bins'][0] == 0) & np.isfinite(persistent)
    source = persistent[mask] if mask.sum() >= 30 else persistent[np.isfinite(persistent)]
    require(len(source) > 0, 'No paired normal short scores')
    cutoff = float(np.quantile(source, quantile))
    require(0. < cutoff < 1., 'Invalid fitted support cutoff')
    model.update(global_guard=h, moving_guard=hm, support_cutoff=cutoff)
    record = dict(global_guard=h, moving_guard=hm, support_cutoff=cutoff,
        normal_rows=int(finite.sum()), moving_rows=int(moving.sum()), paired_rows=len(source),
        support_quantile=quantile, neural_guards_changed=False, FIT_only=True,
        attack_or_evaluation_outcomes_used=False, future_FA_guarantee=False)
    if values == DEFAULTS:
        for key in ('global_guard', 'moving_guard', 'support_cutoff'):
            require(np.isclose(model[key], original[key], rtol=1e-7, atol=1e-9),
                    'Recomputed default calibration differs: '+key)
        # Tiny operational roundoff was documented in the accepted backbone
        # study. Keep the historical default's exact saved constants in both
        # panels after checking normal-only recomputation agrees numerically.
        for key in ('global_guard', 'moving_guard', 'support_cutoff'):
            model[key] = original[key]
        record['default_anchored_to_verified_original_constants'] = True
    return model, record

def prepare(learning, backbone, role, previous, model, normal_only=False):
    rid = role['role_id']; label = role['role']
    data = learning.arrays('policy_inputs/'+rid+'.npz')
    raw = backbone.arrays('readouts/'+label+'.npz')
    require(np.array_equal(raw['stream_ids'], data['stream_ids']) and
            np.array_equal(raw['short_time_ns'], data['short_time_ns']) and
            np.array_equal(raw['long_time_ns'], data['long_time_ns']), 'Operational cache clocks/order differ')
    inputs = rebase_inputs(input_for(data, 'PROTECTED'), data['PROTECTED__motion_bin'],
                           previous, model['normal_transform'])
    bins = data['PROTECTED__motion_bin']; ids = data['stream_ids']
    require(len(ids) == 385 and str(ids[0]) == rid and len(set(ids.tolist())) == 385,
            'Sensitivity requires one normal and all 384 registered attacks')
    ln = raw['MLP__PROTECTED']/model['long_guard']; sn = raw['MLP__SHORT']/model['short_guard']
    require(np.array_equal(np.isfinite(sn), raw['short_available']), 'Short support/readout mismatch')
    if normal_only:
        inputs = {k: v if k == 'time_ns' else v[:1] for k, v in inputs.items()}
        bins, ids, ln, sn = bins[:1], ids[:1], ln[:1], sn[:1]
    return dict(inputs=inputs, bins=bins, ids=ids, short_time=raw['short_time_ns'],
                long_normalized=ln, short_normalized=sn)

def write_decision(path, result, ids):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    require(result['alarm'].shape == result['available'].shape and
            np.all(~result['alarm'] | result['available']), 'Invalid sensitivity decision support')
    fd, name = tempfile.mkstemp(prefix='.decision-', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            np.savez_compressed(f, time_ns=result['time_ns'], stream_ids=np.asarray(ids),
                shape=np.asarray(result['alarm'].shape, np.int64),
                alarm_bits=np.packbits(result['alarm'], axis=1, bitorder='little'),
                available_bits=np.packbits(result['available'], axis=1, bitorder='little'))
        _replace_with_retry(Path(name), path)
    finally:
        try: os.unlink(name)
        except OSError: pass

def verify_default(backbone, role, prepared, trace):
    a = backbone.arrays('decisions/'+role['role']+'/MLP__PROTECTED__GSD.npz')
    shape = tuple(int(v) for v in a['shape'])
    require(shape == trace['alarm'].shape and np.array_equal(a['time_ns'], trace['time_ns'])
            and np.array_equal(a['stream_ids'], prepared['ids']), 'Default replay identity differs')
    for key in ('alarm', 'available'):
        old = np.unpackbits(a[key+'_bits'], axis=1, count=shape[1], bitorder='little').astype(bool)
        require(np.array_equal(old, trace[key]), 'Historical default '+key+' changed')
    return dict(role=role['role'], histories=shape[0], alarm_mismatches=0,
                support_mismatches=0, passed=True)

def case_catalog(backbone, roles, recipe):
    """Called only after all new decisions have been saved; metadata for metrics."""
    from src.evaluation.release_metrics import deadlines_for
    rows = backbone.csv('results/CASE_METRICS.csv', 'OFFLINE_EVALUATION_AFTER_ALL_REPLAYS')
    result = {}
    for role in roles:
        selected = [r for r in rows if r['role'] == role['role'] and r['method'] == 'MLP__PROTECTED__GSD']
        fields = ('case_id', 'role_id', 'role', 'onset_group_id', 'family',
                  'nominal_plateau_rate_mps', 'direction', 'protocol_onset_ns')
        cases = [{k: r[k] for k in fields} for r in selected]
        for c in cases:
            c['protocol_onset_ns'] = int(c['protocol_onset_ns'])
            c['nominal_plateau_rate_mps'] = float(c['nominal_plateau_rate_mps'])
        require(len(cases) == len({c['case_id'] for c in cases}) == 384, 'Incomplete sensitivity case catalog')
        deadlines = deadlines_for(cases, recipe)
        require(all(deadlines[(r['case_id'], b)] == int(r['deadline%dm_ns'%b])
                    for r in selected for b in (5, 10)), 'Registered attack deadlines changed')
        result[role['role']] = cases, deadlines
    return result
