"""Four-parameter, one-at-a-time sensitivity of the frozen TEX-CUP detector.

No model selection, neural training, reference trajectory or UrbanNav input.
The fixed-guard panel tests the deployed configuration after a perturbation.
The recalibrated panel repeats only normal-FIT guard calibration per setting.
The original neural weights, physical representation and readouts stay fixed.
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

NAME = 'TEX-CUP Parameter Sensitivity'
DEFAULTS = dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=3)
GRIDS = dict(tau_s=[10., 20., 30., 45., 60.], kappa=[0., .125, .25, .375, .5],
             eta=[.25, .375, .5, .625, .75], persistence_rows=[1, 2, 3, 4, 5])
PROTOCOLS = ('FIXED_GUARDS', 'NORMAL_FIT_RECALIBRATED')


def validate(config):
    require(config['dataset'] == 'TEX_CUP_ONLY' and config['neural_training'] is False
            and config['model_selection'] is False, 'Sensitivity must be a frozen TEX-CUP study')
    require(config['defaults'] == DEFAULTS and config['grids'] == GRIDS,
            'Default values or declared one-at-a-time grid changed')
    require(tuple(config['protocols']) == PROTOCOLS and config['support_quantile'] == .9,
            'Guard sensitivity protocol changed')
    require(config['metrics'] == ['before5m', 'before10m', 'detected_180s', 'normal_alarms',
            'FA_per_hour', 'capped_mean_delay_180s'], 'Use the registered main metrics')
    require(len(settings()) == 17, 'Exactly 17 unique settings are required')


def settings():
    result = [dict(id='DEFAULT', parameter='DEFAULT', value='', values=dict(DEFAULTS))]
    for parameter, grid in GRIDS.items():
        for value in grid:
            if value == DEFAULTS[parameter]:
                continue
            values = dict(DEFAULTS); values[parameter] = value
            token = ('%g' % value).replace('.', 'p')
            result.append(dict(id=parameter.upper()+'_'+token, parameter=parameter,
                               value=value, values=values))
    return result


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


def axis_rows(metrics):
    rows = []
    for r in metrics:
        if r['cohort'] != 'ALL':
            continue
        if r['setting'] == 'DEFAULT':
            for parameter in GRIDS:
                rows.append(dict(r, axis=parameter, axis_value=DEFAULTS[parameter]))
        else:
            rows.append(dict(r, axis=r['parameter'], axis_value=r['value']))
    return rows


def make_figures(out, axes_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = out/'figures'; folder.mkdir(exist_ok=True)
    labels = dict(tau_s=r'Memory $\tau$ (s)', kappa=r'Margin $\kappa$',
                  eta=r'Quality floor $\eta$', persistence_rows='Short persistence (outputs)')
    files = []
    for protocol in PROTOCOLS:
        fig, axes = plt.subplots(3, 4, figsize=(13., 7.9))
        for col, parameter in enumerate(GRIDS):
            for role, color, name in [('DEVELOPMENT_VALIDATION', '#2166ac', '9 May development'),
                                      ('INSPECTED_CROSS_DAY_CHECK', '#b35806', '12 May inspected cross-day')]:
                rr = sorted([r for r in axes_data if r['protocol'] == protocol and r['role'] == role
                             and r['axis'] == parameter], key=lambda r: r['axis_value'])
                x = [r['axis_value'] for r in rr]
                axes[0, col].plot(x, [r['before5m'] for r in rr], '-o', color=color, label=name+' <5 m', ms=3)
                axes[0, col].plot(x, [r['before10m'] for r in rr], '--s', color=color, label=name+' <10 m', ms=3)
                axes[1, col].plot(x, [r['FA_per_hour'] for r in rr], '-o', color=color, ms=3)
                axes[2, col].plot(x, [r['capped_mean_delay_180s'] for r in rr], '-o', color=color, ms=3)
            for row in range(3):
                ax = axes[row, col]; ax.axvline(DEFAULTS[parameter], ls=':', color='.4', lw=1)
                ax.set_xticks(GRIDS[parameter]); ax.grid(alpha=.2)
                ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            axes[0, col].set_ylim(0, 384); axes[1, col].set_ylim(bottom=0)
            axes[2, col].set_ylim(0, 180); axes[2, col].set_xlabel(labels[parameter])
        axes[0, 0].set_ylabel('Timely attacks / 384'); axes[1, 0].set_ylabel('Normal alarms / hour')
        axes[2, 0].set_ylabel('Mean delay (s; 180-s limit)')
        fig.suptitle('Normal-FIT recalibration per setting' if protocol == PROTOCOLS[1]
                     else 'Original guards held fixed')
        handles, labels_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels_, loc='lower center', ncol=2, frameon=False, fontsize=8)
        fig.tight_layout(rect=(0, .07, 1, .96))
        for suffix in ('pdf', 'svg', 'png'):
            path = folder/('SENSITIVITY_'+protocol+'.'+suffix)
            fig.savefig(path, dpi=180, bbox_inches='tight'); files.append(path.relative_to(out).as_posix())
        plt.close(fig)
    return files


def run_tests(out):
    names = ['tests.test_parameter_sensitivity', 'tests.test_alarm_state_rules',
             'tests.test_budget_and_delay_metrics', 'tests.test_json_atomic_records']
    stream = io.StringIO(); suite = unittest.defaultTestLoader.loadTestsFromNames(names)
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    write_json(out/'audit/SENSITIVITY_TESTS.json', dict(passed=result.wasSuccessful(),
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors)))
    (out/'audit/SENSITIVITY_TESTS.txt').write_text(stream.getvalue(), encoding='utf-8')
    require(result.wasSuccessful(), 'Sensitivity verification tests failed')
    return result.testsRun


def run_sensitivity(root, bundle, out, log):
    started = time.perf_counter(); config = read_config(root/'configs/experiments/parameter_sensitivity.yaml')
    validate(config); (out/'audit').mkdir(exist_ok=True, parents=True)
    write_json(out/'protocol/REGISTERED_BEFORE_NEW_REPLAY.json', config)
    tests = run_tests(out)
    learning = Reviewed(root, config['learning_parent'], log)
    backbone = Reviewed(root, config['backbone_parent'], log)
    identity = read_config(root/'configs/method/frozen_reference.yaml')
    original, _ = load_frozen(root, identity['payload_manifest_sha256'])
    require(original['accumulation'] == {k: DEFAULTS[k] for k in ('tau_s', 'kappa', 'eta')},
            'Historical accumulation defaults differ from registration')
    require(read_config(root/'configs/method/pme_gsd.yaml')['persistence_rows'] == 3,
            'Historical short persistence differs')
    ledger = learning.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')
    require(ledger['held_results_used'] is False, 'Source normal transform used evaluation outcomes')
    previous = ledger['normal_transforms']['PROTECTED']
    # Model/representation creators are not modified by this overlay.
    source_paths = ['src/detection/gsd.py', 'src/experiments/policies.py',
                    'src/experiments/texcup_ablations.py', 'src/models/readouts.py']
    sources = {p: sha256_file(root/p) for p in source_paths}
    for p in source_paths:
        require(sha256_file(backbone.file('code_snapshot/'+p)) == sources[p],
                'Frozen mathematical dependency changed: '+p)
    normal = prepare(learning, backbone, config['roles'][0], previous, original, normal_only=True)
    fitted = {}; calibration_rows = []
    for setting in settings():
        fixed = model_for(original, setting['values'])
        recal, record = calibrate(normal, original, setting['values'], config['support_quantile'])
        fitted[setting['id']] = {PROTOCOLS[0]: fixed, PROTOCOLS[1]: recal}
        calibration_rows.append(dict(setting=setting['id'], parameter=setting['parameter'],
            value=setting['value'], **record))
    write_csv(out/'calibration/NORMAL_FIT_CALIBRATION.csv', calibration_rows)
    frozen = dict(original_model=original, variants=fitted, normal_FIT_only=True,
        original_defaults_changed=False, neural_weights_or_guards_changed=False,
        calibration_used_evaluation_outcomes=False, no_parameter_winner_selected=True)
    lock = out/'calibration/FROZEN_BEFORE_EVALUATION.json'; write_json(lock, frozen); lock_hash = sha256_file(lock)
    log('%s: 17 unique settings, four parameters, two guard protocols. No neural training, architecture search or UrbanNav replay.', NAME)
    log('Defaults verified: tau=30 s; kappa=0.25; eta=0.5; persistence=3 outputs. All calibration frozen using the unique normal FIT history.')
    catalog = []; regression = []
    for role in config['roles']:
        prepared = prepare(learning, backbone, role, previous, original)
        default_trace = replay(prepared, original, 3)
        regression.append(verify_default(backbone, role, prepared, default_trace))
        for setting in settings():
            for protocol in PROTOCOLS:
                # Execute each perturbation with its complete reset/holdoff state.
                tr = default_trace if setting['id'] == 'DEFAULT' else replay(prepared,
                    fitted[setting['id']][protocol], setting['values']['persistence_rows'])
                relative = 'decisions/'+role['role']+'/'+protocol+'/'+setting['id']+'.npz'
                write_decision(out/relative, tr, prepared['ids'])
                entry = dict(role=role['role'], setting=setting['id'], protocol=protocol,
                    parameter=setting['parameter'], value=setting['value'], file=relative,
                    sha256=sha256_file(out/relative))
                catalog.append(entry)
                # Publish separate immutable completion records; avoid rewriting a
                # single progress file repeatedly under Windows file scanners.
                write_json(out/'audit/decision_records'/role['role']/protocol/(setting['id']+'.json'), entry)
            log('%s | %s: both complete-history protocols saved (%d streams each).',
                role['role'], setting['id'], len(prepared['ids']))
    require(len(catalog) == 102 and len(regression) == 3, 'Sensitivity replay coverage incomplete')
    require(sha256_file(lock) == lock_hash, 'Calibration changed during evaluation replay')
    write_json(out/'audit/DEFAULT_REGRESSION.json', regression)
    write_json(out/'audit/COMPLETED_DECISION_STREAMS.json', catalog)
    # Only now read labels/onsets for offline performance accounting.
    recipe = read_config(root/'configs/attacks/existing_v1.yaml')['protocol']
    cases_by_role = case_catalog(backbone, config['roles'], recipe)
    all_cases = []; summaries = []
    for entry in catalog:
        require(sha256_file(out/entry['file']) == entry['sha256'], 'Saved sensitivity decisions changed')
        ids, tr = load_decisions(out/entry['file']); cases, deadlines = cases_by_role[entry['role']]
        rr, mm = evaluate_decisions(tr, ids, cases, deadlines, entry['role'], entry['setting'])
        meta = {k: entry[k] for k in ('setting', 'protocol', 'parameter', 'value')}
        all_cases.extend(dict(r, **meta) for r in rr); summaries.extend(dict(m, **meta) for m in mm)
        m = next(m for m in mm if m['cohort'] == 'ALL')
        log('%s | %s | %s: before5m %d/384; before10m %d/384; within180s %d/384; normal alarms %d; FA/h %.5f; delay %.2f s',
            entry['role'], entry['setting'], entry['protocol'], m['before5m'], m['before10m'],
            m['detected_180s'], m['normal_alarms'], m['FA_per_hour'], m['capped_mean_delay_180s'])
    require(len(all_cases) == 39168 and len(summaries) == 306, 'Sensitivity metric coverage incomplete')
    write_csv(out/'results/CASE_METRICS.csv', all_cases)
    write_csv(out/'results/ROLE_COHORT_METRICS.csv', summaries)
    axes_data = axis_rows(summaries)
    write_csv(out/'results/PLOT_DATA.csv', axes_data)
    baseline = {(r['protocol'], r['role'], r['cohort']): r for r in summaries if r['setting'] == 'DEFAULT'}
    changes = []
    for r in summaries:
        d = baseline[(r['protocol'], r['role'], r['cohort'])]
        changes.append(dict(r, **{'delta_'+k: r[k]-d[k] for k in ('before5m', 'before10m',
            'detected_180s', 'normal_alarms', 'FA_per_hour', 'capped_mean_delay_180s')}))
    write_csv(out/'results/CHANGE_FROM_DEFAULT.csv', changes)
    figures = make_figures(out, axes_data)
    lines = ['# TEX-CUP parameter sensitivity', '',
        'Four GSD decision parameters are changed one at a time. PME, MLP weights, neural guards, observations and attacks remain fixed.',
        'The normal-FIT recalibrated panel is the main parameter comparison; the fixed-guard panel measures deployment sensitivity.',
        'All settings are retained. Neither panel selects a new best parameter from the inspected evaluation days.', '',
        'Defaults: tau=30 s; kappa=0.25; eta=0.5; short persistence=3 outputs.',
        'The stored default matches all 1,155 historical streams in alarms and support.', '',
        'Use results/ROLE_COHORT_METRICS.csv for every metric, PLOT_DATA.csv for the four parameter plots, and CHANGE_FROM_DEFAULT.csv for paired default comparisons.',
        'Mean delay assigns 180 s to misses and limits later alarms to 180 s. Normal exposure is counted once per role.',
        'This study concerns GSD sensitivity. It does not vary PME window length, drift-bank design, scale floors or the MLP architecture.',
        'Both evaluation days were inspected previously. These curves are descriptive robustness evidence, not a new blind test or a false-alarm guarantee.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    write_json(out/'audit/READ_INPUT_LEDGER.json', dict(learning=learning.record, backbone=backbone.record))
    result = dict(passed=True, stage_number=14, parent_artifact=backbone.record,
        unique_settings=17, guard_protocols=2, parameter_count=4, complete_stream_files=102,
        attack_case_metric_rows=39168, cohort_metric_rows=306, default_histories_verified=1155,
        default_alarm_or_support_mismatches=0, neural_training_run=False,
        normal_guard_calibration_run=True, parameter_winner_selected=False,
        original_results_changed=False, datasets=['TEX_CUP'], tests_run=tests,
        figures=figures, elapsed_s=time.perf_counter()-started,
        interpretation='One-at-a-time GSD sensitivity with fixed and normal-FIT recalibrated guards. Not a replacement default, new blind validation or a SOTA comparison.')
    write_json(out/'audit/SENSITIVITY_SUMMARY.json', result)
    log('%s completed: 17 settings; both protocols; all cases retained; default regression passed.', NAME)
    return result
