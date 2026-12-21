"""Four fixed TEX-CUP interventions; no search, training or external scoring.

Operational caches are verified before reuse. Case labels are read only after
all decision streams have been generated. Ordinary-scale readouts were fitted
on the original FIT data with the original architecture, seeds and budget.
"""
import io
import json
import shutil
import unittest
from pathlib import Path

import numpy as np

from src.config import read_config
from src.data.texcup import read_csv, write_csv, child
from src.detection import gsd
from src.evaluation.release_metrics import evaluate, curves
from src.experiments import policies
from src.experiments.release_support import require, verify_parent, load_npz, save_npz
from src.experiments.texcup_release import input_for, old_cases
from src.models import readouts
from src.training.calibrate import load_frozen
from src.utils.provenance import sha256_file, write_json

NAME = 'TEX-CUP Contribution Ablations'
ORDER = ('PME_GSD_FULL', 'PME_ORDINARY_SCALE', 'LONG_ONLY', 'SHORT_ONLY',
         'DIRECT_READOUT_DECISIONS')


def check_registration(config):
    require(config['dataset'] == 'TEX_CUP_ONLY' and config['training_run'] is False
            and config['search_run'] is False, 'Ablations must remain TEX-CUP replay only')
    expected = [('GSD', 'PROTECTED'), ('GSD', 'ORDINARY'), ('NO_SHORT', 'PROTECTED'),
                ('NO_LONG', 'PROTECTED'), ('STANDARD', 'PROTECTED')]
    require(tuple(x['name'] for x in config['comparisons']) == ORDER and
            [(x['policy'], x['representation']) for x in config['comparisons']] == expected,
            'The four declared interventions changed')
    require(type(config['batch_streams']) is int and 1 <= config['batch_streams'] <= 64,
            'Invalid bounded inference batch size')
    require([r['role'] for r in config['roles']] == ['DEVELOPMENT_FIT',
            'DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'], 'TEX-CUP role coverage changed')
    require(config['metrics'] == ['before5m', 'before10m', 'detected_180s', 'normal_alarms',
            'FA_per_hour', 'capped_mean_delay_180s'], 'Registered main metrics changed')


def rebase_inputs(inputs, bins, previous, target):
    """Recover the same operational quantities under the historical FIT transform.

    The official recomputation differs from the original integrals by roundoff.
    Its saved standardized channels can be converted without using any labels.
    """
    result = {k: np.array(v, copy=True) for k, v in inputs.items()}
    b = np.clip(np.nan_to_num(bins, nan=0.).astype(int), 0, 2)
    result['z'] = ((inputs['z'] * np.asarray(previous['scales'])[b]
                    + np.asarray(previous['centers'])[b]
                    - np.asarray(target['centers'])[b]) / np.asarray(target['scales'])[b])
    gain = np.clip(inputs['gain_factor'], 0., 1.)
    ratio = float(target['gain_scale']) / previous['gain_scale']
    new_gain = gain / np.maximum(gain + ratio * (1. - gain), 1e-30)
    fit = np.clip(inputs['fit_factor'], 0., 1.)
    ratio = (float(previous['remaining_scale']) / target['remaining_scale']) ** 2
    new_fit = fit / np.maximum(fit + ratio * (1. - fit), 1e-30)
    product = gain * fit
    mask = np.divide(inputs['quality'], product, out=np.zeros_like(product), where=product > 0.)
    result.update(gain_factor=new_gain, fit_factor=new_fit,
                  quality=np.clip(mask * new_gain * new_fit, 0., 1.))
    return result


def predict_long_bounded(nets, inputs, batch=24):
    values = np.full(inputs['z'].shape, np.nan)
    for start in range(0, len(values), batch):
        stop = min(len(values), start + batch)
        part = {k: v if k == 'time_ns' else v[start:stop] for k, v in inputs.items()}
        history, supported = readouts.windows(part)
        raw = readouts.predict(nets, history)
        raw[~supported] = np.nan
        values[start:stop] = raw
    return values


def load_ordinary_payload(root, config):
    directory = root / 'models/frozen_ablation_reference'
    p = directory / 'PROVENANCE.json'
    require(sha256_file(p) == config['ablation_payload_manifest_sha256'],
            'Ordinary-scale payload provenance changed')
    record = json.loads(p.read_text(encoding='utf-8'))
    require(record['seeds'] == [17, 29, 43] and record['held_results_used_for_selection'] is False,
            'Ordinary-scale fitting identity differs')
    nets = []
    for row in record['files']:
        path = child(directory, row['file'])
        require(not path.is_symlink() and path.stat().st_size == row['bytes']
                and sha256_file(path) == row['sha256'], 'Ordinary-scale weights changed')
        net = load_npz(path)
        require(all(np.isfinite(v).all() for v in net.values()) and
                net['W1'].shape == (91, 4) and net['W2'].shape == (4, 4)
                and net['W3'].shape == (4, 1), 'Ordinary-scale readout shape/values differ')
        nets.append(net)
    require(len(nets) == 3, 'Ordinary-scale ensemble is incomplete')
    return nets, record


def indexed_artifacts(parent):
    rows = json.loads((parent / 'review/package_manifest.json').read_text())['files']
    scope = json.loads((parent / 'review/archive_scope.json').read_text())
    for key, values in scope.items():
        if key.startswith('omitted_') and isinstance(values, list):
            rows += values
    return {r['path']: r for r in rows}


def read_selected_outputs(parent, role_id, ids, short_time, long_time, audit):
    """Reuse only actual operational readouts, never expected-result arrays."""
    rows = indexed_artifacts(parent)
    prefix = 'inference/full/' + role_id + '__batch_'
    selected = sorted((r for name, r in rows.items() if name.startswith(prefix)),
                      key=lambda r: r['path'])
    require(bool(selected), 'Original selected replay batches are not indexed')
    short, long, z, quality, found = [], [], [], [], []
    for row in selected:
        p = child(parent, row['path'])
        require(p.is_file() and not p.is_symlink(),
                'Restore the original complete selected-replay output folder; its REVIEW ZIP '
                'does not contain inference/full/: ' + str(p))
        require(p.stat().st_size == row['size_bytes'] and sha256_file(p) == row['sha256'],
                'Selected operational inference cache changed: ' + row['path'])
        with np.load(str(p), allow_pickle=False) as data:
            require(np.array_equal(data['time_ns'], short_time) and
                    np.array_equal(data['long_time_ns'], long_time), 'Selected cache clock mismatch')
            found.extend(data['stream_ids'].tolist())
            short.append(data['short_readout']); long.append(data['long_readout'])
            z.append(data['long_standardized']); quality.append(data['long_quality'])
        audit.append(dict(path=str(p), sha256=row['sha256'], bytes=row['size_bytes'],
                          source='SELECTED_OPERATIONAL_READOUTS_NOT_EXPECTED_ARRAYS'))
    require(np.array_equal(np.asarray(found), ids), 'Selected operational cache stream order differs')
    return dict(short=np.concatenate(short), long=np.concatenate(long),
                z=np.concatenate(z), quality=np.concatenate(quality))


def prepare_role(data, selected, transforms, model, ordinary_record, nets, batch):
    bins = data['PROTECTED__motion_bin']
    protected = rebase_inputs(input_for(data, 'PROTECTED'), bins,
                             transforms['PROTECTED'], model['normal_transform'])
    require(np.allclose(protected['z'], selected['z'], rtol=1e-6, atol=1e-6, equal_nan=True)
            and np.allclose(protected['quality'], selected['quality'], rtol=1e-6,
                            atol=1e-7, equal_nan=True), 'Selected/cached physical representations differ')
    protected['z'] = selected['z']; protected['quality'] = selected['quality']
    ordinary = rebase_inputs(input_for(data, 'ORDINARY'), bins,
                            transforms['ORDINARY'], ordinary_record['normal_transform'])
    require(np.array_equal(protected['available'], ordinary['available']),
            'Ordinary-scale intervention changed physical support')
    ordinary_raw = predict_long_bounded(nets, ordinary, batch)
    return dict(PROTECTED=protected, ORDINARY=ordinary, bins=bins,
                short_time_ns=data['short_time_ns'], ids=data['stream_ids'],
                long_raw=selected['long'], short_raw=selected['short'], ordinary_raw=ordinary_raw)


def freeze_calibration(prepared_fit, model, record):
    normal = {k: v if k == 'time_ns' else v[:1]
              for k, v in prepared_fit['ORDINARY'].items()}
    guard = policies.guard(prepared_fit['ordinary_raw'][0], normal['available'][0])
    require(np.isclose(guard, record['historical_neural_guard'], rtol=2e-5, atol=1e-7),
            'Ordinary-scale FIT replay differs from its original fixed recipe')
    normalized_short = prepared_fit['short_raw'][:1] / model['short_guard']
    ordinary = policies.calibration(normal, prepared_fit['bins'][:1],
                                    prepared_fit['short_time_ns'], normalized_short)
    protected = dict(default=dict(global_guard=model['global_guard'],
                                  moving_guard=model['moving_guard']),
                     persistence_3=dict(support_cutoff=model['support_cutoff']))
    return dict(PROTECTED=protected, ORDINARY=ordinary, ordinary_neural_guard=guard,
                protected_neural_guard=model['long_guard'], short_neural_guard=model['short_guard'],
                fitted_from='DEVELOPMENT_FIT unique normal history only',
                held_results_used=False, new_neural_training=False)


def run_variants(prepared, calibration, model, specifications):
    results = {}
    for spec in specifications:
        rep = spec['representation']
        raw = prepared['ordinary_raw'] if rep == 'ORDINARY' else prepared['long_raw']
        guard = calibration['ordinary_neural_guard' if rep == 'ORDINARY' else 'protected_neural_guard']
        results[spec['name']] = policies.run(
            prepared[rep], prepared['bins'], prepared['short_time_ns'], raw / guard,
            prepared['short_raw'] / calibration['short_neural_guard'],
            calibration[rep], spec['policy'], diagnostics=spec['name'] == 'PME_GSD_FULL')
    canonical = gsd.run(prepared['short_time_ns'], prepared['PROTECTED']['time_ns'],
                        prepared['PROTECTED'], prepared['long_raw'], prepared['short_raw'],
                        prepared['bins'], model)
    require(np.array_equal(canonical['alarm'], results['PME_GSD_FULL']['alarm'])
            and np.array_equal(canonical['available'], results['PME_GSD_FULL']['available']),
            'Full-method intervention runner differs from canonical selected GSD')
    # Keep its original score convention for secondary full-method diagnostics.
    results['PME_GSD_FULL'] = canonical
    return results


def recheck_f5(parent, out):
    rows = read_csv(parent / 'audit/F5_declared_span_scale.csv')
    checked = []
    for row in rows:
        paths = [p for p in (parent / 'audit/F5_fixed_design').rglob(row['matrix_artifact'])
                 if row['role'] in str(p)]
        require(len(paths) == 1, 'F5 fixed design is missing/ambiguous')
        arrays = load_npz(paths[0]); q = arrays['noise_basis']
        values = []
        for side in ('before', 'after'):
            B = arrays['B_' + side]; residual = B - q @ (q.T @ B)
            energy = max(0., float(np.linalg.eigvalsh(residual.T @ residual)[0]))
            raw = float(np.sqrt(energy / float(row['residual_divisor'])))
            floor = float(row['scale_floor_' + side])
            values.append((residual, raw, max(raw, floor)))
            require(np.isclose(raw, float(row['unfloored_protected_scale_' + side]),
                               rtol=1e-5, atol=1e-7), 'Saved unfloored F5 scale differs')
        error = float(np.max(np.abs(values[0][0] - values[1][0])))
        require(error <= float(row['numeric_tolerance']), 'Declared-span protection failed')
        checked.append(dict(row, replay_projection_max_difference=error,
                            recomputed_unfloored_before=values[0][1],
                            recomputed_unfloored_after=values[1][1],
                            recomputed_final_before=values[0][2],
                            recomputed_final_after=values[1][2], recomputed=True))
    require(len(checked) == 81, 'Expected all 81 TEX-CUP mechanism checks')
    write_csv(out / 'results/F5_DECLARED_SPAN_SCALE.csv', checked)
    return len(checked)


def paper_tables(out, summaries, specifications):
    labels = {s['name']: s['display'] for s in specifications}
    rows = []
    for role in ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'):
        current = [r for r in summaries if r['role'] == role and r['cohort'] == 'ALL']
        current.sort(key=lambda r: ORDER.index(r['method']))
        lines = ['# TEX-CUP ablations: ' + role, '',
                 '| Configuration | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Delay (s) |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for r in current:
            row = dict(role=role, configuration=labels[r['method']],
                       before5m='%d/%d' % (r['before5m'], r['cases']),
                       before10m='%d/%d' % (r['before10m'], r['cases']),
                       within180s='%d/%d' % (r['detected_180s'], r['cases']),
                       normal_alarms=r['normal_alarms'], FA_per_hour=r['FA_per_hour'],
                       delay_s=r['capped_mean_delay_180s'], normal_hours=r['normal_hours'])
            rows.append(row)
            lines.append('| {configuration} | {before5m} | {before10m} | {within180s} | '
                         '{normal_alarms} | {FA_per_hour:.3f} | {delay_s:.2f} |'.format(**row))
        lines += ['', 'Delay averages all attacks; first post-onset delay is limited to 180 s, '
                  'and no alarm within 180 s contributes 180 s. Budget success uses the full '
                  'registered follow-up and a strict crossing deadline. Normal exposure is '
                  'counted once for each configuration. These inspected recordings are not a blind test.', '']
        p = out / 'tables' / (role + '.md'); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('\n'.join(lines), encoding='utf-8')
    write_csv(out / 'tables/TEXCUP_ABLATION_MAIN_TABLES.csv', rows)


def paired_changes(all_rows):
    output = []
    for role in ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'):
        full = {r['case_id']: r for r in all_rows if r['role'] == role and r['method'] == ORDER[0]}
        for method in ORDER[1:]:
            other = {r['case_id']: r for r in all_rows if r['role'] == role and r['method'] == method}
            require(set(full) == set(other) and len(full) == 384, 'Paired comparison dropped cases')
            for metric in ('before5m', 'before10m', 'detected_180s'):
                gains = sum(full[k][metric] and not other[k][metric] for k in full)
                losses = sum(other[k][metric] and not full[k][metric] for k in full)
                output.append(dict(role=role, ablation=method, metric=metric, cases=384,
                                   full_only_successes=gains, ablation_only_successes=losses,
                                   equal_outcomes=384 - gains - losses,
                                   independent_physical_trials=False))
    return output


def run_tests(out):
    suite = unittest.TestSuite()
    for name in ('test_texcup_ablations', 'test_alarm_state_rules',
                 'test_budget_and_delay_metrics', 'test_information_boundary'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.' + name))
    text = io.StringIO(); result = unittest.TextTestRunner(stream=text, verbosity=2).run(suite)
    (out / 'audit/ablation_tests.txt').write_text(text.getvalue(), encoding='utf-8')
    report = dict(tests_run=result.testsRun, errors=len(result.errors),
                  failures=len(result.failures), passed=result.wasSuccessful())
    write_json(out / 'audit/ablation_tests.json', report)
    require(result.wasSuccessful(), 'Ablation verification failed')
    return report


def run_ablations(root, bundle, out, log):
    config = read_config(root / 'configs/experiments/texcup_ablations.yaml')
    check_registration(config)
    log('%s: four fixed interventions; TEX-CUP only; no training or architecture search.', NAME)
    write_json(out / 'protocol/REGISTRATION_BEFORE_REPLAY.json', config)
    tests = run_tests(out)
    learning, learning_record = verify_parent(root, config['learning_parent'], log)
    selected, selected_record = verify_parent(root, config['selected_parent'], log)
    require(learning_record['stage_name'] == 'Learning, Baselines and Matched Controls'
            and selected_record['stage_name'] == 'PME-GSD and Frozen Reference Reproduction',
            'The registered parent stages differ')
    selected_audit = json.loads((selected / 'audit/REPRODUCTION_SUMMARY.json').read_text())
    learning_audit = json.loads((learning / 'audit/LEARNING_SUMMARY.json').read_text())
    require(selected_audit['passed'] and selected_audit['F5_passed']
            and selected_audit['stream_regression_failures'] == 0
            and learning_audit['passed'] and learning_audit['F5_passed'],
            'An accepted parent did not pass its recorded verification')
    source_ledger = json.loads((learning / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json').read_text())
    require(source_ledger['held_results_used'] is False, 'Learning inputs came from held fitting')
    for name in ('src/models/readouts.py', 'src/detection/gsd.py', 'src/experiments/policies.py'):
        require(sha256_file(root / name) == sha256_file(learning / 'code_snapshot' / name),
                'Cached mathematical source changed: ' + name)
    frozen_config = read_config(root / 'configs/method/frozen_reference.yaml')
    model, selected_nets = load_frozen(root, frozen_config['payload_manifest_sha256'])
    ordinary_nets, ordinary_record = load_ordinary_payload(root, config)
    write_json(out / 'calibration/ORDINARY_READOUT_PROVENANCE.json', ordinary_record)
    for p in (root / 'models/frozen_ablation_reference').iterdir():
        if p.is_file():
            destination = out / 'code_snapshot/models/frozen_ablation_reference' / p.name
            destination.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(str(p), str(destination))
    transforms = source_ledger['normal_transforms']; audit = []

    def prepare(role):
        rid = role['role_id']; data = load_npz(learning / 'policy_inputs' / (rid + '.npz'))
        cached = read_selected_outputs(selected, rid, data['stream_ids'],
                                       data['short_time_ns'], data['long_time_ns'], audit)
        prepared = prepare_role(data, cached, transforms, model, ordinary_record,
                                ordinary_nets, config['batch_streams'])
        # Independently recompute the selected long MLPs from their operational inputs.
        recalculated = predict_long_bounded(selected_nets['long'], prepared['PROTECTED'], config['batch_streams'])
        require(np.allclose(recalculated, cached['long'], rtol=1e-5, atol=1e-6, equal_nan=True),
                'Selected readout cache differs from current frozen weights')
        return prepared

    fit = prepare(config['roles'][0]); calibration = freeze_calibration(fit, model, ordinary_record)
    lock = out / 'calibration/FROZEN_BEFORE_EVALUATION.json'; write_json(lock, calibration)
    lock_hash = sha256_file(lock)
    log('Original selected weights/guards retained. Ordinary-scale matched readouts verified; '
        'its normal-FIT guards are frozen. No evaluation outcomes used.')
    written = []
    for role in config['roles']:
        prepared = fit if role['role'] == 'DEVELOPMENT_FIT' else prepare(role)
        results = run_variants(prepared, calibration, model, config['comparisons'])
        for spec in config['comparisons']:
            rr = results[spec['name']]
            path = out / 'traces' / role['role'] / (spec['name'] + '.npz')
            save_npz(path, dict(stream_ids=prepared['ids'], **rr))
            written.append((role, spec, path))
        log('%s: five complete decision streams saved (%d histories each); labels not used.',
            role['role'], len(prepared['ids']))
        require(sha256_file(lock) == lock_hash, 'Calibration changed during inference')
    write_json(out / 'audit/REUSED_OPERATIONAL_CACHE.json', audit)
    f5_count = recheck_f5(learning, out)
    # Offline labels and expected aggregate results are opened after operational decisions.
    cases_source = read_csv(learning / 'results/CASE_METRICS.csv')
    expected = read_csv(learning / 'results/frozen_reference/ROLE_COHORT_METRICS.csv')
    recipe = read_config(root / 'configs/attacks/existing_v1.yaml')['protocol']
    all_rows, summaries, regression = [], [], []
    for role, spec, path in written:
        values = load_npz(path); ids = values.pop('stream_ids')
        cases, deadlines = old_cases(cases_source, role['role'])
        rows, metrics, unused = evaluate(out, 'TEX_CUP', spec['name'], 'CONTRIBUTION_ABLATION',
            'SELECTED_17_29_43', values, ids, cases, deadlines, recipe,
            exposure_bounds=(int(values['time_ns'][0]), int(values['time_ns'][-1])))
        all_rows += rows; summaries += metrics
        write_csv(out / 'curves' / role['role'] / (spec['name'] + '.csv'), curves(rows, recipe))
        if spec['name'] == 'PME_GSD_FULL':
            for metric in metrics:
                want = next(r for r in expected if r['role'] == role['role'] and r['cohort'] == metric['cohort'])
                fields = ('before5m', 'before10m', 'detected_180s', 'normal_alarms')
                require(all(metric[k] == int(want[k]) for k in fields), 'Original full-method results changed')
                regression.append(dict(role=role['role'], cohort=metric['cohort'], passed=True))
        metric = next(r for r in metrics if r['cohort'] == 'ALL')
        log('%s | %s: before5m %d/%d; before10m %d/%d; within180s %d/%d; '
            'normal alarms %d; FA/h %.5f; delay %.2f s', role['role'], spec['display'],
            metric['before5m'], metric['cases'], metric['before10m'], metric['cases'],
            metric['detected_180s'], metric['cases'], metric['normal_alarms'],
            metric['FA_per_hour'], metric['capped_mean_delay_180s'])
    require(len(all_rows) == 5760 and len(regression) == 9, 'Ablation case/role coverage incomplete')
    paper_tables(out, summaries, config['comparisons'])
    write_csv(out / 'results/PAIRED_CASE_CHANGES.csv', paired_changes(all_rows))
    write_csv(out / 'audit/FULL_METHOD_REGRESSION.csv', regression)
    summary = dict(stage_name=NAME, stage_number=10, passed=True,
        parent_artifact=learning_record, selected_parent=selected_record, tests=tests,
        dataset='TEX_CUP_ONLY', neural_training_run=False, search_run=False,
        original_selected_checkpoint_unchanged=True, comparisons=5, ablations=4,
        histories_per_configuration=1155, attack_records=len(all_rows),
        evaluation_attack_records=3840, full_method_regression_checks=len(regression),
        F5_checks=f5_count, calibration_sha256=lock_hash, original_case_denominators_retained=True,
        independent_blind_test=False, external_dataset_read_or_scored=False,
        interpretation='Fixed component interventions with paired FIT-trained ordinary-scale readouts. '
                       'Deletion may increase detections and false alarms; all outcomes retained.')
    write_json(out / 'audit/TEXCUP_ABLATION_SUMMARY.json', summary)
    (out / 'REPORT.md').write_text(NAME + '\n\nFour ablations and the unchanged full method '
        'completed on all three TEX-CUP roles. Main tables are under tables/. FIT results are '
        'diagnostic only. All attack records and complete decision traces are included in the '
        'REVIEW ZIP. No UrbanNav run, neural fitting or parameter search was performed.\n', encoding='utf-8')
    return summary
