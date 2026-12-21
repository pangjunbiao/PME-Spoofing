"""TEX-CUP-only GSD contribution checks with the unchanged selected readouts."""
import csv
import io
import json
import unittest
from pathlib import Path

import numpy as np

from src.config import read_config
from src.data.texcup import read_csv, write_csv
from src.evaluation.metrics import case_metrics, summarize
from src.experiments.records import append_csv
from src.experiments.release_support import require, verify_parent, load_npz, save_npz
from src.experiments.texcup_release import input_for, old_cases
from src.experiments.texcup_ablations import read_selected_outputs, rebase_inputs, predict_long_bounded
from src.experiments.gsd_controls import (run_gsd, run_direct, save_decisions, load_decisions,
                                         select_fit_budget_points, operating_grid)
from src.models import readouts
from src.training.calibrate import load_frozen
from src.utils.provenance import sha256_file, write_json

NAME = 'TEX-CUP GSD Tradeoff and Guard Mechanisms'
LABELS = {'GSD': 'Full GSD', 'DIRECT': 'Direct decisions',
          'GSD_ALWAYS_GLOBAL': 'Always-global guard', 'GSD_CONTEXT_ONLY': 'Context-only relaxation'}


def validate_registration(config):
    expected = operating_grid()
    require(config['dataset'] == 'TEX_CUP_ONLY' and config['neural_training'] is False
            and config['backbone_experiment'] is False, 'This activity is frozen TEX-CUP GSD only')
    require(config['operating_multipliers'] == expected and config['primary_multiplier'] == 1.,
            'The declared operating grid changed')
    require(config['normal_FIT_alarm_budgets'] == [0, 1, 2, 4], 'Normal calibration budgets changed')
    require([r['role'] for r in config['evaluation_roles']] ==
            ['DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'], 'Evaluation roles changed')
    require(config['fit_role']['role'] == 'DEVELOPMENT_FIT' and config['report_waiting_s'] == 60.,
            'FIT or reporting policy changed')


def prepared_role(learning, selected, role, transforms, model, nets, audit, normal_only=False):
    rid = role['role_id']; data = load_npz(learning / 'policy_inputs' / (rid + '.npz'))
    cached = read_selected_outputs(selected, rid, data['stream_ids'], data['short_time_ns'],
                                   data['long_time_ns'], audit)
    inputs = rebase_inputs(input_for(data, 'PROTECTED'), data['PROTECTED__motion_bin'],
                           transforms['PROTECTED'], model['normal_transform'])
    require(np.allclose(inputs['z'], cached['z'], rtol=1e-6, atol=1e-6, equal_nan=True)
            and np.allclose(inputs['quality'], cached['quality'], rtol=1e-6,
                            atol=1e-7, equal_nan=True), 'Selected operational inputs changed')
    inputs['z'] = cached['z']; inputs['quality'] = cached['quality']
    if normal_only:
        inputs = {k: v if k == 'time_ns' else v[:1] for k, v in inputs.items()}
        cached = {k: v[:1] for k, v in cached.items()}
    actual = predict_long_bounded(nets['long'], inputs, 24)
    require(np.allclose(actual, cached['long'], rtol=1e-5, atol=1e-6, equal_nan=True),
            'Selected long readout cache differs from its frozen weights')
    return dict(inputs=inputs, bins=data['PROTECTED__motion_bin'][:1] if normal_only else data['PROTECTED__motion_bin'],
                short_time=data['short_time_ns'], ids=data['stream_ids'][:1] if normal_only else data['stream_ids'],
                long_normalized=cached['long'] / model['long_guard'],
                short_normalized=cached['short'] / model['short_guard'])


def replay(prepared, model, method, multiplier=1., diagnostic=False):
    if method == 'DIRECT':
        return run_direct(prepared['inputs']['time_ns'], prepared['short_time'],
                          prepared['long_normalized'], prepared['short_normalized'], multiplier)
    mode = {'GSD': 'CORROBORATED', 'GSD_ALWAYS_GLOBAL': 'ALWAYS_GLOBAL',
            'GSD_CONTEXT_ONLY': 'CONTEXT_ONLY'}[method]
    return run_gsd(prepared['inputs'], prepared['bins'], prepared['short_time'],
                   prepared['long_normalized'], prepared['short_normalized'], model,
                   multiplier, mode, diagnostic)


def verify_primary(ablation, role, method, ids, result, normal_only=False):
    name = 'PME_GSD_FULL' if method == 'GSD' else 'DIRECT_READOUT_DECISIONS'
    with np.load(str(ablation / 'traces' / role['role'] / (name + '.npz')), allow_pickle=False) as old:
        n = 1 if normal_only else len(ids)
        require(np.array_equal(old['stream_ids'][:n], ids) and
                np.array_equal(old['time_ns'], result['time_ns']), 'Primary replay identity differs')
        for key in ('alarm', 'available'):
            require(np.array_equal(old[key][:n], result[key]), 'Original primary decisions changed: ' + key)
    return dict(role=role['role'], method=method, histories=len(ids),
                alarm_mismatches=0, support_mismatches=0, passed=True)


def record_decision_progress(out, entry):
    """Publish one immutable record for each completed stream."""
    path = out / 'audit/decision_records' / entry['role'] / (Path(entry['file']).stem + '.json')
    require(not path.exists(), 'A completed decision record would be overwritten')
    write_json(path, entry)


def metrics_for_decisions(result, ids, cases, deadlines, method, multiplier, group):
    t = result['time_ns']; lookup = {str(v): i for i, v in enumerate(ids)}; rows = []
    require(len(ids) == 385 and len(cases) == 384, 'A registered case is missing')
    for case in cases:
        i = lookup[case['case_id']]; prefix = t <= int(case['protocol_onset_ns'])
        require(np.array_equal(result['alarm'][i, prefix], result['alarm'][0, prefix])
                and np.array_equal(result['available'][i, prefix], result['available'][0, prefix]),
                'Pre-onset causal prefix changed')
        require(np.all(np.diff(t[result['alarm'][i]]) >= 60000000000), 'Shared waiting period violated')
        record = case_metrics(t, result['alarm'][i], result['available'][i], case, deadlines)
        rows.append(dict(dataset='TEX_CUP', method=method, multiplier=multiplier,
                         comparison_group=group, **record))
    hours = (int(t[-1]) - int(t[0])) / 3.6e12
    role = cases[0]['role']; alarms = int(result['alarm'][0].sum())
    summary = [dict(method=method, multiplier=multiplier, comparison_group=group, **r)
               for r in summarize(rows, {role: alarms}, {role: hours})]
    return rows, summary


def result_tables(out, summary, calibration):
    for role in ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'):
        rr = [r for r in summary if r['role'] == role and r['cohort'] == 'ALL']
        selected = [next(r for r in rr if r['method'] == m and r['multiplier'] == 1.)
                    for m in ('GSD', 'GSD_ALWAYS_GLOBAL', 'GSD_CONTEXT_ONLY')]
        lines = ['# Guard mechanism: ' + role, '',
                 '| Configuration | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Delay (s) |',
                 '|---|---:|---:|---:|---:|---:|---:|']
        for r in selected:
            lines.append('| %s | %d/384 | %d/384 | %d/384 | %d | %.3f | %.2f |' % (
                LABELS[r['method']], r['before5m'], r['before10m'], r['detected_180s'],
                r['normal_alarms'], r['FA_per_hour'], r['capped_mean_delay_180s']))
        lines += ['', 'Only the guard permission changes. Both evidence paths, readouts, accumulation, '
                  'quality modulation and waiting periods remain fixed. Delay uses all attacks with '
                  'a180s limit; misses contribute180s.', '']
        p = out / 'tables' / ('GUARD_MECHANISM_' + role + '.md')
        p.parent.mkdir(parents=True, exist_ok=True); p.write_text('\n'.join(lines), encoding='utf-8')
    budget_rows = []
    for point in calibration['normal_FIT_budget_points']:
        for role in ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'):
            r = next(r for r in summary if r['role'] == role and r['cohort'] == 'ALL'
                     and r['method'] == point['method'] and r['multiplier'] == point['multiplier'])
            budget_rows.append(dict(**point, role=role, before5m=r['before5m'], before10m=r['before10m'],
                detected_180s=r['detected_180s'], normal_alarms=r['normal_alarms'], normal_hours=r['normal_hours'],
                FA_per_hour=r['FA_per_hour'], delay_s=r['capped_mean_delay_180s'],
                note='Equal normal-FIT count budget; evaluation FA/h is measured, not forced to match'))
    write_csv(out / 'tables/NORMAL_FIT_BUDGETED_POINTS.csv', budget_rows)
    write_csv(out / 'tables/GUARD_MECHANISM_METRICS.csv', [r for r in summary if r['multiplier'] == 1.
              and r['method'] in ('GSD', 'GSD_ALWAYS_GLOBAL', 'GSD_CONTEXT_ONLY')])


def make_figures(out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'font.size': 10})
    rows = [r for r in summary if r['cohort'] == 'ALL' and r['method'] in ('GSD', 'DIRECT')]
    write_csv(out / 'figures/GSD_TRADEOFF_PLOT_SOURCE.csv', rows)
    figures = []
    for metric, title in [('before5m', 'Attacks detected before 5 m'), ('before10m', 'Attacks detected before 10 m')]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, role, name in zip(axes, ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK'),
                                  ('9 May: development validation', '12 May: inspected cross-day')):
            maximum = 0.
            for method, color in [('GSD', '#234b75'), ('DIRECT', '#b76818')]:
                current = sorted([r for r in rows if r['role'] == role and r['method'] == method],
                                 key=lambda r: r['multiplier'])
                x = [r['FA_per_hour'] for r in current]; y = [r[metric] for r in current]
                maximum = max(maximum, max(x)); ax.plot(x, y, 'o-', ms=4, lw=1.1, color=color, label=LABELS[method])
                primary = next(r for r in current if r['multiplier'] == 1.)
                ax.scatter([primary['FA_per_hour']], [primary[metric]], marker='*', s=130,
                           color=color, edgecolors='black', linewidths=.5, zorder=5)
            ax.set(title=name, xlabel='Observed normal alarms per hour', ylim=(0, 384),
                   xlim=(-max(.2, maximum * .025), max(1., maximum * 1.06)))
            ax.grid(alpha=.25, lw=.5); ax.legend(loc='lower right', fontsize=8)
        axes[0].set_ylabel(title + ' /384')
        fig.text(.5, .015, 'Stars: original operating points. All26 settings retained; each marker is a complete stateful replay.',
                 ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .045, 1, 1))
        base = out / 'figures' / ('GSD_' + metric.upper() + '_VS_FALSE_ALARMS')
        for suffix in ('pdf', 'svg', 'png'):
            path = base.with_suffix('.' + suffix); fig.savefig(str(path), dpi=180, bbox_inches='tight')
            figures.append(path.relative_to(out).as_posix())
        for ax in axes: ax.set_xlim(-.2, 10.)
        fig.texts[-1].set_text('Low-alarm zoom:0-10 FA/h. All26 settings remain in the full-range figure and source CSV.')
        zoom = base.with_name(base.name + '_LOW_FA_ZOOM')
        for suffix in ('pdf', 'svg', 'png'):
            path = zoom.with_suffix('.' + suffix); fig.savefig(str(path), dpi=180, bbox_inches='tight')
            figures.append(path.relative_to(out).as_posix())
        plt.close(fig)
    write_json(out / 'figures/FIGURE_INDEX.json', dict(files=figures, all_grid_points_retained=True))
    return figures


def run_tests(out):
    suite = unittest.TestSuite()
    for name in ('test_gsd_validation', 'test_json_atomic_records', 'test_texcup_ablations', 'test_alarm_state_rules',
                 'test_budget_and_delay_metrics', 'test_information_boundary'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.' + name))
    stream = io.StringIO(); result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / 'audit/gsd_validation_tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    record = dict(tests_run=result.testsRun, errors=len(result.errors), failures=len(result.failures),
                  passed=result.wasSuccessful())
    write_json(out / 'audit/gsd_validation_tests.json', record)
    require(result.wasSuccessful(), 'GSD contribution checks failed')
    return record


def run_gsd_validation(root, bundle, out, log):
    config = read_config(root / 'configs/experiments/gsd_validation.yaml'); validate_registration(config)
    write_json(out / 'protocol/REGISTERED_BEFORE_NEW_REPLAY.json', config)
    levels = len(config['operating_multipliers'])
    log('%s:%d declared alarm levels for each decision method; two guard interventions; no training.', NAME, levels)
    tests = run_tests(out)
    ablation, parent_record = verify_parent(root, config['ablation_parent'], log)
    require(json.loads((ablation / 'audit/TEXCUP_ABLATION_SUMMARY.json').read_text())['passed'],
            'Accepted ablation parent did not pass')
    learning, learning_record = verify_parent(root, config['learning_parent'], log)
    selected, selected_record = verify_parent(root, config['selected_parent'], log)
    require(json.loads((selected / 'audit/REPRODUCTION_SUMMARY.json').read_text())['passed'],
            'Accepted selected replay did not pass')
    for name in ('src/models/readouts.py', 'src/detection/gsd.py', 'src/experiments/policies.py'):
        require(sha256_file(root / name) == sha256_file(ablation / 'code_snapshot' / name),
                'Frozen mathematical source changed: ' + name)
    identity = read_config(root / 'configs/method/frozen_reference.yaml')
    model, nets = load_frozen(root, identity['payload_manifest_sha256'])
    ledger = json.loads((learning / 'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json').read_text())
    require(ledger['held_results_used'] is False, 'Source fitting used held outcomes')
    cache_audit = []; normal = prepared_role(learning, selected, config['fit_role'],
        ledger['normal_transforms'], model, nets, cache_audit, normal_only=True)
    calibration_rows = []; catalog = []; primary_checks = []
    for method in ('GSD', 'DIRECT'):
        for index, multiplier in enumerate(config['operating_multipliers']):
            result = replay(normal, model, method, multiplier)
            t = result['time_ns']; hours = (int(t[-1]) - int(t[0])) / 3.6e12
            path = out / 'decisions/NORMAL_FIT' / ('%s_%02d.npz' % (method, index))
            save_decisions(path, result, normal['ids'])
            calibration_rows.append(dict(method=method, multiplier=multiplier,
                normal_alarms=int(result['alarm'][0].sum()), normal_hours=hours,
                FA_per_hour=int(result['alarm'][0].sum()) / hours))
            if multiplier == 1.:
                primary_checks.append(verify_primary(ablation, config['fit_role'], method,
                                                       normal['ids'], result, normal_only=True))
        log('Normal-FIT calibration replay: %s, all%d settings saved; no attack outcomes used.', LABELS[method], levels)
    selected_points = select_fit_budget_points(calibration_rows, config['operating_multipliers'],
                                               config['normal_FIT_alarm_budgets'])
    calibration = dict(frozen_original_model=model, grid=config['operating_multipliers'],
        normal_FIT_grid=calibration_rows, normal_FIT_budget_points=selected_points,
        held_results_used=False, neural_training_run=False, original_primary_changed=False,
        calibration_scope='Unique continuous normal-FIT history; no future-rate guarantee')
    lock = out / 'calibration/FROZEN_BEFORE_HELD_REPLAY.json'; write_json(lock, calibration)
    lock_hash = sha256_file(lock)
    write_csv(out / 'calibration/NORMAL_FIT_GRID.csv', calibration_rows)
    log('Normal-FIT budget points frozen. Both neural guards and short corroboration normalization stay unchanged.')
    for role in config['evaluation_roles']:
        prepared = prepared_role(learning, selected, role, ledger['normal_transforms'],
                                  model, nets, cache_audit)
        jobs = [(m, v, i, 'OPERATING_CURVE') for m in ('GSD', 'DIRECT')
                for i, v in enumerate(config['operating_multipliers'])]
        jobs += [(m, 1., 99, 'GUARD_MECHANISM') for m in ('GSD_ALWAYS_GLOBAL', 'GSD_CONTEXT_ONLY')]
        for method, multiplier, index, group in jobs:
            diagnostic = method.startswith('GSD') and multiplier == 1.
            result = replay(prepared, model, method, multiplier, diagnostic)
            path = out / 'decisions' / role['role'] / ('%s_%02d.npz' % (method, index))
            save_decisions(path, result, prepared['ids'])
            catalog.append(dict(role=role['role'], method=method, multiplier=multiplier,
                comparison_group=group, file=path.relative_to(out).as_posix(), sha256=sha256_file(path)))
            record_decision_progress(out, catalog[-1])
            if method in ('GSD', 'DIRECT') and multiplier == 1.:
                primary_checks.append(verify_primary(ablation, role, method, prepared['ids'], result))
            if diagnostic:
                sample = np.asarray(config['diagnostic_stream_indices'])
                diagnostics = {k: v if k.endswith('time_ns') else v[sample]
                    for k, v in result.items() if k not in ('alarm', 'available')}
                diagnostics['stream_ids'] = prepared['ids'][sample]
                save_npz(out / 'diagnostics' / role['role'] / (method + '.npz'), diagnostics)
            log('%s | %s | alarm multiplier %.6g:385 complete histories replayed.',
                role['role'], LABELS[method], multiplier)
            require(sha256_file(lock) == lock_hash, 'Calibration changed during held replay')
    expected_streams = len(config['evaluation_roles']) * (2 * levels + 2)
    require(len(catalog) == expected_streams and len(primary_checks) == 6, 'Declared operating coverage incomplete')
    write_json(out / 'audit/COMPLETED_DECISION_STREAMS.json', catalog)
    write_json(out / 'audit/REUSED_OPERATIONAL_CACHE.json', cache_audit)
    # Evaluation labels are opened only after EVERY new decision stream is saved.
    source_cases = read_csv(learning / 'results/CASE_METRICS.csv')
    expected = read_csv(ablation / 'results/ROLE_COHORT_METRICS.csv')
    summaries = []; records = 0
    for entry in catalog:
        path = out / entry['file']; require(sha256_file(path) == entry['sha256'], 'Saved decisions changed')
        ids, result = load_decisions(path); cases, deadlines = old_cases(source_cases, entry['role'])
        rows, metrics = metrics_for_decisions(result, ids, cases, deadlines, entry['method'],
                                              entry['multiplier'], entry['comparison_group'])
        append_csv(out / 'results/CASE_METRICS.csv', rows); records += len(rows); summaries += metrics
        if entry['method'] in ('GSD', 'DIRECT') and entry['multiplier'] == 1.:
            old_name = 'PME_GSD_FULL' if entry['method'] == 'GSD' else 'DIRECT_READOUT_DECISIONS'
            for m in metrics:
                old = next(r for r in expected if r['role'] == entry['role']
                           and r['method'] == old_name and r['cohort'] == m['cohort'])
                require(all(m[k] == int(old[k]) for k in
                    ('before5m', 'before10m', 'detected_180s', 'normal_alarms')), 'Original primary counts changed')
        primary = next(r for r in metrics if r['cohort'] == 'ALL')
        log('%s | %s | %.6g: before5m %d/384; before10m %d/384; within180s %d/384; '
            'normal alarms %d; FA/h %.5f; delay %.2f s', entry['role'], LABELS[entry['method']],
            entry['multiplier'], primary['before5m'], primary['before10m'], primary['detected_180s'],
            primary['normal_alarms'], primary['FA_per_hour'], primary['capped_mean_delay_180s'])
    require(records == expected_streams * 384, 'Operating analysis dropped attack records')
    write_csv(out / 'results/ROLE_COHORT_METRICS.csv', summaries)
    write_csv(out / 'audit/ORIGINAL_PRIMARY_STREAM_CHECKS.csv', primary_checks)
    result_tables(out, summaries, calibration); figures = make_figures(out, summaries)
    report = dict(stage_name=NAME, stage_number=11, passed=True, parent_artifact=parent_record,
        learning_parent=learning_record, selected_parent=selected_record, tests=tests,
        operating_levels_per_method=levels, decision_methods=2, guard_mechanisms=3,
        full_evaluation_decision_streams=len(catalog), attack_records=records,
        primary_stream_regressions=len(primary_checks), calibration_sha256=lock_hash,
        neural_training_run=False, external_dataset_run=False, backbone_experiment_run=False,
        original_main_results_unchanged=True, all_declared_settings_retained=True,
        evaluation_threshold_selection=False, independent_blind_test=False, figures=figures,
        interpretation='Exploratory operating analysis on previously inspected TEX-CUP roles. '
          'Normal-FIT-matched calibration budgets do not force equal evaluation FA/h or prove optimality.')
    write_json(out / 'audit/GSD_VALIDATION_SUMMARY.json', report)
    (out / 'REPORT.md').write_text(NAME + '\n\nAll26 settings for both decision methods and both '
        'additional guard controls were replayed. Original primary alarms/support matched exactly. '
        'See figures/ and tables/. Normal-FIT budgeted settings were frozen before evaluation; '
        'no setting was selected from evaluation outcomes. Complete packed alarms/support and '
        'all41472 attack records are included in the REVIEW ZIP. Backbone compatibility is a '
        'separate future experiment; no new neural fitting ran.\n', encoding='utf-8')
    return report
