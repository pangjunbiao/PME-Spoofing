"""Run from project root: python -m tools.texcup_matched_neural."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import shutil
import sys
import traceback
from datetime import datetime, timezone
import uuid
import zipfile
import numpy as np
from .common import canonical_hash, sha256_file, write_csv, write_json
from .inputs import (open_inputs, cache_path, load_cache, verify_code,
                     verify_saved_references, ROLES)
from .evaluation import attach_deadlines, evaluate_trace
from .reference import networks, statistics as stats
from .selection import normal_only, select_neural

PACKAGE = Path(__file__).resolve().parent


def protected_files(root):
    """Check that this additive experiment never edits official code/config/models."""
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for folder in ('src', 'configs', 'models')
            for p in sorted((root / folder).rglob('*'))
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts}


def verify_protocol(config):
    old = json.loads((PACKAGE / 'original_baseline_protocol.json').read_text())
    changed = dict(config['neural'])
    changed['positive_window'] = old['neural']['positive_window']
    if changed != old['neural']:
        raise ValueError('Matched run must retain the original standalone neural recipe')
    if config['neural']['positive_window'] != 'early5m':
        raise ValueError('Matched positive window must be early5m')
    if config['neural']['ensemble_seeds'] != [17, 29, 43]:
        raise ValueError('All three registered seeds must be retained')
    return dict(only_training_policy_change='positive_window: 180s -> early5m',
                validation_label_window='early5m; no cross-day selection',
                original_neural_budget_FA_per_hour=5.0,
                budget_applies_to='FIT and development separately',
                unchanged=['independent features', 'search grid', 'optimizer',
                           'seed procedure', 'sampling weights', 'threshold policy'],
                refitted=['label-dependent scaler', 'standalone weights',
                          'standalone selected settings and thresholds'],
                proposed_r2_changed=False, baseline_persistence=1,
                identical_native_support_required=False)


def eligibility_audit(rep, cases, neural, role):
    rows = []
    histories = sorted({16} | {p['history_rows'] for p in neural['search']})
    for history in histories:
        ix, y, weights, starts, pop = networks.training_examples(
            rep, cases, history, neural['minimum_supported_history_rows'], 'early5m')
        normal = ix[y == 0]
        if len(normal) != len(set(map(tuple, normal.tolist()))) or np.any(normal[:, 0]):
            raise ValueError('Normal fitting rows duplicated or taken from attack prefixes')
        normal_mass = float(weights[y == 0].sum(dtype=float))
        pos_mass = float(weights[y == 1].sum(dtype=float))
        if not np.isclose(normal_mass, pos_mass, rtol=2e-6):
            raise ValueError('Normal/positive class masses differ')
        attacks = set(ix[y == 1, 0].tolist())
        case_masses = []
        for i, c in enumerate(cases, 1):
            loc = ix[(y == 1) & (ix[:, 0] == i), 1]
            limit = min(int(c['protocol_onset_ns']) + 180_000_000_000,
                        int(c['deadline5m_ns']))
            if np.any(rep['time_ns'][loc] <= int(c['protocol_onset_ns'])) or np.any(
                    rep['time_ns'][loc] >= limit):
                raise ValueError('A positive sample falls outside the matched early window')
            mass = float(weights[(y == 1) & (ix[:, 0] == i)].sum(dtype=float))
            if i in attacks:
                case_masses.append(mass)
            rows.append(dict(role=role, history_rows=history, case_id=c['case_id'],
                             onset_ns=c['protocol_onset_ns'], positive_end_exclusive_ns=limit,
                             early_positive_rows=len(loc), positive_weight_mass=mass,
                             available_for_training=bool(len(loc))))
        if not np.allclose(case_masses, case_masses[0], rtol=2e-6):
            raise ValueError('Eligible positive cases have unequal total training mass')
    return rows


def make_tables(out, references, new_rows):
    rows = []
    for role in ROLES[1:]:
        for method in ('MLP', 'CFC'):
            old = next(r for r in references if r['role'] == role and
                       r['method'] == method and 'ORIGINAL_180S' in r['source'])
            new = next(r for r in new_rows if r['role'] == role and r['method'] == method)
            rows.extend([dict(old, training_positive_policy='180 s (original)'),
                         dict(new, training_positive_policy='before 5 m and 180 s (matched)')])
        proposed = next(r for r in references if r['role'] == role and
                        r['source'] == 'PROPOSED_R2_SAVED_REFERENCE')
        rows.append(dict(proposed, method='Proposed (unchanged r=2)',
                         training_positive_policy='before 5 m and 180 s'))
    write_csv(out / 'tables/MATCHED_NEURAL_COMPARISON.csv', rows)
    lines = []
    for role in ROLES[1:]:
        lines += ['### ' + role, '',
                  '| Detector / positive window | Before 5 m ↑ | Before 10 m ↑ | Within 180 s ↑ | NA ↓ | FA/h ↓ | Capped delay (s) ↓ |',
                  '|---|---:|---:|---:|---:|---:|---:|']
        latex = [r'\begin{table}[!htbp]', r'\centering\small',
                 r'\caption{Neural baselines with matched early-positive training.}',
                 r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
                 r'Detector & 5 m$\uparrow$ & 10 m$\uparrow$ & 180 s$\uparrow$ & NA$\downarrow$ & FA/h$\downarrow$ & Delay (s)$\downarrow$ \\',
                 r'\midrule']
        for r in [a for a in rows if a['role'] == role]:
            name = ('CfC' if r['method'] == 'CFC' else r['method'])
            if r['method'] in ('MLP', 'CFC'):
                name += ' (original)' if r['training_positive_policy'].startswith('180') else ' (matched)'
            values = [str(int(r[k])) for k in ('before5m', 'before10m', 'detected_180s', 'normal_alarms')]
            values += ['%.2f' % float(r['FA_per_hour']), '%.2f' % float(r['capped_mean_delay_180s'])]
            lines.append('| ' + name + ' | ' + ' | '.join(values) + ' |')
            latex.append(name.replace('_', r'\_') + ' & ' + ' & '.join(values) + r' \\')
        latex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
        (out / 'tables' / ('MATCHED_' + role + '.tex')).write_text('\n'.join(latex) + '\n')
        lines += ['']
    (out / 'tables/MATCHED_NEURAL_COMPARISON.md').write_text('\n'.join(lines), encoding='utf-8')


def execution(root, out, args, log):
    config = json.loads((PACKAGE / 'protocol.json').read_text())
    recipe = json.loads((PACKAGE / 'attack_recipe.json').read_text())['protocol']
    verify_code(PACKAGE)
    policy = verify_protocol(config)
    write_json(out / 'protocol/PREDECLARED_PROTOCOL.json', dict(config=config, matching=policy))
    parents_before = protected_files(root)
    write_json(out / 'audit/OFFICIAL_FILES_BEFORE.json', parents_before)
    datasets, parents, binding = open_inputs(root, config, log)
    deadlines = {role: attach_deadlines(d, recipe) for role, d in datasets.items()}
    references = verify_saved_references(root, config, parents, out)
    # Hash-check all required files up front. No cross-day features/scores are loaded
    # or used for training/selection until FROZEN_BEFORE_CROSS_DAY.json is written.
    paths = {role: cache_path(parents['features'], role, PACKAGE) for role in ROLES}
    from .tests import run_tests
    tests = run_tests()
    write_json(out / 'audit/TESTS.json', tests)
    if not tests['passed']:
        raise ValueError('Verification tests failed')
    if args.check_only:
        write_json(out / 'audit/FINAL_INPUT_BINDINGS.json', {k: p.record for k, p in parents.items()})
        if protected_files(root) != parents_before:
            raise ValueError('Official files changed during preflight')
        return dict(status='PREFLIGHT_PASSED_NO_TRAINING', passed=True,
                    saved_references_verified=True, training_completed=False,
                    dependency_tests=tests)
    import torch
    if importlib.metadata.version('ncps') != '1.0.1':
        raise ValueError('This source was verified with ncps==1.0.1; use the original environment')
    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('Requested CUDA is unavailable')
    if tests['neural_forward_tests_skipped']:
        raise ValueError('Actual MLP/CfC forward tests must pass before fitting')
    fit, val = datasets[ROLES[0]], datasets[ROLES[1]]
    fr = load_cache(paths[ROLES[0]], fit, log)
    vr = load_cache(paths[ROLES[1]], val, log)
    eligibility = eligibility_audit(fr, fit['cases'], config['neural'], ROLES[0])
    eligibility += eligibility_audit(vr, val['cases'], config['neural'], ROLES[1])
    write_csv(out / 'audit/EARLY_POSITIVE_ELIGIBILITY.csv', eligibility)
    scaler = networks.fit_scaler(fr, fit['cases'],
                                 config['neural']['minimum_supported_history_rows'], 'early5m')
    write_json(out / 'calibration/NEURAL_TRAINING_SCALER.json', scaler)
    versions = dict(python=platform.python_version(), numpy=np.__version__,
                    torch=torch.__version__, ncps=importlib.metadata.version('ncps'), device=device)
    sources = {p.relative_to(PACKAGE).as_posix(): sha256_file(p)
               for p in PACKAGE.rglob('*.py') if '__pycache__' not in p.parts}
    identity = canonical_hash(dict(config=config, scaler=scaler, versions=versions,
                                   sources=sources, case_manifest=binding['sha256']))
    write_json(out / 'audit/ENVIRONMENT.json', versions)
    selected, models, fitting, fitted, reused = select_neural(
        root, out, fr, fit['cases'], vr, val, deadlines[ROLES[1]], recipe,
        scaler, config, identity, device, log)
    freeze = out / 'protocol/FROZEN_BEFORE_CROSS_DAY.json'
    write_json(freeze, dict(training_signature=identity, selected=selected,
                            cross_day_used_for_selection=False,
                            cross_day_previously_inspected=True, blind_test=False,
                            training_positive_policy='onset < t < min(first5m, onset+180s)',
                            proposed_reference_unchanged=True))
    freeze_hash = sha256_file(freeze)
    all_summaries, all_cases = [], []
    for role in ROLES:
        rep = fr if role == ROLES[0] else vr if role == ROLES[1] else load_cache(paths[role], datasets[role], log)
        for method in ('MLP', 'CFC'):
            record = selected[method]
            score = networks.predict(rep, scaler, models[method], record['profile'],
                                     config['neural'], device)
            trace = stats.trace(rep['time_ns'], score, record['guard'], wait_s=60.)
            rr, mm, _ = evaluate_trace(out, method, 'MATCHED_EARLY_POSITIVE', trace,
                                      datasets[role], deadlines[role], recipe, save=True)
            path = out / 'inference' / role / (method + '.npz')
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, stream_ids=np.asarray(['NORMAL'] + [c['case_id'] for c in datasets[role]['cases']]), **trace)
            m = next(r for r in mm if r['cohort'] == 'ALL')
            all_summaries.append(m)
            all_cases.extend(rr)
            log('%s | %s: before5m %d/384; before10m %d/384; within180s %d/384; normal alarms %d; FA/h %.5f; capped delay %.5f s',
                role, method, m['before5m'], m['before10m'], m['detected_180s'],
                m['normal_alarms'], m['FA_per_hour'], m['capped_mean_delay_180s'])
        if role == ROLES[0]:
            for m in all_summaries:
                if m['role'] != role:
                    continue
                budget = config['neural']['development_normal_budget_per_hour']
                if m['normal_alarms'] > int(np.floor(budget * m['normal_hours'])):
                    raise ValueError('FIT normal-budget replay differs from selection')
    if len(all_cases) != 2304 or len(all_summaries) != 6:
        raise ValueError('Incomplete matched evaluation population')
    if protected_files(root) != parents_before or sha256_file(freeze) != freeze_hash:
        raise ValueError('Official files or frozen selection changed')
    write_csv(out / 'results/PRIMARY_CASE_METRICS.csv', all_cases)
    write_csv(out / 'results/PRIMARY_ROLE_METRICS.csv', all_summaries)
    make_tables(out, references, all_summaries)
    write_json(out / 'audit/FINAL_INPUT_BINDINGS.json', {k: p.record for k, p in parents.items()})
    write_json(out / 'audit/IMMUTABILITY_CHECK.json', dict(passed=True, official_files_unchanged=True))
    return dict(status='COMPLETED_REQUIRES_REVIEW', passed=True, proposed_changed=False,
                original_baselines_changed=False, all_case_denominators_retained=True,
                matched_case_records=len(all_cases), fitted_jobs=fitted, reused_jobs=reused,
                cross_day_used_for_selection=False, blind_test=False,
                original_neural_budget_and_grid_retained=True)


def finalize(out):
    code = out / 'code_snapshot' / PACKAGE.name
    shutil.copytree(PACKAGE, code, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    manifest = [dict(path=p.relative_to(out).as_posix(), size_bytes=p.stat().st_size,
                     sha256=sha256_file(p)) for p in sorted(out.rglob('*'))
                if p.is_file() and 'review' not in p.relative_to(out).parts]
    write_json(out / 'review/package_manifest.json', dict(files=manifest))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and p != archive:
                z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError('Review ZIP CRC verification failed')
    print('REVIEW ZIP:', archive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PACKAGE.parents[1])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        from .tests import run_tests
        record = run_tests()
        print(json.dumps(record, indent=2))
        return 0 if record['passed'] else 1
    root = args.project_root.resolve()
    if not (root / 'outputs').is_dir() or not (root / 'src').is_dir():
        parser.error('Run from the Tex-cup1 project after extracting tools/ into its root')
    run_id = 'TEXCUP_MATCHED_NEURAL_R2_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:6]
    out = root / 'outputs' / run_id
    out.mkdir(parents=True, exist_ok=False)
    for name in ('audit', 'protocol', 'calibration', 'results', 'tables', 'review'):
        (out / name).mkdir()
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    handlers = [logging.StreamHandler(), logging.FileHandler(out / 'run_log.txt', encoding='utf-8')]
    for h in handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(h)
    exit_code = 0
    try:
        logger.info('Matched early-positive standalone MLP/CfC. Proposed r=2 and official files stay unchanged.')
        logger.info('Results folder: %s', out)
        summary = execution(root, out, args, logger.info)
        write_json(out / 'audit/SUMMARY.json', summary)
        logger.info('Run status: %s', summary['status'])
    except Exception:
        exit_code = 1
        summary = dict(status='FAILED', passed=False, training_results_not_accepted=True)
        (out / 'audit/ERROR.txt').write_text(traceback.format_exc(), encoding='utf-8')
        logger.exception('Run stopped; inspect audit/ERROR.txt. No substitute results were generated.')
    finally:
        write_json(out / 'run_manifest.json', dict(run_id=run_id, exit_code=exit_code, **summary))
        for h in handlers:
            logger.removeHandler(h)
            h.close()
        finalize(out)
    print('RESULTS FOLDER:', out)
    return exit_code


if __name__ == '__main__':
    raise SystemExit(main())
