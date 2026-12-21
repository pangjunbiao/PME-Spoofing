"""Full finite-grid search, development-only selection, then cross-day audit.

Uses the accepted frozen numerical engine. No network fitting, sensor rebuild,
automatic change to project defaults, or cross-day-based winner selection.
"""
import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import logging
import multiprocessing as mp
import os
import platform
import shutil
import socket
import sys
import tempfile
import time
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from src.experiments import gsd_joint_reference as ref
from src.config import read_config
from src.independent.io import Reviewed
from src.training.calibrate import load_frozen

VERSION = 'GSD_JOINT_GRID_V1'
PREFIX = 'TEX-CUP_GSD_JOINT_SEARCH_'
DEV = 'DEVELOPMENT_VALIDATION'
CROSS = 'INSPECTED_CROSS_DAY_CHECK'
PARAMS = ('tau_s', 'kappa', 'eta', 'persistence_rows')
METRICS = ('before5m', 'before10m', 'detected_180s', 'normal_alarms',
           'FA_per_hour', 'capped_mean_delay_180s')
MATH_FILES = ('src/detection/gsd.py', 'src/experiments/policies.py',
              'src/experiments/texcup_ablations.py', 'src/models/readouts.py',
              'src/evaluation/metrics.py', 'src/evaluation/cohorts.py',
              'src/data/attack_profiles.py', 'src/experiments/gsd_controls.py')
OWN_FILES = ('run_gsd_joint_search.py', 'src/experiments/gsd_joint_search.py',
             'src/experiments/gsd_joint_reference.py',
             'configs/experiments/gsd_joint_search.json', 'REFERENCE_BINDING.json')
W = {}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()


def replace_retry(source, target):
    for attempt in range(20):
        try:
            os.replace(str(source), str(target))
            return
        except OSError as e:
            if (e.errno not in (1, 13, 16) and getattr(e, 'winerror', None) not in (5, 32, 33)) or attempt == 19:
                raise
            time.sleep(min(.025 * 2 ** min(attempt, 4), .4))


@contextlib.contextmanager
def atomic_file(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.joint-', suffix='.tmp', dir=str(path.parent))
    try:
        kwargs = {} if binary else dict(encoding='utf-8', newline='')
        with os.fdopen(fd, 'wb' if binary else 'w', **kwargs) as f:
            yield f
            f.flush()
        replace_retry(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def write_json(path, obj):
    with atomic_file(path) as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with atomic_file(path) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def grid(config):
    require(config['dataset'] == 'TEX_CUP_ONLY' and config['defaults'] == ref.DEFAULTS,
            'Original dataset/default identity differs')
    require(config['protocol'] == 'NORMAL_FIT_RECALIBRATED' and config['selection_role'] == DEV,
            'Only the declared normal-FIT / development-selection protocol is supported')
    expected = dict(tau_s=[10., 20., 30., 45., 60.], kappa=[0., .125, .25, .375, .5],
                    eta=[.25, .375, .5, .625, .75], persistence_rows=[1, 2, 3, 4, 5])
    require(config['grids'] == expected and config['support_quantile'] == .9,
            'The requested 5 x 5 x 5 x 5 grid or calibration rule changed')
    rule = dict(normal_alarm_constraint=0,
                maximize_in_order=['before5m', 'before10m', 'detected_180s'],
                minimize_next='capped_mean_delay_180s',
                ties=['fewest_parameters_changed_from_original', 'setting_id'])
    require(config['selection_rule'] == rule, 'Selection rule changed; register a separate study')
    out = []
    for i, values in enumerate(itertools.product(*(config['grids'][k] for k in PARAMS))):
        v = dict(zip(PARAMS, values))
        ref.check_parameters(v)
        out.append(dict(id='G%04d' % i, values=v,
                        changed_parameters=sum(v[k] != ref.DEFAULTS[k] for k in PARAMS),
                        is_original_default=v == ref.DEFAULTS))
    require(len(out) == config['grid_size'] == 625, 'Expected exactly 625 unique combinations')
    return out


def rank_key(row, setting):
    return (-int(row['before5m']), -int(row['before10m']), -int(row['detected_180s']),
            float(row['capped_mean_delay_180s']), setting['changed_parameters'], setting['id'])


def select_development(rows, settings):
    """The interface rejects cross-day rows: they cannot select the winner."""
    lookup = {s['id']: s for s in settings}
    require(len(rows) == len(lookup) and {r['setting'] for r in rows} == set(lookup),
            'Selection requires every declared combination exactly once')
    require(all(r['role'] == DEV and r['cohort'] == 'ALL' and int(r['cases']) == 384 for r in rows),
            'Only 9 May development ALL metrics may enter selection')
    feasible = [r for r in rows if int(r['normal_alarms']) == 0]
    require(feasible, 'No zero-observed-normal-alarm development setting; do not relax the rule silently')
    ordered = sorted(feasible, key=lambda r: rank_key(r, lookup[r['setting']]))
    return ordered[0]['setting'], ordered


def cost_vector(row):
    return [float(row['normal_alarms']), float(row['FA_per_hour']),
            float(row['capped_mean_delay_180s']), -float(row['before5m']),
            -float(row['before10m']), -float(row['detected_180s'])]


def dominates(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return bool(np.all(a <= b + 1e-10) and np.any(a < b - 1e-10))


def pareto_ids(rows_by_role, settings, roles):
    ids = [s['id'] for s in settings]
    vectors = {i: sum((cost_vector(rows_by_role[role][i]) for role in roles), []) for i in ids}
    front = [i for i in ids if not any(dominates(vectors[j], vectors[i]) for j in ids if j != i)]
    default = next(s['id'] for s in settings if s['is_original_default'])
    dominators = [i for i in ids if dominates(vectors[i], vectors[default])]
    return front, dominators


def pack_tree(directory, obj, identity):
    """One immutable, hash-bound read-only mmap cache per role, not per setting."""
    directory = Path(directory)
    desc_path = directory / 'descriptor.json'
    if desc_path.is_file():
        d = read_json(desc_path)
        require(d['identity'] == identity, 'Resume cache belongs to different inputs/code')
        for r in d['files']:
            p = directory / r['path']
            require(p.is_file() and digest(p) == r['sha256'], 'Resume input cache changed: ' + str(p))
        return desc_path
    directory.mkdir(parents=True, exist_ok=True)
    files = []

    def save(x):
        if isinstance(x, dict):
            return dict(kind='dict', items={k: save(v) for k, v in x.items()})
        if isinstance(x, np.ndarray):
            name = 'array_%03d.npy' % len(files)
            with atomic_file(directory / name, binary=True) as f:
                np.save(f, x, allow_pickle=False)
            files.append(dict(path=name, sha256=digest(directory / name)))
            return dict(kind='array', path=name)
        return dict(kind='scalar', value=x)

    tree = save(obj)
    write_json(desc_path, dict(identity=identity, tree=tree, files=files))
    return desc_path


def unpack_tree(desc_path):
    path = Path(desc_path)
    def load(node):
        if node['kind'] == 'dict':
            return {k: load(v) for k, v in node['items'].items()}
        if node['kind'] == 'array':
            return np.load(str(path.parent / node['path']), mmap_mode='r', allow_pickle=False)
        return node['value']
    return load(read_json(path)['tree'])


def receipt_path(out, phase, setting):
    return Path(out) / 'checkpoints' / phase / (setting + '.json')


def write_receipt(out, phase, setting, identity, paths, **extra):
    rows = [dict(path=Path(p).relative_to(out).as_posix(), sha256=digest(p),
                 size_bytes=Path(p).stat().st_size) for p in paths]
    r = dict(setting=setting, phase=phase, identity=identity, artifacts=rows, **extra)
    write_json(receipt_path(out, phase, setting), r)
    return r


def completed(out, phase, setting, identity):
    p = receipt_path(out, phase, setting)
    if not p.is_file():
        return False
    r = read_json(p)
    require(r['identity'] == identity and r['setting'] == setting and r['phase'] == phase,
            'Checkpoint signature differs: ' + str(p))
    for a in r['artifacts']:
        f = Path(out) / a['path']
        require(f.is_file() and f.stat().st_size == a['size_bytes'] and digest(f) == a['sha256'],
                'Completed checkpoint artifact changed: ' + str(f))
    return True


def worker_init(spec):
    global W
    W = dict(spec)
    W['prepared'] = unpack_tree(spec['cache'])
    W['original'] = read_json(Path(spec['out']) / 'protocol/ORIGINAL_MODEL.json')
    if spec['phase'] != 'CALIBRATION':
        c = read_json(spec['catalog'])
        W['cases'] = c['cases']
        W['deadlines'] = {(x[0], int(x[1])): int(x[2]) for x in c['deadlines']}


def work(setting):
    out = Path(W['out'])
    sid, values = setting['id'], setting['values']
    phase = W['phase']
    if phase == 'CALIBRATION':
        model, audit = ref.calibrate(W['prepared'], W['original'], values, .9)
        p = out / 'calibration' / (sid + '.json')
        write_json(p, dict(setting=setting, model=model, audit=audit))
        write_receipt(out, phase, sid, W['identity'], [p])
        return dict(setting=sid)
    cal = read_json(out / 'calibration' / (sid + '.json'))
    prepared = W['prepared']
    trace = ref.replay(prepared, cal['model'], values['persistence_rows'])
    p = out / 'decisions' / phase / (sid + '.npz')
    ref.write_decision(p, trace, prepared['ids'])
    # Complete alarm/support history is committed before offline labels are scored.
    cases, metrics = ref.evaluate_decisions(trace, prepared['ids'], W['cases'], W['deadlines'], phase, sid)
    meta = dict(setting=sid, **values)
    a = out / 'case_metrics' / phase / (sid + '.csv')
    b = out / 'summaries' / phase / (sid + '.json')
    write_csv(a, [dict(r, **meta) for r in cases])
    write_json(b, [dict(r, **meta) for r in metrics])
    all_row = next(r for r in metrics if r['cohort'] == 'ALL')
    write_receipt(out, phase, sid, W['identity'], [p, a, b],
                  complete_histories=385, attack_cases=384, labels_not_supplied_to_replay=True)
    return dict(setting=sid, metrics=all_row)


def phase_run(out, phase, settings, spec, workers, log, every):
    pending = [s for s in settings if not completed(out, phase, s['id'], spec['identity'])]
    done = len(settings) - len(pending)
    log.info('%s: %d verified checkpoints reused; %d combinations pending.', phase, done, len(pending))
    if not pending:
        return
    pool = None
    started = time.perf_counter()
    lookup = {s['id']: s for s in settings}
    try:
        if workers == 1:
            worker_init(spec)
            iterator = map(work, pending)
        else:
            pool = mp.get_context('spawn').Pool(workers, worker_init, (spec,))
            iterator = pool.imap_unordered(work, pending, chunksize=1)
        for count, result in enumerate(iterator, 1):
            sid = result['setting']; values = lookup[sid]['values']
            detail = 'tau=%g kappa=%g eta=%g r=%d' % tuple(values[k] for k in PARAMS)
            m = result.get('metrics')
            if m:
                detail += ' | <5m %d/384; <10m %d/384; 180s %d/384; NA %d; FA/h %.5f; delay %.2f s' % (
                    m['before5m'], m['before10m'], m['detected_180s'], m['normal_alarms'],
                    m['FA_per_hour'], m['capped_mean_delay_180s'])
            log.debug('%s %s | %s', phase, sid, detail)
            if count % every == 0 or count == len(pending) or lookup[sid]['is_original_default']:
                eta = (time.perf_counter() - started) / count * (len(pending) - count)
                log.info('%s %d/%d | %s | %s | remaining estimate %.1f min',
                         phase, done + count, len(settings), sid, detail, eta / 60.)
        if pool:
            pool.close(); pool.join(); pool = None
    finally:
        if pool:
            pool.terminate(); pool.join()


def load_summaries(out, role, settings):
    rows = [r for s in settings for r in read_json(Path(out) / 'summaries' / role / (s['id'] + '.json'))]
    require(len(rows) == 3 * len(settings), 'Missing ALL/weak/fast cohort summaries')
    return rows, {r['setting']: r for r in rows if r['cohort'] == 'ALL'}


def merge_cases(out, settings):
    with atomic_file(Path(out) / 'results/ALL_CASE_METRICS.csv') as f:
        writer = None
        count = 0
        for role in (DEV, CROSS):
            for s in settings:
                with (Path(out) / 'case_metrics' / role / (s['id'] + '.csv')).open(encoding='utf-8', newline='') as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    for row in reader:
                        writer.writerow(row); count += 1
        require(count == len(settings) * 2 * 384, 'Merged case count differs')
    return count


def reports(out, config, settings, selection, smoke, figures, log):
    out = Path(out)
    lookup = {s['id']: s for s in settings}
    default = next(s['id'] for s in settings if s['is_original_default'])
    selected = selection['selected_setting']
    all_rows, by_role = [], {}
    for role in (DEV, CROSS):
        rr, by_role[role] = load_summaries(out, role, settings)
        all_rows.extend(rr)
    winner, ranked = select_development(list(by_role[DEV].values()), settings)
    require(winner == selected, 'Selection changed after cross-day evaluation')
    rank = {r['setting']: i + 1 for i, r in enumerate(ranked)}
    front_dev, dom_dev = pareto_ids(by_role, settings, (DEV,))
    front_both, dom_both = pareto_ids(by_role, settings, (DEV, CROSS))
    write_csv(out / 'results/ALL_COHORT_METRICS.csv', all_rows)
    ranking = []
    for r in sorted(by_role[DEV].values(), key=lambda r: (int(r['normal_alarms']) != 0,
                    int(r['normal_alarms']), rank_key(r, lookup[r['setting']]))):
        sid = r['setting']
        ranking.append(dict(r, eligible_zero_normal_alarms=int(r['normal_alarms']) == 0,
                            development_rank=rank.get(sid, ''), selected=sid == selected,
                            is_original_default=sid == default))
    write_csv(out / 'tables/DEVELOPMENT_RANKING_ALL.csv', ranking)
    write_csv(out / 'tables/DEVELOPMENT_TOP20.csv', ranking[:20])
    comparisons = []
    paired = []
    for role in (DEV, CROSS):
        for sid in dict.fromkeys((default, selected)):
            comparisons.append(dict(configuration='ORIGINAL_DEFAULT' if sid == default else 'DEVELOPMENT_SELECTED',
                                    **by_role[role][sid]))
        d = by_role[role][default]
        for sid, r in by_role[role].items():
            paired.append(dict(r, **{'delta_' + k: r[k] - d[k] for k in METRICS},
                               dominates_default_all_six=dominates(cost_vector(r), cost_vector(d)),
                               exploratory_only=role == CROSS))
    write_csv(out / 'tables/DEFAULT_VS_SELECTED.csv', comparisons)
    write_csv(out / 'results/CHANGES_FROM_DEFAULT.csv', paired)
    for name, ids, roles in [('DEVELOPMENT_PARETO', front_dev, (DEV,)),
                             ('EXPLORATORY_TWO_ROLE_PARETO', front_both, (DEV, CROSS)),
                             ('EXPLORATORY_TWO_ROLE_DEFAULT_DOMINATORS', dom_both, (DEV, CROSS))]:
        rows = []
        for sid in ids:
            r = dict(setting=sid, **lookup[sid]['values'])
            for role in roles:
                for k in METRICS:
                    r[role + '__' + k] = by_role[role][sid][k]
            rows.append(r)
        if rows:
            write_csv(out / 'tables' / (name + '.csv'), rows)
        else:
            (out / 'tables' / (name + '.csv')).write_text('setting\n', encoding='utf-8')
    answer = dict(executed_settings=len(settings), requested_full_grid=625,
        full_grid_completed=not smoke and len(settings) == 625,
        selection_role=DEV, selected_setting=selected, selected_parameters=lookup[selected]['values'],
        original_setting=default, original_parameters=ref.DEFAULTS,
        default_rank_under_development_rule=rank.get(default),
        default_selected_under_development_rule=selected == default,
        default_development_pareto_efficient=not dom_dev,
        development_default_dominators=dom_dev,
        default_two_role_pareto_efficient=not dom_both,
        exploratory_two_role_default_dominators=dom_both,
        selected_dominates_default_on_cross_day=dominates(cost_vector(by_role[CROSS][selected]), cost_vector(by_role[CROSS][default])),
        selected_dominates_default_on_both_roles=all(np.all(np.asarray(cost_vector(by_role[r][selected])) <=
             np.asarray(cost_vector(by_role[r][default])) + 1e-10) for r in (DEV, CROSS)) and
             any(dominates(cost_vector(by_role[r][selected]), cost_vector(by_role[r][default])) for r in (DEV, CROSS)),
        no_automatic_project_default_replacement=True, independent_blind_test=False,
        interpretation='Optimal only under the declared development ranking within this finite grid. '
                       'Pareto efficiency is a different question. Cross-day grid tables are exploratory, not selection evidence.')
    write_json(out / 'results/DEFAULT_TRADEOFF_ANSWER.json', answer)
    lines = ['# GSD full-grid search and default comparison', '',
        'SMOKE VALIDATION ONLY; NOT THE 625-SETTING RESULT.' if smoke else 'All 625 registered combinations completed.', '',
        'Primary protocol: NORMAL_FIT_RECALIBRATED. Networks, neural thresholds and motion evidence are frozen.',
        'Winner selection: 9 May development only; zero observed normal alarms required, then maximize <5m, <10m, within180s, then minimize all-attack mean delay.',
        'Exact metric ties prefer fewer changed parameters, then setting ID. No rounded metric enters selection.',
        'The selection lock was committed before cross-day input preparation/replay. 12 May remains an inspected cross-day check.', '',
        'Original default: ' + json.dumps(ref.DEFAULTS, sort_keys=True),
        'Development-selected candidate: ' + json.dumps(lookup[selected]['values'], sort_keys=True),
        'Original default development rank: ' + str(rank.get(default)),
        'Original default Pareto-efficient on development: ' + str(not dom_dev),
        'Original default Pareto-efficient across both inspected roles (exploratory): ' + str(not dom_both), '',
        '| Role | Configuration | <5m /384 | <10m /384 | 180s /384 | Normal alarms | FA/h | Delay (s) |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in comparisons:
        lines.append('| %s | %s | %d | %d | %d | %d | %.5f | %.2f |' % (
            r['role'], r['configuration'], r['before5m'], r['before10m'], r['detected_180s'],
            r['normal_alarms'], r['FA_per_hour'], r['capped_mean_delay_180s']))
    lines += ['', 'A Pareto dominator is no worse on all six metrics and strictly better on at least one. '
        'Two-role dominance requires no deterioration on either role. It is not the same as winning the declared priority ordering.',
        'All 12 May grid comparisons are retrospective diagnostics after the selection lock; no cross-day winner replaces the development-selected candidate.',
        'Zero observed normal alarms is a finite-record observation, not a future false-alarm guarantee. '
        'The 768 variants reuse two recordings and are not 768 independent drives.',
        'The program never writes to old outputs, trained models, or project defaults. Review this new candidate before updating paper results.', '',
        'Files: tables/DEVELOPMENT_RANKING_ALL.csv, tables/DEFAULT_VS_SELECTED.csv, '
        'results/DEFAULT_TRADEOFF_ANSWER.json, tables/EXPLORATORY_TWO_ROLE_DEFAULT_DOMINATORS.csv.',
        'Complete packed decisions and per-case metrics are included in the REVIEW ZIP. Large mmap caches are omitted and bound by hashes.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if figures:
        make_figures(out, by_role, selected, default)
    count = merge_cases(out, settings)
    for r in comparisons:
        log.info('FINAL %s %s | <5m %d/384; <10m %d/384; 180s %d/384; NA %d; FA/h %.5f; delay %.2f s',
            r['role'], r['configuration'], r['before5m'], r['before10m'], r['detected_180s'],
            r['normal_alarms'], r['FA_per_hour'], r['capped_mean_delay_180s'])
    log.info('Default development rank: %s. Two-role Pareto dominators: %d. See REPORT.md.', rank.get(default), len(dom_both))
    return dict(answer=answer, complete_decision_files=2 * len(settings), attack_case_rows=count)


def make_figures(out, by_role, selected, default):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(out) / 'figures'; folder.mkdir(exist_ok=True)
    for kind in ('FALSE_ALARM_TRADEOFF', 'ZERO_ALARM_BUDGET_TRADEOFF'):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for ax, role, title in zip(axes, (DEV, CROSS), ('9 May: development selection', '12 May: exploratory cross-day grid')):
            rows = list(by_role[role].values())
            if kind == 'ZERO_ALARM_BUDGET_TRADEOFF':
                rows = [r for r in rows if int(r['normal_alarms']) == 0]
            xk, yk = ('FA_per_hour', 'before5m') if kind == 'FALSE_ALARM_TRADEOFF' else ('before5m', 'before10m')
            ax.scatter([r[xk] for r in rows], [r[yk] for r in rows], s=18, alpha=.32, color='#777777', label='Grid combinations')
            for sid, marker, color, label in [(default, 'D', '#2166ac', 'Original default'),
                                             (selected, '*', '#b2182b', 'Development-selected')]:
                r = by_role[role][sid]
                if kind == 'ZERO_ALARM_BUDGET_TRADEOFF' and int(r['normal_alarms']) != 0:
                    ax.text(.02, .02, '%s has %d normal alarms; excluded from this zero-alarm subset' %
                            (label, r['normal_alarms']), transform=ax.transAxes, fontsize=7,
                            va='bottom', wrap=True)
                    continue
                ax.scatter([r[xk]], [r[yk]], marker=marker, color=color, edgecolors='white',
                           linewidths=.6, s=135 if marker == '*' else 55, label=label, zorder=4)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel('Normal alarms / hour' if xk == 'FA_per_hour' else 'Attacks detected before 5 m /384')
            ax.set_ylabel('Attacks detected before 5 m /384' if yk == 'before5m' else 'Attacks detected before 10 m /384')
            ax.grid(alpha=.18); ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(str(folder / (kind + '.' + ext)), dpi=180, bbox_inches='tight')
        plt.close(fig)


@contextlib.contextmanager
def run_lock(out):
    """OS lock releases on crashes; no stale PID-file permission workaround."""
    p = Path(out) / '.run.lock'
    with p.open('a+b') as f:
        if p.stat().st_size == 0:
            f.write(b'0'); f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def catalog_for(backbone, role, recipe, out):
    cases, deadlines = ref.case_catalog(backbone, [role], recipe)[role['role']]
    p = Path(out) / '_cache' / (role['role'] + '_catalog.json')
    write_json(p, dict(cases=cases, deadlines=[[k[0], k[1], v] for k, v in deadlines.items()]))
    return p


def run(root, out, config, settings, args, log):
    learning = Reviewed(root, config['learning_parent'], log.info)
    backbone = Reviewed(root, config['backbone_parent'], log.info)
    identity = read_config(root / 'configs/method/frozen_reference.yaml')
    original, _ = load_frozen(root, identity['payload_manifest_sha256'])
    require(original['accumulation'] == {k: ref.DEFAULTS[k] for k in ('tau_s', 'kappa', 'eta')},
            'Original accumulation defaults changed')
    require(read_config(root / 'configs/method/pme_gsd.yaml')['persistence_rows'] == 3,
            'Original short default changed; this study must not silently adopt a new default')
    ledger = learning.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')
    require(ledger['held_results_used'] is False, 'Source representation fitted using held results')
    previous = ledger['normal_transforms']['PROTECTED']
    sources = {p: digest(root / p) for p in MATH_FILES + OWN_FILES}
    for p in MATH_FILES:
        require(digest(backbone.file('code_snapshot/' + p)) == sources[p],
                'Accepted mathematical dependency changed: ' + p)
    signature = dict(version=VERSION, config=config, settings=settings, sources=sources,
                     frozen_payload=identity['payload_manifest_sha256'],
                     python=platform.python_version(), numpy=np.__version__, smoke=args.smoke_test)
    sig = fingerprint(signature)
    pin = out / 'protocol/EXECUTION_BINDING.json'
    if pin.is_file():
        require(read_json(pin)['identity'] == sig, 'Resume code/config/input/numerical-environment signature differs')
    else:
        write_json(pin, dict(identity=sig, signature=signature))
    write_json(out / 'protocol/ORIGINAL_MODEL.json', original)
    for p in OWN_FILES + MATH_FILES:
        dest = out / 'code_snapshot' / p
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(root / p, dest)
    roles = {r['role']: r for r in config['roles']}
    recipe = read_config(root / 'configs/attacks/existing_v1.yaml')['protocol']
    regressions = []
    # FIT normal only calibrates; FIT attack outcomes never select a setting.
    normal = ref.prepare(learning, backbone, roles['DEVELOPMENT_FIT'], previous, original, normal_only=True)
    normal_cache = pack_tree(out / '_cache/NORMAL_FIT', normal, sig + ':NORMAL_FIT')
    del normal
    for name in ('DEVELOPMENT_FIT', DEV):
        prepared = ref.prepare(learning, backbone, roles[name], previous, original)
        trace = ref.replay(prepared, original, 3)
        regressions.append(ref.verify_default(backbone, roles[name], prepared, trace))
        if name == DEV:
            dev_cache = pack_tree(out / '_cache' / DEV, prepared, sig + ':' + DEV)
        del prepared, trace
    base = dict(out=str(out), identity=sig)
    phase_run(out, 'CALIBRATION', settings, dict(base, phase='CALIBRATION', cache=str(normal_cache)),
              args.workers, log, args.progress_every)
    calibration_hashes = {s['id']: digest(out / 'calibration' / (s['id'] + '.json')) for s in settings}
    cal_lock = out / 'protocol/CALIBRATION_FROZEN_BEFORE_SCORING.json'
    if cal_lock.is_file():
        require(read_json(cal_lock)['calibration_hashes'] == calibration_hashes, 'Frozen calibration changed')
    else:
        write_json(cal_lock, dict(identity=sig, calibration_hashes=calibration_hashes,
                   source='Unique normal DEVELOPMENT_FIT only', neural_weights_changed=False))
    dev_catalog = catalog_for(backbone, roles[DEV], recipe, out)
    phase_run(out, DEV, settings, dict(base, phase=DEV, cache=str(dev_cache), catalog=str(dev_catalog)),
              args.workers, log, args.progress_every)
    _, dev = load_summaries(out, DEV, settings)
    selected, ranked = select_development(list(dev.values()), settings)
    selection = dict(identity=sig, selected_setting=selected,
        selected_parameters=next(s['values'] for s in settings if s['id'] == selected),
        criterion=config['selection_rule'], selection_role=DEV,
        development_metrics_fingerprint=fingerprint(dev), cross_day_outcomes_used=False,
        selection_locked_before_cross_day_replay=True, smoke_only=args.smoke_test)
    lock = out / 'selection/SELECTION_LOCK.json'
    if lock.is_file():
        require(read_json(lock) == selection, 'Frozen development selection changed')
    else:
        write_json(lock, selection)
    selection_sha = digest(lock)
    log.info('SELECTION LOCKED FROM 9 MAY ONLY: %s %s', selected, selection['selected_parameters'])
    log.info('Now evaluating the complete cross-day grid for retrospective sensitivity; it cannot alter the selected candidate.')
    prepared = ref.prepare(learning, backbone, roles[CROSS], previous, original)
    trace = ref.replay(prepared, original, 3)
    regressions.append(ref.verify_default(backbone, roles[CROSS], prepared, trace))
    cross_cache = pack_tree(out / '_cache' / CROSS, prepared, sig + ':' + CROSS)
    del prepared, trace
    cross_catalog = catalog_for(backbone, roles[CROSS], recipe, out)
    phase_run(out, CROSS, settings, dict(base, phase=CROSS, cache=str(cross_cache), catalog=str(cross_catalog)),
              args.workers, log, args.progress_every)
    require(digest(lock) == selection_sha, 'Selection changed after cross-day replay')
    for sid, h in calibration_hashes.items():
        require(digest(out / 'calibration' / (sid + '.json')) == h, 'Calibration changed during replay')
    write_json(out / 'audit/DEFAULT_REGRESSION.json', dict(passed=True, histories=1155, roles=regressions))
    write_json(out / 'audit/INPUT_LEDGER.json', dict(learning=learning.record, backbone=backbone.record))
    result = reports(out, config, settings, selection, args.smoke_test, not args.no_figures, log)
    result.update(default_histories_verified=1155, neural_training=False,
                  sources_unchanged=all(digest(root / p) == h for p, h in sources.items()))
    require(result['sources_unchanged'], 'A source file changed during the run')
    return result


def review_zip(out):
    out = Path(out)
    paths = [p for p in out.rglob('*') if p.is_file() and not p.is_symlink()
             and p.relative_to(out).parts[0] not in ('_cache', 'review')
             and not any(x.startswith('.') for x in p.relative_to(out).parts)
             and p.name != 'REVIEW_CONTENTS.json']
    ledger = [dict(path=p.relative_to(out).as_posix(), sha256=digest(p), size_bytes=p.stat().st_size) for p in sorted(paths)]
    audit = out / 'audit/REVIEW_CONTENTS.json'
    write_json(audit, dict(files=ledger, omitted='Large mmap input caches; original parent inputs remain hash-bound',
                          full_decisions_and_case_metrics_included=True))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with atomic_file(archive, binary=True) as f:
        with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in paths + [audit]:
                z.write(str(p), p.relative_to(out).as_posix())
    with zipfile.ZipFile(str(archive)) as z:
        require(z.testzip() is None, 'REVIEW ZIP CRC failure')
        for r in ledger:
            data = z.read(r['path'])
            require(len(data) == r['size_bytes'] and hashlib.sha256(data).hexdigest() == r['sha256'],
                    'REVIEW ZIP content mismatch: ' + r['path'])
    write_json(archive.parent / 'REVIEW_RECEIPT.json', dict(path=str(archive), sha256=digest(archive), verified=True))
    return archive


def main(project_root, argv=None):
    root = Path(project_root).resolve()
    parser = argparse.ArgumentParser(description='625 GSD combinations, development-only selection and cross-day audit')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--resume', help='Existing run folder, or latest')
    parser.add_argument('--output-root', default='outputs')
    parser.add_argument('--progress-every', type=int, default=5)
    parser.add_argument('--no-figures', action='store_true')
    parser.add_argument('--smoke-test', action='store_true', help='Validation only: three combinations, explicitly not a full-grid result')
    args = parser.parse_args(argv)
    require(args.workers >= 1 and args.progress_every >= 1, 'workers/progress-every must be positive')
    args.workers = min(args.workers, max(1, os.cpu_count() or 1))
    config = read_json(root / 'configs/experiments/gsd_joint_search.json')
    settings = grid(config)
    if args.smoke_test:
        settings = [s for s in settings if s['is_original_default'] or
                    s['values'] == dict(ref.DEFAULTS, persistence_rows=2) or s['id'] == 'G0624']
    output_root = (root / args.output_root).resolve()
    protected = [(root / p).resolve() for p in ('data', 'test', 'models', 'src', 'configs')]
    protected += [(root / 'outputs' / config[k]['run_id']).resolve()
                  for k in ('learning_parent', 'backbone_parent')]
    require(not any(output_root == p or p in output_root.parents for p in protected), 'Output overlaps protected project content')
    output_root.mkdir(parents=True, exist_ok=True)
    if args.resume == 'latest':
        candidates = sorted([p for p in output_root.glob(PREFIX + '*') if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
        require(candidates, 'No joint-search run exists to resume')
        out = candidates[0]
    elif args.resume:
        out = (root / args.resume).resolve()
        require(out.is_dir() and out.name.startswith(PREFIX), 'Resume must name an existing joint-search run')
    else:
        out = output_root / (PREFIX + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:6])
        out.mkdir()
    require(not any(out == p or p in out.parents for p in protected),
            'Resume/output path overlaps protected project or accepted parent content')
    with run_lock(out):
        log = logging.getLogger(out.name); log.setLevel(logging.DEBUG); log.propagate = False
        console = logging.StreamHandler(sys.stdout); console.setLevel(logging.INFO)
        file_handler = logging.FileHandler(str(out / 'run_log.txt'), encoding='utf-8'); file_handler.setLevel(logging.DEBUG)
        for h in (console, file_handler):
            h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s')); log.addHandler(h)
        started = time.perf_counter(); code = 1
        manifest = dict(activity=config['activity'], version=VERSION, run_directory=str(out),
                        started_utc=datetime.now(timezone.utc).isoformat(), workers=args.workers,
                        settings=len(settings), status='RUNNING', neural_training=False,
                        protocol=config['protocol'], smoke_only=args.smoke_test, host=socket.gethostname())
        try:
            write_json(out / 'protocol/REGISTERED_GRID_AND_SELECTION.json', config)
            log.info('GSD JOINT SEARCH: %d combinations; %d workers; no neural training or sensor rebuilding.', len(settings), args.workers)
            log.info('Results folder: %s', out)
            result = run(root, out, config, settings, args, log)
            manifest.update(status='SMOKE_CHECK_COMPLETED_NOT_FULL_GRID' if args.smoke_test else
                            'GSD_JOINT_SEARCH_COMPLETED_REQUIRES_REVIEW', result=result)
            code = 0
        except KeyboardInterrupt:
            manifest.update(status='INTERRUPTED_CAN_RESUME', error='KeyboardInterrupt'); code = 130
            log.warning('Interrupted. Verified checkpoints are retained for resume.')
        except Exception as e:
            manifest.update(status='FAILED_REQUIRES_REVIEW', error=str(e))
            log.exception('Joint search stopped. No old outputs or defaults were modified.')
            (out / 'audit').mkdir(exist_ok=True)
            (out / 'audit/FAILURE.txt').write_text(traceback.format_exc(), encoding='utf-8')
        finally:
            manifest.update(exit_code=code, elapsed_seconds=time.perf_counter() - started,
                            ended_utc=datetime.now(timezone.utc).isoformat())
            write_json(out / 'run_manifest.json', manifest)
            log.info('Run status: %s', manifest['status'])
            if code:
                log.info('Resume: python run_gsd_joint_search.py --resume "%s"', out)
            for h in (console, file_handler):
                h.flush(); log.removeHandler(h)
            file_handler.close()
        archive = review_zip(out)
        print('REVIEW ZIP VERIFIED: %s (%.2f MiB)' % (archive, archive.stat().st_size / 1024. ** 2))
        return code
