"""Verified one-parameter sensitivity around B, drawn from completed joint replays.

No detector/model is imported. All 17 unique settings already exist in the
accepted joint grid. Source decisions/cases are verified before plotting, and
the shared B point must match the accepted r=2 ablation in both roles.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import logging
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULTS = dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=2)
PARAMETERS = ('tau_s', 'kappa', 'eta', 'persistence_rows')
GRIDS = dict(tau_s=[10., 20., 30., 45., 60.], kappa=[0., .125, .25, .375, .5],
             eta=[.25, .375, .5, .625, .75], persistence_rows=[1, 2, 3, 4, 5])
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
COLORS = {ROLES[0]: '#2166ac', ROLES[1]: '#b35806'}
STEM = 'TEXCUP_GSD_SENSITIVITY_MAIN_R2'
OWN_FILES = ('run_texcup_sensitivity_r2.py', 'src/experiments/sensitivity_r2_figure.py',
             'configs/experiments/sensitivity_r2_figure.json',
             'README_SENSITIVITY_R2.md', 'tests/test_sensitivity_r2_selection.py')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replace_retry(source, target):
    for attempt in range(20):
        try:
            os.replace(str(source), str(target)); return
        except OSError as e:
            if (e.errno not in (1, 13, 16) and getattr(e, 'winerror', None) not in (5, 32, 33)) or attempt == 19:
                raise
            time.sleep(min(.025 * 2 ** min(attempt, 4), .4))


@contextlib.contextmanager
def atomic(path, binary=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.sensitivity-', suffix='.tmp', dir=str(path.parent))
    try:
        options = {} if binary else dict(encoding='utf-8', newline='')
        with os.fdopen(fd, 'wb' if binary else 'w', **options) as f:
            yield f
        replace_retry(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass


def write_json(path, value):
    with atomic(path) as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n')


def write_csv(path, rows):
    require(bool(rows), 'Empty exported data')
    with atomic(path) as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class AcceptedSource:
    """An accepted output directory or its unchanged REVIEW ZIP."""
    def __init__(self, path, pin, expected_status):
        self.path = Path(path).resolve(); self.pin = pin; self.used = {}
        self.archive = zipfile.ZipFile(str(self.path)) if self.path.is_file() else None
        if self.archive:
            require(self.archive.testzip() is None, 'Source ZIP failed CRC: ' + str(path))
        run = self._read('run_manifest.json'); index = self._read(pin['index_path'])
        require(sha(run) == pin['manifest_sha256'] and sha(index) == pin['index_sha256'],
                'Accepted source identity missing/changed: ' + str(self.path))
        self.run = json.loads(run)
        require(self.run['status'] == expected_status and self.run['exit_code'] == 0,
                'Accepted source is not complete')
        rows = json.loads(index)['files']; self.index = {r['path']: r for r in rows}
        require(len(rows) == len(self.index), 'Duplicate source paths')

    def _read(self, name):
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and '\\' not in name,
                'Unsafe source path')
        if self.archive:
            return self.archive.read(name)
        p = self.path / name
        require(p.is_file() and not p.is_symlink(), 'Required source file missing: ' + str(p))
        return p.read_bytes()

    def read(self, name):
        row = self.index[name]; data = self._read(name)
        require(len(data) == row['size_bytes'] and sha(data) == row['sha256'],
                'Accepted artifact changed: ' + name)
        self.used[name] = dict(path=name, sha256=row['sha256'], size_bytes=row['size_bytes'])
        return data

    def json(self, name):
        return json.loads(self.read(name))

    def csv(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'))))

    def arrays(self, name):
        with np.load(io.BytesIO(self.read(name)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def record(self):
        return dict(source_path=str(self.path), **self.pin, used_files=list(self.used.values()))

    def close(self):
        if self.archive:
            self.archive.close()


def point_design(settings, defaults=DEFAULTS, grids=GRIDS):
    """Build OAT around B; never recenter non-r panels on the original r=3."""
    require(defaults == DEFAULTS and grids == GRIDS, 'Registered B defaults/grid changed')
    lookup = {}
    for setting in settings:
        values = setting['values']
        key = tuple(values[p] for p in PARAMETERS)
        require(key not in lookup, 'Duplicate registered parameter tuple')
        lookup[key] = setting['id']
    require(len(lookup) == 625, 'The completed full grid is required')
    output = []
    for parameter in PARAMETERS:
        for value in grids[parameter]:
            values = dict(defaults); values[parameter] = value
            key = tuple(values[p] for p in PARAMETERS)
            require(key in lookup, 'Required B sensitivity point is absent')
            require(all(values[p] == defaults[p] for p in PARAMETERS if p != parameter),
                    'Nonvaried parameter differs from B')
            output.append(dict(parameter=parameter, parameter_value=value,
                               setting=lookup[key], values=values, is_default=values == defaults))
    require(len(output) == 20 and len({r['setting'] for r in output}) == 17,
            'Expected 20 panel points and 17 unique settings')
    require(len({r['setting'] for r in output if r['is_default']}) == 1,
            'Panels do not share one default')
    return output


def unpack(data):
    shape = tuple(int(v) for v in data['shape'])
    require(shape == (385, len(data['time_ns'])) and len(data['stream_ids']) == 385,
            'Expected one normal plus all 384 complete attack histories')
    result = dict(time_ns=data['time_ns'], stream_ids=data['stream_ids'])
    require(np.all(np.diff(result['time_ns']) > 0), 'Source clock is not strictly increasing')
    for field in ('alarm', 'available'):
        result[field] = np.unpackbits(data[field + '_bits'], axis=1,
            count=shape[1], bitorder='little').astype(bool)
    require(np.all(~result['alarm'] | result['available']), 'Unsupported emitted alarm')
    return result


def verify_point(trace, cases, summary, setting, role):
    """Recompute plotted/selected metrics from the complete saved emitted events."""
    t = trace['time_ns']; ids = trace['stream_ids']; index = {str(v): i for i, v in enumerate(ids)}
    require(len(cases) == len({r['case_id'] for r in cases}) == 384
            and set(index) == {str(ids[0])} | {r['case_id'] for r in cases}, 'Case population differs')
    counts = dict(before5m=0, before10m=0, detected_180s=0); delays = []
    for row in cases:
        require(row['role'] == role and row['setting'] == setting, 'Mixed case role/setting')
        i = index[row['case_id']]; onset = int(row['protocol_onset_ns'])
        events = t[trace['alarm'][i]]
        require(np.all(np.diff(events) >= 60_000_000_000), 'Shared report suppression differs')
        post = events[events > onset]; first = int(post[0]) if len(post) else None
        stored = int(row['first_post_onset_alarm_ns']) if row['first_post_onset_alarm_ns'] else None
        require(first == stored, 'Saved first alarm differs from complete events')
        prefix = t <= onset
        for field in ('alarm', 'available'):
            require(np.array_equal(trace[field][i, prefix], trace[field][0, prefix]),
                    'Pre-onset causal prefix differs')
        for budget in (5, 10):
            hit = first is not None and first < int(row['deadline%dm_ns' % budget])
            require(hit == (row['before%dm' % budget] == 'True'), 'Strict displacement count differs')
            counts['before%dm' % budget] += int(hit)
        age = (first - onset) / 1e9 if first is not None else math.inf
        detected = age <= 180.
        require(detected == (row['detected_180s'] == 'True'), '180-s outcome differs')
        delay = min(age, 180.)
        require(math.isclose(delay, float(row['capped_delay_180s']), abs_tol=1e-9), 'Capped delay differs')
        counts['detected_180s'] += int(detected); delays.append(delay)
    hours = (int(t[-1]) - int(t[0])) / 1e9 / 3600.
    alarms = int(trace['alarm'][0].sum())
    values = dict(counts, normal_alarms=alarms, normal_hours=hours,
                  FA_per_hour=alarms / hours, capped_mean_delay_180s=float(np.mean(delays)))
    require(summary['cases'] == 384 and summary['cohort'] == 'ALL'
            and summary['role'] == role and summary['setting'] == setting, 'Mixed/filtered summary')
    for key, value in values.items():
        require(math.isclose(value, summary[key], rel_tol=1e-12, abs_tol=1e-9),
                'Metric recomputation differs: ' + setting + '/' + role + '/' + key)
    return dict(setting=setting, role=role, cases=384, passed=True, **values)


def collect(grid, accepted, config, out, log):
    execution = grid.json('protocol/EXECUTION_BINDING.json')['signature']
    require(execution['smoke'] is False and execution['config']['grid_size'] == 625
            and execution['config']['protocol'] == config['protocol'], 'Wrong/incomplete grid protocol')
    design = point_design(execution['settings'], config['defaults'], config['grids'])
    originals = grid.json('protocol/ORIGINAL_MODEL.json')
    accepted_model = accepted.json('calibration/FROZEN_BEFORE_EVALUATION.json')
    require(accepted.run['parameters'] == DEFAULTS
            and accepted_model['parameters'] == DEFAULTS, 'Accepted B default differs')
    unique = {p['setting']: p['values'] for p in design}
    source_metrics = {}; verification = []; defaults_checked = []; case_ids = {}
    for number, (setting, values) in enumerate(sorted(unique.items()), 1):
        calibration = grid.json('calibration/' + setting + '.json')
        require(calibration['setting']['values'] == values and calibration['audit']['FIT_only'] is True
                and calibration['audit']['attack_or_evaluation_outcomes_used'] is False,
                'Calibration identity or FIT-only protocol differs')
        for key in ('long_guard', 'short_guard'):
            require(calibration['model'][key] == originals[key], 'Neural normalization changed')
        if values == DEFAULTS:
            require(calibration['model'] == accepted_model['models']['PROTECTED'],
                    'B default calibration differs from accepted main/ablation results')
        write_json(out / 'calibration' / (setting + '.json'), calibration)
        for role in ROLES:
            summary = next(r for r in grid.json('summaries/' + role + '/' + setting + '.json')
                           if r['cohort'] == 'ALL')
            for parameter in PARAMETERS:
                require(summary[parameter] == values[parameter], 'Summary parameter identity differs')
            cases = grid.csv('case_metrics/' + role + '/' + setting + '.csv')
            packed = grid.arrays('decisions/' + role + '/' + setting + '.npz'); trace = unpack(packed)
            verification.append(verify_point(trace, cases, summary, setting, role))
            current = {r['case_id'] for r in cases}
            if role in case_ids:
                require(case_ids[role] == current, 'Sensitivity changed the evaluated case population')
            case_ids[role] = current
            if values == DEFAULTS:
                expected = unpack(accepted.arrays('decisions/' + role + '/PME_GSD_FULL.npz'))
                for field in ('time_ns', 'stream_ids', 'alarm', 'available'):
                    require(np.array_equal(trace[field], expected[field]),
                            'B default complete-history regression failed: ' + role + '/' + field)
                defaults_checked.append(dict(role=role, setting=setting, histories=385, passed=True))
            source_metrics[setting, role] = summary
            # Full source evidence for the selected settings is retained in the review.
            for source_name in ('case_metrics/' + role + '/' + setting + '.csv',
                                'decisions/' + role + '/' + setting + '.npz'):
                with atomic(out / source_name, binary=True) as f:
                    f.write(grid.read(source_name))
        log('Verified B sensitivity settings: %d/17', number)
    rows = []
    metric_keys = ('before5m', 'before10m', 'detected_180s', 'normal_alarms',
                   'FA_per_hour', 'capped_mean_delay_180s', 'normal_hours')
    for p in design:
        for role in ROLES:
            s = source_metrics[p['setting'], role]
            rows.append(dict(parameter=p['parameter'], parameter_value=p['parameter_value'],
                setting=p['setting'], role=role, is_default=p['is_default'], cases=384,
                **p['values'], **{key: s[key] for key in metric_keys}))
    require(len(rows) == 40 and len(defaults_checked) == 2 and len(verification) == 34,
            'Sensitivity coverage incomplete')
    write_csv(out / 'data/SENSITIVITY_R2_POINTS.csv', rows)
    write_csv(out / 'data/UNIQUE_SETTINGS_R2.csv',
              [dict(setting=k, **v) for k, v in sorted(unique.items())])
    write_json(out / 'audit/POINT_METRIC_RECOMPUTATION.json', verification)
    write_json(out / 'audit/DEFAULT_B_FULL_STREAM_REGRESSION.json', defaults_checked)
    return rows


def draw(out, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    titles = ('(a) Accumulation memory', '(b) Evidence margin',
              '(c) Quality attenuation', '(d) Short confirmation')
    labels = (r'Memory time $\tau$ (s)', r'Input margin $\kappa$',
              r'Quality floor $\eta$', r'Consecutive short outputs $r$')
    default_labels = ('Default: 30 s', 'Default: 0.25', 'Default: 0.5', 'Default: 2')
    legend_labels = {ROLES[0]: '9 May: development validation',
                     ROLES[1]: '12 May: inspected cross-day'}
    # Offsets preserve the reference's uncluttered nonzero-alarm labels.
    positions = {
        ('tau_s', 20., ROLES[1]): ((0, 12), 'center'),
        ('kappa', .375, ROLES[1]): ((0, 12), 'center'),
        ('kappa', .5, ROLES[1]): ((-2, -22), 'right'),
        ('eta', .625, ROLES[1]): ((-132, 4), 'left'),
        ('eta', .75, ROLES[1]): ((-2, 12), 'right'),
        ('persistence_rows', 1, ROLES[1]): ((60, 10), 'left'),
        ('persistence_rows', 1, ROLES[0]): ((60, -28), 'left')}
    annotations = []
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 9.,
                         'axes.labelsize': 9., 'axes.titlesize': 10.,
                         'xtick.labelsize': 9., 'ytick.labelsize': 9.,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.9), sharey=True)
        for i, (ax, parameter) in enumerate(zip(axes.flat, PARAMETERS)):
            for role in ROLES:
                rr = sorted((r for r in rows if r['parameter'] == parameter and r['role'] == role),
                            key=lambda r: r['parameter_value'])
                x = [r['parameter_value'] for r in rr]; color = COLORS[role]
                ax.plot(x, [r['before5m'] for r in rr], '-o', color=color,
                        linewidth=1.5, markersize=3.8,
                        label=legend_labels[role] + ' (<5 m)', zorder=3)
                ax.plot(x, [r['before10m'] for r in rr], '--s', color=color,
                        linewidth=1.35, markersize=3.5,
                        label=legend_labels[role] + ' (<10 m)', zorder=3)
                for r in rr:
                    n = r['normal_alarms']
                    if not n:
                        continue
                    offset, ha = positions.get((parameter, r['parameter_value'], role),
                                               ((10, 15 if role == ROLES[1] else -25), 'left'))
                    text = '%d normal alarm%s' % (n, '' if n == 1 else 's')
                    ax.annotate(text, xy=(r['parameter_value'], r['before5m']),
                        xytext=offset, textcoords='offset points', ha=ha, va='center',
                        color=color, fontsize=7.2, zorder=6, annotation_clip=False,
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.94, pad=.5),
                                arrowprops=dict(
                                    arrowstyle='-', color=color,
                                    linewidth=.9 if parameter in ('tau_s', 'kappa') else .65,
                                    shrinkA=1 if parameter in ('tau_s', 'kappa') else 4,
                                    shrinkB=2 if parameter in ('tau_s', 'kappa') else 3))
                    annotations.append(dict(parameter=parameter, parameter_value=r['parameter_value'],
                        role=role, normal_alarms=n, label=text, offset_x_pt=offset[0],
                        offset_y_pt=offset[1], horizontal_alignment=ha))
            x = GRIDS[parameter]; width = x[-1] - x[0]
            ax.set_xlim(x[0] - .05 * width, x[-1] + .05 * width)
            ax.set_xticks(x); ax.set_xticklabels(['%g' % value for value in x])
            ax.set_ylim(0, 384); ax.set_yticks([0, 96, 192, 288, 384])
            ax.grid(color='0.92', linewidth=.65, zorder=0)
            ax.set_title(titles[i], pad=10); ax.set_xlabel(labels[i], labelpad=5)
            ax.axvline(DEFAULTS[parameter], color='0.48', linestyle=':', linewidth=1., zorder=2)
            ax.text(DEFAULTS[parameter], .95, default_labels[i],
                    transform=ax.get_xaxis_transform(), ha='center', va='top',
                    color='0.33', fontsize=8.,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.))
            if i % 2 == 0:
                ax.set_ylabel('Attacks detected before limit\n(count out of 384)', labelpad=5)
        handles, legend = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, legend, loc='lower center', bbox_to_anchor=(.54, .008),
                   ncol=2, frameon=False, fontsize=8.2, handlelength=2.5,
                   columnspacing=1.5, handletextpad=.6)
        fig.subplots_adjust(left=.10, right=.99, top=.93, bottom=.18, hspace=.43, wspace=.13)
        for ext in ('pdf', 'svg', 'png'):
            with atomic(out / 'figures' / (STEM + '.' + ext), binary=True) as f:
                fig.savefig(f, format=ext, dpi=300, bbox_inches='tight', pad_inches=.04)
        plt.close(fig)
    write_csv(out / 'data/NONZERO_NORMAL_ALARM_LABELS.csv', annotations)
    return annotations


def paper_directory(root, configured, override=None):
    if override is not None:
        path = Path(override)
        return path.resolve() if path.is_absolute() else (root / path).resolve()
    candidates = [root / configured, root / 'output/paper_figure/sensitivity',
                  root / 'outputs/paper_figures/sensitivity', root / 'output/paper_figures/sensitivity']
    return next((p for p in candidates if p.is_dir()), candidates[0])


def publish(source, target, suffix):
    """Preserve the completed run even if Windows has an older PDF open."""
    data = source.read_bytes()
    try:
        with atomic(target, binary=True) as f:
            f.write(data)
        return target
    except PermissionError:
        alternative = target.with_name(target.stem + '_' + suffix + target.suffix)
        with atomic(alternative, binary=True) as f:
            f.write(data)
        return alternative


def make_review(out):
    files = sorted(p for p in out.rglob('*') if p.is_file()
                   and 'review' not in p.relative_to(out).parts and p.name != 'REVIEW_CONTENTS.json')
    index = [dict(path=p.relative_to(out).as_posix(), sha256=sha(p.read_bytes()),
                  size_bytes=p.stat().st_size) for p in files]
    ledger = out / 'audit/REVIEW_CONTENTS.json'; write_json(ledger, dict(files=index))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with atomic(archive, binary=True) as f:
        with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in files + [ledger]:
                z.write(str(p), p.relative_to(out).as_posix())
    with zipfile.ZipFile(str(archive)) as z:
        require(z.testzip() is None, 'Figure REVIEW ZIP failed CRC')
        for row in index:
            require(sha(z.read(row['path'])) == row['sha256'], 'Review content hash differs')
    return archive


def main(project_root, argv=None):
    root = Path(project_root).resolve()
    parser = argparse.ArgumentParser(description='Verified B/r=2 sensitivity figure from the completed joint grid')
    parser.add_argument('--grid-source', type=Path, help='Accepted joint-grid folder or REVIEW ZIP')
    parser.add_argument('--ablation-source', type=Path, help='Accepted B ablation folder or REVIEW ZIP')
    parser.add_argument('--output-dir', type=Path, help='Paper sensitivity folder; relative to project root by default')
    args = parser.parse_args(argv)
    config = read_json(root / 'configs/experiments/sensitivity_r2_figure.json')
    require(config['defaults'] == DEFAULTS and config['grids'] == GRIDS
            and config['protocol'] == 'NORMAL_FIT_RECALIBRATED' and config['roles'] == list(ROLES),
            'B sensitivity configuration differs')
    import matplotlib
    matplotlib.use('Agg')
    directory = paper_directory(root, config['output_directory'], args.output_dir)
    require(directory != root and directory.name.lower() == 'sensitivity',
            'Choose a dedicated sensitivity output directory')
    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = directory / 'audit_runs' / ('TEXCUP_SENSITIVITY_R2_' + suffix)
    out.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(out.name); logger.setLevel(logging.INFO); logger.propagate = False
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(str(out / 'run_log.txt'), encoding='utf-8')]
    for h in handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s')); logger.addHandler(h)
    grid = accepted = None; code = 1; published = []
    try:
        logger.info('Sensitivity figure at B: tau=30 s, kappa=0.25, eta=0.5, r=2. No detector replay or training.')
        grid_path = args.grid_source or root / 'outputs' / config['grid_parent']['run_id']
        accepted_path = args.ablation_source or root / 'outputs' / config['accepted_ablation']['run_id']
        grid = AcceptedSource(grid_path, config['grid_parent'], 'GSD_JOINT_SEARCH_COMPLETED_REQUIRES_REVIEW')
        accepted = AcceptedSource(accepted_path, config['accepted_ablation'], 'COMPLETED_REQUIRES_REVIEW')
        rows = collect(grid, accepted, config, out, logger.info)
        annotations = draw(out, rows)
        write_json(out / 'audit/SOURCE_BINDING.json', dict(grid=grid.record(), accepted_B=accepted.record()))
        write_json(out / 'audit/FIGURE_DATA_CHECKS.json', dict(passed=True, default_parameters=DEFAULTS,
            unique_settings=17, panel_positions=20, role_point_rows=40, complete_streams_verified=34,
            case_records_verified=13056, default_B_stream_regressions=2,
            other_parameters_fixed_at_B=True, plotted_detection_values=80,
            nonzero_alarm_annotations=len(annotations), all_nonzero_alarm_labels_retained=True,
            detector_replay=False, neural_training=False, setting_selection=False))
        for name in OWN_FILES:
            target = out / 'code_snapshot' / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(root / name), str(target))
        for ext in ('pdf', 'png', 'svg'):
            published.append(publish(out / 'figures' / (STEM + '.' + ext),
                                     directory / (STEM + '.' + ext), suffix[-6:]))
        published.append(publish(out / 'data/SENSITIVITY_R2_POINTS.csv',
                                 directory / (STEM + '_DATA.csv'), suffix[-6:]))
        for parameter in PARAMETERS:
            logger.info('Panel: %s; remaining parameters fixed at B', parameter)
            for value in GRIDS[parameter]:
                pair = [next(r for r in rows if r['parameter'] == parameter
                        and r['parameter_value'] == value and r['role'] == role) for role in ROLES]
                logger.info('  %g | 9 May: <5m %d, <10m %d, NA %d | 12 May: <5m %d, <10m %d, NA %d',
                    value, pair[0]['before5m'], pair[0]['before10m'], pair[0]['normal_alarms'],
                    pair[1]['before5m'], pair[1]['before10m'], pair[1]['normal_alarms'])
        code = 0
        logger.info('Verified all 17 settings; shared B default matches the accepted main/ablation histories.')
    except Exception:
        failure = traceback.format_exc()
        with atomic(out / 'audit/FAILURE.txt') as f:
            f.write(failure)
        logger.error('Sensitivity figure did not complete:\n%s', failure)
    finally:
        for source in (grid, accepted):
            if source is not None:
                source.close()
    status = 'COMPLETED_REQUIRES_REVIEW' if code == 0 else 'FAILED_REQUIRES_REVIEW'
    write_json(out / 'run_manifest.json', dict(run_id=out.name, status=status, exit_code=code,
        defaults=DEFAULTS, published_files=[str(p) for p in published],
        detector_replay=False, neural_training=False))
    logger.info('Run status: %s', status)
    for h in handlers:
        h.flush(); logger.removeHandler(h); h.close()
    archive = make_review(out)
    for p in published:
        print('SAVED: ' + str(p))
    print('REVIEW ZIP VERIFIED: ' + str(archive))
    return code
