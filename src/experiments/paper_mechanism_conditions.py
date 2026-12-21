"""Revised paper presentation: a displacement-budget curve and cohort table.

The fixed-design PME diagnostic belongs in the supplement. This activity reads
only the pinned accepted ablation records; no models or sensors are rerun.
"""
import argparse
import csv
import hashlib
import json
import logging
import math
import shutil
import sys
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

NAME = 'TEX-CUP Timely Detection Presentation'
SOURCE_RUN = 'TEX-CUP_CONTRIBUTION_ABLATIONS_20261203T101956106621Z_88156b'
SOURCE_MANIFEST_SHA = '2b1ed6f8d8d0dca40e946d98b0c7e0b84482cc5efd42c91867a8cc42a38c0fdc'
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
ALL_ROLES = ('DEVELOPMENT_FIT',) + ROLES
FAMILIES = ('SMOOTH_RAMP', 'SMOOTH_RATE_CHANGE', 'LINEAR_RAMP_CONTROL')
RATES = (.05, .1, .2, .5)
METHODS = ('PME_GSD_FULL', 'PME_ORDINARY_SCALE', 'LONG_ONLY', 'SHORT_ONLY', 'DIRECT_READOUT_DECISIONS')
PLOT_METHODS = METHODS[:4]
LABELS = {'PME_GSD_FULL': 'Proposed', 'PME_ORDINARY_SCALE': 'Ordinary residual scale',
          'LONG_ONLY': 'Long only', 'SHORT_ONLY': 'Short only'}
EXPECTED = {'DEVELOPMENT_VALIDATION': [(154, 269), (127, 206), (126, 258), (42, 42)],
            'INSPECTED_CROSS_DAY_CHECK': [(169, 236), (139, 187), (129, 228), (28, 28)]}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    require(bool(rows), 'Empty output table.')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def truth(value):
    require(value in ('True', 'False'), 'Invalid stored boolean.')
    return value == 'True'


def displacement(row):
    if not row['first_post_onset_alarm_ns']:
        require(not row['added_displacement_at_alarm_m'], 'A missing alarm has a displacement value.')
        return math.inf
    value = float(row['added_displacement_at_alarm_m'])
    require(math.isfinite(value) and value >= 0, 'Invalid added displacement at the first alarm.')
    return value


def budget_count(values, limit):
    """All cases remain in the denominator; strict displacement crossing."""
    return int(np.count_nonzero(np.asarray(values, float) < limit))


def staircase(values, maximum=10.):
    """Exact empirical step nodes, including the strict values at 5 and 10 m."""
    values = np.asarray(values, float)
    require(not np.isnan(values).any() and np.all(values >= 0), 'Invalid curve population.')
    events = np.unique(values[np.isfinite(values) & (values <= maximum)])
    after = np.nextafter(events, np.inf)
    # One-ULP pairs represent the jump immediately after an event, rather than
    # interpolating between the tabulated 5-m and 10-m performance points.
    x = np.unique(np.r_[0., 5., maximum, events, after[after <= maximum]])
    x = x[(x >= 0) & (x <= maximum)]
    y = np.searchsorted(np.sort(values), x, side='left')
    return x, y


def verify_recipe(cases, protocol):
    require(tuple(protocol['plateau_rates_mps']) == RATES and set(protocol['families']) == set(FAMILIES),
            'Unexpected registered attack bank.')
    require(protocol['ramp_up_s'] > 0 and protocol['rate_change_transition_s'] > 0
            and protocol['rate_change_start_s'] >= 0 and protocol['rate_change_multiplier'] >= 1,
            'This curve requires the registered monotone displacement recipes.')
    directions = protocol['directions_EN']
    require(all(len(v) == 2 and math.isclose(sum(float(x)**2 for x in v), 1., abs_tol=1e-12)
                for v in directions.values()), 'Attack directions must have fixed unit norm.')

    def smooth(age, rise):
        if age <= 0:
            return 0.
        if age >= rise:
            return age - rise / 2.
        x = age / rise
        return rise * (x**3 - .5 * x**4)

    maximum = 0.
    for row in cases:
        require(row['direction'] in directions, 'Unknown attack direction.')
        if not row['first_post_onset_alarm_ns']:
            continue
        age = (int(row['first_post_onset_alarm_ns']) - int(row['protocol_onset_ns'])) / 1e9
        value = age if row['family'] == 'LINEAR_RAMP_CONTROL' else smooth(age, protocol['ramp_up_s'])
        if row['family'] == 'SMOOTH_RATE_CHANGE':
            value += (protocol['rate_change_multiplier'] - 1.) * smooth(
                age - protocol['rate_change_start_s'], protocol['rate_change_transition_s'])
        value *= float(row['nominal_plateau_rate_mps'])
        error = abs(value - displacement(row))
        require(math.isclose(value, displacement(row), rel_tol=1e-9, abs_tol=1e-8),
                'Stored displacement differs from the continuous registered recipe.')
        maximum = max(maximum, error)
    return maximum


class AcceptedSource:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        manifest = self.folder / 'review/package_manifest.json'
        require(manifest.is_file(), 'Accepted source manifest missing: ' + str(manifest))
        require(sha(manifest) == SOURCE_MANIFEST_SHA, 'Accepted source manifest identity differs.')
        items = json.loads(manifest.read_text(encoding='utf-8'))['files']
        self.index = {r['path']: r for r in items}
        require(len(self.index) == len(items), 'Duplicate source paths.')
        self.used = {}
        record = json.loads(self.verified('run_manifest.json').read_text(encoding='utf-8'))
        require(record['run_id'] == SOURCE_RUN and record['exit_code'] == 0, 'Wrong or incomplete source run.')

    def verified(self, relative):
        require(relative in self.index and '..' not in Path(relative).parts, 'Unbound source: ' + relative)
        path = self.folder / relative
        item = self.index[relative]
        require(path.is_file(), 'Missing accepted source: ' + str(path))
        require(path.stat().st_size == item['size_bytes'] and sha(path) == item['sha256'], 'Source hash/size differs: ' + relative)
        self.used[relative] = item['sha256']
        return path

    def unchanged(self):
        for name, value in self.used.items():
            require(sha(self.folder / name) == value, 'Source changed during rendering.')


def verify_cases(cases, summaries):
    require(len(cases) == 5760 and len({(r['method'], r['case_id']) for r in cases}) == 5760,
            'Expected 5760 unique frozen case/configuration records.')
    groups = {}
    recipe = {}
    for row in cases:
        require(row['dataset'] == 'TEX_CUP' and row['repetition'] == 'SELECTED_17_29_43'
                and row['comparison_group'] == 'CONTRIBUTION_ABLATION', 'Mixed dataset/checkpoint/comparison.')
        require(row['method'] in METHODS and row['role'] in ALL_ROLES and row['family'] in FAMILIES
                and float(row['nominal_plateau_rate_mps']) in RATES, 'Unexpected recipe or method.')
        onset = int(row['protocol_onset_ns'])
        alarm = int(row['first_post_onset_alarm_ns']) if row['first_post_onset_alarm_ns'] else None
        require(alarm is None or alarm > onset, 'Alarm is not strictly after onset.')
        error = displacement(row)
        for m in (5, 10):
            deadline = int(row['deadline%dm_ns' % m])
            success = alarm is not None and alarm < deadline
            require(deadline > onset and success == truth(row['before%dm' % m]) and success == (error < m),
                    'Saved displacement/deadline outcomes disagree.')
            # The archived "strict_before" columns additionally require a
            # clean pre-onset alarm prefix; do not change that separate metric.
            require(truth(row['strict_before%dm' % m]) == (success and not truth(row['pre_onset_alarm'])),
                    'Clean-prefix metric accounting differs.')
        delay = (alarm - onset) / 1e9 if alarm is not None else math.inf
        require(truth(row['detected_180s']) == (delay <= 180.)
                and math.isclose(float(row['capped_delay_180s']), min(delay, 180.), abs_tol=1e-8),
                '180-s metric accounting differs.')
        require(0 <= float(row['first180s_supported_fraction']) <= 1, 'Invalid availability diagnostic.')
        fields = ('role', 'onset_group_id', 'family', 'nominal_plateau_rate_mps', 'direction',
                  'protocol_onset_ns', 'deadline5m_ns', 'deadline10m_ns')
        identity = tuple(row[k] for k in fields)
        require(row['case_id'] not in recipe or recipe[row['case_id']] == identity, 'Case recipes differ across configurations.')
        recipe[row['case_id']] = identity
        groups.setdefault((row['role'], row['method']), []).append(row)
    reports = []
    for role in ALL_ROLES:
        ids = None
        for method in METHODS:
            rows = groups[(role, method)]
            current_ids = {r['case_id'] for r in rows}
            require(len(rows) == 384 and len({r['onset_group_id'] for r in rows}) == 8, 'Incomplete case population.')
            require(ids is None or ids == current_ids, 'Unmatched configurations.')
            ids = current_ids
            summary = [r for r in summaries if r['role'] == role and r['method'] == method and r['cohort'] == 'ALL']
            require(len(summary) == 1, 'Ambiguous stored role summary.')
            summary = summary[0]
            counts = [sum(truth(r[k]) for r in rows) for k in ('before5m', 'before10m', 'detected_180s')]
            require(counts == [int(summary[k]) for k in ('before5m', 'before10m', 'detected_180s')], 'Stored counts differ.')
            require(math.isclose(float(np.mean([float(r['capped_delay_180s']) for r in rows])),
                                 float(summary['capped_mean_delay_180s']), abs_tol=1e-8), 'Stored mean delay differs.')
            if role in ROLES and method in PLOT_METHODS:
                require(tuple(counts[:2]) == EXPECTED[role][PLOT_METHODS.index(method)], 'Locked ablation endpoints changed.')
                require(int(summary['normal_alarms']) == 0 and float(summary['FA_per_hour']) == 0.,
                        'Main component curves require the original zero-observed-alarm settings.')
            reports.append(dict(role=role, method=method, cases=384, before5m=counts[0], before10m=counts[1],
                detected_180s=counts[2], normal_alarms=int(summary['normal_alarms']), normal_hours=float(summary['normal_hours']),
                FA_per_hour=float(summary['FA_per_hour']), mean_delay_180s=float(summary['capped_mean_delay_180s'])))
    return groups, reports


def cohort_table(groups):
    result = []
    for role in ROLES:
        for cohort, rate in [('Weak', .05), ('Fast', .5)]:
            selected = [r for r in groups[(role, 'PME_GSD_FULL')] if r['family'] == 'SMOOTH_RAMP'
                        and float(r['nominal_plateau_rate_mps']) == rate]
            require(len(selected) == 32 and len({(r['onset_group_id'], r['direction']) for r in selected}) == 32,
                    'Registered cohort must contain eight onsets and four directions.')
            result.append(dict(role=role, cohort=cohort, cases=32, nominal_plateau_rate_mps=rate,
                before5m=sum(truth(r['before5m']) for r in selected), before10m=sum(truth(r['before10m']) for r in selected),
                detected_180s=sum(truth(r['detected_180s']) for r in selected),
                mean_delay_180s=float(np.mean([float(r['capped_delay_180s']) for r in selected]))))
    return result


def export_tables(out, cohorts, groups):
    table = out / 'tables'
    table.mkdir()
    write_csv(table / 'WEAK_FAST_MAIN_TABLE.csv', cohorts)
    lines = ['| Recording | Cohort | Before 5 m | Before 10 m | Within 180 s | Mean delay (s) |',
             '|---|---|---:|---:|---:|---:|']
    tex = [r'\begin{table}[t]', r'\centering',
           r'\caption{Timely detection in the registered weak and fast smooth-ramp cohorts. Each detection count is out of 32 attacks.}',
           r'\label{tab:weak_fast}', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{llrrrr}', r'\toprule',
           r'Recording & Cohort & \shortstack{Before\\5 m} & \shortstack{Before\\10 m} & \shortstack{Within\\180 s} & \shortstack{Mean delay\\(s)} \\',
           r'\midrule']
    for i, r in enumerate(cohorts):
        day = '9 May' if r['role'] == ROLES[0] else '12 May'
        lines.append('| %s | %s | %d/32 | %d/32 | %d/32 | %.2f |' %
                     (day, r['cohort'], r['before5m'], r['before10m'], r['detected_180s'], r['mean_delay_180s']))
        if i == 2:
            tex.append(r'\midrule')
        tex.append(r'%s & %s & %d & %d & %d & %.2f \\' %
                   (day, r['cohort'], r['before5m'], r['before10m'], r['detected_180s'], r['mean_delay_180s']))
    note = ('Weak/Fast are the smooth-ramp cohorts at nominal plateau rates 0.05/0.5 m/s. '
            'Displacement success uses strict crossing deadlines and complete registered follow-up. '
            'Within-180-s detection is separate. Mean delay assigns 180 s to non-detections within 180 s. '
            'Normal alarms are measured once on each unique normal history, not separately per cohort; '
            'the selected method has zero observed normal alarms on both roles.')
    lines += ['', note]
    tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '% Requires booktabs. ' + note]
    (table / 'WEAK_FAST_MAIN_TABLE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (table / 'WEAK_FAST_MAIN_TABLE.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
    detail = []
    for role in ROLES:
        for family in FAMILIES:
            for rate in RATES:
                rows = [r for r in groups[(role, 'PME_GSD_FULL')] if r['family'] == family
                        and float(r['nominal_plateau_rate_mps']) == rate]
                require(len(rows) == 32, 'Incomplete condition breakdown.')
                detail.append(dict(role=role, family=family, nominal_plateau_rate_mps=rate, cases=32,
                    before5m=sum(truth(r['before5m']) for r in rows), before10m=sum(truth(r['before10m']) for r in rows),
                    detected_180s=sum(truth(r['detected_180s']) for r in rows)))
    write_csv(table / 'SUPPLEMENTARY_ATTACK_CONDITIONS.csv', detail)


def make_figure(out, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = {'font.size': 9, 'axes.labelsize': 9.5, 'axes.titlesize': 10, 'legend.fontsize': 8.5,
             'pdf.fonttype': 42, 'ps.fonttype': 42}
    colors = ('#185b92', '#c56e1a', '#2b8273', '#767676')
    styles = ('-', '--', '-.', ':')
    curve_data = []
    folder = out / 'figures'
    folder.mkdir()
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), sharey=True)
        for ax, role, title in zip(axes, ROLES, ('(a) 9 May: validation', '(b) 12 May: inspected cross-day')):
            for method, color, line_style in zip(PLOT_METHODS, colors, styles):
                values = [displacement(r) for r in groups[(role, method)]]
                x, y = staircase(values)
                ax.plot(x, y, color=color, ls=line_style, lw=2. if method == PLOT_METHODS[0] else 1.45,
                        label=LABELS[method], zorder=5 if method == PLOT_METHODS[0] else 3)
                for xx, yy in zip(x, y):
                    curve_data.append(dict(role=role, method=method, displacement_limit_m=float(xx),
                                           timely_detections=int(yy), cases=384))
                for limit, marker in [(5., 'o'), (10., 's')]:
                    count = budget_count(values, limit)
                    ax.plot(limit, count, marker=marker, color=color, ms=4, clip_on=False)
                    if method == PLOT_METHODS[0]:
                        ax.annotate(str(count), (limit, count), xytext=(-8, 12) if limit == 5 else (-6, 8),
                                    textcoords='offset points', ha='right',
                                    color=color, fontsize=8.5)
            ax.axvline(5., ls=':', color='.65', lw=.9, zorder=0)
            ax.text(5., 370., '5 m', ha='center', va='top', fontsize=8, color='.4',
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .95, 'pad': 1})
            ax.set_title(title, pad=9)
            ax.set_xlabel(r'Added spoofing displacement limit $\rho$ (m)')
            ax.set_xlim(0, 10.25)
            ax.set_xticks([0, 2, 4, 6, 8, 10])
            ax.set_ylim(0, 384)
            ax.set_yticks([0, 96, 192, 288, 384])
            ax.grid(axis='y', alpha=.17)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        axes[0].set_ylabel('Attacks detected before the limit\n(count out of 384)')
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, columnspacing=2.)
        fig.subplots_adjust(left=.10, right=.985, top=.88, bottom=.30, wspace=.15)
        for suffix in ('pdf', 'svg', 'png'):
            fig.savefig(str(folder / ('F1_DETECTION_BEFORE_DISPLACEMENT_LIMIT.' + suffix)), dpi=260, bbox_inches='tight')
        plt.close(fig)
    write_csv(out / 'results/DISPLACEMENT_BUDGET_CURVES.csv', curve_data)
    (folder / 'FIGURE_CAPTION.txt').write_text(
        'Timely detection as a function of the permitted added spoofing displacement. Each curve counts the first emitted '
        'post-onset alarm before the continuous displacement crossing, over all 384 registered attack variants in that role. '
        'The monotone fixed-direction attack recipes permit evaluation from the added displacement at that alarm. '
        'Steps use per-case records; circles and squares mark the exact strict 5-m and 10-m counts. '
        'Misses and unsupported cases remain in the denominator. All four configurations retain their original calibrated '
        'settings and have zero observed normal alarms over the two unique normal histories (0.394722 h and 1.440556 h). '
        'Displacement follow-up is not truncated at the separate 180-s detection horizon.\n', encoding='utf-8')


def archive_review(out):
    folder = out / 'review'
    folder.mkdir()
    files = sorted(p for p in out.rglob('*') if p.is_file() and folder not in p.parents)
    manifest = folder / 'package_manifest.json'
    write_json(manifest, {'files': [dict(path=p.relative_to(out).as_posix(), size_bytes=p.stat().st_size, sha256=sha(p)) for p in files]})
    archive = folder / (out.name + '_REVIEW.zip')
    with zipfile.ZipFile(str(archive), 'w', zipfile.ZIP_DEFLATED) as zipped:
        for path in files + [manifest]:
            zipped.write(str(path), path.relative_to(out).as_posix())
    with zipfile.ZipFile(str(archive)) as zipped:
        require(zipped.testzip() is None, 'Review ZIP CRC verification failed.')
    (folder / 'REVIEW_SHA256.txt').write_text(sha(archive) + '  ' + archive.name + '\n', encoding='utf-8')
    return archive


def main(project_root, argv=None):
    root = Path(project_root).resolve()
    parser = argparse.ArgumentParser(description=NAME + ': revised main figure and cohort table.')
    parser.add_argument('--ablation-run', default='outputs/' + SOURCE_RUN)
    parser.add_argument('--output-root', default='outputs')
    args = parser.parse_args(argv)
    resolve = lambda value: (Path(value) if Path(value).is_absolute() else root / value).resolve()
    source_folder, output_root = map(resolve, (args.ablation_run, args.output_root))
    require(output_root != source_folder and source_folder not in output_root.parents, 'Do not write inside the accepted run.')
    run_id = 'TEX-CUP_TIMELY_DETECTION_PRESENTATION_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:6]
    out = output_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(str(out / 'run_log.txt'), encoding='utf-8')]
    for handler in handlers:
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s ' + NAME + ': %(message)s'))
        logger.addHandler(handler)
    started = time.perf_counter()
    record = dict(activity_name=NAME, run_id=run_id, status='RUNNING', presentation_version=2,
                  source_run=str(source_folder), run_directory=str(out), training_run=False,
                  detector_replay_run=False, threshold_selection=False)
    code = 1
    try:
        logger.info('Revised main-paper output: displacement-budget figure plus weak/fast table.')
        logger.info('PME fixed-design plot and detailed heatmap remain supplementary diagnostics; no new fitting or replay.')
        logger.info('Results folder: %s', out)
        source = AcceptedSource(source_folder)
        case_path = source.verified('results/CASE_METRICS.csv')
        summary_path = source.verified('results/ROLE_COHORT_METRICS.csv')
        recipe_path = source.verified('code_snapshot/configs/attacks/existing_v1.yaml')
        cases, summaries = read_csv(case_path), read_csv(summary_path)
        protocol = json.loads(recipe_path.read_text(encoding='utf-8'))['protocol']
        recipe_error = verify_recipe(cases, protocol)
        groups, reports = verify_cases(cases, summaries)
        cohorts = cohort_table(groups)
        export_tables(out, cohorts, groups)
        make_figure(out, groups)
        write_csv(out / 'audit/ALL_COMPONENT_SUMMARIES.csv', reports)
        target = out / 'audit/accepted_inputs'
        target.mkdir(parents=True)
        for path in (case_path, summary_path, recipe_path):
            shutil.copyfile(path, target / path.name)
        source.unchanged()
        write_json(out / 'audit/RECONCILIATION.json', dict(passed=True, case_configuration_records=5760,
            methods_checked=5, plotted_methods=list(PLOT_METHODS), cases_per_method_per_role=384,
            main_cohort_rows=4, cases_per_cohort=32, all_locked_5m_10m_counts_preserved=True,
            strict_displacement_vs_deadline_checks=11520, source_unchanged=True,
            max_continuous_recipe_displacement_difference_m=recipe_error,
            curve_rule='Count all cases with first-post-onset alarm displacement strictly below rho; no 180-s truncation.',
            displayed_method_rule='Full, ordinary-scale, long-only and short-only component controls. Direct decision has a separate GSD false-alarm study.',
            independent_blind_test=False))
        write_json(out / 'audit/INPUT_BINDINGS.json', dict(source_manifest_sha256=SOURCE_MANIFEST_SHA, files=source.used))
        for relative in ('main.py', 'src/experiments/paper_mechanism_conditions.py'):
            target = out / 'code_snapshot' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        for r in cohorts:
            logger.info('%s | %s: before5m %d/32; before10m %d/32; within180s %d/32; delay %.2f s',
                        r['role'], r['cohort'], r['before5m'], r['before10m'], r['detected_180s'], r['mean_delay_180s'])
        logger.info('All 5760 records checked; exact 5-m and 10-m curve endpoints match the locked ablation tables.')
        record.update(status='TEXCUP_TIMELY_DETECTION_PRESENTATION_COMPLETED_REQUIRES_REVIEW',
                      main_figure_filesets=1, main_tables=1, cases_per_plotted_role=384, exit_code=0)
        code = 0
    except Exception as error:
        record.update(status='TEXCUP_TIMELY_DETECTION_PRESENTATION_FAILED_REQUIRES_REVIEW', error=str(error), exit_code=1)
        logger.exception('Presentation activity could not complete.')
    finally:
        record.update(elapsed_seconds=time.perf_counter() - started, ended_utc=datetime.now(timezone.utc).isoformat(),
                      review_zip=str(out / 'review' / (out.name + '_REVIEW.zip')))
        write_json(out / 'run_manifest.json', record)
        logger.info('Run status: %s', record['status'])
        for handler in handlers:
            handler.flush()
            logger.removeHandler(handler)
            handler.close()
    archive = archive_review(out)
    print('REVIEW ZIP VERIFIED: %s (%.2f MiB)' % (archive, archive.stat().st_size / 1024. ** 2))
    return code
