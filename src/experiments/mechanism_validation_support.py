"""Final reporting for the actual mechanism experiment; no detector changes.

Raw paired measurements are formed by mechanism_validation_io.summarize.
This module aggregates attacks equally and adds floor-only to the accepted
ablation table. It never selects a model, guard, example or operating point.
"""
import csv
import numpy as np
from src.experiments import mechanism_validation_io as io

METHODS = (
    ('PME_ORDINARY_SCALE', 'Without protected scaling'),
    ('FLOOR_ONLY', 'Floor-only scaling'),
    ('LONG_ONLY', 'Long only'),
    ('SHORT_ONLY', 'Short only'),
    ('DIRECT_READOUT_DECISIONS', 'Without GSD --- direct decisions'),
    ('PME_GSD_FULL', 'Proposed'),
)
STAT_KEYS = ('ordinary_inflation', 'protected_inflation', 'ordinary_raw_change',
             'protected_raw_change', 'protected_raw_paired_change', 'protected_raw_ratio',
             'protected_floor_fraction', 'ordinary_floor_fraction', 'evidence_ratio',
             'unfloored_evidence_ratio')
BOOL_KEYS = ('before5m', 'before10m', 'strict_before5m', 'strict_before10m',
             'detected_180s', 'pre_onset_alarm')


def is_true(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    io.require(value in ('True', 'False'), 'Invalid saved Boolean: ' + str(value))
    return value == 'True'


def missing(value):
    return value is None or value == ''


def group_summary(rows, role, family='ALL'):
    selected = [r for r in rows if r['role'] == role and (family == 'ALL' or r['family'] == family)]
    valid = [r for r in selected if int(r['valid_paired_windows']) > 0]
    result = dict(role=role, family=family, cases=len(selected),
                  valid_paired_attacks=len(valid), unavailable_paired_attacks=len(selected)-len(valid),
                  valid_paired_windows=sum(int(r['valid_paired_windows']) for r in valid),
                  clean_unsupported_pre5m_windows=sum(int(r.get('clean_unsupported_pre5m_windows', 0)) for r in selected),
                  nonfinite_paired_windows=sum(int(r.get('nonfinite_paired_windows', 0)) for r in selected))
    for key in STAT_KEYS:
        values = [float(r[key]) for r in valid if not missing(r.get(key)) and np.isfinite(float(r[key]))]
        stat = io.describe(values)
        stat['iqr_width'] = stat['q75'] - stat['q25'] if stat['n'] else None
        result.update({key+'_'+k: v for k, v in stat.items()})
    for prefix in ('ordinary', 'protected'):
        count = sum(round(float(r[prefix+'_floor_fraction']) * int(r['valid_paired_windows'])) for r in valid)
        n = result['valid_paired_windows']
        result[prefix+'_floor_windows'] = count
        result[prefix+'_floor_window_fraction'] = count/n if n else None
    return result


def verify_cases(cases, summaries):
    """Check all endpoints from saved times; never drop a missed/late case."""
    report = []
    for summary in summaries:
        rows = [r for r in cases if r['role'] == summary['role'] and r['method'] == summary['method']]
        io.require(len(rows) == 384 and len({r['case_id'] for r in rows}) == 384,
                   'Incomplete or duplicated population: '+summary['method'])
        values = []
        for row in rows:
            onset = int(row['protocol_onset_ns'])
            first = None if missing(row['first_post_onset_alarm_ns']) else int(row['first_post_onset_alarm_ns'])
            delay = None if first is None else (first-onset)/1e9
            io.require(delay is None or delay > 0., 'First report is not strictly after onset')
            detected = delay is not None and delay <= 180.
            capped = delay if detected else 180.
            io.require(is_true(row['detected_180s']) == detected, '180-s endpoint differs')
            io.require(abs(float(row['capped_delay_180s'])-capped) < 1e-9, 'Capped delay differs')
            values.append(capped)
            for budget in (5, 10):
                success = first is not None and first < int(row['deadline%dm_ns' % budget])
                io.require(is_true(row['before%dm' % budget]) == success, 'Displacement endpoint differs')
                # Existing auxiliary strict_* columns additionally exclude a pre-onset report.
                io.require(is_true(row['strict_before%dm' % budget]) == (success and not is_true(row['pre_onset_alarm'])),
                           'Auxiliary prefix-clean endpoint differs')
        for key in ('before5m', 'before10m', 'strict_before5m', 'strict_before10m', 'detected_180s'):
            io.require(sum(is_true(r[key]) for r in rows) == int(summary[key]), 'Count differs: '+key)
        io.require(abs(float(np.mean(values))-float(summary['capped_mean_delay_180s'])) < 1e-10,
                   'All-attack mean delay differs')
        hours = float(summary['normal_hours'])
        io.require(hours > 0 and abs(int(summary['normal_alarms'])/hours-float(summary['FA_per_hour'])) < 1e-10,
                   'Unique normal exposure/FA per hour differs')
        report.append(dict(role=summary['role'], method=summary['method'], attacks=384,
                           later_than_180s=sum(not missing(r['full_followup_delay_s']) and float(r['full_followup_delay_s']) > 180. for r in rows),
                           no_post_onset_alarm=sum(missing(r['first_post_onset_alarm_ns']) for r in rows),
                           misses_and_late_alarms_retained=True))
    return report


def verify_reference_cases(old, current):
    n = 0
    for previous, now in (('PME_GSD_FULL', 'PROPOSED'), ('PME_ORDINARY_SCALE', 'ORDINARY')):
        a = {(r['role'], r['case_id']): r for r in old if r['method'] == previous}
        b = {(r['role'], r['case_id']): r for r in current if r['method'] == now}
        io.require(set(a) == set(b) and len(a) == 768, 'Accepted reference case identities differ')
        for key in a:
            for field in ('protocol_onset_ns', 'first_post_onset_alarm_ns', 'deadline5m_ns', 'deadline10m_ns'):
                av, bv = a[key][field], b[key][field]
                io.require((missing(av) and missing(bv)) or (not missing(av) and not missing(bv) and int(av) == int(bv)),
                           'Accepted reference time differs: '+field)
            for field in BOOL_KEYS:
                io.require(is_true(a[key][field]) == is_true(b[key][field]), 'Accepted reference flag differs: '+field)
            for field in ('capped_delay_180s', 'first180s_supported_fraction'):
                io.require(abs(float(a[key][field])-float(b[key][field])) < 1e-10, 'Accepted reference value differs: '+field)
            n += 1
    return n


def compact_pair_rows(paired):
    rows = []
    for role in io.ROLES:
        grouped = group_summary(paired, role)
        item = dict(role=role, evaluated_attacks=grouped['cases'],
                    valid_paired_attacks=grouped['valid_paired_attacks'],
                    unavailable_paired_attacks=grouped['unavailable_paired_attacks'],
                    paired_windows=grouped['valid_paired_windows'],
                    clean_unsupported_pre5m_windows=grouped['clean_unsupported_pre5m_windows'],
                    nonfinite_paired_windows=grouped['nonfinite_paired_windows'])
        for original, name in (('ordinary_raw_change', 'ordinary_raw_change'),
                               ('protected_raw_change', 'protected_raw_change'),
                               ('protected_floor_fraction', 'protected_floor_fraction_per_attack')):
            for stat in ('n', 'median', 'q25', 'q75', 'iqr_width'):
                item[name+'_'+stat] = grouped[original+'_'+stat]
        item['protected_floor_windows'] = grouped['protected_floor_windows']
        item['protected_floor_fraction_window_weighted'] = grouped['protected_floor_window_fraction']
        rows.append(item)
    return rows


def fmt_interval(row, name, percent=False):
    vals = [row[name+'_'+k] for k in ('median', 'q25', 'q75')]
    if any(v is None for v in vals):
        return 'Unavailable'
    if percent:
        return '%.2f%% [%.2f%%, %.2f%%]' % tuple(100.*float(v) for v in vals)
    return '%.6g [%.6g, %.6g]' % tuple(vals)


def write_tables(out, pairs, combined):
    paired_md = ['| Partition | Ordinary raw change: median [Q1, Q3] | Protected raw change: median [Q1, Q3] | Floor-active per attack: median [Q1, Q3] | Valid / total | Unavailable |',
                 '|---|---:|---:|---:|---:|---:|']
    pair_tex = [r'\begin{table*}[!t]', r'\caption{Paired raw-scale changes and floor use.}',
                r'\label{tab:paired_scale_mechanism}', r'\centering\footnotesize',
                r'\begin{tabular}{@{}lcccrr@{}}', r'\toprule',
                r'Partition & Ordinary raw change & Protected raw change & Floor-active (\%) & Valid & Unavailable \\', r'\midrule']
    for row in pairs:
        label = '9 May' if row['role'] == io.ROLES[0] else '12 May'
        intervals = [fmt_interval(row, 'ordinary_raw_change'), fmt_interval(row, 'protected_raw_change'),
                     fmt_interval(row, 'protected_floor_fraction_per_attack', True)]
        paired_md.append('| %s | %s | %d/%d | %d |' % (label, ' | '.join(intervals), row['valid_paired_attacks'], row['evaluated_attacks'], row['unavailable_paired_attacks']))
        pair_tex.append('%s & %s & %d/%d & %d' % (label, ' & '.join(v.replace('%',r'\%') for v in intervals), row['valid_paired_attacks'], row['evaluated_attacks'], row['unavailable_paired_attacks']) + r' \\')
    pair_tex.extend([r'\bottomrule', r'\end{tabular}', r'\end{table*}'])
    table = {(r['role'], r['method']): r for r in combined}
    tex = [r'\begin{table*}[!t]', r'\caption{Detection performance under component ablations.}',
           r'\label{tab:ablation_performance}', r'\centering\footnotesize', r'\setlength{\tabcolsep}{2pt}',
           r'\renewcommand{\arraystretch}{1.12}', r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{12}{r}@{}}',
           r'\toprule', r'& \multicolumn{6}{c}{\textbf{9 May: development validation}}',
           r'& \multicolumn{6}{c}{\textbf{12 May: inspected cross-day check}} \\',
           r'\cmidrule(lr){2-7}\cmidrule(lr){8-13}', r'\textbf{Configuration}' + 2*(r' & \textbf{5 m}$\uparrow$ & \textbf{10 m}$\uparrow$ & \textbf{180 s}$\uparrow$ & \textbf{NA}$\downarrow$ & \textbf{FA/h}$\downarrow$ & \textbf{Delay (s)}$\downarrow$') + r' \\', r'\midrule']
    md = ['| Configuration | 9 May: 5m / 10m / 180s | NA | FA/h | Delay (s) | 12 May: 5m / 10m / 180s | NA | FA/h | Delay (s) |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for method, label in METHODS:
        cells, short = [], []
        for role in io.ROLES:
            row = table[(role, method)]
            values = [str(int(row[k])) for k in ('before5m', 'before10m', 'detected_180s', 'normal_alarms')]
            values.extend('%.2f' % float(row[k]) for k in ('FA_per_hour', 'capped_mean_delay_180s'))
            cells.extend(values)
            short.extend([' / '.join(values[:3])] + values[3:])
        if method == 'PME_GSD_FULL':
            tex.append(r'\midrule')
        name = r'\textbf{Proposed}' if method == 'PME_GSD_FULL' else label
        tex.append(name + ' & ' + ' & '.join(cells) + r' \\')
        md.append('| ' + label + ' | ' + ' | '.join(short) + ' |')
    tex.extend([r'\bottomrule', r'\end{tabular*}', r'\end{table*}'])
    for name, lines in [('PAIRED_SCALE_SUMMARY.md', paired_md), ('PAIRED_SCALE_SUMMARY.tex', pair_tex),
                        ('UPDATED_ABLATION.md', md), ('UPDATED_ABLATION.tex', tex)]:
        io.atomic_bytes(out/'tables'/name, ('\n'.join(lines)+'\n').encode('utf-8'))


def write_supporting_outputs(out, parent, metrics, paired, log):
    old_metrics = [r for r in parent.csv('results/ROLE_COHORT_METRICS.csv') if r['cohort'] == 'ALL']
    old_cases = parent.csv('results/CASE_METRICS.csv')
    with (out/'results/CASE_METRICS.csv').open(encoding='utf-8-sig', newline='') as f:
        current_cases = list(csv.DictReader(f))
    current_metrics = [r for r in metrics if r['cohort'] == 'ALL']
    io.require(len(old_metrics) == 10 and len(old_cases) == 3840, 'Accepted ablation has incomplete populations')
    io.require(len(current_metrics) == 6 and len(current_cases) == 2304, 'Mechanism controls have incomplete populations')
    validation = dict(status='PASSED', statistics_only=True,
                      original_case_checks=verify_cases(old_cases, old_metrics),
                      mechanism_case_checks=verify_cases(current_cases, current_metrics),
                      unchanged_reference_cases=verify_reference_cases(old_cases, current_cases))
    combined = []
    for role in io.ROLES:
        for method, label in METHODS:
            source = current_metrics if method == 'FLOOR_ONLY' else old_metrics
            row = dict(next(r for r in source if r['role'] == role and r['method'] == method))
            row['configuration'] = label
            combined.append(row)
    combined_cases = old_cases + [r for r in current_cases if r['method'] == 'FLOOR_ONLY']
    io.require(len(combined_cases) == 4608, 'Merged ablation population differs')
    io.require(len(paired) == 768 and len({(r['role'],r['case_id']) for r in paired}) == 768, 'Missing/duplicate paired attacks')
    expected_pairs = {(r['role'],r['case_id']) for r in current_cases if r['method'] == 'PROPOSED'}
    io.require({(r['role'],r['case_id']) for r in paired} == expected_pairs, 'Paired attack identities differ')
    pair_rows = compact_pair_rows(paired)
    for row in pair_rows:
        io.require(row['evaluated_attacks'] == 384, 'Paired attack denominator differs')
    unavailable = [dict(role=r['role'], case_id=r['case_id'], reason='No valid same-time supported measurement after onset and before first 5m crossing',
                        supported_pre5m_windows=r['supported_pre5m_windows'], clean_unsupported_pre5m_windows=r.get('clean_unsupported_pre5m_windows',0),
                        nonfinite_paired_windows=r.get('nonfinite_paired_windows',0)) for r in paired if int(r['valid_paired_windows']) == 0]
    io.write_csv(out/'results/PAIRED_SCALE_SUMMARY.csv', pair_rows)
    io.write_csv(out/'results/PAIRED_MEASUREMENTS_UNAVAILABLE.csv', unavailable,
                 fields=['role','case_id','reason','supported_pre5m_windows','clean_unsupported_pre5m_windows','nonfinite_paired_windows'])
    io.write_csv(out/'results/UPDATED_ABLATION.csv', combined)
    io.write_csv(out/'results/UPDATED_ABLATION_CASE_METRICS.csv', combined_cases)
    write_tables(out, pair_rows, combined)
    validation.update(paired_evaluated_attacks=768, unavailable_paired_attacks=len(unavailable),
                      original_ablation_rows_unchanged=True, merged_case_rows=4608,
                      window='strictly after onset and strictly before first continuous 5m crossing',
                      change='within-attack median of attacked raw scale minus clean raw scale at identical supported finite windows; across-attack median and Q25/Q75',
                      floor_frequency='within-attack fraction, then equal-attack median and Q25/Q75; window-weighted frequency reported separately',
                      intervals='linear Q25/Q75; these are distribution quartiles, not confidence intervals',
                      finalized_method_changed=False)
    io.write_json(out/'audit/SUPPORTING_STATISTICS_VALIDATION.json', validation)
    io.write_json(out/'results/PAIRED_SUMMARY_DEFINITION.json', {k:validation[k] for k in ('window','change','floor_frequency','intervals')})
    for row in pair_rows:
        log.info('PAIRED %s | ordinary raw change %s | protected raw change %s | protected floor per attack %s | valid %d/384 | unavailable %d | paired windows %d',
                 row['role'], fmt_interval(row,'ordinary_raw_change'), fmt_interval(row,'protected_raw_change'),
                 fmt_interval(row,'protected_floor_fraction_per_attack',True), row['valid_paired_attacks'], row['unavailable_paired_attacks'], row['paired_windows'])
        log.info('PAIRED %s | auxiliary window-weighted protected floor frequency %.6f%% (different weighting).', row['role'], 100.*row['protected_floor_fraction_window_weighted'] if row['paired_windows'] else float('nan'))
    for row in combined:
        log.info('ABLATION %s | %s | <5m %s/384 | <10m %s/384 | <=180s %s/384 | NA %s | FA/h %.5f | capped delay %.2f s',
                 row['role'], row['configuration'], row['before5m'], row['before10m'], row['detected_180s'], row['normal_alarms'], float(row['FA_per_hour']), float(row['capped_mean_delay_180s']))
    return pair_rows, combined


FIGURE_NOTE = '''

Protected and floor-only evidence coincide when the protected scale is floor-controlled.

Paper caption: Scale protection and sequential alarm formation for an illustrative attack (left) and an attack-free disturbance (right).

Paired raw-scale summaries use identical supported clean/attacked windows strictly after onset and before the first 5 m crossing. Changes are additive native scale units. Each attack contributes a within-attack median; reported intervals are across-attack Q25/Q75. Floor activation is first summarized within each attack. The separately labeled pooled window frequency has different weighting.

The floor-only row is included in UPDATED_ABLATION, not in a second main performance table. These end-to-end controls use matching fitted components; the common-numerator evidence curves compare normalization only. All misses and late detections remain in the detection denominator. The figure remains illustrative, with the fixed example and original normal-peak rule.
'''


def finish_figure_files(out):
    guide = out/'figures/CAPTION_AND_READING_GUIDE.md'
    original = guide.read_text(encoding='utf-8')
    io.atomic_bytes(guide, (original+FIGURE_NOTE).encode('utf-8'))
    # Exact-byte alias for the filename already used by the manuscript.
    io.atomic_bytes(out/'figures/MECHANISM_VALIDATION_R2_V2-1.pdf',
                    (out/'figures/SCALE_PROTECTION_AND_ALARM_FORMATION_V2.pdf').read_bytes())
