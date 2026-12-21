"""Established first-emitted-alarm metrics, with unique normal exposure."""
import numpy as np
from .reference.metrics import case_metrics, summarize
from .reference.attack_profiles import crossing_delay_s, distance
from .common import write_csv


def attach_deadlines(dataset, recipe):
    cases = [dict(c, protocol_onset_ns=int(c['protocol_onset_ns']),
                  nominal_plateau_rate_mps=float(c['nominal_plateau_rate_mps']))
             for c in dataset['cases']]
    deadlines = {}
    for c in cases:
        for budget in (5, 10):
            delta = crossing_delay_s(budget, c['family'],
                                     c['nominal_plateau_rate_mps'], recipe)
            stop = c['protocol_onset_ns'] + int(round(delta * 1e9))
            deadlines[c['case_id'], budget] = stop
            c['deadline%dm_ns' % budget] = stop
        if c['protocol_onset_ns'] + 180_000_000_000 > dataset['g']['time_ns'][-1]:
            raise ValueError('Missing 180-second follow-up: ' + c['case_id'])
    if max(deadlines.values()) > dataset['g']['time_ns'][-1]:
        raise ValueError('Missing displacement follow-up')
    dataset['cases'] = cases
    return deadlines


def evaluate_trace(out, method, group, trace, dataset, deadlines, recipe,
                   save=False):
    t = trace['time_ns']
    rows = []
    for i, c in enumerate(dataset['cases'], 1):
        prefix = t <= int(c['protocol_onset_ns'])
        for field in ('alarm', 'available'):
            if not np.array_equal(trace[field][i, prefix], trace[field][0, prefix]):
                raise ValueError('Pre-onset independence failed: ' + c['case_id'])
        if np.any(np.diff(t[trace['alarm'][i]]) < 60_000_000_000):
            raise ValueError('Shared report suppression violated')
        r = case_metrics(t, trace['alarm'][i], trace['available'][i], c, deadlines)
        delay = r['full_followup_delay_s']
        r['added_displacement_at_alarm_m'] = None if delay is None else float(
            distance(delay, c['family'], c['nominal_plateau_rate_mps'], recipe))
        rows.append(dict(method=method, comparison_group=group, **r))
    role = dataset['role']
    # Exactly one original normal stream. Attack prefixes add no exposure.
    hours = (int(t[-1]) - int(t[0])) / 3.6e12
    alarms = int(trace['alarm'][0].sum())
    summaries = [dict(method=method, **m) for m in
                 summarize(rows, {role: alarms}, {role: hours})]
    if save:
        write_csv(out / 'results' / role / (method + '_CASES.csv'), rows)
        write_csv(out / 'results' / role / (method + '_SUMMARY.csv'), summaries)
    return rows, summaries, []
