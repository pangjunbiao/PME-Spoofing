"""Independent event recount, paired controls and real-data causal checks."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from baselines import cusum_trace, ptc_trace


def recount(trace, cases, first_ns, last_ns):
    t = np.asarray(trace['time_ns'])
    if t.dtype != np.dtype('int64') or np.any(np.diff(t) <= 0):
        raise AssertionError('Integer, strictly ordered event times are required')
    if trace['alarm'].shape != (385, len(t)) or len(cases) != 384:
        raise AssertionError('One clean replay and all 384 attacks required')
    if np.any(trace['alarm'] & ~trace['available']):
        raise AssertionError('Unsupported emitted alarm')
    keep = (t >= first_ns) & (t <= last_ns)
    times = t[keep]
    alarms = np.asarray(trace['alarm'])[:, keep]
    available = np.asarray(trace['available'])[:, keep]
    clean_events = times[alarms[0]]
    clean_set = set(map(int, clean_events))
    rows = []
    for k, case in enumerate(cases, start=1):
        onset = int(case['protocol_onset_ns'])
        prefix = times <= onset
        np.testing.assert_array_equal(alarms[k, prefix], alarms[0, prefix])
        np.testing.assert_array_equal(available[k, prefix], available[0, prefix])
        events = times[alarms[k]]
        if np.any(np.diff(events) < 60_000_000_000):
            raise AssertionError('Reporting suppression violated')
        events = events[events > onset]
        first = None if not len(events) else int(events[0])
        clean_post = clean_events[(clean_events > onset) & (clean_events <= onset + 180_000_000_000)]
        clean_first = None if not len(clean_post) else int(clean_post[0])
        within = first is not None and first <= onset + 180_000_000_000
        earlier = within and (clean_first is None or first < clean_first)
        horizon = (times > onset) & (times <= onset + 180_000_000_000)
        before5 = first is not None and first < int(case['before5m_deadline_ns'])
        rows.append(dict(case_id=case['case_id'], before5m=before5,
            before10m=first is not None and first < int(case['before10m_deadline_ns']),
            within180s=within, capped_delay_s=180. if first is None else min(180., (first-onset)/1e9),
            first_alarm_ns=first, first_alarm_also_in_clean_replay=first in clean_set,
            first_within180s_earlier_than_clean=bool(earlier),
            before5m_and_earlier_than_clean=bool(before5 and earlier),
            supported_fraction_first180s=float(available[k, horizon].mean()) if horizon.any() else 0.))
    hours = (int(last_ns)-int(first_ns))/3.6e12
    na = int(alarms[0].sum())
    total = dict(cases=len(rows), before5m=sum(int(x['before5m']) for x in rows),
        before10m=sum(int(x['before10m']) for x in rows),
        within180s=sum(int(x['within180s']) for x in rows), normal_alarms=na,
        normal_exposure_h=hours, FA_per_hour=na/hours,
        capped_delay_s=float(np.mean([x['capped_delay_s'] for x in rows])),
        before5m_coincident_clean=sum(int(x['before5m'] and x['first_alarm_also_in_clean_replay']) for x in rows),
        mean_support_first180s=float(np.mean([x['supported_fraction_first180s'] for x in rows])))
    paired = dict(first_within180s_earlier_than_clean=sum(int(x['first_within180s_earlier_than_clean']) for x in rows),
        before5m_and_earlier_than_clean=sum(int(x['before5m_and_earlier_than_clean']) for x in rows),
        before5m_at_clean_alarm_timestamp=total['before5m_coincident_clean'])
    return total, rows, paired


def validate(results, cases, g, camera, positions, models, folder):
    from experiment import load, js
    import pandas as pd
    root = Path(folder)
    paired_rows = []
    for row in results:
        trace = load(root/(row['method']+'_DECISIONS.npz'))
        total, cases_rows, paired = recount(trace, cases, int(g['time_ns'][0]), int(g['time_ns'][-1]))
        for name, value in total.items():
            if isinstance(value, float):
                np.testing.assert_allclose(value, row[name], rtol=1e-12, atol=1e-12)
            else:
                if value != row[name]:
                    raise AssertionError('Independent metric differs: %s %s' % (row['method'], name))
        js(root/(row['method']+'_INDEPENDENT_CASE_METRICS.json'), cases_rows)
        paired_rows.append(dict(method=row['method'], **paired))
        if row['method'] in ('CUSUM', 'PTC'):
            np.testing.assert_array_equal(trace['time_ns'], camera['available_ns'])
            if np.any(trace['available'] & (trace['time_ns'][None] < g['time_ns'][None])):
                raise AssertionError('An output was backdated before its GNSS epoch')
        if row['method'] == 'PTC':
            if np.any(trace['raw_candidate'] & trace['accepted_for_alignment']):
                raise AssertionError('Rejected PTC observation entered alignment')
            computed = np.linalg.norm(positions-trace['previous_alignment_prediction_EN_m'], axis=2)
            np.testing.assert_allclose(computed, trace['instant_error_m'], rtol=1e-12, atol=1e-10, equal_nan=True)
            if not np.array_equal(trace['raw_candidate'], trace['instant_hit'] | trace['cumulative_hit']):
                raise AssertionError('PTC branch union differs')
    # Change only future GNSS values, retaining exact case identities and timing.
    selection = np.array([0, 1, 48, 97, 192, 288, 384])
    sample = positions[selection]
    prefix_checks = 0
    for name, function in [('CUSUM', cusum_trace), ('PTC', ptc_trace)]:
        normal = function(g, camera, sample, models[name]['model'])
        for index in (len(g['time_ns'])//3, 2*len(g['time_ns'])//3):
            changed = sample.copy(); changed[:, index+1:] += np.array([500., -300.])
            altered = function(g, camera, changed, models[name]['model'])
            prefix = normal['time_ns'] <= g['time_ns'][index]
            for key in ('alarm','available','score'):
                np.testing.assert_allclose(normal[key][:, prefix], altered[key][:, prefix],
                                           rtol=0, atol=0, equal_nan=True)
            prefix_checks += len(selection)
    pd.DataFrame(paired_rows).to_csv(root/'PAIRED_CLEAN_REPLAY_CHECKS.csv', index=False)
    report = dict(passed=True, methods_recounted=len(results), attack_case_recounts=384*len(results),
        all_384_cases_retained=True, integer_receipt_timestamps=True,
        no_backdating_of_visual_outputs=True, pre_onset_independence=True,
        supported_alarms_only=True, shared_60s_reporting=True,
        new_baseline_future_position_prefix_checks=prefix_checks,
        PTC_rejected_fixes_excluded_from_alignment=True,
        independent_metric_recount=True, camera_baseline_inputs_include_IMU=False,
        reference_trajectory_used_by_baselines=False,
        CHECK_outcomes_used_for_baseline_selection=False)
    js(root/'BASELINE_AND_COMPARISON_VALIDATION.json', report)
    return report, paired_rows
