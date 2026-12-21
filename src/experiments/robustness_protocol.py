"""Offline intervention recipes and evaluation; never an operational input."""
import hashlib
import json
import math
import numpy as np
from src.data.attack_profiles import distance, crossing_delay_s
from src.evaluation.metrics import case_metrics

CONDITIONS = (
    dict(name='NOMINAL', label='Nominal', bias_multiple=0., gaps=()),
    dict(name='BIAS_0P5', label='Bias drift 0.5 sigma', bias_multiple=.5, gaps=()),
    dict(name='BIAS_1P0', label='Bias drift 1.0 sigma', bias_multiple=1., gaps=()),
    dict(name='GAP_SINGLE', label='One 0.5 s IMU gap', bias_multiple=0., gaps=(.5,)),
    dict(name='GAP_REPEATED', label='Three 0.5 s IMU gaps', bias_multiple=0., gaps=(.25, .5, .75)))
GAP_SECONDS = .5
UNSEEN_ONSETS = 4


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def force_reference(model):
    cov = np.asarray(model['CALIBRATED_FACTOR']['cov'], float)
    require(cov.shape == (3, 3) and np.isfinite(cov).all(), 'Invalid frozen force covariance')
    require(np.trace(cov) > 0 and np.linalg.eigvalsh(cov).min() >= -1e-12, 'Force covariance must be nonnegative with positive trace')
    return float(np.sqrt(np.trace(cov) / 3.))


def stress(imu, g, condition, sigma):
    """Same sensor intervention for every normal/attack stream in one role."""
    result = {k: v.copy() for k, v in imu.items()}
    start, end = int(g['time_ns'][0]), int(g['time_ns'][-1])
    age = np.clip((imu['time_ns'] - start) / float(end - start), 0., 1.)
    active = (imu['time_ns'] >= start) & (imu['time_ns'] <= end)
    u = np.array([1., -1., 1.]) / np.sqrt(3.)
    offset = condition['bias_multiple'] * sigma * age[:, None] * u
    result['force_mps2'][active] += offset[active]
    intervals = []
    for fraction in condition['gaps']:
        begin = start + int(round(fraction * (end - start)))
        finish = begin + int(GAP_SECONDS * 1e9)
        mask = (imu['time_ns'] >= begin) & (imu['time_ns'] < finish)
        result['row_flags'][mask] |= 1
        intervals.append(dict(start_ns=begin, end_ns=finish, native_samples=int(mask.sum())))
    # Trusted startup/past-role samples and timestamps are never changed.
    require(np.array_equal(result['time_ns'], imu['time_ns']), 'Stress changed the native clock')
    require(np.array_equal(result['force_mps2'][~active], imu['force_mps2'][~active], equal_nan=True), 'Stress changed observations outside the monitored role')
    return result, dict(condition=condition['name'], force_reference_sigma_mps2=sigma,
                         endpoint_bias_native_mps2=(condition['bias_multiple'] * sigma * u).tolist(),
                         gap_intervals=intervals, gyro_changed=False, timestamps_preserved=True,
                         startup_and_fitted_calibration_changed=False)


def enriched_original(cases, recipe):
    rows = []
    for case in cases:
        row = dict(case)
        row.update(direction_E=float(recipe['directions_EN'][case['direction']][0]),
                   direction_N=float(recipe['directions_EN'][case['direction']][1]),
                   rise_duration_s=float(recipe['ramp_up_s']))
        rows.append(row)
    return rows


def case_recipe(case, recipe):
    result = dict(recipe)
    result['ramp_up_s'] = float(case['rise_duration_s'])
    return result


def positions(g, cases, recipe, normal=False):
    output = []
    if normal:
        output.append(g['position_EN_m'].copy())
    for case in cases:
        age = (g['time_ns'] - int(case['protocol_onset_ns'])) / 1e9
        d = distance(age, case['family'], float(case['nominal_plateau_rate_mps']), case_recipe(case, recipe))
        p = g['position_EN_m'] + d[:, None] * np.array([float(case['direction_E']), float(case['direction_N'])])
        before = age <= 0.
        require(np.array_equal(p[before], g['position_EN_m'][before], equal_nan=True), 'Injection changed the normal prefix')
        output.append(p)
    return np.asarray(output)


def unseen_cases(g, factor, old_cases, role, registration, recipe, role_index):
    t = g['time_ns']
    old = np.unique([int(c['protocol_onset_ns']) for c in old_cases])
    candidates, audit = [], []
    max_cross = max(crossing_delay_s(10., 'SMOOTH_RAMP', rate, dict(recipe, ramp_up_s=rise))
                    for rate in registration['new_plateau_rates_mps'] for rise in registration['new_rise_durations_s'])
    followup = max(180., max_cross)
    for k, now in enumerate(t):
        if now - t[0] < 120e9 or t[-1] - now < followup * 1e9:
            continue
        a = int(np.searchsorted(t, int(now) - 120_000_000_000))
        coverage = float(np.mean(factor['available'][a:k + 1]))
        separation = float(np.min(np.abs(old - now)) / 1e9)
        eligible = bool(g['usable'][k] and k > 0 and g['usable'][k - 1] and coverage >= .9 and separation >= 30.)
        audit.append(dict(role=role['role'], GNSS_index=k, onset_ns=int(now),
                          past_native_factor_coverage=coverage, distance_from_original_onset_s=separation,
                          eligible=eligible, selected=False))
        if eligible:
            candidates.append(k)
    rng = np.random.RandomState(int(registration['seed']) + role_index)
    chosen = []
    for k in rng.permutation(candidates):
        if all(abs(int(t[k]) - int(t[j])) >= 60_000_000_000 for j in chosen):
            chosen.append(int(k))
        if len(chosen) == UNSEEN_ONSETS:
            break
    require(bool(chosen), 'No time/support-eligible unseen onsets; no cases silently removed')
    chosen.sort()
    for row in audit:
        row['selected'] = row['GNSS_index'] in chosen
    cases, deadlines = [], {}
    for group, k in enumerate(chosen, 1):
        for rate in registration['new_plateau_rates_mps']:
            for rise in registration['new_rise_durations_s']:
                for angle in registration['direction_angles_EN_degrees']:
                    cid = role['role_id'] + '__UNSEEN_G%02d_C%03d' % (group, len(cases) + 1)
                    radians = np.deg2rad(angle)
                    c = dict(case_id=cid, role_id=role['role_id'], role=role['role'],
                             onset_group_id=role['role_id'] + '__UNSEEN_G%02d' % group,
                             family='SMOOTH_RAMP', nominal_plateau_rate_mps=float(rate),
                             rise_duration_s=float(rise), direction='ANGLE_%g' % angle,
                             direction_E=float(np.cos(radians)), direction_N=float(np.sin(radians)),
                             angle_EN_degrees=float(angle), protocol_onset_ns=int(t[k]))
                    cases.append(c)
                    for budget in (5, 10):
                        delay = crossing_delay_s(budget, c['family'], rate, case_recipe(c, recipe))
                        deadlines[(cid, budget)] = int(t[k]) + int(math.ceil(delay * 1e9))
                        require(deadlines[(cid, budget)] <= int(t[-1]), 'Unseen case lacks complete displacement follow-up')
    return cases, deadlines, audit


def metrics(t, trace, cases, deadlines, recipe, condition):
    rows = []
    for i, case in enumerate(cases, 1):
        r = case_metrics(t, trace['alarm'][i], trace['available'][i], case, deadlines)
        onset = int(case['protocol_onset_ns'])
        before = t <= onset
        require(np.array_equal(trace['alarm'][i, before], trace['alarm'][0, before]), 'Attack injection changed emitted alarms before its onset')
        require(np.array_equal(trace['available'][i, before], trace['available'][0, before]), 'Attack injection changed support before its onset')
        m = (t > onset) & (t <= onset + 180_000_000_000)
        support = trace['physical_available'][i]
        usable = np.flatnonzero(support & (t > onset))
        first = int(t[usable[0]]) if len(usable) else None
        r.update(condition=condition, physical_evidence_epoch_fraction_180s=float(np.mean(support[m])),
                 unsupported_entire_180s=bool(not support[m].any()),
                 first_physical_evidence_delay_s=(first - onset) / 1e9 if first is not None else None,
                 added_displacement_at_alarm_m=float(distance(r['full_followup_delay_s'], case['family'],
                     float(case['nominal_plateau_rate_mps']), case_recipe(case, recipe))) if r['full_followup_delay_s'] is not None else None)
        if 'angle_EN_degrees' in case:
            r.update(angle_EN_degrees=case['angle_EN_degrees'], rise_duration_s=case['rise_duration_s'])
        rows.append(r)
    return rows


def summary(rows, trace, t, role, condition):
    hours = (int(t[-1]) - int(t[0])) / 1e9 / 3600.
    alarms = int(trace['alarm'][0].sum())
    evidence = np.flatnonzero(trace['physical_available'][0])
    return dict(role=role, condition=condition, cases=len(rows),
                onset_groups=len({r['onset_group_id'] for r in rows}),
                before5m=sum(r['before5m'] for r in rows), before10m=sum(r['before10m'] for r in rows),
                within180s=sum(r['detected_180s'] for r in rows),
                mean_delay_s=float(np.mean([r['capped_delay_180s'] for r in rows])),
                normal_alarms=alarms, unique_normal_hours=hours, FA_per_hour=alarms / hours,
                normal_physical_epoch_coverage_pct=100 * float(np.mean(trace['physical_available'][0])),
                attack_physical_epoch_coverage_180s_pct=100 * float(np.mean([r['physical_evidence_epoch_fraction_180s'] for r in rows])),
                attacks_without_physical_evidence_180s=sum(r['unsupported_entire_180s'] for r in rows),
                first_normal_physical_evidence_s=(int(t[evidence[0]]) - int(t[0])) / 1e9 if len(evidence) else None)
