"""Fit normal references and select baseline settings using 9 May only."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from baselines import (velocity_innovations, fit_whitener, whiten,
                       fit_cusum_guard, cusum_trace, fit_ptc, ptc_trace)


def selection_key(summary, identifier):
    return (-summary['before5m'], -summary['before10m'], -summary['within180s'],
            summary['capped_delay_s'], identifier)


def select_models(reference, protocol, out):
    # Imports are from the frozen reference bundle, which has already been
    # placed first on sys.path by the command-line runner.
    from experiment import load, js
    from visual_odometry import align_visual_to_gnss
    from benchmark import cases_and_positions, metrics
    import pandas as pd
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    reference = Path(reference)
    inputs = reference/'assets/inputs'
    original_protocol = json.loads((reference/'assets/PROTOCOL.json').read_text())
    g = load(inputs/'FIT_gnss.npz')
    camera = align_visual_to_gnss(load(reference/'assets/visual/FIT_VISUAL_MOTION.npz'), g['time_ns'])
    np.savez_compressed(out/'FIT_ALIGNED_VISUAL.npz', **camera)
    cases, positions = cases_and_positions(g, original_protocol)
    js(out/'FIT_ATTACK_CASES.json', cases)
    selected = {}; rows = []
    for h in protocol['cusum']['alignment_past_intervals']:
        rep = velocity_innovations(g, camera, positions, h)
        norm = fit_whitener(rep['residual'][0], rep['available'][0])
        single = dict(time_ns=rep['time_ns'], residual=rep['residual'][:1],
                      available=rep['available'][:1], measurement_ns=rep['measurement_ns'])
        normal = whiten(single, norm)
        for shift in protocol['cusum']['mean_shifts']:
            for r in protocol['cusum']['confirmations']:
                identifier = 'CUSUM_H%02d_M%g_R%d' % (h, shift, r)
                guard = fit_cusum_guard(normal, shift, r)
                model = dict(horizon=h, mean_shift=shift, confirmation=r,
                             normalization=norm, guard=guard)
                trace = cusum_trace(g, camera, positions, model, representation=rep)
                total, _ = metrics(trace, cases, g['time_ns'][0], g['time_ns'][-1])
                if total['normal_alarms'] != 0:
                    raise AssertionError('CUSUM normal calibration changed')
                row = dict(method='CUSUM', candidate=identifier, **total)
                rows.append(row)
                key = selection_key(total, identifier)
                if 'CUSUM' not in selected or key < selected['CUSUM']['selection_key']:
                    selected['CUSUM'] = dict(candidate=identifier, model=model,
                                             FIT_metrics=total, selection_key=key)
        print('9 May CUSUM selection: completed horizon %d (%d candidates)' % (h, len(rows)), flush=True)
    for h in protocol['ptc']['alignment_accepted_rows']:
        for w in protocol['ptc']['cumulative_rows']:
            identifier = 'PTC_H%02d_W%02d' % (h, w)
            model = fit_ptc(g, camera, h, w)
            trace = ptc_trace(g, camera, positions, model)
            total, _ = metrics(trace, cases, g['time_ns'][0], g['time_ns'][-1])
            if total['normal_alarms'] != 0:
                raise AssertionError('PTC normal calibration changed')
            rows.append(dict(method='PTC', candidate=identifier, **total))
            key = selection_key(total, identifier)
            if 'PTC' not in selected or key < selected['PTC']['selection_key']:
                selected['PTC'] = dict(candidate=identifier, model=model,
                                       FIT_metrics=total, selection_key=key)
        print('9 May PTC selection: completed alignment history %d' % h, flush=True)
    # A declared, fixed data role: no CHECK data are loaded in this function.
    selected['fitting_scope'] = dict(recording='2019May09',
        start_ns=int(g['time_ns'][0]), end_ns=int(g['time_ns'][-1]),
        normal_exposure_s=(int(g['time_ns'][-1])-int(g['time_ns'][0]))/1e9,
        supported_native_visual_observations=int(camera['supported'].sum()),
        zero_normal_alarms_required=True,
        calibration_data='Original normal FIT history, counted once',
        setting_selection_data='All 384 FIT synthetic attacks and FIT normal history',
        reference_or_IMU_used=False, CHECK_performance_used=False,
        normal_alarm_guarantee='Observed FIT history only; not a bound on future FA/h')
    js(out/'BASELINE_MODELS.json', selected)
    pd.DataFrame(rows).to_csv(out/'FIT_SELECTION_GRID.csv', index=False)
    for kind, function in [('CUSUM', cusum_trace), ('PTC', ptc_trace)]:
        trace = function(g, camera, positions, selected[kind]['model'])
        total, cases_rows = metrics(trace, cases, g['time_ns'][0], g['time_ns'][-1])
        np.savez_compressed(out/(kind+'_FIT_DECISIONS.npz'), **trace)
        js(out/(kind+'_FIT_CASE_METRICS.json'), cases_rows)
        print('Selected from 9 May only:', selected[kind]['candidate'],
              total['before5m'], total['before10m'], total['within180s'],
              'normal alarms', total['normal_alarms'], flush=True)
    return selected
