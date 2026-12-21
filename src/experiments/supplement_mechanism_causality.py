"""Fixed-design PME checks and real-history causal-prefix checks, TEX-CUP only.

No fitting, attack-label access, alarm-level selection or new detection table.
F5 observation-matrix interventions are not physical spoofing trajectories.
"""
import argparse
import hashlib
import io
import json
import logging
import shutil
import sys
import time
import traceback
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.experiments import computational_cost as audit
from src.independent.io import Reviewed
from src.data.operational_loader import load_rtk, load_imu
from src.data.texcup import write_csv
from src.training.calibrate import load_frozen
from src.evidence import pme, short_physics, mechanism
from src.models import readouts
from src.detection import gsd
from src.imu.factors import causal_prefix, interval_factors
from src.imu.context import motion_context

NAME = 'TEX-CUP PME Mechanism and Causal Validity'
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
AMPLITUDES = (0., .25, .5, 1., 2., 4., 8.)
CUT_FRACTIONS = (.25, .5, .75)
PROTOCOL = dict(activity=NAME, roles=list(ROLES), training_run=False,
    fitted_parameter_changes=False, attack_labels_or_reference_values_used=False,
    geometry_selection='Nine evenly spaced supported normal-window indices per role; no score-based selection',
    templates='First, middle and last declared template plus one equal-weight mixture of the complete bank',
    perturbation='B(a) = B + a G_j K, or B + a mean_j(G_j) K; K=[[0.3,0.2],[0.2,-0.3]]; algebraic observation-matrix intervention',
    amplitudes=list(AMPLITUDES), floor='Unchanged normal-FIT context floor',
    causal_cuts=list(CUT_FRACTIONS), native_IMU_cut_fraction=.5,
    causal_checks=['GNSS future position/quality/support changes', 'Append-only observation prefixes',
                   'Native-IMU future force/gyro/flags changes and recomputed context'],
    causal_comparison='Exact time/support/alarm equality; float64 physical factors atol2e-7 rtol1e-8; evidence/scores atol2e-5 rtol2e-5',
    interpretation='Implementation mechanism and causality checks; no new detection-rate or generalization claim')
LONG_FIELDS = ('long_evidence', 'protected_scale', 'unfloored_scale', 'long_readout',
               'long_score', 'long_guard', 'long_candidate', 'long_ready', 'corroboration')
SHORT_FIELDS = ('score', 'alarm', 'available', 'ranking_score_pre_shared_holdoff',
                'short_readout', 'short_features', 'short_supported', 'short_persistent')
MECHANISM_SHA = '7854479bbce4b512945c54e584355fc3dc66707f18b7afc934a328b280c7a1c2'


def require(ok, message):
    audit.require(ok, message)


def prefix_rows(values, count):
    return {k: v[:count].copy() for k, v in values.items()}


def infer(g, factor, context, model, nets):
    """Only causal monitoring inputs and frozen model constants enter here."""
    t = g['time_ns']
    geometry = pme.add_noise_geometry(pme.make_geometry(t, g['usable'], g['position_scale_m'], context))
    require(bool(geometry), 'This causal prefix has no supported long geometry')
    raw = pme.score_positions(g['position_EN_m'][None], t, geometry, model['scale_floors'])
    runtime, lt = pme.scheduled(raw, geometry, t)
    runtime['time_ns'] = lt
    inputs, long_score = readouts.predict_long(nets['long'], runtime, model['normal_transform'])
    features, supported = short_physics.features(g, factor, context, g['position_EN_m'][None])
    short_score = readouts.predict_short(nets['short'], features, supported)
    result = gsd.run(t, lt, inputs, long_score, short_score, runtime['motion_bin'], model)
    result.update(long_evidence=runtime['heading_first_protected'],
                  protected_scale=runtime['protected_scale'], unfloored_scale=runtime['bank_error_scale'],
                  long_readout=long_score, short_readout=short_score,
                  short_features=features, short_supported=supported)
    return result, geometry


def compare_prefix(reference, candidate, cut_ns):
    records = []
    for clock, keys in (('time_ns', SHORT_FIELDS), ('long_time_ns', LONG_FIELDS)):
        a, b = np.asarray(reference[clock]), np.asarray(candidate[clock])
        ai, bi = np.flatnonzero(a <= cut_ns), np.flatnonzero(b <= cut_ns)
        records += audit.check_arrays({'x': a[ai]}, {'x': b[bi]}, ('x',), atol=0., rtol=0.)
        records[-1]['field'] = clock
        for key in keys:
            rr = audit.check_arrays({'x': reference[key][:, ai]}, {'x': candidate[key][:, bi]},
                                     ('x',), atol=2e-5, rtol=2e-5)[0]
            rr['field'] = key
            records.append(rr)
    return records


def history_hash(g, count):
    h = hashlib.sha256()
    for key in sorted(g):
        a = np.asarray(g[key][:count])
        h.update(key.encode())
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def alter_future_gnss(g, count):
    result = {k: v.copy() for k, v in g.items()}
    n = len(g['time_ns']) - count
    if n:
        age = (g['time_ns'][count:] - g['time_ns'][count - 1]) / 1e9
        result['position_EN_m'][count:] += np.c_[50. + .3 * age, -30. + 5. * np.sin(age / 9.)]
        result['position_scale_m'][count:] *= 3.
        result['usable'][count::7] = False
    require(history_hash(g, count) == history_hash(result, count), 'Future GNSS intervention changed the observed prefix')
    return result


def protected_check(B, w, floor, amplitude, template):
    K = np.array([[.3, .2], [.2, -.3]])
    response = w['G'][template] if template >= 0 else w['G'].mean(axis=0)
    delta = float(amplitude) * response @ K
    r0, before = mechanism.scale_measurement(B, w, floor)
    r1, after = mechanism.scale_measurement(B + delta, w, floor)
    error = r1 - r0
    span_error = delta - w['noise_Q'] @ (w['noise_Q'].T @ delta)
    matrix_tol = 2e-8 * max(1., float(np.max(np.abs(B))), float(np.max(np.abs(delta))))
    # Weyl's inequality plus a roundoff allowance bounds the eigenvalue change.
    err_norm, baseline_norm = float(np.linalg.norm(error, 2)), float(np.linalg.norm(r0, 2))
    eig_roundoff = 64 * np.finfo(float).eps * max(1., baseline_norm**2, float(np.linalg.norm(r1, 2))**2)
    energy_bound = 2 * baseline_norm * err_norm + err_norm**2 + eig_roundoff
    scale_bound = float(np.sqrt(energy_bound / w['noise_divisor']))
    row = dict(amplitude=float(amplitude), template=int(template),
               template_kind='single_declared_pattern' if template >= 0 else 'equal_weight_complete_bank_mixture',
               motion_bin=int(w['motion_bin']),
               measurement_rows=int(w['normal_rows']), protected_design_rank=int(w['noise_rank']),
               residual_divisor=int(w['noise_divisor']),
               projected_matrix_max_change=float(np.max(np.abs(error))),
               span_projection_residual_norm=float(np.linalg.norm(span_error)),
               matrix_tolerance=matrix_tol, J_perp_absolute_change=abs(after['J_perp'] - before['J_perp']),
               eigenvalue_change_bound=energy_bound,
               unfloored_scale_absolute_change=abs(after['unfloored_protected_scale'] - before['unfloored_protected_scale']),
               final_scale_absolute_change=abs(after['final_scale'] - before['final_scale']),
               scale_change_bound=scale_bound, fixed_design_hash=mechanism.design_hash(w),
               floor_active=bool(before['unfloored_protected_scale'] < floor))
    row.update({key + '_before': value for key, value in before.items()})
    row.update({key + '_after': value for key, value in after.items()})
    row['passed'] = bool(row['projected_matrix_max_change'] <= matrix_tol and
                         np.max(np.abs(span_error)) <= matrix_tol and
                         row['J_perp_absolute_change'] <= energy_bound and
                         row['unfloored_scale_absolute_change'] <= scale_bound and
                         row['final_scale_absolute_change'] <= scale_bound)
    return row


def mechanism_rows(g, geometry, model, role, out):
    indices = np.unique(np.linspace(0, len(geometry) - 1, min(9, len(geometry))).astype(int))
    rows, windows = [], []
    for index in indices:
        w = geometry[index]
        B = pme.position_matrix(g['position_EN_m'], g['time_ns'], w)[0]
        floor = float(model['scale_floors']['by_motion_bin'][w['motion_bin']])
        digest = mechanism.design_hash(w)
        relative = 'matrices/' + role + '/window_%04d.npz' % index
        p = out / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, B=B, normal_basis=w['Q0'], protected_basis=w['noise_Q'],
                            drift_bank=w['G'], nuisance_design=w['design'][0, :, :2],
                            floor=np.array(floor), divisor=np.array(w['noise_divisor']),
                            weights=w['weights'], directions=w['directions'], indices=w['indices'],
                            K=np.array([[.3, .2], [.2, -.3]]))
        windows.append(dict(role=role, geometry_index=int(index), output_time_ns=int(g['time_ns'][w['k']]),
                            fixed_design_hash=digest, matrix_file=relative, matrix_sha256=audit.sha(p)))
        for template in sorted({-1, 0, len(w['G']) // 2, len(w['G']) - 1}):
            for strength in AMPLITUDES:
                row = protected_check(B, w, floor, strength, template)
                row.update(role=role, geometry_index=int(index), output_time_ns=int(g['time_ns'][w['k']]),
                           matrix_file=relative, fixed_design_unchanged=mechanism.design_hash(w) == digest)
                row['passed'] = row['passed'] and row['fixed_design_unchanged']
                rows.append(row)
    return rows, windows


def native_prefix(imu, times, first, stop, startup, force, forest, log):
    prefix = causal_prefix(imu['time_ns'], imu['force_mps2'], imu['gyro_radps'], imu['row_flags'],
                            times, first, stop, np.asarray(startup['effective_gyro_zero_native_radps']),
                            hold_s=.02, log=lambda text: log('%s', text))
    factor = interval_factors(prefix, force['CALIBRATED_FACTOR'], 1.)
    return factor, motion_context(factor, forest)


def native_causality(root, foundation, role, g, factor, context, out, log):
    day, rid = role['source_day'], role['role_id']
    path, binding = audit.raw_file(root, foundation, 'common/IMU/' + day + '/IMU_native.npz')
    startup_path, startup_binding = audit.raw_file(root, foundation, 'common/startup/' + day + '/limited_calibration.json')
    imu, startup = load_imu(path), audit.read_json(startup_path)
    force = foundation.json('foundation/frozen_models/imu_force_model.json')
    forest = foundation.arrays('foundation/frozen_models/imu_context_model.npz')
    first = int(np.searchsorted(imu['time_ns'], g['time_ns'][0], side='right') - 1)
    stop = int(np.searchsorted(imu['time_ns'], g['time_ns'][-1], side='right'))
    require(first >= 0 and imu['time_ns'][first] >= int(role['requested_start_ns']), 'Native role boundary differs')
    require(int(startup['available_time_ns']) <= int(g['time_ns'][0]), 'Startup calibration is unavailable at role start')
    count = int(np.floor((len(g['time_ns']) - 1) * .5)) + 1
    times = g['time_ns'][:count]
    log('%s: native-IMU prefix control and future-only intervention.', role['role'])
    f0, c0 = native_prefix(imu, times, first, stop, startup, force, forest, log)
    changed = {k: v.copy() for k, v in imu.items()}
    future = (imu['time_ns'] > times[-1]) & (imu['time_ns'] <= g['time_ns'][-1])
    changed['force_mps2'][future] += np.array([.4, -.2, .3])
    changed['gyro_radps'][future] += np.array([.02, -.015, .01])
    positions = np.flatnonzero(future)[::11]
    changed['row_flags'][positions] |= 1
    observed_stop = int(np.searchsorted(imu['time_ns'], times[-1], side='right'))
    prefix_identical = history_hash(imu, observed_stop) == history_hash(changed, observed_stop)
    require(prefix_identical, 'Future IMU intervention changed an observed sensor sample')
    f1, c1 = native_prefix(changed, times, first, stop, startup, force, forest, log)
    records = []
    for test, a, b in (('Recomputed factors versus accepted prefix', f0, prefix_rows(factor, count)),
                        ('Recomputed context versus accepted prefix', c0, prefix_rows(context, count)),
                        ('Future IMU change: factors', f1, f0), ('Future IMU change: context', c1, c0)):
        records.extend(dict(test=test, **r) for r in audit.check_arrays(a, b, tuple(b)))
    for r in records:
        r.update(role=role['role'], cut_time_ns=int(times[-1]), changed_future_native_samples=int(future.sum()))
    audit.write_json(out / 'audit' / (rid + '__NATIVE_INPUTS.json'), dict(native=binding, startup=startup_binding,
                      cut_time_ns=int(times[-1]), future_force_change_mps2=[.4, -.2, .3],
                      future_gyro_change_radps=[.02, -.015, .01], future_invalid_flag_stride=11,
                      past_sensor_rows_unchanged=prefix_identical, full_future_array_retained_for_the_check=True))
    return records


def figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    colors = {'ordinary_scale_after': '#C45A00', 'unfloored_protected_scale_after': '#1261A0',
              'final_scale_after': '#168575'}
    labels = {'ordinary_scale_after': 'Ordinary residual scale',
              'unfloored_protected_scale_after': 'Unfloored protected scale', 'final_scale_after': 'Final protected scale'}
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65), sharex=True)
    for column, (role, name) in enumerate(zip(ROLES, ('9 May', '12 May'))):
        quantiles = {}
        for key in labels:
            values = [[r[key] / r['scale_floor_after'] for r in rows if r['role'] == role and r['amplitude'] == amplitude] for amplitude in AMPLITUDES]
            quantiles[key] = np.array([np.quantile(v, [.25, .5, .75]) for v in values])
        for row, keys in enumerate((('ordinary_scale_after', 'final_scale_after'),
                                    ('unfloored_protected_scale_after', 'final_scale_after'))):
            ax = axes[row, column]
            for key in keys:
                q = quantiles[key]
                ax.plot(AMPLITUDES, q[:, 1], label=labels[key], color=colors[key], lw=1.8,
                        ls='--' if key == 'final_scale_after' else '-', marker='o', ms=3)
                if key != 'final_scale_after':
                    ax.fill_between(AMPLITUDES, q[:, 0], q[:, 2], color=colors[key], alpha=.12)
            if row:
                ax.axhline(1., color='.35', lw=1., ls=':', label='Fixed scale floor')
                top = max(1.15, float(quantiles['unfloored_protected_scale_after'][:, 2].max()) * 1.15,
                          float(quantiles['final_scale_after'][:, 1].max()) * 1.15)
                ax.set_ylim(0., top)
                ax.set_xlabel('Declared-span perturbation multiplier', fontsize=8)
            else:
                ax.set_ylim(bottom=0.)
            letter = ('a', 'b', 'c', 'd')[2 * row + column]
            title = 'ordinary and protected' if not row else 'protected-scale detail'
            ax.set_title('(%s) %s: %s' % (letter, name, title), fontsize=8.5)
            ax.grid(axis='y', color='.9', lw=.6)
    for ax in axes[:, 0]:
        ax.set_ylabel('Scale / fixed normal-FIT floor', fontsize=8)
    entries = {}
    for ax in axes.flat:
        handles, names = ax.get_legend_handles_labels()
        entries.update(zip(names, handles))
    order = [labels[k] for k in ('ordinary_scale_after', 'unfloored_protected_scale_after', 'final_scale_after')] + ['Fixed scale floor']
    fig.legend([entries[k] for k in order], order, loc='lower center', ncol=2, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.09, right=.99, top=.94, bottom=.18, wspace=.28, hspace=.4)
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(folder / ('S1_PME_FIXED_DESIGN_MECHANISM.' + suffix), dpi=240)
    plt.close(fig)


def tables(rows, checks, out):
    summary = []
    for role in ROLES:
        rr = [r for r in rows if r['role'] == role]
        cc = [r for r in checks if r['role'] == role]
        summary.append(dict(role=role, windows=len({r['geometry_index'] for r in rr}),
                            interventions=len(rr), mechanism_passed=all(r['passed'] for r in rr),
                            max_projected_matrix_change=max(r['projected_matrix_max_change'] for r in rr),
                            max_unfloored_scale_change=max(r['unfloored_scale_absolute_change'] for r in rr),
                            max_final_scale_change=max(r['final_scale_absolute_change'] for r in rr),
                            floor_active_windows=len({r['geometry_index'] for r in rr if r['floor_active']}),
                            causal_field_checks=len(cc), causal_passed=all(r['passed'] for r in cc)))
    audit.write_csv(out / 'results/SUPPLEMENTARY_CHECK_SUMMARY.csv', summary)
    text = ['| Recording | Windows | Interventions | Max unfloored-scale change | Causal checks | Passed |',
            '|---|---:|---:|---:|---:|---|']
    for r, name in zip(summary, ('9 May validation', '12 May inspected cross-day')):
        text.append('| %s | %d | %d | %.3g | %d | %s |' % (name, r['windows'], r['interventions'],
                    r['max_unfloored_scale_change'], r['causal_field_checks'], 'Yes' if r['causal_passed'] and r['mechanism_passed'] else 'No'))
    (out / 'results/SUPPLEMENTARY_CHECK_SUMMARY.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    return summary


def main(root, arguments=None):
    parser = argparse.ArgumentParser(description=NAME)
    parser.parse_args(arguments)
    root = Path(root).resolve()
    run_id = 'TEX-CUP_PME_MECHANISM_AND_CAUSAL_VALIDITY_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = root / 'outputs' / run_id
    (out / 'audit').mkdir(parents=True, exist_ok=False)
    (out / 'results').mkdir()
    log = logging.getLogger(run_id)
    log.setLevel(logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run_log.txt', encoding='utf-8')]
    for handler in handlers:
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        log.addHandler(handler)
    record = dict(run_id=run_id, activity=NAME, status='RUNNING', exit_code=1,
                  fitting_run=False, attack_detection_metrics_computed=False,
                  started_utc=datetime.now(timezone.utc).isoformat())
    code = 1
    try:
        log.info('%s: fixed models, no attack scoring, no fitting.', NAME)
        # Save the complete test design before reading any monitoring outcomes.
        audit.write_json(out / 'protocol/REGISTERED_CHECKS.json', PROTOCOL)
        audit.write_json(out / 'audit/ENVIRONMENT.json', audit.environment())
        own = {k: v for k, v in audit.CORE_HASHES.items() if not k.startswith('src/independent/')}
        own['src/evidence/mechanism.py'] = MECHANISM_SHA
        for path, expected in own.items():
            require(audit.sha(root / path) == expected, 'Reviewed method module changed: ' + path)
        audit.write_json(out / 'audit/METHOD_SOURCE_IDENTITY.json', own)
        foundation = Reviewed(root, audit.FOUNDATION, log.info)
        model, nets = load_frozen(root, audit.PAYLOAD)
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_supplement_mechanism_causality')
        stream = io.StringIO()
        tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        (out / 'audit/VERIFICATION_TESTS.txt').write_text(stream.getvalue(), encoding='utf-8')
        require(tests.wasSuccessful(), 'Supplementary verification tests failed')
        all_rows, all_windows, all_checks = [], [], []
        for role in foundation.csv('foundation/role_support.csv'):
            if role['role'] not in ROLES:
                continue
            rid = role['role_id']
            g = load_rtk(foundation.file('foundation/operational/RTK/normal/' + rid + '.npz'))
            factor = foundation.arrays('foundation/factors/' + rid + '__1s.npz')
            context = foundation.arrays('foundation/context/' + rid + '.npz')
            baseline, geometry = infer(g, factor, context, model, nets)
            # The first expected output read follows the monitoring computation.
            normal_checks = audit.check_trace(baseline, audit.arrays(root / 'models/frozen_reference/expected' / (rid + '.npz')))
            all_checks.extend(dict(role=role['role'], test='Accepted normal replay', cut_time_ns=int(g['time_ns'][-1]), **r) for r in normal_checks)
            rows, windows = mechanism_rows(g, geometry, model, role['role'], out)
            all_rows.extend(rows)
            all_windows.extend(windows)
            log.info('%s: %d fixed-design interventions; protected scales checked before floor and after floor.', role['role'], len(rows))
            for fraction in CUT_FRACTIONS:
                count = int(np.floor((len(g['time_ns']) - 1) * fraction)) + 1
                cut = int(g['time_ns'][count - 1])
                changed, _ = infer(alter_future_gnss(g, count), factor, context, model, nets)
                prefix, _ = infer(prefix_rows(g, count), prefix_rows(factor, count), prefix_rows(context, count), model, nets)
                for test, candidate in (('Future GNSS change', changed), ('Append-only prefix', prefix)):
                    cc = compare_prefix(baseline, candidate, cut)
                    all_checks.extend(dict(role=role['role'], test=test, cut_time_ns=cut, **r) for r in cc)
                    log.info('%s | %s at %.0f%% history: %d/%d fields passed.', role['role'], test, 100 * fraction, sum(r['passed'] for r in cc), len(cc))
            all_checks.extend(native_causality(root, foundation, role, g, factor, context, out, log.info))
            write_csv(out / 'results/F5_DECLARED_SPAN_INTERVENTIONS.csv', all_rows)
            write_csv(out / 'results/CAUSAL_PREFIX_CHECKS.csv', all_checks)
            write_csv(out / 'audit/FIXED_WINDOW_MANIFEST.csv', all_windows)
        audit.write_json(out / 'audit/USED_FOUNDATION_ARTIFACTS.json', foundation.record)
        summary = tables(all_rows, all_checks, out)
        figure(all_rows, out)
        passed = all(r['mechanism_passed'] and r['causal_passed'] for r in summary)
        record.update(status='COMPLETED_REQUIRES_REVIEW' if passed else 'INCOMPLETE_CHECKS_REQUIRES_REVIEW',
                      exit_code=0 if passed else 1, passed=passed, verification_tests=tests.testsRun,
                      fixed_design_interventions=len(all_rows), causal_field_checks=len(all_checks))
        code = 0 if passed else 1
        (out / 'REPORT.md').write_text(
            '# PME mechanism and causal validity\n\n'
            'This study checks the implementation mechanism and causal use of observations. '
            'It does not add another attack-detection performance table. All prescribed windows, '
            'templates, strengths and checks are retained.\n\n'
            'F5 holds the full augmented normal/drift design, heading domain, receiver weights, '
            'context, divisor and floor fixed. B+a G_j K is a declared-span matrix intervention, '
            'not a claim that every physically injected spoofing profile lies in this space. '
            'The figure shows medians over the declared window/template pairs; shading is '
            'the interquartile range of ordinary/unfloored scales, not a confidence interval. Every scale '
            'is divided by its fixed normal-FIT context floor. The unfloored scale is checked '
            'separately, so a fixed floor cannot conceal a change. Exact response matrices '
            'are retained in matrices/ for independent inspection.\n\n'
            'Causal checks compare emitted alarms, support, long/short evidence and readouts '
            'before three prespecified cuts. Future GNSS positions, quality and support are '
            'changed together; append-only prefixes are replayed. Native force/gyro/flags are '
            'changed strictly after the middle cut while the complete future arrays remain '
            'present; native factors and IMU-only context are recomputed. Frozen calibration '
            'is retained. Expected normal arrays enter only the post-inference regression. '
            'No reference trajectory, attack label or true onset is a monitoring input.\n\n'
            'Passing finite interventions supports these tested properties; it is not a proof '
            'of all possible executions, immunity to out-of-bank drift, a detection guarantee '
            'or new independent driving evidence.\n', encoding='utf-8')
        log.info('Fixed-design mechanism and causal checks: %s.', 'PASSED' if passed else 'REQUIRES REVIEW')
    except Exception:
        record.update(status='FAILED_REQUIRES_REVIEW', error=traceback.format_exc())
        log.exception('%s could not complete.', NAME)
    finally:
        record['ended_utc'] = datetime.now(timezone.utc).isoformat()
        audit.write_json(out / 'run_manifest.json', record)
        # Snapshot only the patch and directly used numerical modules.
        for name in ('main.py', 'src/experiments/supplement_mechanism_causality.py',
                     'src/experiments/computational_cost.py',
                     'tests/test_supplement_mechanism_causality.py'):
            p = out / 'code_snapshot' / name
            p.parent.mkdir(parents=True, exist_ok=True)
            if (root / name).is_file():
                shutil.copyfile(root / name, p)
            else:
                log.warning('Snapshot source missing: %s', name)
        log.info('Run status: %s. Results: %s', record['status'], out)
        for handler in handlers:
            handler.flush()
            handler.close()
            log.removeHandler(handler)
        archive = audit.package(out)
        print('REVIEW ZIP VERIFIED: ' + str(archive), flush=True)
    return code
