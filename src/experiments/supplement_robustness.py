"""Frozen TEX-CUP robustness study; coordinator labels never enter infer_batch."""
import argparse
import io
import json
import logging
import os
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
from src.experiments import robustness_protocol as protocol
from src.experiments.supplement_mechanism_causality import native_prefix
from src.independent.io import Reviewed
from src.data.operational_loader import load_rtk, load_imu
from src.data.texcup import write_csv
from src.training.calibrate import load_frozen
from src.evidence import pme, short_physics
from src.models import readouts
from src.detection import gsd

NAME = 'TEX-CUP Robustness and Operational Evidence'
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
ACCEPTED_A = dict(run_id='TEX-CUP_PME_MECHANISM_AND_CAUSAL_VALIDITY_20261204T231317125359Z_0afdda',
                  manifest_sha256='98af064bedaefe02b16e59c5d6cdf586a6b68ecc8c4ed4d1dfd65216c700667b',
                  package_manifest_sha256='39e9ae13216d316b6c721189ea9cb71e701cc793d772439041d5e76012ffcea2')
UNSEEN_SHA = 'c67933ca5e873075e8fb42ff3b8edc5ffd3842c6682379a7ad5e6dda5375561a'
EXPECTED = {'DEVELOPMENT_VALIDATION': (154, 269, 345, 0),
            'INSPECTED_CROSS_DAY_CHECK': (169, 236, 321, 0)}


def npz_write(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + '_' + uuid.uuid4().hex + '.writing.npz')
    try:
        np.savez_compressed(temp, **values)
        for attempt in range(7):
            try:
                os.replace(str(temp), str(path))
                return
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(.05 * (attempt + 1))
    finally:
        if temp.exists():
            temp.unlink()


class Cache:
    """Content-bound computation cache; inference outputs, never model fitting."""
    def __init__(self, root, identity):
        self.folder = Path(root) / 'outputs/_cache/TEXCUP_ROBUSTNESS_V1' / identity
        self.used = []

    def get(self, name):
        path, meta = self.folder / (name + '.npz'), self.folder / (name + '.json')
        if not meta.exists():
            return None
        record = audit.read_json(meta)
        protocol.require(record['name'] == name and path.is_file() and audit.sha(path) == record['sha256'], 'Computation cache identity differs: ' + name)
        self.used.append(dict(name=name, path=str(path), sha256=record['sha256'], reused=True))
        return audit.arrays(path)

    def put(self, name, values):
        path = self.folder / (name + '.npz')
        npz_write(path, values)
        record = dict(name=name, sha256=audit.sha(path), bytes=path.stat().st_size)
        audit.write_json(self.folder / (name + '.json'), record)
        self.used.append(dict(name=name, path=str(path), sha256=record['sha256'], reused=False))


def infer_batch(g, factor, context, geometry, positions, model, nets):
    """Monitoring function: no case IDs, onset, labels, deadlines or clean pair."""
    protocol.require(set(g) == {'time_ns', 'usable', 'position_scale_m', 'receiver_mode'},
                     'Monitoring receiver context must contain timing/quality only; positions enter solely through the actual stream argument')
    t, b = g['time_ns'], len(positions)
    if geometry:
        raw = pme.score_positions(positions, t, geometry, model['scale_floors'])
        runtime, lt = pme.scheduled(raw, geometry, t)
    else:
        lt = t[::pme.MOTION_CONFIG['output_stride']]
        keys = ('heading_first_protected', 'motion_bin', 'plugin_persistent_rate_E_mps',
                'plugin_persistent_rate_N_mps', 'persistent_gain_min_eigenvalue', 'remaining_rms',
                'protected_scale', 'bank_error_scale')
        runtime = {k: np.full((b, len(lt)), np.nan) for k in keys}
        runtime['available'] = np.zeros((b, len(lt)), bool)
    runtime['time_ns'] = lt
    inputs, long_score = readouts.predict_long(nets['long'], runtime, model['normal_transform'])
    features, short_supported = short_physics.features(g, factor, context, positions)
    short_score = readouts.predict_short(nets['short'], features, short_supported)
    result = gsd.run(t, lt, inputs, long_score, short_score, runtime['motion_bin'], model)
    physical = short_supported.copy()
    physical[:, np.searchsorted(t, lt)] |= runtime['available']
    result.update(physical_available=physical, short_supported=short_supported,
                  long_evidence=runtime['heading_first_protected'], long_readout=long_score,
                  short_readout=short_score, protected_scale=runtime['protected_scale'])
    return result


def geometry_for(g, context):
    return pme.add_noise_geometry(pme.make_geometry(g['time_ns'], g['usable'], g['position_scale_m'], context))


def receiver_context(g):
    return {k: g[k] for k in ('time_ns', 'usable', 'position_scale_m', 'receiver_mode')}


def full_inference(g, factor, context, cases, recipe, model, nets, batch_size, cache, task, log):
    geometry = geometry_for(g, context)
    # The normal stream is always evaluated once, not once per attack case.
    ids = [None] + list(cases)
    parts = []
    for start in range(0, len(ids), batch_size):
        group = ids[start:start + batch_size]
        label = task + '__batch_%04d' % start
        part = cache.get(label)
        expected_ids = np.asarray([c['case_id'] if c is not None else 'NORMAL' for c in group])
        if part is None:
            normal = group[0] is None
            position = protocol.positions(g, group[1:] if normal else group, recipe, normal)
            result = infer_batch(receiver_context(g), factor, context, geometry, position, model, nets)
            part = {k: result[k] for k in ('time_ns', 'score', 'alarm', 'available', 'physical_available')}
            part['stream_ids'] = expected_ids
            cache.put(label, part)
            mode = 'computed'
        else:
            mode = 'cache reused'
        protocol.require(np.array_equal(part['time_ns'], g['time_ns']) and np.array_equal(part['stream_ids'], expected_ids), 'Cached stream clock/order differs')
        parts.append(part)
        log('%s: %d/%d complete histories (%s).', task, start + len(group), len(ids), mode)
    result = {k: np.concatenate([part[k] for part in parts], axis=0)
              for k in ('score', 'alarm', 'available', 'physical_available')}
    result.update(time_ns=g['time_ns'], stream_ids=np.concatenate([part['stream_ids'] for part in parts]))
    return result


def nominal_regression(root, rid, actual, log):
    # Archived outputs are read only after complete nominal inference.
    expected = audit.arrays(Path(root) / 'models/frozen_reference/expected' / (rid + '.npz'))
    lookup = {str(cid): i for i, cid in enumerate(expected['stream_ids'])}
    records = []
    for i, cid in enumerate(actual['stream_ids']):
        j = 0 if i == 0 else lookup[str(cid)]
        for key in ('score', 'alarm', 'available'):
            rr = audit.check_arrays({key: actual[key][i]}, {key: expected[key][j]}, (key,), atol=2e-5, rtol=2e-5)
            records.extend(dict(stream_id=str(cid), **r) for r in rr)
    protocol.require(np.array_equal(expected['time_ns'], actual['time_ns']), 'Nominal regression clock differs')
    failures = [r for r in records if not r['passed']]
    log('%s: nominal frozen regression %d/%d fields passed.', rid, len(records) - len(failures), len(records))
    return records


def sensor_context(root, foundation, role, g, condition, sigma, cache, log):
    name = role['role'] + '__' + condition['name'] + '__native_context'
    found = cache.get(name)
    if found is not None:
        factor = {k[2:]: v for k, v in found.items() if k.startswith('f_')}
        context = {k[2:]: v for k, v in found.items() if k.startswith('c_')}
        log('%s: reused verified native factors/context.', name)
        return factor, context
    day = role['source_day']
    p, _ = audit.raw_file(root, foundation, 'common/IMU/' + day + '/IMU_native.npz')
    startup_path, _ = audit.raw_file(root, foundation, 'common/startup/' + day + '/limited_calibration.json')
    imu, startup = load_imu(p), audit.read_json(startup_path)
    changed, description = protocol.stress(imu, g, condition, sigma)
    first = int(np.searchsorted(imu['time_ns'], g['time_ns'][0], side='right') - 1)
    stop = int(np.searchsorted(imu['time_ns'], g['time_ns'][-1], side='right'))
    protocol.require(first >= 0 and imu['time_ns'][first] >= int(role['requested_start_ns']), 'Native role boundary differs')
    protocol.require(int(startup['available_time_ns']) <= int(g['time_ns'][0]), 'Calibration is not available at role start')
    force = foundation.json('foundation/frozen_models/imu_force_model.json')
    forest = foundation.arrays('foundation/frozen_models/imu_context_model.npz')
    log('%s: native integration; no calibration refit.', name)
    factor, context = native_prefix(changed, g['time_ns'], first, stop, startup, force, forest, log)
    cache.put(name, dict(**{'f_' + k: v for k, v in factor.items()}, **{'c_' + k: v for k, v in context.items()}))
    return factor, context


def pick_traces(nominal_rows, datasets):
    cross = next(d for d in datasets if d['role']['role'] == ROLES[1])
    selected = []
    for kind, rate in (('TIMELY_WEAK', .05), ('TIMELY_FAST', .5)):
        candidates = [r for r in nominal_rows if r['role'] == ROLES[1] and r['family'] == 'SMOOTH_RAMP'
                      and float(r['nominal_plateau_rate_mps']) == rate and r['before5m']]
        candidates.sort(key=lambda r: (r['full_followup_delay_s'], r['case_id']))
        protocol.require(bool(candidates), 'No nominal timely example for the declared trace rule')
        chosen = candidates[(len(candidates) - 1) // 2]
        selected.append(dict(kind=kind, role=ROLES[1], case_id=chosen['case_id'],
                             eligible_population=len(candidates), selected_delay_s=chosen['full_followup_delay_s'],
                             rule='Median detected delay among smooth-ramp cases at this rate detected strictly before 5 m; conditional illustrative example'))
    failures = sorted([r for r in nominal_rows if r['role'] == ROLES[1] and r['family'] == 'SMOOTH_RAMP'
                       and float(r['nominal_plateau_rate_mps']) == .05 and not r['detected_180s']], key=lambda r: r['case_id'])
    protocol.require(bool(failures), 'No missed weak example for the declared rule; report this absence instead of changing the rule')
    selected.append(dict(kind='MISSED_WEAK', role=ROLES[1], case_id=failures[0]['case_id'],
                         eligible_population=len(failures),
                         rule='Lexicographically first smooth-ramp 0.05 m/s case not detected within 180 s'))
    normal = next(d for d in datasets if d['role']['role'] == ROLES[0])
    R = normal['factor']['delta_R']
    angle = np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2., -1., 1.))
    value = angle / np.maximum(normal['factor']['actual_duration_s'], 1e-8)
    t = normal['g']['time_ns']
    eligible = normal['factor']['available'] & normal['context']['ready'] & np.isfinite(value)
    eligible &= (t - t[0] >= 120e9) & (t[-1] - t >= 180e9)
    protocol.require(eligible.any(), 'No supported normal maneuver with the declared trace history')
    value[~eligible] = -np.inf
    center = int(normal['g']['time_ns'][int(np.argmax(value))])
    selected.append(dict(kind='NORMAL_MANEUVER', role=ROLES[0], case_id='NORMAL', center_ns=center,
                         rule='Earliest maximum supported IMU relative-rotation-rate proxy with ready IMU context, 120 s prior history and 180 s follow-up on the unique normal validation history'))
    return selected


def make_traces(selected, datasets, recipe, model, nets, out):
    for selection in selected:
        d = next(d for d in datasets if d['role']['role'] == selection['role'])
        case = next((c for c in d['cases'] if c['case_id'] == selection['case_id']), None)
        if case is None:
            pos = d['g']['position_EN_m'][None]
            center = selection['center_ns']
        else:
            pos = protocol.positions(d['g'], [case], recipe)
            center = int(case['protocol_onset_ns'])
        result = infer_batch(receiver_context(d['g']), d['factor'], d['context'], geometry_for(d['g'], d['context']), pos, model, nets)
        reference_index = 0 if case is None else 1 + next(i for i, c in enumerate(d['cases']) if c['case_id'] == case['case_id'])
        for key in ('score', 'alarm', 'available'):
            checked = audit.check_arrays({key: result[key][0]}, {key: d['nominal_trace'][key][reference_index]}, (key,), atol=2e-5, rtol=2e-5)
            protocol.require(checked[0]['passed'], 'Selected example differs from the complete nominal stream: ' + key)
        t = d['g']['time_ns']
        displacement = np.zeros(len(t)) if case is None else protocol.distance((t - center) / 1e9, case['family'], float(case['nominal_plateau_rate_mps']), protocol.case_recipe(case, recipe))
        R = d['factor']['delta_R']
        turn = np.rad2deg(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2., -1., 1.))) / np.maximum(d['factor']['actual_duration_s'], 1e-8)
        turn[~d['factor']['available']] = np.nan
        result.update(added_displacement_m=displacement, IMU_rotation_rate_proxy_degps=turn,
                      center_ns=np.array(center), case_id=np.array(selection['case_id']), kind=np.array(selection['kind']))
        npz_write(out / 'traces' / (selection['kind'] + '.npz'), result)


def write_tables(rows, path):
    write_csv(path.with_suffix('.csv'), rows)
    text = ['| Recording | Condition | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Mean delay (s) | Normal physical evidence (%) |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        role = '9 May validation' if r['role'] == ROLES[0] else '12 May inspected cross-day'
        text.append('| %s | %s | %d/%d | %d/%d | %d/%d | %d | %.3f | %.2f | %.2f |' % (
            role, r['condition'], r['before5m'], r['cases'], r['before10m'], r['cases'], r['within180s'], r['cases'],
            r['normal_alarms'], r['FA_per_hour'], r['mean_delay_s'], r['normal_physical_epoch_coverage_pct']))
    text.append('\nMean delay assigns 180 s to misses/late detections. Displacement counts use complete follow-up. Physical evidence coverage is supported GNSS epochs, not operating-time coverage. Normal histories are unique within a role/condition; repeated rows across alternative conditions do not add independent normal exposure.\n')
    path.with_suffix('.md').write_text('\n'.join(text), encoding='utf-8')


def main(root, arguments=None):
    parser = argparse.ArgumentParser(description=NAME)
    parser.add_argument('--batch-size', type=int, default=24, choices=range(1, 65))
    args = parser.parse_args(arguments)
    root = Path(root).resolve()
    run_id = 'TEX-CUP_ROBUSTNESS_AND_OPERATIONAL_EVIDENCE_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = root / 'outputs' / run_id
    (out / 'audit').mkdir(parents=True, exist_ok=False)
    (out / 'results').mkdir()
    logger = logging.getLogger(run_id)
    logger.setLevel(logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run_log.txt', encoding='utf-8')]
    for h in handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logger.addHandler(h)
    log = logger.info
    record = dict(run_id=run_id, activity=NAME, started_utc=datetime.now(timezone.utc).isoformat(), status='RUNNING',
                  exit_code=1, fitting_run=False, monitoring_thresholds_changed=False, detector_inputs_include_onset_or_labels=False)
    code = 1
    try:
        log('%s: five sensor conditions plus registered unseen settings; CPU NumPy, no training.', NAME)
        parent_a = Reviewed(root, ACCEPTED_A, log)
        protocol.require(parent_a.run['passed'] and parent_a.run['exit_code'] == 0, 'Accepted mechanism/causality activity did not pass')
        audit.write_json(out / 'protocol/ACCEPTED_MECHANISM_DECISION.json', dict(
            source=ACCEPTED_A, decision='Accepted for supplementary mechanism and tested causal-validity evidence',
            fixed_design_checks=504, causal_field_checks=308,
            caption_requirements=['Declared-span matrix interventions', 'Unfloored ordinary scale identified',
                                  'Median curves and interquartile bands, not confidence intervals'],
            no_detection_or_external_generalization_guarantee=True))
        foundation = Reviewed(root, audit.FOUNDATION, log)
        own = {k: v for k, v in audit.CORE_HASHES.items() if not k.startswith('src/independent/')}
        for name, expected in own.items():
            protocol.require(audit.sha(root / name) == expected, 'Selected numerical method changed: ' + name)
        model, nets = load_frozen(root, audit.PAYLOAD)
        config_path = root / 'configs/attacks/unseen_evaluation.yaml'
        protocol.require(audit.sha(config_path) == UNSEEN_SHA, 'Registered unseen settings changed')
        unseen = audit.read_json(config_path)
        recipe = audit.read_json(root / 'configs/attacks/existing_v1.yaml')['protocol']
        force = foundation.json('foundation/frozen_models/imu_force_model.json')
        sigma = protocol.force_reference(force)
        source = {name: audit.sha(root / name) for name in ('src/experiments/supplement_robustness.py', 'src/experiments/robustness_protocol.py')}
        frozen = dict(activity=NAME, accepted_A=ACCEPTED_A, foundation=audit.FOUNDATION, payload_manifest=audit.PAYLOAD,
                       numerical_sources=own, activity_sources=source, original_attack_recipe=recipe, unseen_registration=unseen,
                       conditions=list(protocol.CONDITIONS), gap_duration_s=protocol.GAP_SECONDS,
                       force_reference_sigma_mps2=sigma, bias_direction_native=(np.array([1., -1., 1.]) / np.sqrt(3.)).tolist(),
                       bias_evolution='Linear from zero at role start to the declared multiple of the frozen FIT residual RMS at role end',
                       unseen_onset_count_target=protocol.UNSEEN_ONSETS, unseen_minimum_separation_s=60.,
                       unseen_minimum_distance_from_original_onset_s=30., unseen_minimum_past_factor_coverage=.9,
                       batch_streams=args.batch_size,
                       unseen_followup='At least 180 s and complete continuous 10-m crossing for every generated setting',
                       trace_selection='Timely weak/fast median-delay examples; first missed weak case; maximum IMU turn proxy normal maneuver',
                       no_case_removal_on_missing_evidence=True, no_refitting_or_guard_changes=True,
                       interpretation='Previously unscored parameter combinations on inspected recordings, not independent external data or unseen attack families')
        # This protocol is fixed before any new detector scoring.
        audit.write_json(out / 'protocol/FROZEN_BEFORE_SCORING.json', frozen)
        audit.write_json(out / 'audit/ENVIRONMENT.json', audit.environment())
        signature = protocol.canonical(frozen)
        cache = Cache(root, signature)
        suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_supplement_robustness')
        capture = io.StringIO()
        tests = unittest.TextTestRunner(stream=capture, verbosity=2).run(suite)
        (out / 'audit/VERIFICATION_TESTS.txt').write_text(capture.getvalue(), encoding='utf-8')
        protocol.require(tests.wasSuccessful(), 'Robustness verification tests failed')
        cases_raw = foundation.csv('foundation/offline_only/case_manifest.csv', 'OFFLINE_INJECTION_AND_EVALUATION_ONLY')
        deadline_rows = foundation.csv('foundation/offline_only/case_deadlines.csv', 'OFFLINE_EVALUATION_ONLY')
        deadlines = {(r['case_id'], int(float(r['error_budget_m']))): int(r['deadline_ns']) for r in deadline_rows}
        datasets, new_case_rows, onset_audit, new_deadlines, raw_bindings = [], [], [], {}, []
        for role in foundation.csv('foundation/role_support.csv'):
            if role['role'] not in ROLES:
                continue
            rid = role['role_id']
            g = load_rtk(foundation.file('foundation/operational/RTK/normal/' + rid + '.npz'))
            factor = foundation.arrays('foundation/factors/' + rid + '__1s.npz')
            context = foundation.arrays('foundation/context/' + rid + '.npz')
            for relative in ('common/IMU/' + role['source_day'] + '/IMU_native.npz',
                             'common/startup/' + role['source_day'] + '/limited_calibration.json'):
                _, binding = audit.raw_file(root, foundation, relative)
                raw_bindings.append(binding)
            cases = protocol.enriched_original([c for c in cases_raw if c['role_id'] == rid], recipe)
            protocol.require(len(cases) == 384, 'Original attack population differs')
            new_cases, dd, choice = protocol.unseen_cases(g, factor, cases, role, unseen, recipe, len(datasets))
            datasets.append(dict(role=role, g=g, factor=factor, context=context, cases=cases, unseen=new_cases))
            new_case_rows.extend(new_cases)
            new_deadlines.update(dd)
            onset_audit.extend(choice)
            log('%s: %d original cases; %d unseen cases; stress sigma %.6g m/s^2.', role['role'], len(cases), len(new_cases), sigma)
        write_csv(out / 'protocol/UNSEEN_CASES.csv', new_case_rows)
        audit.write_json(out / 'audit/RAW_INPUT_BINDINGS.json', raw_bindings)
        write_csv(out / 'protocol/UNSEEN_ONSET_SELECTION.csv', onset_audit)
        audit.write_json(out / 'protocol/UNSEEN_DEADLINES.json', [dict(case_id=k[0], budget_m=k[1], deadline_ns=v) for k, v in new_deadlines.items()])
        all_rows, stress_summary, unseen_rows, unseen_summary, regression, nominal_rows = [], [], [], [], [], []
        for d in datasets:
            role, g = d['role'], d['g']
            for condition in protocol.CONDITIONS:
                task = role['role'] + '__' + condition['name']
                if condition['name'] == 'NOMINAL':
                    factor, context = d['factor'], d['context']
                else:
                    factor, context = sensor_context(root, foundation, role, g, condition, sigma, cache, log)
                result = full_inference(g, factor, context, d['cases'], recipe, model, nets, args.batch_size, cache, task, log)
                rr = protocol.metrics(g['time_ns'], result, d['cases'], deadlines, recipe, condition['name'])
                ss = protocol.summary(rr, result, g['time_ns'], role['role'], condition['name'])
                all_rows.extend(rr)
                stress_summary.append(ss)
                if condition['name'] == 'NOMINAL':
                    checks = nominal_regression(root, role['role_id'], result, log)
                    regression.extend(dict(role=role['role'], **r) for r in checks)
                    write_csv(out / 'audit/NOMINAL_REGRESSION.csv', regression)
                    protocol.require(all(r['passed'] for r in checks), 'Nominal streams differ from frozen selected results; stress study halted')
                    got = (ss['before5m'], ss['before10m'], ss['within180s'], ss['normal_alarms'])
                    protocol.require(got == EXPECTED[role['role']], 'Nominal metrics differ from accepted main results')
                    nominal_rows.extend(rr)
                    d['nominal_trace'] = result
                write_csv(out / 'results/STRESS_CASE_METRICS.csv', all_rows)
                write_tables(stress_summary, out / 'results/STRESS_ROLE_METRICS')
                audit.write_json(out / 'audit/CACHE_BINDINGS.json', cache.used)
                log('%s: <5m %d/%d; <10m %d/%d; within180s %d/%d; normal alarms %d; FA/h %.5f; physical evidence %.2f%%.',
                    task, ss['before5m'], ss['cases'], ss['before10m'], ss['cases'], ss['within180s'], ss['cases'], ss['normal_alarms'], ss['FA_per_hour'], ss['normal_physical_epoch_coverage_pct'])
            result = full_inference(g, d['factor'], d['context'], d['unseen'], recipe, model, nets, args.batch_size, cache, role['role'] + '__UNSEEN_SETTINGS', log)
            rr = protocol.metrics(g['time_ns'], result, d['unseen'], new_deadlines, recipe, 'UNSEEN_SETTINGS')
            unseen_rows.extend(rr)
            unseen_summary.append(protocol.summary(rr, result, g['time_ns'], role['role'], 'UNSEEN_SETTINGS'))
            write_csv(out / 'results/UNSEEN_CASE_METRICS.csv', unseen_rows)
            write_tables(unseen_summary, out / 'results/UNSEEN_ROLE_METRICS')
        selected = pick_traces(nominal_rows, datasets)
        audit.write_json(out / 'traces/SELECTION_RULES_AND_CASES.json', selected)
        make_traces(selected, datasets, recipe, model, nets, out)
        from src.experiments.robustness_plots import draw
        draw(stress_summary, out)
        audit.write_json(out / 'audit/INPUT_BINDINGS.json', dict(foundation=foundation.record, accepted_mechanism=parent_a.record,
                           expected_arrays_used_in_inference=False, reference_numeric_read=False))
        audit.write_json(out / 'audit/CACHE_BINDINGS.json', cache.used)
        record.update(status='COMPLETED_REQUIRES_REVIEW', exit_code=0, verification_tests=tests.testsRun,
                      original_stress_case_records=len(all_rows), unseen_case_records=len(unseen_rows),
                      nominal_regression_field_checks=len(regression), numerical_protocol_sha256=signature)
        (out / 'REPORT.md').write_text(REPORT, encoding='utf-8')
        code = 0
        log('Completed: five sensor conditions, unseen settings and four operational examples. All prescribed cases retained.')
    except Exception:
        record.update(status='FAILED_REQUIRES_REVIEW', error=traceback.format_exc())
        logger.exception('%s could not complete.', NAME)
    finally:
        record['ended_utc'] = datetime.now(timezone.utc).isoformat()
        audit.write_json(out / 'run_manifest.json', record)
        for name in ('main.py', 'src/experiments/supplement_robustness.py', 'src/experiments/robustness_protocol.py',
                     'src/experiments/robustness_plots.py', 'tests/test_supplement_robustness.py'):
            if (root / name).is_file():
                dest = out / 'code_snapshot' / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(root / name, dest)
        logger.info('Run status: %s. Results: %s', record['status'], out)
        for h in handlers:
            h.flush()
            h.close()
            logger.removeHandler(h)
        archive = audit.package(out)
        print('REVIEW ZIP VERIFIED: ' + str(archive), flush=True)
    return code


REPORT = '''# TEX-CUP robustness and operational evidence

All six selected NumPy/float64 readout replicas, PME floors, transforms,
quality scales and GSD guards stay fixed. There is no fitting or model
selection. This is a proposed-method robustness study, not a new baseline
ranking or an independent dataset. Original selected nominal streams are
recomputed and checked against their frozen scores, support and alarms before
interpreting stress results.

The unseen smooth-ramp settings were already registered: new rates, rise times,
noncardinal directions and separate time/support-selected onsets. They are new
parameter combinations of a known family. Each generated case has at least
120 s prehistory, full 180 s and full continuous 10-m follow-up. No unsupported
case is removed. New onsets are at least 30 s from original onsets and at least
60 s from each other. Up to four groups per role are chosen with the fixed
registered seed; actual eligible populations are saved before detector scoring.

Bias stress is accelerometer-only, linearly increasing from zero to 0.5 or 1.0
times the RMS standard deviation of the frozen normal-FIT force-residual
covariance. It is a declared residual-reference stress, not a sensor-specification
claim. Native direction is fixed at (1,-1,1)/sqrt(3). Gap stress flags either one
or three 0.5 s intervals invalid without deleting/filling timestamps. The same
stress affects the unique normal control and every original attack variant.
Startup and correction models are unchanged. This examines degraded motion
measurements; it does not expand the threat model to a compromised IMU.

Counts and miss-inclusive mean delay use the original evaluator. Misses and
late detections receive 180 s; displacement successes use full follow-up and
strict crossing deadlines. FA/h uses the unique normal-history span, including
unsupported time; physical-evidence epoch coverage is reported alongside it.
Copies under alternative stresses do not provide new independent normal hours.

Physical availability means a supported current short comparison or a supported
long output at that timestamp. It differs from neural/decision availability.
All event streams include the full pre-attack history and use no onset reset.

Examples are conditional illustrations, not new average-performance evidence.
The timely weak/fast examples use the median detected delay among the declared
smooth-ramp rates that succeed before 5 m. A lexicographically first weak miss
and a maximum-IMU-turn normal maneuver are included by fixed rules. Full traces
and selection populations are auditable. Threshold ratios are not probabilities.

The content-bound outputs/_cache directory permits interrupted computations to
be reused after hash checks. Raw/checkpoint event arrays remain there; REVIEW
ZIP contains their bindings, all metric rows and the selected complete traces.
No official main-paper results, trained weights or raw data are overwritten.
'''
