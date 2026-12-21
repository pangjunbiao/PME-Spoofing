"""Raw UrbanNav preparation. Calibration is confined to the Medium drive.

No alarm scores, neural readouts, attack outcome labels or Deep references are
read here. Context-score calibration is an explicitly versioned transfer change.
"""
import csv
import calendar
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import canonical_hash, read_config
from src.data.prepare import profile, crossing_delay, save_npz
from src.data.operational_loader import load_rtk, validate_rtk
from src.data.receiver_stream import read_receiver_stream, stream_frames
from src.data.texcup import write_csv
from src.data.urbannav_inputs import (read_imu, read_extrinsics, causal_support,
    tod_ns, coordinate, rmc_time, time_summary)
from src.data.urbannav_reference import (
    read_calibration_reference, horizontal_positions, exact_reference, enu_from_body)
from src.imu.external_calibration import (
    startup_gyro, make_raw_factors, calibration_targets, fit_force_model,
    apply_force_model, canonical_factors, residual_summary)
from src.imu.factors import interval_factors
from src.imu.context import motion_context
from src.training.external_context import fit_external_context
from src.utils.provenance import sha256_file, write_json

MEDIUM = 'UrbanNav-HK-Medium-Urban-1'
DEEP = 'UrbanNav-HK-Deep-Urban-1'
C = np.diag([-1., 1., -1.])
NAME = 'UrbanNav Preprocessing and Transfer Readiness'


def read_dated_receiver(path, acquisition_date):
    """An acquisition date fixed in the official drive metadata dates GGA rows.

    A GGA carries UTC time of day, not a calendar date. The configured date is
    available before the drive; a later RMC is used only for consistency checks.
    This retains the Deep prefix without using future RMC date backfilling.
    """
    day = calendar.timegm(datetime.strptime(acquisition_date, '%Y%m%d').timetuple())*int(1e9)
    counts = Counter(); rows = []; previous_tod = None; errors = []
    for offset, fields, _ in stream_frames(Path(path).read_bytes(), counts):
        kind = fields[0][-3:]
        try:
            if kind == 'RMC' and len(fields) >= 10 and fields[2] == 'A':
                stamp = rmc_time(fields[9], fields[1])
                require(day <= stamp < day+int(86400e9), 'RMC/configured acquisition date conflict')
            if kind != 'GGA':
                continue
            quality = int(fields[6])
            if quality not in (1, 2, 4, 5):
                counts['invalid_or_unsupported_quality'] += 1
                continue
            current = tod_ns(fields[1])
            if previous_tod is not None and current < previous_tod-int(43200e9):
                day += int(86400e9)
            stamp = day+current
            lat = coordinate(fields[2], fields[3], True)
            lon = coordinate(fields[4], fields[5], False)
            if rows and stamp <= rows[-1][0]:
                identical = stamp == rows[-1][0] and (lat, lon, quality) == tuple(rows[-1][1:4])
                require(identical, 'Conflicting/out-of-order receiver observation')
                counts['identical_duplicate_GGA'] += 1
                continue
            satellites = int(fields[7]); hdop = float(fields[8]); altitude = float(fields[9])
            require(satellites >= 0 and np.isfinite(hdop) and hdop >= 0 and np.isfinite(altitude),
                    'Invalid GGA quality metadata')
            rows.append((stamp, lat, lon, quality, satellites, hdop, altitude, offset))
            previous_tod = current
        except (ValueError, IndexError) as error:
            errors.append(dict(byte_offset=offset, sentence=kind, error=str(error)))
    require(len(rows) > 2 and not errors, 'Dated receiver clock/schema conflict: '+str(errors[:2]))
    keys = ('time_ns','latitude_deg','longitude_deg','preceding_gga_quality',
            'satellites','hdop','altitude_m','source_byte_offset')
    arrays = {key: np.asarray([r[j] for r in rows],
        dtype=np.float64 if key in ('latitude_deg','longitude_deg','hdop','altitude_m') else np.int64)
        for j, key in enumerate(keys)}
    return dict(passed=True, source='ORIGINAL_CHECKSUM_VALID_GGA',
        acquisition_date=acquisition_date, date_source='OFFICIAL_DRIVE_METADATA_FIXED_IN_CONFIG',
        future_RMC_date_backfill=False, sentence_counts=dict(counts),
        timestamps=time_summary(arrays['time_ns'], 2.5), errors=errors), arrays


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def locate_source(folder, basename, expected_hash):
    """Directory prefixes/nesting are allowed; bytes, rather than names, decide.

    Identical duplicate downloads are harmless. Changed bytes cannot be accepted
    by renaming them. This never searches outputs or the old test archive.
    """
    folder = Path(folder)
    require(folder.is_dir(), 'External source directory missing: ' + str(folder))
    pattern = 'extrinsic*.yaml' if basename == 'extrinsic.yaml' else basename
    candidates = sorted(p for p in folder.rglob(pattern)
                        if p.is_file() and not p.is_symlink())
    matches = [p for p in candidates if sha256_file(p) == expected_hash]
    require(matches, 'Missing or changed source: ' + basename +
            '. Keep the original downloaded file below data/external/.')
    return matches[0], dict(path=str(matches[0]), sha256=expected_hash,
        size_bytes=matches[0].stat().st_size, identical_copies=len(matches),
        other_same_name_candidates=len(candidates)-len(matches))


def choose_context_cutoff(labels, calibration_start_ns, check_start_ns):
    """One score calibration, no architecture/seed search and no attack labels.

    Use the maximum labelled moving score in Medium's 70--85% time interval,
    with a conventional binary-score lower bound of 0.5. Scores strictly above
    the fitted cutoff indicate low motion. The final 15% is diagnostic only.
    """
    t = np.asarray(labels['time_ns'], np.int64)
    allowed = labels['supported'] & labels['labelled']
    cal = allowed & (t >= calibration_start_ns) & (t < check_start_ns)
    moving = cal & ~labels['reference_low_motion']
    low = cal & labels['reference_low_motion']
    require(moving.sum() >= 10 and low.sum() >= 10,
            'Insufficient Medium context-calibration classes; cutoff not guessed')
    max_moving = float(np.max(labels['context_score'][moving]))
    cutoff = max(0.5, max_moving)
    require(cutoff < 1., 'Context calibration cannot separate any low-motion scores')
    return cutoff, dict(policy='MAX_MEDIUM_CALIBRATION_MOVING_SCORE_WITH_0_5_LOWER_BOUND',
        score_comparison='STRICTLY_GREATER', score_cutoff=cutoff,
        calibration_start_ns=int(calibration_start_ns),
        check_start_ns=int(check_start_ns), calibration_rows=int(cal.sum()),
        moving_calibration_rows=int(moving.sum()),
        low_motion_calibration_rows=int(low.sum()), maximum_moving_score=max_moving,
        reference_role='MEDIUM_CALIBRATION_ONLY',
        original_cutoff_control=0.95, architecture_changed=False,
        Deep_reference_read=False, attack_scores_used=False,
        guarantee='Empirical calibration only; no future false-positive guarantee.')


def calibrated_context(factors, forest, cutoff):
    """Keep the original factor/feature/rotation recipe, change only score cut.

    The original 0.95 context is also saved. No global default is mutated.
    """
    base = motion_context(factors, forest)
    n = len(factors['time_ns']); t = factors['time_ns']
    up = np.full((n, 3), np.nan); ready = np.zeros(n, bool)
    latest = np.full(n, -1, np.int64); current = None; last = -1
    score = base['low_motion_score']; segment = base['segment']; R = base['R']
    for k in range(1, n):
        if segment[k] != segment[k-1]:
            current = None; last = -1
        if (k >= 5 and segment[k-5] == segment[k] and
                np.min(score[k-5:k+1]) > cutoff):
            ix = np.arange(k-4, k+1)
            force = factors['beta_corrected_mps'][ix] / factors['actual_duration_s'][ix, None]
            g = np.einsum('nij,nj->ni', R[ix], force).mean(axis=0)
            norm = np.linalg.norm(g)
            if np.isfinite(norm) and norm > 1.:
                current = g/norm; last = int(t[k])
        if current is not None:
            up[k] = current; ready[k] = True; latest[k] = last
    base.update(up=up, ready=ready, gravity_context_time_ns=latest)
    return base


def class_metrics(labels, cutoff, start_ns, end_ns=None):
    t = labels['time_ns']; mask = labels['supported'] & labels['labelled'] & (t >= start_ns)
    if end_ns is not None:
        mask &= t < end_ns
    truth = labels['reference_low_motion']; pred = labels['context_score'] > cutoff
    tp = int(np.sum(mask & truth & pred)); fn = int(np.sum(mask & truth & ~pred))
    fp = int(np.sum(mask & ~truth & pred)); tn = int(np.sum(mask & ~truth & ~pred))
    return dict(rows=int(mask.sum()), TP=tp, FN=fn, FP=fp, TN=tn,
        recall=tp/(tp+fn) if tp+fn else None,
        precision=tp/(tp+fp) if tp+fp else None)


def vertical_check(reference, factors, context, start_ns):
    ref, exact = exact_reference(reference, factors['time_ns'])
    R = enu_from_body(ref['roll_pitch_heading_deg'])
    # Up in RFU, then in the canonical body frame and the context segment frame.
    body_up = R[:, 2, :] @ C.T
    segment_up = np.einsum('nij,nj->ni', context['R'], body_up)
    cosine = np.sum(segment_up * context['up'], axis=1)
    angles = np.rad2deg(np.arccos(np.clip(cosine, -1., 1.)))
    good = (exact & context['ready'] & np.isin(ref['quality'], [1, 2]) &
            (factors['time_ns'] >= start_ns) & np.isfinite(angles))
    return dict(rows=int(good.sum()),
        median_error_deg=float(np.median(angles[good])) if good.any() else None,
        p95_error_deg=float(np.quantile(angles[good], .95)) if good.any() else None,
        source='MEDIUM_FINAL_CHECK_ONLY', used_for_fitting=False,
        note='Approximate plane diagnostic; not a certified gravity or standstill estimate.')


def support_summary(factors, context, original):
    t = factors['time_ns']; ready = np.flatnonzero(context['ready'])
    old = np.flatnonzero(original['ready']); good = factors['available']
    rotation = factors['delta_R'][good]
    orth = np.max(np.abs(rotation.transpose(0, 2, 1) @ rotation - np.eye(3)))
    return dict(rows=len(t), factors_available=int(good.sum()),
        feature_context_supported=int(context['feature_context_supported'].sum()),
        vertical_proxy_rows=int(context['ready'].sum()),
        original_0_95_vertical_proxy_rows=int(original['ready'].sum()),
        first_proxy_delay_s=float((t[ready[0]]-t[0])/1e9) if len(ready) else None,
        original_0_95_first_proxy_delay_s=float((t[old[0]]-t[0])/1e9) if len(old) else None,
        rotation_orthogonality_error=float(orth),
        heading_or_reference_used_for_operational_plane=False,
        samples_after_output_time_used=False)


def package_attacks(normal, factors, context, original, recipes_path, attack, out, log):
    """Retain exactly the previous 384 attack recipes, including early cases."""
    with Path(recipes_path).open(encoding='utf-8-sig', newline='') as stream:
        recipes = list(csv.DictReader(stream))
    require(len(recipes) == 384 and len({r['case_id'] for r in recipes}) == 384,
            'Expected all 384 registered external recipes')
    t = normal['time_ns']; rows = []; deadlines = []; onset_groups = set()
    for ordinal, r in enumerate(recipes, 1):
        onset = int(r['protocol_onset_ns']); ix = int(r['onset_index'])
        original_ix = ix; ix = int(np.searchsorted(t, onset))
        require(r['drive'] == DEEP and 0 <= ix < len(t) and int(t[ix]) == onset,
                'Registered onset clock/index differs: ' + r['case_id'])
        family = r['family']; rate = float(r['nominal_plateau_rate_mps'])
        require(family in attack['families'] and rate in attack['plateau_rates_mps'] and
                r['direction'] in attack['directions_EN'], 'Unregistered attack recipe')
        delta = profile((t-onset)/1e9, family, rate,
                        attack['directions_EN'][r['direction']], attack)
        values = {k: v.copy() for k, v in normal.items()}
        values['position_EN_m'] += delta
        require(np.array_equal(values['position_EN_m'][t <= onset],
                               normal['position_EN_m'][t <= onset]),
                'Attack modified a pre-onset observation')
        path = out/'prepared/operational/cases'/(r['case_id']+'.npz')
        save_npz(path, values)
        saved = load_rtk(path)
        require(np.max(np.abs(saved['position_EN_m']-normal['position_EN_m']-delta)) < 1e-8,
                'Saved synthetic displacement differs from its recipe')
        require(all(np.array_equal(saved[key], normal[key]) for key in (
            'time_ns','usable','position_scale_m','receiver_mode')),
            'Synthetic injection modified timing, support or receiver metadata')
        label_path = out/'prepared/offline_only/attack_labels'/(r['case_id']+'.npz')
        save_npz(label_path, dict(time_ns=t, added_displacement_EN_m=delta,
            added_displacement_norm_m=np.linalg.norm(delta, axis=1),
            protocol_onset_ns=np.array(onset, np.int64)))
        rows.append(dict(case_id=r['case_id'], drive=DEEP, role='INSPECTED_EXTERNAL_EVALUATION',
            onset_group_id=r['onset_group_id'], protocol_onset_ns=onset, onset_index=ix,
            original_registered_onset_index=original_ix,
            family=family, nominal_plateau_rate_mps=rate, direction=r['direction'],
            runtime_file=path.relative_to(out).as_posix(),
            runtime_sha256=sha256_file(path), labels_file=label_path.relative_to(out).as_posix(),
            physical_factors_unchanged=True, support_and_quality_unchanged=True,
            included_regardless_of_context=True, scored=False))
        onset_groups.add(r['onset_group_id'])
        for budget in (5., 10.):
            delay = crossing_delay(family, rate, budget, attack)
            deadline = onset + int(np.ceil(delay*1e9))
            in180 = (t > onset) & (t <= onset+int(180e9))
            before = (t > onset) & (t < deadline)
            deadlines.append(dict(case_id=r['case_id'], budget_m=budget,
                protocol_onset_ns=onset, deadline_ns=deadline, deadline_delay_s=delay,
                full_deadline_followup=bool(t[-1] >= deadline),
                full_180s_followup=bool(t[-1] >= onset+int(180e9)),
                factor_supported_before_deadline=int(np.sum(before & factors['available'])),
                proxy_supported_before_deadline=int(np.sum(before & context['ready'])),
                original_proxy_supported_before_deadline=int(np.sum(before & original['ready'])),
                proxy_supported_in_first_180s=int(np.sum(in180 & context['ready'])),
                original_proxy_supported_in_first_180s=int(np.sum(in180 & original['ready'])),
                long_geometry_supported_before_deadline=int(np.sum(before & context['long_geometry_available'])),
                long_geometry_supported_in_first_180s=int(np.sum(in180 & context['long_geometry_available'])),
                alarm_or_detection_score_computed=False))
        if ordinal % 96 == 0:
            log('Packaged external attack histories: %d / 384; no detector scoring.', ordinal)
    require(len(onset_groups) == 8 and all(r['full_deadline_followup'] for r in deadlines),
            'Registered full-budget follow-up is incomplete')
    write_csv(out/'prepared/offline_only/CASE_MANIFEST.csv', rows)
    write_csv(out/'prepared/offline_only/DEADLINES_AND_SUPPORT.csv', deadlines)
    d5 = [r for r in deadlines if r['budget_m'] == 5.]
    return dict(cases=len(rows), onset_groups=len(onset_groups),
        zero_proxy_rows_before_5m=sum(r['proxy_supported_before_deadline'] == 0 for r in d5),
        original_zero_proxy_rows_before_5m=sum(r['original_proxy_supported_before_deadline'] == 0 for r in d5),
        zero_proxy_rows_in_first_180s=sum(r['proxy_supported_in_first_180s'] == 0 for r in d5),
        original_zero_proxy_rows_in_first_180s=sum(r['original_proxy_supported_in_first_180s'] == 0 for r in d5),
        zero_long_geometry_rows_before_5m=sum(r['long_geometry_supported_before_deadline'] == 0 for r in d5),
        zero_long_geometry_rows_in_first_180s=sum(r['long_geometry_supported_in_first_180s'] == 0 for r in d5),
        exclusions=0, detector_scoring=False, support_is_not_detection=True)


def run_preprocessing(root, bundle, out, log):
    root = Path(root); out = Path(out)
    cfg = read_config(root/'configs/data/urban_preprocessing.yaml')
    ext = read_config(root/'configs/data/external.yaml')
    phys = read_config(root/'configs/data/external_physical.yaml')
    attack = read_config(root/'configs/attacks/existing_v1.yaml')['protocol']
    require(cfg['detector_scoring'] is False and cfg['held_reference_fitting'] is False,
            'Preprocessing cannot enable detector scoring or held-reference fitting')
    recipes = root/cfg['registered_case_file']
    require(sha256_file(recipes) == cfg['registered_case_sha256'], 'Registered external recipes changed')
    source_root = root/'data/external'; sources = {}; bindings = {}; parsed = {}
    log('Stage 8 activity: %s. Raw inputs, calibration and dataset packaging only.', NAME)
    import io
    import unittest
    suite = unittest.TestSuite()
    for name in ('test_urban_preprocessing','test_receiver_stream','test_urbannav_inputs',
                 'test_external_physical','test_external_normal','test_information_boundary',
                 'test_causality_and_support'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/'audit/PREPROCESSING_VERIFICATION_TESTS.txt').write_text(stream.getvalue(), encoding='utf-8')
    verification = dict(tests_run=result.testsRun, failures=len(result.failures),
        errors=len(result.errors), passed=result.wasSuccessful())
    write_json(out/'audit/PREPROCESSING_VERIFICATION_TESTS.json', verification)
    require(result.wasSuccessful(), 'Preprocessing verification failed; inspect the saved test transcript')
    log('Preprocessing and causal-interface checks passed: %d.', result.testsRun)
    for drive in ext['drives']:
        name = drive['name']; paths = {}; identity = {}
        for key, filename in [('imu', drive['imu_file']), ('nmea', drive['nmea_file']),
                              ('extrinsics', 'extrinsic.yaml')]:
            paths[key], identity[key] = locate_source(source_root, filename,
                                                       drive['pinned_input_sha256'][key])
        sources[name] = paths; bindings[name] = identity
        metadata_folder = out/'prepared/source_metadata'/name
        metadata_folder.mkdir(parents=True, exist_ok=True)
        for key in ('nmea', 'extrinsics'):
            shutil.copyfile(paths[key], metadata_folder/paths[key].name)
        log('%s: reading original IMU and checksum-checked receiver records.', name)
        ir, imu = read_imu(paths['imu'])
        old_receiver_report, old_receiver = read_receiver_stream(paths['nmea'])
        require(old_receiver_report['passed'] and old_receiver is not None,
                'Previous receiver adapter failed its consistency control')
        gr, receiver = read_dated_receiver(paths['nmea'], drive['extrinsic_marker'])
        gr['previous_past_RMC_date_adapter'] = old_receiver_report
        # The new date policy may retain additional prefix rows, never edit a
        # position previously accepted by the strict past-RMC-date adapter.
        old_ix = np.searchsorted(receiver['time_ns'], old_receiver['time_ns'])
        require(np.all(old_ix < len(receiver['time_ns'])) and
                np.array_equal(receiver['time_ns'][old_ix], old_receiver['time_ns']),
                'Dated receiver changed an existing timestamp')
        for key in ('latitude_deg','longitude_deg','preceding_gga_quality'):
            require(np.array_equal(receiver[key][old_ix], old_receiver[key]),
                    'Dated receiver changed an existing observation')
        gr['previous_rows_preserved_exactly'] = len(old_ix)
        gr['additional_prefix_rows'] = len(receiver['time_ns'])-len(old_ix)
        er = read_extrinsics(paths['extrinsics'], drive['extrinsic_marker'])
        write_json(out/'audit'/name/'RAW_INPUT_AUDIT.json', dict(imu=ir, receiver=gr, extrinsics=er))
        require(ir['passed'] and gr['passed'] and er['passed'], 'Raw sensor validation failed: '+name)
        require(8. < ir['median_force_norm_mps2'] < 12.,
                'Specific-force units/gravity convention failed plausibility check')
        require(np.all(receiver['preceding_gga_quality'] == 2), 'Receiver product differs from declared DGNSS stream')
        latest, supported = causal_support(imu['time_ns'], receiver['time_ns'], cfg['maximum_imu_age_s'])
        receiver['imu_endpoint_supported'] = supported
        receiver['imu_interval_supported'] = supported & np.r_[False, supported[:-1]]
        receiver['imu_interval_supported'] &= np.r_[False, np.diff(receiver['time_ns']) <= int(2.5e9)]
        folder = out/'prepared/operational'/name
        canonical_imu = dict(time_ns=imu['time_ns'], force_mps2=imu['measured_accel_mps2']@C.T,
            gyro_radps=imu['omega_radps']@C.T, row_flags=np.zeros(len(imu['time_ns']), np.uint16))
        save_npz(folder/'IMU_NATIVE_CANONICAL.npz', canonical_imu)
        save_npz(out/'prepared/offline_only'/name/'IMU_CLOCK_DIAGNOSTICS.npz',
            dict(time_ns=imu['time_ns'], receipt_time_ns=imu['receipt_time_ns']))
        parsed[name] = (imu, receiver, er)
        log('%s: native IMU %d; original GNSS %d; past-IMU endpoints %d.',
            name, len(imu['time_ns']), len(receiver['time_ns']), int(supported.sum()))
    refcfg = phys['reference']
    refpath, refbinding = locate_source(source_root, refcfg['filename'], refcfg['sha256'])
    sources[MEDIUM]['reference'] = refpath; bindings[MEDIUM]['reference'] = refbinding
    reference = read_calibration_reference(refpath, 'CALIBRATION_ONLY', refcfg['date'], 18)
    reference_copy = out/'prepared/offline_only'/refpath.name
    reference_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(refpath, reference_copy)
    save_npz(out/'prepared/offline_only/MEDIUM_REFERENCE.npz', reference)
    c = dict(phys['calibration'], maximum_imu_age_s=cfg['maximum_imu_age_s'])
    require(c['fit_fraction'] == .7, 'This preparation fixes the Medium FIT/calibration/CHECK time partitions')
    imu, receiver, er = parsed[MEDIUM]
    gyro_zero, startup = startup_gyro(imu, reference, c)
    log('Medium only: fixed gyro correction; integrating native IMU with %.3f s maximum sample age.', c['maximum_imu_age_s'])
    f, prefix, receiver = make_raw_factors(imu, receiver, gyro_zero, c, lambda s: log('%s', s))
    span = np.asarray(er['matrices']['body_T_SPAN'], float)
    require(np.allclose(span[:3, :3], np.eye(3)), 'Unexpected SPAN/body axes')
    target, eligible, rotation_error, _, _ = calibration_targets(
        reference, f, prefix, span[:3, 3], c['gravity_mps2'], [1, 2])
    model, residual, before, fit, check = fit_force_model(f, target, eligible, c)
    corrected = apply_force_model(f, model); canonical = canonical_factors(corrected)
    cutoff_ns = int(model['fit_cutoff_ns'])
    check_ns = int(f['time_ns'][0]) + int(.85*(int(f['time_ns'][-1])-int(f['time_ns'][0])))
    forest, training, labels = fit_external_context(canonical, reference, cutoff_ns, [1, 2], 'CALIBRATION_ONLY')
    cutoff, context_calibration = choose_context_cutoff(labels, cutoff_ns, check_ns)
    context_calibration['calibration'] = class_metrics(labels, cutoff, cutoff_ns, check_ns)
    context_calibration['final_check'] = class_metrics(labels, cutoff, check_ns)
    context_calibration['applies_to'] = 'VERTICAL_PROXY_ADMISSION_ONLY'
    context_calibration['PME_forward_constraint_score_cutoff_unchanged'] = 0.95
    context_calibration['original_0_95_final_check'] = class_metrics(labels, .95, check_ns)
    diagnostics = dict(fit_before=residual_summary(before, fit), fit_after=residual_summary(residual, fit),
        check_before=residual_summary(before, check), check_after=residual_summary(residual, check),
        median_relative_rotation_error_deg=float(np.median(rotation_error[eligible])),
        force_bias_norm_mps2=float(np.linalg.norm(model['bias'])))
    require(diagnostics['force_bias_norm_mps2'] < 2. and
            diagnostics['check_after']['median_norm_mps2'] < 1. and
            diagnostics['median_relative_rotation_error_deg'] < 3.,
            'Physical calibration failed fixed review limits')
    write_json(out/'prepared/calibration/FORCE_MODEL.json', model)
    write_json(out/'prepared/calibration/GYRO_STARTUP.json', startup)
    save_npz(out/'prepared/calibration/IMU_CONTEXT_MODEL.npz', forest)
    write_json(out/'prepared/calibration/CONTEXT_TRAINING.json', training)
    write_json(out/'prepared/calibration/CONTEXT_SCORE_CALIBRATION.json', context_calibration)
    write_json(out/'audit/PHYSICAL_CALIBRATION_CHECK.json', diagnostics)
    save_npz(out/'prepared/offline_only/CONTEXT_LABELS_AND_PARTITIONS.npz', labels)
    save_npz(out/'prepared/offline_only/FORCE_TARGETS.npz', dict(time_ns=f['time_ns'],
        target_mps=target, eligible=eligible, fit=fit, check=check))
    log('Medium context score cutoff %.6f; final CHECK TP/FN/FP/TN: %s.',
        cutoff, str(context_calibration['final_check']))
    write_json(out/'protocol/PREPROCESSING_FROZEN_BEFORE_DEEP_APPLICATION.json', dict(
        config_sha256=canonical_hash(cfg), force_model_sha256=canonical_hash(model),
        forest_sha256=sha256_file(out/'prepared/calibration/IMU_CONTEXT_MODEL.npz'),
        context_calibration_sha256=canonical_hash(context_calibration),
        neural_models_fitted=False, detector_scores_read=False, Deep_reference_read=False,
        note='Deep drive was previously inspected. This corrected preparation is not a new blind test.'))
    reports = []; payload = {}
    for name in (MEDIUM, DEEP):
        if name == MEDIUM:
            rf, pp, rec = f, prefix, receiver
        else:
            native, rec, _ = parsed[name]
            log('Deep: applying the already frozen Medium calibration; no Deep reference opened.')
            rf, pp, rec = make_raw_factors(native, rec, gyro_zero, c, lambda s: log('%s', s))
        factors = canonical_factors(apply_force_model(rf, model))
        old = motion_context(factors, forest)
        context = calibrated_context(factors, forest, cutoff)
        pos, origin = horizontal_positions(rec)
        normal = dict(time_ns=rec['time_ns'], position_EN_m=pos,
            usable=np.isfinite(pos).all(axis=1) & (rec['preceding_gga_quality'] == 2),
            position_scale_m=np.ones(len(pos)), receiver_mode=np.full(len(pos), 2, np.int16))
        validate_rtk(normal)
        folder = out/'prepared/operational'/name
        save_npz(folder/'GNSS_NORMAL.npz', normal)
        save_npz(folder/'RECEIVER_QUALITY.npz', {k:rec[k] for k in (
            'time_ns','preceding_gga_quality','satellites','hdop','altitude_m','source_byte_offset')})
        save_npz(folder/'CAUSAL_IMU_FACTORS_1s.npz', factors)
        save_npz(folder/'IMU_ONLY_CONTEXT.npz', context)
        save_npz(out/'prepared/controls'/name/'ORIGINAL_0_95_CONTEXT.npz', old)
        for horizon in (2., 5.):
            fh = canonical_factors(interval_factors(pp, model, horizon))
            save_npz(folder/('CAUSAL_IMU_FACTORS_%ds.npz' % horizon), fh)
        latest, endpoint = causal_support(parsed[name][0]['time_ns'], normal['time_ns'], c['maximum_imu_age_s'])
        save_npz(folder/'SENSOR_SUPPORT.npz', dict(time_ns=normal['time_ns'],
            latest_native_index=latest, endpoint_imu_supported=endpoint,
            interval_imu_supported=factors['available']))
        write_json(folder/'ORIGIN_AND_FRAME.json', dict(origin=origin,
            receiver='ORIGINAL_F9P_GGA_QUALITY_2_DGNSS', canonical_IMU_frame='LEFT_FORWARD_DOWN',
            RFU_to_canonical_rotation=C.tolist(), global_heading_supplied=False,
            position_weight_scale_m=1., calibrated_position_std_claim=False,
            trajectory_smoothed=False, reference_used_to_repair_receiver=False))
        summary = dict(drive=name, **support_summary(factors, context, old))
        from src.evidence.pme import make_geometry
        # Availability probe only: no GNSS position values or residual scores.
        geometry = make_geometry(normal['time_ns'], normal['usable'], normal['position_scale_m'], context)
        long_available = np.zeros(len(normal['time_ns']), bool)
        for window in geometry:
            long_available[window['k']] = True
        context['long_geometry_available'] = long_available
        save_npz(folder/'PME_GEOMETRY_SUPPORT.npz', dict(time_ns=normal['time_ns'],
            available=long_available))
        summary['long_geometry_windows'] = len(geometry)
        summary['first_long_geometry_delay_s'] = (float((normal['time_ns'][geometry[0]['k']]-normal['time_ns'][0])/1e9)
            if geometry else None)
        if name == MEDIUM:
            summary['vertical_final_check'] = vertical_check(reference, factors, context, check_ns)
        write_json(out/'audit'/name/'SUPPORT_SUMMARY.json', summary)
        reports.append(summary); payload[name] = (normal, factors, context, old)
        log('%s: factors %d/%d; first proxy %s s (original cutoff %s s).', name,
            summary['factors_available'], summary['rows'], str(summary['first_proxy_delay_s']),
            str(summary['original_0_95_first_proxy_delay_s']))
    attacks = package_attacks(*payload[DEEP], recipes, attack, out, log)
    after = {name: {key: sha256_file(path) for key, path in paths.items()}
             for name, paths in sources.items()}
    unchanged = all(after[name][key] == bindings[name][key]['sha256']
                    for name in after for key in after[name])
    require(unchanged, 'Raw source changed during preprocessing')
    write_json(out/'audit/RAW_SOURCE_BINDINGS.json', bindings)
    manifest = []
    for path in sorted((out/'prepared').rglob('*')):
        if path.is_file():
            manifest.append(dict(path=path.relative_to(out).as_posix(),
                size_bytes=path.stat().st_size, sha256=sha256_file(path)))
    write_json(out/'prepared/DATASET_MANIFEST.json', dict(files=manifest,
        operational_labels_separated=True, attack_recipes=384, source_unchanged=unchanged))
    check_metrics = context_calibration['final_check']
    plane = reports[0]['vertical_final_check']
    ready = bool(all(r['vertical_proxy_rows'] > 0 for r in reports) and
                 check_metrics['FP'] == 0 and check_metrics['TP'] > 0 and
                 plane['median_error_deg'] is not None and plane['median_error_deg'] < 5.)
    summary = dict(preprocessing_completed=True, physical_checks_passed=True,
        context_readiness_checks_passed=ready, requires_review=True, stage_number=8,
        verification_tests=verification,
        drives=reports, attacks=attacks, source_contents_unchanged=unchanged,
        reference_numeric_read_roles=['MEDIUM_CALIBRATION_ONLY'],
        Deep_reference_numeric_read=False, neural_training=False, detector_replay=False,
        normal_guard_calibration_rerun=False, performance_guarantee=False,
        vertical_proxy_admission_score_cutoff=cutoff,
        PME_forward_constraint_score_cutoff_unchanged=0.95,
        transfer_scope='MEDIUM_NORMAL_CALIBRATED_TRANSFER; NOT ZERO_SHOT OR NEW_BLIND_TEST',
        receiver_product='DGNSS_QUALITY_2; NOT RTK',
        next_action='Review raw preparation, support and calibration before fresh common-protocol detector evaluation.')
    write_json(out/'audit/URBANNAV_PREPROCESSING_SUMMARY.json', summary)
    log('Prepared all 384 attack recipes; original onsets and all difficult cases retained.')
    log('No baseline, PME evidence, GSD alarms or attack detection results were computed.')
    return summary
