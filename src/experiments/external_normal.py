"""Normal-only external calibration using reviewed physical artifacts.

This activity explicitly registers a DGNSS robustness protocol. It does not
read raw reference files, fit networks/context, or score held-drive attacks.
"""
import csv
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config, canonical_hash
from src.contracts import ConfigurationError
from src.utils.provenance import sha256_file, write_json
from src.experiments.readiness import checked_child, method_cards
from src.experiments.external_physical import load_npz, save_npz
from src.evidence import pme, short_physics
from src.evidence.mechanism import declared_span_check
from src.models import readouts
from src.training.calibrate import load_frozen, fit_normal_transform
from src.experiments import policies
from src.detection import gsd
from src.data.texcup import write_csv

NAME = 'External Protocol and Normal PME-GSD Calibration'
MEDIUM = 'UrbanNav-HK-Medium-Urban-1'
DEEP = 'UrbanNav-HK-Deep-Urban-1'
FROZEN_CORE = ('src/evidence/pme.py','src/evidence/short_physics.py',
    'src/models/readouts.py','src/detection/gsd.py','src/experiments/policies.py',
    'src/training/calibrate.py','src/experiments/external_physical.py')


def require(ok, message):
    if not bool(ok):
        raise ConfigurationError(message)


def verify_physical_parent(root, pin, log):
    parent = checked_child(Path(root) / 'outputs', pin['run_id'])
    for name, key in [('run_manifest.json', 'manifest_sha256'),
                      ('review/package_manifest.json', 'package_manifest_sha256'),
                      ('audit/EXTERNAL_PHYSICAL_SUMMARY.json', 'summary_sha256')]:
        p = checked_child(parent, name)
        require(p.is_file() and sha256_file(p) == pin[key], 'Reviewed physical parent missing or changed: ' + name)
    manifest = json.loads((parent / 'run_manifest.json').read_text(encoding='utf-8'))
    summary = json.loads((parent / 'audit/EXTERNAL_PHYSICAL_SUMMARY.json').read_text(encoding='utf-8'))
    require(manifest['run_id'] == pin['run_id'] and manifest['exit_code'] == 2,
            'Physical parent identity/status differs from the reviewed run')
    require(all(summary.get(k) is True for k in ('physical_calibration_completed',
        'physical_calibration_checks_passed', 'causal_factor_generation_completed', 'motion_context_transfer_ready')),
        'Reviewed physical/context preparation did not pass')
    require(not summary['held_reference_numeric_read'] and not summary['held_fitting'],
            'Physical parent violates the assigned reference boundary')
    entries = json.loads((parent / 'review/package_manifest.json').read_text(encoding='utf-8'))['files']
    names = set()
    for row in entries:
        require(row['path'] not in names, 'Duplicate physical parent manifest path')
        names.add(row['path']); p = checked_child(parent, row['path'])
        require(p.is_file() and p.stat().st_size == row['size_bytes'] and sha256_file(p) == row['sha256'],
                'Reviewed physical artifact missing or changed: ' + row['path'])
    require({d['drive'] for d in summary['drives']} == {MEDIUM, DEEP}, 'External drive assignment changed')
    sources={x['path']:x for x in json.loads((parent/'audit/source_snapshot.json').read_text(encoding='utf-8'))}
    for name in FROZEN_CORE:
        require(name in sources and sha256_file(checked_child(Path(root),name))==sources[name]['sha256'],
                'Frozen operational/calibration core differs from accepted physical run: '+name)
    log('Verified accepted physical parent: %d artifacts; no native integration or fitting repeated.', len(entries))
    record = dict(run_id=pin['run_id'], stage_name=manifest['stage_name'],
        manifest_sha256=pin['manifest_sha256'], manifest_path=str(parent / 'run_manifest.json'),
        verified_artifacts=len(entries),frozen_core_files_verified=len(FROZEN_CORE),
        scope='All 142 accepted compact artifacts and the unchanged operational core; no raw sensor integration replay.')
    return parent, summary, record


def receiver_adapter(receiver, policy):
    require(policy['rtk_claim'] is False and policy['reference_positions_as_receiver'] is False,
            'This external protocol must not claim RTK or substitute reference positions')
    require(policy['allowed_quality_codes'] == [2], 'DGNSS quality-code scope differs')
    scale = float(policy['nominal_position_weight_scale_m'])
    require(np.isfinite(scale) and scale > 0, 'Invalid declared receiver weighting scale')
    t = np.asarray(receiver['time_ns'], np.int64)
    p = np.asarray(receiver['position_EN_m'], float)
    require(p.shape == (len(t), 2) and len(t) > 2 and np.all(np.diff(t) > 0), 'Invalid receiver positions or timestamps')
    quality = np.asarray(receiver['receiver_quality_code'])
    require(quality.shape == t.shape and np.all(quality == 2), 'Receiver is not the declared all-quality-2 stream')
    return dict(time_ns=t, position_EN_m=p,
        usable=np.isfinite(p).all(axis=1) & np.isin(quality, policy['allowed_quality_codes']),
        position_scale_m=np.full(len(t), scale))


def load_drive(parent, name, policy):
    folder = parent / 'external_physical/operational' / name
    g = receiver_adapter(load_npz(folder / 'RECEIVER_HORIZONTAL_POSITIONS.npz'), policy)
    f = load_npz(folder / 'CAUSAL_IMU_FACTORS.npz')
    c = load_npz(folder / 'IMU_ONLY_CONTEXT.npz')
    require(np.array_equal(g['time_ns'], f['time_ns']) and np.array_equal(g['time_ns'], c['time_ns']),
            'External operational clocks differ')
    return g, f, c


def fit_floors(scales, bins, fit_mask, config):
    x = np.asarray(scales, float); bins = np.asarray(bins, int)
    mask = np.asarray(fit_mask, bool) & np.isfinite(x) & (x >= 0)
    require(mask.sum() >= config['minimum_floor_windows'], 'Insufficient normal-FIT protected residual windows')
    overall = max(float(np.median(x[mask])), config['floor_epsilon'])
    floors = []; counts = []; fallback = []
    for b in range(3):
        mb = mask & (bins == b); count = int(mb.sum()); counts.append(count)
        use_global = count < config['minimum_per_motion_bin']; fallback.append(use_global)
        floors.append(overall if use_global else max(float(np.median(x[mb])), config['floor_epsilon']))
    return dict(overall=overall, by_motion_bin=floors, training_windows_by_bin=counts,
        training_windows=int(mask.sum()), minimum_per_bin=config['minimum_per_motion_bin'],
        global_fallback_by_bin=fallback, fitted_from='MEDIUM_NORMAL_BEFORE_PINNED_PHYSICAL_CUTOFF',
        interpretation='Empirical weighted-residual floor, not a formal noise variance or false-alarm bound.')


def representations(g, f, c, floors, geom=None):
    if geom is None:
        geom = pme.add_noise_geometry(pme.make_geometry(g['time_ns'], g['usable'], g['position_scale_m'], c))
    require(len(geom) > 0, 'No supported long PME geometry; no fallback data are invented')
    raw = pme.score_positions(g['position_EN_m'], g['time_ns'], geom, floors)
    runtime, lt = pme.scheduled(raw, geom, g['time_ns']); runtime['time_ns'] = lt
    sf, sok = short_physics.features(g, f, c, g['position_EN_m'][None])
    return runtime, sf, sok, geom


def prefix_inputs(inp, cutoff_ns):
    keep = inp['time_ns'] < cutoff_ns
    return {k: v[keep] if k == 'time_ns' else v[:, keep] for k, v in inp.items()}


def fit_decision_model(inp, bins, short_time, long_positive, short_positive, cutoff_ns, original):
    """All fitting arrays are sliced before any guard/envelope calculation."""
    fit_inp = prefix_inputs(inp, cutoff_ns); lm = inp['time_ns'] < cutoff_ns
    sm = np.asarray(short_time) < cutoff_ns; st = short_time[sm]
    require(int(fit_inp['available'].sum()) >= 30, 'Insufficient normal-FIT long support')
    lg = policies.guard(long_positive[:, lm], fit_inp['available'])
    sg = policies.guard(short_positive[:, sm], np.isfinite(short_positive[:, sm]))
    normalized_short = short_positive[:, sm] / sg
    fit_bins=bins[:,lm];ix=np.searchsorted(st,fit_inp['time_ns'])
    require(np.all(ix<len(st)) and np.array_equal(st[ix],fit_inp['time_ns']), 'Normal calibration clocks differ')
    cal={}
    for label,eta in [('default',.5),('no_quality',1.)]:
        env=policies.envelope(fit_inp,dict(policies.PARAMS,eta=eta));valid=np.isfinite(env)
        require(valid.any(),'No finite normal-FIT accumulation envelope')
        peak=max(0.,float(env[valid].max()));h=peak+max(1e-10,1e-9*peak)
        moving=valid&(fit_bins[0]==0);values=env[moving]
        mp=max(0.,float(values.max())) if len(values)>=30 else peak
        cal[label]=dict(global_guard=h,moving_guard=min(h,mp+max(1e-10,1e-9*mp)),
            normal_rows=int(valid.sum()),moving_rows=int(moving.sum()),future_FA_guarantee=False)
    for count in (1,3):
        persistent=policies.persistence(st,normalized_short,count)[0,ix]
        paired=fit_inp['available'][0]&(fit_bins[0]==0)&np.isfinite(persistent)
        values=persistent[paired]
        require(len(values)>0,'No paired moving-context normal-FIT scores; corroboration cutoff cannot be fitted')
        q=float(np.quantile(values,.9))
        require(0<q<1,'Invalid moving-context short support cutoff')
        cal['persistence_'+str(count)]=dict(support_cutoff=q,paired_rows=len(values),quantile=.9,
            population='MOVING_PROXY_CONTEXT_ZERO_NORMAL_FIT_ONLY',other_context_fallback=False)
    model = dict(long_guard=lg, short_guard=sg,
        global_guard=cal['default']['global_guard'], moving_guard=cal['default']['moving_guard'],
        support_cutoff=cal['persistence_3']['support_cutoff'],
        accumulation=dict(original['accumulation']), anchors=dict(original['anchors']))
    require(model['accumulation'] == policies.PARAMS, 'Selected accumulation recipe differs')
    require(0 < model['moving_guard'] <= model['global_guard'], 'Invalid external accumulation guards')
    require(0 < model['support_cutoff'] < 1, 'Invalid short corroboration cutoff')
    return model, cal


def register_onsets(time_ns, config):
    """Uses retained timestamps only, never readiness, scores or motion labels."""
    t = np.asarray(time_ns, np.int64)
    lo = int(t[0]) + int(config['minimum_prehistory_s'] * 1e9)
    hi = int(t[-1]) - int(config['minimum_followup_s'] * 1e9)
    ix = np.flatnonzero((t >= lo) & (t <= hi))
    require(len(ix) >= config['onset_groups'], 'Insufficient time coverage for the declared eight onset groups')
    chosen = ix[np.linspace(0, len(ix) - 1, config['onset_groups']).astype(int)]
    require(len(np.unique(chosen)) == config['onset_groups'], 'Onset registration is not unique')
    return [dict(onset_group_id='URBANNAV_DEEP_ONSET_%02d' % (j + 1), onset_index=int(i),
                 protocol_onset_ns=int(t[i]), seconds_from_first_receiver=(int(t[i])-int(t[0]))/1e9)
            for j, i in enumerate(chosen)]


def attack_recipes(onsets, recipe, config):
    p = recipe['protocol']; rows = []
    require(p['ramp_up_s'] == 10. and p['plateau_rates_mps'] == [.05, .1, .2, .5], 'Attack recipe changed')
    require(p['rate_change_start_s']==60. and p['rate_change_transition_s']==20. and
            p['rate_change_multiplier']==2.,'Rate-change recipe differs from its registered continuous definition')
    require(p['directions_EN']==dict(EAST=[1.,0.],WEST=[-1.,0.],NORTH=[0.,1.],SOUTH=[0.,-1.]),
            'Declared cardinal attack directions differ')
    require(p['families'] == ['SMOOTH_RAMP', 'LINEAR_RAMP_CONTROL', 'SMOOTH_RATE_CHANGE'], 'Attack families changed')
    # The slowest family reaches 10 m at 205 s (0.05 m/s, 10-s smooth rise).
    require(config['minimum_followup_s'] >= 10. / min(p['plateau_rates_mps']) + p['ramp_up_s']/2,
            'The declared follow-up cannot cover the slowest 10-m deadline')
    for onset in onsets:
        for family in p['families']:
            for rate in p['plateau_rates_mps']:
                for direction in p['directions_EN']:
                    rows.append(dict(case_id='URBANNAV_DEEP_%04d' % (len(rows)+1), role='HELD_EVALUATION',
                        role_id='urbannav_hk_deep_urban_1__HELD_EVALUATION',
                        drive=DEEP, **onset, family=family, nominal_plateau_rate_mps=rate, direction=direction,
                        generated=False, scored=False, retained_regardless_of_vertical_proxy=True))
    require(len(rows) == config['cases'], 'Registered case count differs')
    return rows


def exposure_hours(t, start, end, available=None):
    """Unique full-span exposure and right-endpoint support-coverage diagnostic."""
    t = np.asarray(t, np.int64)
    seconds = max(0., (int(end)-int(start))/1e9)
    if available is None: return seconds/3600.
    left = np.maximum(t[:-1], int(start)); right = np.minimum(t[1:], int(end))
    widths = np.maximum(right-left, 0)/1e9
    return float(widths[np.asarray(available, bool)[1:]].sum())/3600.


def normal_rows(result, cutoff_ns):
    t = result['time_ns']; rows = []
    for label, start, end in [('NORMAL_FIT_CALIBRATION', int(t[0]), int(cutoff_ns)),
                              ('NORMAL_CHECK_NO_REFIT', int(cutoff_ns), int(t[-1]))]:
        mask = (t >= start) & ((t < end) if label.startswith('NORMAL_FIT') else (t <= end))
        count = int(result['alarm'][0, mask].sum()); hours = exposure_hours(t, start, end)
        supported = exposure_hours(t, start, end, result['available'][0])
        rows.append(dict(drive=MEDIUM, partition=label, normal_alarms=count,
            unique_full_span_hours=hours, FA_per_hour=count/hours if hours > 0 else None,
            evidence_support_hours_right_endpoint=supported,
            evidence_support_fraction=supported/hours if hours > 0 else None,
            fitted_on_this_partition=label.startswith('NORMAL_FIT'),
            state_policy='CONTINUOUS_FROM_DRIVE_START; NO_RESET_AT_CHECK_CUTOFF',
            population='NORMAL_CALIBRATION_DRIVE_ONLY; NOT_HELD_EXTERNAL_ATTACK_EVALUATION'))
    return rows


def support_audit(g, f, c, geom):
    lt = g['time_ns'][::pme.MOTION_CONFIG['output_stride']]
    long_ok = np.isin(np.arange(0, len(g['time_ns']), pme.MOTION_CONFIG['output_stride']), [w['k'] for w in geom])
    sg = short_physics.geometry(g, f, c, 3, 5)
    short_ok = np.zeros(len(g['time_ns']), bool)
    for w in sg: short_ok[w['k']] = True
    def first(t, ok):
        ix = np.flatnonzero(ok)
        return (int(t[ix[0]])-int(g['time_ns'][0]))/1e9 if len(ix) else None
    return dict(receiver_rows=len(g['time_ns']), factors_available=int(f['available'].sum()),
        context_feature_rows=int(c['feature_context_supported'].sum()), vertical_proxy_rows=int(c['ready'].sum()),
        first_proxy_wait_s=first(g['time_ns'], c['ready']), long_output_rows=len(lt),
        supported_long_geometry_rows=int(long_ok.sum()), first_long_geometry_wait_s=first(lt, long_ok),
        supported_short_geometry_rows=int(short_ok.sum()), first_short_geometry_wait_s=first(g['time_ns'], short_ok),
        detector_scoring_performed_in_this_support_audit=False), dict(long_time_ns=lt, long_geometry_available=long_ok,
            short_time_ns=g['time_ns'], short_geometry_available=short_ok, vertical_proxy_available=c['ready'])


def run_external_normal(root, bundle, out, log):
    log('Stage 5 activity: %s; published comparators are the following activity.', NAME)
    config = read_config(root / 'configs/data/external_normal.yaml')
    require(config['activity_name'] == NAME and config['stage_number'] == 5, 'Activity identity differs')
    require(config['calibration']['role'] == 'CALIBRATION_ONLY' and config['calibration']['drive'] == MEDIUM,
            'Calibration role changed')
    require(config['attack_registration']['drive'] == DEEP and config['attack_registration']['role'] == 'HELD_EVALUATION',
            'Attack registration drive changed')
    require(not any(config['calibration'][k] for k in ['neural_training','context_training','force_refitting']) and
            not config['attack_registration']['held_attack_scoring_run'], 'This activity cannot train models or score held attacks')
    require(config['calibration']['support_cutoff_quantile']==.9 and config['calibration']['short_context_cutoff']==.95,
            'The existing short corroboration/context recipe is fixed in this activity')
    suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_external_normal')
    stream = io.StringIO(); tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out / 'audit/external_normal_tests.txt').write_text(stream.getvalue(), encoding='utf-8')
    write_json(out / 'audit/external_normal_tests.json', dict(tests_run=tests.testsRun,
        passed=tests.wasSuccessful(), errors=len(tests.errors), failures=len(tests.failures)))
    require(tests.wasSuccessful(), 'External normal calibration tests failed')
    parent, physical, parent_record = verify_physical_parent(root, config['accepted_physical_parent'], log)
    frozen_config = read_config(root / 'configs/method/frozen_reference.yaml')
    original, nets = load_frozen(root, frozen_config['payload_manifest_sha256'])
    force = json.loads((parent / 'external_physical/calibration/FORCE_MODEL.json').read_text(encoding='utf-8'))
    cutoff = int(force['fit_cutoff_ns']); policy = config['receiver_protocol']
    caldir = out / 'external_normal/calibration'; caldir.mkdir(parents=True, exist_ok=True)
    write_json(out / 'external_normal/RECEIVER_PROTOCOL.json', policy)
    write_json(out / 'external_normal/TRANSFER_SCOPE.json', dict(
        claim='NORMAL_CALIBRATED_DGNSS_TRANSFER_NOT_ZERO_SHOT', calibration_drive=MEDIUM,
        held_drive=DEEP, reference_numeric_values_read=False,
        calibration_reference_bytes_hashed_only_for_parent_integrity=True,network_weights_frozen=True,
        IMU_context_refit_in_this_activity=False, force_refit_in_this_activity=False,
        original_TEXCUP_protocol_modified=False, receiver_weight_is_accuracy_guarantee=False,
        held_normal_sensor_availability_previously_inspected=True, held_attack_results_not_used=True))
    g, f, c = load_drive(parent, MEDIUM, policy)
    require(int(g['time_ns'][0]) < cutoff < int(g['time_ns'][-1]), 'Physical calibration cutoff lies outside Medium')
    geom = pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    require(len(geom) > 0, 'Medium has no supported long-window geometry')
    log('%s: %d Medium long geometries; calculating normal-FIT protected floors.', NAME, len(geom))
    bank = pme.bank_error(g['position_EN_m'], g['time_ns'], geom)[0]
    bins = np.array([w['motion_bin'] for w in geom]); gt = g['time_ns'][[w['k'] for w in geom]]
    floors = fit_floors(bank, bins, gt < cutoff, config['calibration'])
    runtime, sf, sok, geom = representations(g,f,c,floors,geom)
    lm = runtime['time_ns'] < cutoff
    transform = fit_normal_transform(runtime['heading_first_protected'][0], runtime['motion_bin'][0],
        runtime['available'][0] & lm, runtime['persistent_gain_min_eigenvalue'][0],runtime['remaining_rms'][0])
    inputs, ln = readouts.predict_long(nets['long'],runtime,transform)
    sn = readouts.predict_short(nets['short'],sf,sok)
    model, diagnostics = fit_decision_model(inputs,runtime['motion_bin'],g['time_ns'],ln,sn,cutoff,original)
    diagnostics['calibration_scope']=dict(fit_cutoff_ns=cutoff,normal_reference_or_attack_labels_used=False,
        global_floor_fallback_bins=[b for b,flag in enumerate(floors['global_fallback_by_bin']) if flag],
        moving_guard_falls_back_to_global=diagnostics['default']['moving_rows']<30,
        held_results_used=False,future_false_alarm_guarantee=False)
    calibration = dict(scale_floors=floors,normal_transform=transform,**model)
    write_json(caldir / 'CALIBRATION.json', calibration)
    write_json(caldir / 'CALIBRATION_DIAGNOSTICS.json', diagnostics)
    fit_geom = [w for w in geom if g['time_ns'][w['k']] < cutoff]
    f5 = declared_span_check(g['position_EN_m'],g['time_ns'],fit_geom,floors,
        'EXTERNAL_MEDIUM_NORMAL_FIT',artifact_directory=out/'audit/F5_fixed_design/EXTERNAL_MEDIUM_NORMAL_FIT')
    require(all(x['passed'] for x in f5), 'External fixed-design projection check failed')
    write_csv(out/'results/F5_DECLARED_SPAN_SCALE.csv',f5)
    write_json(out/'audit/F5_mechanism_registration.json',dict(status='EXECUTED_PASSED',
        checks=len(f5),passed=True,population='EXTERNAL_MEDIUM_NORMAL_FIT_ONLY',
        measurements='results/F5_DECLARED_SPAN_SCALE.csv',
        definition=bundle['suite']['experiment_contract']['F5_declared_span_scale_check']))
    # Registration uses only the held receiver clock. No held positions are scored.
    held_receiver = load_npz(parent/'external_physical/operational'/DEEP/'RECEIVER_HORIZONTAL_POSITIONS.npz')
    onsets = register_onsets(held_receiver['time_ns'],config['attack_registration'])
    recipe = read_config(root / config['attack_registration']['base_attack_recipe'])
    cases = attack_recipes(onsets,recipe,config['attack_registration'])
    write_csv(out/'external_normal/registration/ONSET_GROUPS.csv',onsets)
    write_csv(out/'external_normal/registration/ATTACK_CASES_REGISTERED_NOT_GENERATED.csv',cases)
    write_json(out/'external_normal/registration/ATTACK_PROTOCOL.json',dict(
        **config['attack_registration'], recipe=recipe['protocol'], onsets=onsets,
        definition='Added horizontal displacement, not travelled distance or total position error.',
        continuous_displacement_definition=dict(
            age_s='a=max(t-t_on,0)', smooth_primitive='F_r(a)=r*(x^3-0.5*x^4), x=a/r, for 0<=a<r; a-r/2 for a>=r; zero for a<=0. Velocity ramp is 3*x^2-2*x^3.',
            LINEAR_RAMP_CONTROL='delta=direction*rate*a', SMOOTH_RAMP='delta=direction*rate*F10(a)',
            SMOOTH_RATE_CHANGE='delta=direction*rate*(F10(a)+(multiplier-1)*F20(a-60)); multiplier=2',
            note='Rate-change adds one further plateau rate; coefficient is fixed at multiplier 2.'),
        independent_blind_test=False,attack_files_generated=False,attack_scores_computed=False))
    core_paths = [caldir/'CALIBRATION.json', caldir/'CALIBRATION_DIAGNOSTICS.json',
        out/'external_normal/RECEIVER_PROTOCOL.json',out/'external_normal/TRANSFER_SCOPE.json',
        out/'external_normal/registration/ATTACK_PROTOCOL.json',out/'external_normal/registration/ONSET_GROUPS.csv',
        out/'external_normal/registration/ATTACK_CASES_REGISTERED_NOT_GENERATED.csv']
    payload = json.loads((root/'models/frozen_reference/PAYLOAD_MANIFEST.json').read_text())
    ledger = dict(activity_name=NAME,stage_number=5,parent=parent_record,
        configuration_sha256=canonical_hash(config),fit_cutoff_ns=cutoff,
        fitted_quantities=[dict(path=p.relative_to(out).as_posix(),sha256=sha256_file(p)) for p in core_paths],
        frozen_MLP_manifest_sha256=frozen_config['payload_manifest_sha256'],
        frozen_MLP_files=[x for x in payload['files'] if x['file'].endswith('.npz') and '_seed' in x['file']],
        external_force_model_sha256=sha256_file(parent/'external_physical/calibration/FORCE_MODEL.json'),
        selected_context_sha256=sha256_file(parent/'external_physical/calibration/EXTERNAL_MOTION_PRIOR.npz'),
        held_results_used_for_fitting=False,reference_numeric_values_read=False,
        frozen_before_normal_CHECK_alarm_replay=True,frozen_before_held_detector_scoring=True)
    write_json(caldir/'FROZEN_BEFORE_CHECK_AND_HELD_SCORING.json',ledger)
    log('Frozen %d normal-FIT long windows; bin counts %s; MLP weights retained.',
        floors['training_windows'],str(floors['training_windows_by_bin']))
    log('Guards: long neural %.8g; short neural %.8g; global accumulation %.8g; moving %.8g; support %.8g.',
        model['long_guard'],model['short_guard'],model['global_guard'],model['moving_guard'],model['support_cutoff'])
    log('Sparse-context calibration: global floor fallback bins %s; moving guard fallback to global: %s.',
        str(diagnostics['calibration_scope']['global_floor_fallback_bins']),
        str(diagnostics['calibration_scope']['moving_guard_falls_back_to_global']))
    result = gsd.run(g['time_ns'],runtime['time_ns'],inputs,ln,sn,runtime['motion_bin'],model)
    rows = normal_rows(result,cutoff)
    require(rows[0]['normal_alarms'] == 0,'Normal FIT alarms violate the all-restart envelope/guard calibration')
    write_csv(out/'results/NORMAL_CALIBRATION_CHECK_METRICS.csv',rows)
    for row in rows:
        log('%s: %d normal alarms / %.6f unique hours; FA/h %.6f; evidence coverage %.2f%%.',
            row['partition'],row['normal_alarms'],row['unique_full_span_hours'],row['FA_per_hour'],100*row['evidence_support_fraction'])
    folder = out/'external_normal/normal_calibration_drive';folder.mkdir(parents=True,exist_ok=True)
    save_npz(folder/'NORMAL_PME_REPRESENTATIONS.npz', dict(long_time_ns=runtime['time_ns'],
        short_time_ns=g['time_ns'],short_features=sf,short_available=sok,
        **{'long_'+k:v for k,v in runtime.items() if k!='time_ns'}))
    save_npz(folder/'READOUTS_AND_DECISION_INPUTS.npz',dict(long_time_ns=runtime['time_ns'],
        short_time_ns=g['time_ns'],long_positive=ln,short_positive=sn,
        **{'input_'+k:v for k,v in inputs.items() if k!='time_ns'}))
    save_npz(folder/'NORMAL_GSD_TRACE.npz',result)
    events=[dict(time_ns=int(result['time_ns'][k]),seconds_from_first=(int(result['time_ns'][k])-int(g['time_ns'][0]))/1e9,
        partition='NORMAL_FIT_CALIBRATION' if int(result['time_ns'][k])<cutoff else 'NORMAL_CHECK_NO_REFIT')
        for k in np.flatnonzero(result['alarm'][0])]
    ep=out/'results/NORMAL_ALARM_EVENTS.csv'
    with ep.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['time_ns','seconds_from_first','partition']);writer.writeheader();writer.writerows(events)
    support = []
    for name in (MEDIUM,DEEP):
        if name==MEDIUM:gg,ff,cc,geometry=g,f,c,geom
        else:
            gg,ff,cc=load_drive(parent,name,policy)
            geometry=pme.add_noise_geometry(pme.make_geometry(gg['time_ns'],gg['usable'],gg['position_scale_m'],cc))
        report, arrays=support_audit(gg,ff,cc,geometry);report['drive']=name;support.append(report)
        save_npz(out/'external_normal/support_only'/(name+'.npz'),arrays)
    write_json(out/'audit/EXTERNAL_GEOMETRY_SUPPORT.json',support)
    cards=method_cards(read_config(root/'configs/comparisons/published_methods.yaml'))
    write_json(out/'audit/PUBLISHED_COMPARATOR_REMAINING_WORK.json',cards)
    reasons=['Published comparator source-to-code and operational input integration remains for the next activity.',
        'Held external attack scoring and full registered experiments have not run.']
    summary=dict(stage_name='Published Comparators and External Readiness',stage_number=5,activity_name=NAME,
        activity_completed=True,external_protocol_and_calibration_completed=True,parent_artifact=parent_record,
        transfer_claim='NORMAL_CALIBRATED_DGNSS_ROBUSTNESS',readiness_passed=False,
        normal_check=rows[1],normal_fit=rows[0],calibration_fit_run=True,
        neural_training_run=False,context_training_run=False,training_run=False,
        detector_run=True,normal_detector_replay_run=True,external_evaluation_executed=False,
        held_detector_scoring_run=False,held_reference_numeric_read=False,held_fitting=False,
        attack_cases_registered=len(cases),attack_cases_generated=0,published_comparators_executed=0,
        full_experiments_started=False,next_stage_started=False,F5_checks=len(f5),F5_passed=True,
        support=support,freeze_ledger_sha256=sha256_file(caldir/'FROZEN_BEFORE_CHECK_AND_HELD_SCORING.json'),
        tests_passed=True,unresolved=reasons,
        interpretation='Normal calibration/CHECK and a frozen DGNSS external protocol; no external attack-performance or SOTA claim.')
    write_json(out/'audit/EXTERNAL_NORMAL_CALIBRATION_SUMMARY.json',summary)
    write_json(out/'audit/READINESS_SUMMARY.json',summary)
    (out/'REPORT.md').write_text('# '+NAME+'\n\nActivity complete. Stage 5 remains open for published comparators.\n\n'
        'This run fits normal-only external calibration, replays the Medium normal stream, and registers 384 Deep attack recipes without generating or scoring attacks. '
        'Receiver quality 2 is declared DGNSS. The 1-m position weighting unit is not an accuracy guarantee. '
        'All initial missing proxy/evidence periods remain in the registered primary attack population.\n\n'+
        '\n'.join('- '+x for x in reasons)+'\n',encoding='utf-8')
    log('%s COMPLETED: 384 Deep attack recipes registered; 0 held attack scores computed.',NAME)
    return summary
