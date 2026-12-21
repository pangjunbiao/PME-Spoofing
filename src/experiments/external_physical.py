"""Stage 5 physical calibration; no attacks, detector replay or held labels."""
import hashlib
import io
import json
import unittest
from pathlib import Path
import numpy as np

from src.config import read_config,canonical_hash
from src.contracts import ConfigurationError
from src.data.texcup import write_csv
from src.utils.provenance import write_json,sha256_file
from src.data.urbannav_reference import (read_calibration_reference,enu_from_body,
    surface_ecef,enu_axes,horizontal_positions)
from src.imu.external_calibration import (startup_gyro,make_raw_factors,calibration_targets,
    fit_force_model,apply_force_model,canonical_factors,residual_summary)
from src.imu.context import motion_context

NAME='External Physical Calibration and Causal IMU Factors'
FOREST_SHA='4611530ba3df9be4dc918c875b18b5113f5104a9220d304decd98a110f8c4457'


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def save_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays)
    return dict(path=str(path.name),sha256=sha256_file(path),size_bytes=path.stat().st_size)


def verify_input_parent(root,pin,log):
    from src.experiments.readiness import checked_child
    parent=checked_child(Path(root)/'outputs',pin['run_id'])
    for name,key in [('run_manifest.json','manifest_sha256'),
                     ('review/package_manifest.json','package_manifest_sha256'),
                     ('audit/EXTERNAL_INPUT_PREPARATION.json','input_audit_sha256')]:
        p=checked_child(parent,name)
        if not p.is_file() or sha256_file(p)!=pin[key]:
            raise ConfigurationError('Reviewed external-input record changed or missing: '+name)
    manifest=json.loads((parent/'review/package_manifest.json').read_text(encoding='utf-8'))
    for row in manifest['files']:
        p=checked_child(parent,row['path'])
        if not p.is_file() or p.stat().st_size!=row['size_bytes'] or sha256_file(p)!=row['sha256']:
            raise ConfigurationError('Reviewed external artifact changed: '+row['path'])
    preparation=json.loads((parent/'audit/EXTERNAL_INPUT_PREPARATION.json').read_text(encoding='utf-8'))
    if not preparation['input_preparation_passed'] or len(preparation['drives'])!=2:
        raise ConfigurationError('Reviewed input preparation did not pass')
    for drive in preparation['drives']:
        for row in drive['prepared_arrays'].values():
            p=checked_child(parent,'external/prepared/'+drive['name']+'/'+row['path'])
            if not p.is_file() or p.stat().st_size!=row['size_bytes'] or sha256_file(p)!=row['sha256']:
                raise ConfigurationError('Prepared array changed or missing: '+str(p))
    log('Verified reviewed external input: %d compact artifacts and 4 complete sensor arrays.',len(manifest['files']))
    return parent,preparation,dict(run_id=pin['run_id'],manifest_sha256=pin['manifest_sha256'],
        compact_artifacts_verified=len(manifest['files']),complete_sensor_arrays_verified=4)


def load_drive(parent,entry):
    folder=parent/'external/prepared'/entry['name']
    arrays={key:load_npz(folder/value['path']) for key,value in entry['prepared_arrays'].items()}
    ext=json.loads((folder/'INPUT_AUDIT.json').read_text(encoding='utf-8'))['extrinsics']
    return arrays['imu'],arrays['receiver'],ext


def offline_reference_frame_check(reference):
    axes=enu_axes(reference['latitude_deg'][0],reference['longitude_deg'][0])
    p=surface_ecef(reference['latitude_deg'],reference['longitude_deg'],reference['height_m'])@axes.T
    t=reference['time_ns'];dt=(t[2:]-t[:-2])/1e9
    measured=(p[2:]-p[:-2])/dt[:,None]
    rotation=enu_from_body(reference['roll_pitch_heading_deg'])
    predicted=np.einsum('nij,nj->ni',rotation,reference['velocity_body_mps'])[1:-1]
    error=np.linalg.norm(measured[:,:2]-predicted[:,:2],axis=1)
    ok=(dt>0)&(dt<=3)&np.isfinite(error)
    return dict(rows=int(ok.sum()),median_horizontal_velocity_difference_mps=float(np.median(error[ok])),
        p95_horizontal_velocity_difference_mps=float(np.quantile(error[ok],.95)),
        role='CALIBRATION_ONLY',clock_shift_fitted=False,axis_permutation_selected=False,
        interpretation='Offline reference internal-consistency check; central differences are labels/diagnostics, never operational inputs.')


def write_factor_report(out,name,factors,context,receiver,origin):
    folder=out/'external_physical/operational'/name;folder.mkdir(parents=True,exist_ok=True)
    files={}
    files['factors']=save_npz(folder/'CAUSAL_IMU_FACTORS.npz',factors)
    files['context']=save_npz(folder/'IMU_ONLY_CONTEXT.npz',context)
    position,_=horizontal_positions(receiver)
    operational=dict(time_ns=receiver['time_ns'],position_EN_m=position,
        receiver_quality_code=receiver['preceding_gga_quality'],
        endpoint_imu_supported=receiver['imu_endpoint_supported'],
        interval_imu_supported=receiver['imu_interval_supported'])
    files['receiver']=save_npz(folder/'RECEIVER_HORIZONTAL_POSITIONS.npz',operational)
    write_json(folder/'ORIGIN_AND_FRAME.json',dict(origin=origin,
        imu_factor_frame='CANONICAL_NATIVE_LFDOWN',RFU_to_canonical_rotation=np.diag([-1.,1.,-1.]).tolist(),
        absolute_heading_used=False,position_scale_fitted=False,approved_for_detector_scoring=False))
    angle=factors['delta_R'];good=factors['available']
    orth=np.linalg.norm(angle[good].transpose(0,2,1)@angle[good]-np.eye(3),axis=(1,2))
    ready_indices=np.flatnonzero(context['ready'])
    first_ready=int(ready_indices[0]) if len(ready_indices) else None
    summary=dict(drive=name,rows=len(good),factors_available=int(good.sum()),
        context_supported=int(context['feature_context_supported'].sum()),
        low_motion_score_crossings=int((context['low_motion_score']>.95).sum()),
        vertical_proxy_available=int(context['ready'].sum()),
        first_vertical_proxy_time_ns=int(factors['time_ns'][first_ready]) if first_ready is not None else None,
        initial_vertical_proxy_wait_s=float((int(factors['time_ns'][first_ready])-int(factors['time_ns'][0]))/1e9) if first_ready is not None else None,
        initial_proxy_wait_not_approved_for_exclusion_from_attack_scoring=True,
        causality_clock='SENSOR_MEASUREMENT_TIMESTAMPS; wall-clock delivery latency is not certified here',
        rotation_orthogonality_max=float(np.max(orth)) if len(orth) else None,
        absolute_reference_or_heading_used_in_operational_factors=False,
        files=files,origin=origin)
    write_json(folder/'FACTOR_SUMMARY.json',summary)
    preview=[]
    for k in np.flatnonzero(good):
        preview.append(dict(time_ns=int(factors['time_ns'][k]),duration_s=float(factors['actual_duration_s'][k]),
            beta_x=float(factors['beta_corrected_mps'][k,0]),beta_y=float(factors['beta_corrected_mps'][k,1]),
            beta_z=float(factors['beta_corrected_mps'][k,2]),low_motion_score=float(context['low_motion_score'][k]),
            vertical_proxy_available=bool(context['ready'][k])))
    write_csv(folder/'FACTOR_PREVIEW.csv',preview)
    return summary


def run_external_physical(root,bundle,out,log):
    from src.experiments.readiness import verify_learning_parent
    log('Stage 5 activity: %s',NAME)
    suite=unittest.TestSuite()
    for module in ('test_receiver_stream','test_urbannav_inputs','test_published_external_readiness',
                   'test_external_sensor_audit','test_pads_source_core','test_external_physical'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+module))
    stream=io.StringIO();test_result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/readiness_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    write_json(out/'audit/readiness_tests.json',dict(tests_run=test_result.testsRun,passed=test_result.wasSuccessful(),
        errors=len(test_result.errors),failures=len(test_result.failures)))
    if not test_result.wasSuccessful():raise ConfigurationError('Physical calibration verification tests failed')
    config=read_config(root/'configs/data/external_physical.yaml')
    external=read_config(root/'configs/data/external.yaml')
    if any(config['protocol'][key] for key in ['detector_scoring_enabled','held_reference_reading','held_fitting','neural_retraining']):
        raise ConfigurationError('Physical calibration release cannot enable held fitting or detector scoring')
    pub=read_config(root/'configs/comparisons/published_methods.yaml')
    learning=verify_learning_parent(root,pub['accepted_learning_parent'],log)
    parent,prepared,parent_record=verify_input_parent(root,config['accepted_input_parent'],log)
    entries={d['role']:d for d in prepared['drives']}
    if set(entries)!={'CALIBRATION_ONLY','HELD_EVALUATION'}:raise ConfigurationError('External roles differ')
    refcfg=config['reference'];calib=entries['CALIBRATION_ONLY']
    if refcfg['drive']!=calib['name'] or refcfg['role']!='CALIBRATION_ONLY':
        raise ConfigurationError('Reference is not confined to the assigned calibration drive')
    rawcfg=next(d for d in external['drives'] if d['name']==calib['name'])
    directory=Path(rawcfg['directory']);directory=directory if directory.is_absolute() else root/directory
    matches=[p for p in directory.rglob(refcfg['filename']) if p.is_file() and not p.is_symlink()]
    if len(matches)!=1 or sha256_file(matches[0])!=refcfg['sha256']:
        raise ConfigurationError('Calibration reference file missing or different; held reference was not opened')
    reference=read_calibration_reference(matches[0],refcfg['role'],refcfg['date'],refcfg['gps_utc_offset_s'])
    frame_check=offline_reference_frame_check(reference)
    write_json(out/'audit/CALIBRATION_REFERENCE_SCHEMA.json',dict(format='OFFICIAL_20_COLUMN_DMS_BODY_VELOCITY',
        rows=len(reference['time_ns']),role='CALIBRATION_ONLY',sha256=refcfg['sha256'],
        reference_frame_check=frame_check,held_reference_numeric_read=False,
        source_urls=config['sources']))
    # Include the small calibration-only source for a complete, independent review.
    refcopy=out/'external_physical/offline_only/CALIBRATION_REFERENCE.txt'
    refcopy.parent.mkdir(parents=True,exist_ok=True);refcopy.write_bytes(matches[0].read_bytes())
    forest_path=root/'models/frozen_external_transfer/FROZEN_MOTION_PRIOR.npz'
    if sha256_file(forest_path)!=FOREST_SHA:raise ConfigurationError('Frozen motion-model identity changed')
    forest=load_npz(forest_path)
    c=config['calibration'];imu,receiver,ext=load_drive(parent,calib)
    zero,startup=startup_gyro(imu,reference,c)
    log('%s: %d reference-supported startup samples; fixed gyro correction %s.',NAME,startup['samples'],str(startup['bias_radps']))
    log('%s: fitting effective force correction on calibration data only.',NAME)
    factors,prefix,receiver=make_raw_factors(imu,receiver,zero,c,lambda msg:log('%s',msg))
    span=np.asarray(ext['matrices']['body_T_SPAN'],float)
    antenna=np.asarray(ext['matrices']['ANTENNA_T_IMU'],float)
    if not np.allclose(span[:3,:3],np.eye(3),atol=1e-10):
        raise ConfigurationError('This reference adapter requires the documented aligned SPAN/body axes')
    target,eligible,rotation_error,matched,_=calibration_targets(reference,factors,prefix,
        span[:3,3],c['gravity_mps2'],c['reference_quality_codes'])
    model,residual,before,fit,check=fit_force_model(factors,target,eligible,c)
    limits=config['review_limits']
    diagnostics=dict(fit_before=residual_summary(before,fit),fit_after=residual_summary(residual,fit),
        check_before=residual_summary(before,check),check_after=residual_summary(residual,check),
        median_relative_rotation_error_deg=float(np.median(rotation_error[eligible])),
        p95_relative_rotation_error_deg=float(np.quantile(rotation_error[eligible],.95)),
        effective_force_bias_norm_mps2=float(np.linalg.norm(model['bias'])),
        reference_frame_check=frame_check,reference_only_for_offline_targets=True)
    checks=dict(force_bias_within_declared_limit=diagnostics['effective_force_bias_norm_mps2']<=limits['maximum_effective_force_bias_norm_mps2'],
        check_residual_within_declared_limit=diagnostics['check_after']['median_norm_mps2']<=limits['maximum_check_median_rate_residual_mps2'],
        relative_rotation_within_declared_limit=diagnostics['median_relative_rotation_error_deg']<=limits['maximum_median_relative_rotation_error_deg'])
    caldir=out/'external_physical/calibration';caldir.mkdir(parents=True,exist_ok=True)
    write_json(caldir/'FORCE_MODEL.json',model)
    write_json(caldir/'PHYSICAL_CALIBRATION_DIAGNOSTICS.json',dict(diagnostics=diagnostics,checks=checks))
    (caldir/'FROZEN_MOTION_PRIOR.npz').write_bytes(forest_path.read_bytes())
    save_npz(out/'external_physical/offline_only/CALIBRATION_TARGETS.npz',dict(
        time_ns=factors['time_ns'],target_beta_mps=target,eligible=eligible,
        fit=fit,check=check,residual_rate_mps2=residual,uncorrected_residual_rate_mps2=before,
        relative_rotation_error_deg=rotation_error))
    write_csv(caldir/'CALIBRATION_RESIDUALS.csv',[dict(time_ns=int(factors['time_ns'][i]),
        partition='FIT' if fit[i] else 'CHECK',raw_norm_mps2=float(np.linalg.norm(before[i])),
        corrected_norm_mps2=float(np.linalg.norm(residual[i])),rotation_error_deg=float(rotation_error[i])) for i in np.flatnonzero(eligible)])
    calibrated=canonical_factors(apply_force_model(factors,model))
    frozen_control=motion_context(calibrated,forest)
    use_refit=config['protocol'].get('context_refit_authorized',False)
    context_meta=None;selected_forest=forest
    if use_refit:
        if config['protocol'].get('context_training_role')!='CALIBRATION_ONLY':
            raise ConfigurationError('External context fitting must stay on the calibration role')
        from src.training.external_context import fit_external_context
        selected_forest,context_meta,context_labels=fit_external_context(calibrated,reference,
            model['fit_cutoff_ns'],c['reference_quality_codes'],'CALIBRATION_ONLY')
        save_npz(caldir/'EXTERNAL_MOTION_PRIOR.npz',selected_forest)
        write_json(caldir/'EXTERNAL_MOTION_PRIOR_TRAINING.json',context_meta)
        save_npz(out/'external_physical/offline_only/CONTEXT_FITTING_LABELS.npz',context_labels)
        log('Same-architecture context fitting: %d calibration FIT rows; %d separate CHECK rows; original 0.95 cutoff retained.',
            context_meta['fit']['rows'],context_meta['check']['rows'])
    selected_sha=sha256_file(caldir/'EXTERNAL_MOTION_PRIOR.npz') if use_refit else FOREST_SHA
    ledger=dict(activity_name=NAME,stage_number=5,config_sha256=canonical_hash(config),
        reference_sha256=refcfg['sha256'],force_model_sha256=sha256_file(caldir/'FORCE_MODEL.json'),
        frozen_context_model_sha256=FOREST_SHA,gyro_zero_radps=zero.tolist(),
        selected_context_model_sha256=selected_sha,external_context_refit=use_refit,
        context_training_role='CALIBRATION_ONLY' if use_refit else None,
        native_frame='RFU',context_frame='CANONICAL_NATIVE_LFDOWN',
        RFU_to_canonical_rotation=np.diag([-1.,1.,-1.]).tolist(),
        SPAN_origin_in_body_m=span[:3,3].tolist(),antenna_matrix_as_declared=antenna.tolist(),
        held_reference_read=False,held_results_used=False,held_fitting=False,
        neural_retraining=False,rtk_only_requirement_unchanged=True,
        frozen_before_held_factor_generation=True,startup=startup)
    write_json(caldir/'FROZEN_BEFORE_HELD_FACTORS.json',ledger)
    controls=out/'external_physical/controls';controls.mkdir(parents=True,exist_ok=True)
    save_npz(controls/(calib['name']+'_ORIGINAL_FROZEN_CONTEXT.npz'),frozen_control)
    baseline=[dict(drive=calib['name'],vertical_proxy_available=int(frozen_control['ready'].sum()),
        low_motion_score_crossings=int((frozen_control['low_motion_score']>.95).sum()))]
    context=motion_context(calibrated,selected_forest);_,origin=horizontal_positions(receiver)
    outputs=[write_factor_report(out,calib['name'],calibrated,context,receiver,origin)]
    log('Calibration CHECK median residual: %.6f -> %.6f m/s^2; relative-rotation median %.6f degrees.',
        diagnostics['check_before']['median_norm_mps2'],diagnostics['check_after']['median_norm_mps2'],diagnostics['median_relative_rotation_error_deg'])
    del imu,prefix,reference
    held=entries['HELD_EVALUATION'];imu,receiver,ext=load_drive(parent,held)
    log('%s: applying the frozen calibration to %s; no held reference or refitting.',NAME,held['name'])
    raw,prefix,receiver=make_raw_factors(imu,receiver,zero,c,lambda msg:log('%s',msg))
    heldf=canonical_factors(apply_force_model(raw,model))
    frozen_control=motion_context(heldf,forest)
    save_npz(controls/(held['name']+'_ORIGINAL_FROZEN_CONTEXT.npz'),frozen_control)
    baseline.append(dict(drive=held['name'],vertical_proxy_available=int(frozen_control['ready'].sum()),
        low_motion_score_crossings=int((frozen_control['low_motion_score']>.95).sum())))
    write_json(controls/'ORIGINAL_FROZEN_CONTEXT_SUMMARY.json',baseline)
    context=motion_context(heldf,selected_forest);_,origin=horizontal_positions(receiver)
    outputs.append(write_factor_report(out,held['name'],heldf,context,receiver,origin))
    for row in outputs:
        log('%s: factors %d / %d; IMU-only context supported %d; vertical proxy available %d.',
            row['drive'],row['factors_available'],row['rows'],row['context_supported'],row['vertical_proxy_available'])
    motion_ready=all(row['vertical_proxy_available']>0 for row in outputs)
    reasons=['Published detector source-to-code/input integration is still incomplete.',
        'Current external NMEA positions are DGNSS (quality 2); the RTK-only protocol has not been relaxed.',
        'Normal PME/GSD calibration and external attack protocol freeze precede held detector scoring.']
    if not motion_ready:
        reasons.insert(0,'The selected IMU motion-context model produced no vertical proxy on at least one drive; PME scoring must wait for a reviewed context-transfer correction.')
    result=dict(stage_name='Published Comparators and External Readiness',stage_number=5,
        activity_name=NAME,parent_artifact=learning,external_input_parent=parent_record,
        physical_calibration_completed=True,physical_diagnostic_checks=checks,
        physical_calibration_checks_passed=all(checks.values()),causal_factor_generation_completed=True,
        motion_context_transfer_ready=motion_ready,
        calibration_fit_run=True,context_training_run=use_refit,neural_training_run=False,training_run=use_refit,detector_run=False,
        original_frozen_context_control=baseline,external_context_training=context_meta,
        transfer_claim='NORMAL_CALIBRATED_TRANSFER' if use_refit else 'FROZEN_CONTEXT_TRANSFER_CHECK',
        held_reference_numeric_read=False,held_fitting=False,tests_passed=True,
        readiness_passed=False,next_stage_started=False,published_comparators_executed=0,
        external_evaluation_executed=False,drives=outputs,diagnostics=diagnostics,unresolved=reasons)
    write_json(out/'audit/EXTERNAL_PHYSICAL_SUMMARY.json',result)
    write_json(out/'audit/READINESS_SUMMARY.json',result)
    (out/'REPORT.md').write_text('# '+NAME+'\n\nPhysical calibration and causal factors were generated. '
        'These are sensor/calibration results, not spoofing-detection performance. Full stage 5 remains open.\n\n'+
        '\n'.join('- '+r for r in reasons)+'\n',encoding='utf-8')
    return result
