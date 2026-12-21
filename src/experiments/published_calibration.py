"""Verified normal-only comparator preparation, not held attack scoring."""
import io
import json
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config,canonical_hash
from src.contracts import ConfigurationError
from src.utils.provenance import write_json,sha256_file
from src.experiments.readiness import checked_child
from src.experiments.external_physical import load_npz,save_npz
from src.experiments.external_normal import (verify_physical_parent,load_drive,normal_rows,
    exposure_hours,MEDIUM,DEEP,NAME as NORMAL_NAME)
from src.data.urbannav_reference import read_calibration_reference
from src.data.texcup import write_csv
from src.training.calibrate import load_frozen
from src.baselines.published import onboard_ahrs,pads_o_adapted,metric_fusion

NAME='Published Comparator Calibration and Frozen External Suite'


def require(ok,message):
    if not bool(ok):raise ConfigurationError(message)


def verify_normal_parent(root,pin,log):
    parent=checked_child(root/'outputs',pin['run_id'])
    for name,key in [('run_manifest.json','manifest_sha256'),
                     ('review/package_manifest.json','package_manifest_sha256'),
                     ('audit/EXTERNAL_NORMAL_CALIBRATION_SUMMARY.json','summary_sha256')]:
        p=checked_child(parent,name)
        require(p.is_file() and sha256_file(p)==pin[key],'Accepted normal-calibration parent changed or missing: '+name)
    run=json.loads((parent/'run_manifest.json').read_text(encoding='utf-8'))
    s=json.loads((parent/'audit/EXTERNAL_NORMAL_CALIBRATION_SUMMARY.json').read_text(encoding='utf-8'))
    require(run['run_id']==pin['run_id'] and run['exit_code']==2 and run.get('activity_completed') and
            s['activity_name']==NORMAL_NAME and s['F5_passed'] and not s['held_fitting'] and
            not s['held_detector_scoring_run'],'Normal-calibration parent did not meet its accepted scope')
    rows=json.loads((parent/'review/package_manifest.json').read_text(encoding='utf-8'))['files']
    for x in rows:
        p=checked_child(parent,x['path'])
        require(p.is_file() and p.stat().st_size==x['size_bytes'] and sha256_file(p)==x['sha256'],
                'Accepted normal-calibration artifact changed: '+x['path'])
    ledger=parent/'external_normal/calibration/FROZEN_BEFORE_CHECK_AND_HELD_SCORING.json'
    require(sha256_file(ledger)==s['freeze_ledger_sha256'],'Normal-calibration freeze ledger changed')
    sources={x['path']:x for x in json.loads((parent/'audit/source_snapshot.json').read_text(encoding='utf-8'))}
    for name in ('configs/data/external_normal.yaml','configs/data/external.yaml',
                 'configs/attacks/existing_v1.yaml','src/experiments/external_normal.py',
                 'src/baselines/published/pads_core.py'):
        require(name in sources and sha256_file(checked_child(root,name))==sources[name]['sha256'],
                'Accepted protocol or source equation core changed: '+name)
    record=dict(stage_name=run['stage_name'],run_id=run['run_id'],manifest_path=str(parent/'run_manifest.json'),
        manifest_sha256=pin['manifest_sha256'],verified_artifacts=len(rows),activity_name=run['activity_name'])
    log('Verified accepted normal calibration: %d artifacts; no proposed-method refitting.',len(rows))
    return parent,s,record


def source_map(config):
    return dict(PADS_O_NATIVE_AHRS_INPUT_ADAPTED=dict(
        source=config['PADS_O']['source'],DOI=config['PADS_O']['DOI'],faithful_author_reproduction=False,
        status='COMPLETE_NORMAL_CALIBRATED_INPUT_ADAPTATION_PENDING_ATTACK_EVALUATION',
        equation_mapping={'5-6':'pads_core.constrained_polynomial','7':'pads_o_adapted.run motion prediction',
            '10':'pads_o_adapted.variance_prediction','11-16':'pads_core.fuse_gaussians and causal CI history',
            '17':'loda.score','Algorithm1':'pads_o_adapted.run screening feedback'},
        choices=config['PADS_O']['declared_implementation_choices'],
        richer_operational_input='Native Xsens AHRS; the proposed method does not use this quaternion channel'),
        GAUSSIAN_PME_METRIC_FUSION_CONTROL=dict(source=config['metric_fusion_control']['source'],
            DOI=config['metric_fusion_control']['DOI'],original_RF_method_reproduced=False,
            status='MATCHED_EVIDENCE_GAUSSIAN_CONTROL',theoretical_false_alarm_bound=False),
        excluded_original_methods=config['original_methods_not_reproduced'])


def trace_rows(trace,cutoff,name,group,drive_start_ns,drive_end_ns):
    # Output cadence does not change the driving-exposure denominator.
    t=trace['time_ns'];rows=[]
    for label,start,end in [('NORMAL_FIT_CALIBRATION',drive_start_ns,cutoff),
                            ('NORMAL_CHECK_NO_REFIT',cutoff,drive_end_ns)]:
        mask=(t>=start)&((t<end) if label.startswith('NORMAL_FIT') else (t<=end))
        count=int(trace['alarm'][mask].sum());hours=(int(end)-int(start))/1e9/3600.
        supported=exposure_hours(t,start,end,trace['available'])
        rows.append(dict(method=name,comparison_group=group,drive=MEDIUM,partition=label,
            normal_alarms=count,unique_full_span_hours=hours,FA_per_hour=count/hours,
            evidence_support_hours_right_endpoint=supported,evidence_support_fraction=supported/hours,
            fitted_on_this_partition=label.startswith('NORMAL_FIT'),
            state_policy='CONTINUOUS_FROM_DRIVE_START; NO_RESET_AT_CHECK_CUTOFF',
            population='NORMAL_CALIBRATION_DRIVE_ONLY; NOT_HELD_EXTERNAL_ATTACK_EVALUATION'))
    return rows


def run_published_calibration(root,bundle,out,log):
    log('Stage 5 activity: %s',NAME)
    config=read_config(root/'configs/comparisons/published_execution.yaml')
    operating=read_config(root/'configs/evaluation/operating_points.yaml')
    require(config['activity_name']==NAME and config['stage_number']==5,'Comparator activity identity differs')
    require(not config['held_reference_reading'] and not config['held_attack_scoring'] and
            not config['normal_CHECK_used_for_selection'],'This activity cannot use held references/scores or select on normal CHECK')
    suite=unittest.TestSuite()
    for module in ('test_pads_source_core','test_published_execution'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+module))
    stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/published_execution_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    write_json(out/'audit/published_execution_tests.json',dict(tests_run=tests.testsRun,passed=tests.wasSuccessful(),
        errors=len(tests.errors),failures=len(tests.failures)))
    require(tests.wasSuccessful(),'Comparator tests failed')
    parent,normal,record=verify_normal_parent(root,config['accepted_normal_parent'],log)
    external_normal=read_config(root/'configs/data/external_normal.yaml')
    physical,phys,physical_record=verify_physical_parent(root,external_normal['accepted_physical_parent'],log)
    ledger=json.loads((parent/'external_normal/calibration/FROZEN_BEFORE_CHECK_AND_HELD_SCORING.json').read_text())
    frozen_cfg=read_config(root/'configs/method/frozen_reference.yaml')
    require(frozen_cfg['payload_manifest_sha256']==ledger['frozen_MLP_manifest_sha256'],
            'Selected proposed-method checkpoint identity changed')
    load_frozen(root,frozen_cfg['payload_manifest_sha256'])
    cutoff=int(ledger['fit_cutoff_ns']);policy=external_normal['receiver_protocol']
    external=read_config(root/'configs/data/external.yaml')
    drive_configs={d['name']:d for d in external['drives']}
    g,f,_=load_drive(physical,MEDIUM,policy)
    raw,source=onboard_ahrs.locate_pinned_csv(root,drive_configs[MEDIUM]['imu_file'],drive_configs[MEDIUM]['pinned_input_sha256']['imu'])
    log('%s: reading original Medium AHRS columns; receiver queries use only past IMU samples.',NAME)
    sampled=onboard_ahrs.sample_csv(raw,g['time_ns'])
    require(float(sampled['available'].mean())>=config['minimum_AHRS_receiver_support_fraction'],
            'Medium AHRS support below the declared input requirement')
    reference_file=physical/'external_physical/offline_only/CALIBRATION_REFERENCE.txt'
    require(sha256_file(reference_file)=='9d48bb497878aafbd17290789560394c72ecafec20c9e0eaff448418695d92bf',
            'Medium-only orientation target changed')
    reference=read_calibration_reference(reference_file,'CALIBRATION_ONLY','20210517',18)
    alignment=onboard_ahrs.fit_alignment(sampled,reference,cutoff,'CALIBRATION_ONLY')
    motion=onboard_ahrs.motion_from_factors(sampled,f,alignment)
    folder=out/'comparators/pads_o_adapted';folder.mkdir(parents=True,exist_ok=True)
    write_json(folder/'INPUT_FRAME_CALIBRATION.json',alignment)
    save_npz(out/'comparators/onboard_inputs'/('MEDIUM_AHRS_MOTION.npz'),motion)
    settings=config['PADS_O']['settings']
    log('PADS-O adaptation: fitting tolerance, GP and LODA on Medium normal FIT only; no PME/GSD input.')
    pads_model,histograms,trials=pads_o_adapted.fit(g,motion,cutoff,settings)
    write_json(folder/'MODEL.json',pads_model);save_npz(folder/'LODA_MODEL.npz',histograms)
    write_csv(folder/'GP_NORMAL_FIT_TRIALS.csv',trials)
    log('PADS-O adaptation fitted %d normal rows; %d LODA projections; GP length %.3g s, nugget %.3g.',
        pads_model['normal_training_rows'],pads_model['LODA']['projections'],pads_model['GP']['length_s'],pads_model['GP']['nugget'])
    rep=load_npz(parent/'external_normal/normal_calibration_drive/NORMAL_PME_REPRESENTATIONS.npz')
    fusion_model=metric_fusion.fit(rep,cutoff,config['metric_fusion_control']['covariance_ridge_fraction'],
        operating['PADS_and_Gaussian_control_normal_FIT_score_quantiles'])
    fusion_folder=out/'comparators/gaussian_metric_fusion';fusion_folder.mkdir(parents=True,exist_ok=True)
    write_json(fusion_folder/'MODEL.json',fusion_model)
    mapping=source_map(config);write_json(out/'audit/PUBLISHED_SOURCE_TO_CODE_AND_ADAPTATIONS.json',mapping)
    operating_path=out/'comparators/REGISTERED_OPERATING_POINTS.json';write_json(operating_path,operating)
    # Freeze both comparator models before any normal-CHECK alarm replay and
    # before even constructing the held AHRS motion adapter.
    fixed=[folder/'MODEL.json',folder/'LODA_MODEL.npz',folder/'INPUT_FRAME_CALIBRATION.json',
        fusion_folder/'MODEL.json',out/'audit/PUBLISHED_SOURCE_TO_CODE_AND_ADAPTATIONS.json',operating_path]
    freeze=dict(stage_number=5,activity_name=NAME,normal_parent=record,physical_parent=physical_record,
        fit_cutoff_ns=cutoff,configuration_sha256=canonical_hash(config),
        proposed_MLP_manifest_sha256=frozen_cfg['payload_manifest_sha256'],
        models=[dict(path=p.relative_to(out).as_posix(),sha256=sha256_file(p)) for p in fixed],
        proposed_model_and_protocol_parent_sha256=config['accepted_normal_parent']['manifest_sha256'],
        models_frozen_before_CHECK_alarm_replay=True,models_frozen_before_held_motion_loading=True,
        held_reference_used=False,held_attack_scores_used=False,normal_CHECK_used_for_selection=False)
    freeze_path=out/'comparators/calibration/FROZEN_BEFORE_CHECK_AND_HELD_REPLAY.json';write_json(freeze_path,freeze)
    trace=pads_o_adapted.run(g,motion,settings,pads_model,histograms)
    save_npz(folder/'NORMAL_TRACE.npz',trace)
    fusion_trace=metric_fusion.run(rep,fusion_model);save_npz(fusion_folder/'NORMAL_TRACE.npz',fusion_trace)
    start,end=int(g['time_ns'][0]),int(g['time_ns'][-1])
    rows=trace_rows(trace,cutoff,config['PADS_O']['id'],'PUBLISHED_METHOD_INPUT_ADAPTATION',start,end)
    rows+=trace_rows(fusion_trace,cutoff,config['metric_fusion_control']['id'],'MATCHED_EVIDENCE_FUSION_CONTROL',start,end)
    require(all(r['normal_alarms']==0 for r in rows if r['fitted_on_this_partition']),
            'Normal-FIT replay does not respect the fitted comparator guard')
    write_csv(out/'results/PUBLISHED_NORMAL_FIT_CHECK.csv',rows)
    for r in rows:
        log('%s %s: normal alarms %d / %.6f h; FA/h %.6f; support %.2f%%.',
            r['method'],r['partition'],r['normal_alarms'],r['unique_full_span_hours'],r['FA_per_hour'],100*r['evidence_support_fraction'])
    # Operational AHRS input preparation only. No held reference or detector
    # invocation occurs for Deep in this activity.
    hg,hf,_=load_drive(physical,DEEP,policy)
    raw,held_source=onboard_ahrs.locate_pinned_csv(root,drive_configs[DEEP]['imu_file'],drive_configs[DEEP]['pinned_input_sha256']['imu'])
    log('Reading Deep native AHRS for fixed input adaptation only; no reference or detector scores.')
    hs=onboard_ahrs.sample_csv(raw,hg['time_ns'])
    require(float(hs['available'].mean())>=config['minimum_AHRS_receiver_support_fraction'],
            'Deep AHRS sensor support below the predeclared requirement')
    hm=onboard_ahrs.motion_from_factors(hs,hf,alignment)
    save_npz(out/'comparators/onboard_inputs/DEEP_AHRS_MOTION.npz',hm)
    source_rows=[dict(drive=MEDIUM,**source,receiver_queries=len(g['time_ns']),AHRS_supported=int(sampled['available'].sum()),
        motion_supported=int(motion['available'].sum()),native_rows=int(sampled['native_rows'])),
        dict(drive=DEEP,**held_source,receiver_queries=len(hg['time_ns']),AHRS_supported=int(hs['available'].sum()),
        motion_supported=int(hm['available'].sum()),native_rows=int(hs['native_rows']))]
    write_json(out/'audit/ONBOARD_AHRS_SOURCE_AND_SUPPORT.json',source_rows)
    suite_manifest=dict(protocol='URBANNAV_EXTERNAL_DGNSS_ROBUSTNESS_V1',
        proposed_method_parent=record,comparator_model_ledger_sha256=sha256_file(freeze_path),
        attack_registration_parent_sha256=config['accepted_normal_parent']['manifest_sha256'],
        selected_comparisons=[dict(id=config['PADS_O']['id'],group='PUBLISHED_METHOD_INPUT_ADAPTATION',faithful_original=False),
            dict(id=config['metric_fusion_control']['id'],group='MATCHED_EVIDENCE_FUSION_CONTROL',original_RF_reproduction=False)],
        exclusions=config['original_methods_not_reproduced'],held_attack_scoring_run=False,
        scoring_requires_registered_full_experiments_stage=True,
        operating_points_path='comparators/REGISTERED_OPERATING_POINTS.json',
        dataset_coverage=dict(UrbanNav='Native-AHRS PADS-O adaptation and Gaussian PME control prepared.',
            TEX_CUP='PADS input mapping is not verified here; no TEX-CUP PADS result is claimed. Gaussian control code is reusable with separately fitted TEX-CUP normal calibration.'),
        boundary='Feasible, explicitly adapted external comparator preparation; original Ceccato/RF methods and original benchmark reproduction remain unclaimed.')
    write_json(out/'comparators/FROZEN_EXTERNAL_COMPARISON_SUITE.json',suite_manifest)
    result=dict(stage_number=5,stage_name='Published Comparators and External Readiness',activity_name=NAME,
        activity_completed=True,parent_artifact=record,readiness_passed=True,
        readiness_scope='FROZEN_EXTERNAL_SUITE_WITH_EXPLICIT_INPUT_ADAPTATION_AND_EXCLUSIONS',
        published_method_adaptations_calibrated=1,matched_fusion_controls_calibrated=1,
        faithful_original_detectors_reproduced=0,published_attack_comparisons_executed=0,
        complete_project_published_SOTA_evidence=False,
        calibration_fit_run=True,training_run=True,neural_training_run=False,context_training_run=False,
        detector_run=True,normal_detector_replay_run=True,held_detector_scoring_run=False,
        held_reference_numeric_read=False,held_fitting=False,normal_CHECK_used_for_selection=False,
        external_evaluation_executed=False,next_stage_started=False,full_experiments_started=False,
        normal_results=rows,AHRS_alignment=alignment,AHRS_sources=source_rows,
        source_mapping='audit/PUBLISHED_SOURCE_TO_CODE_AND_ADAPTATIONS.json',
        comparator_model_ledger_sha256=sha256_file(freeze_path),tests_passed=True,
        unresolved_scientific_evidence=['Registered held attack evaluation and full results release remain to run.',
            'No exact original-paper/SOTA reproduction or SOTA-superiority claim is established by this normal-calibration activity.'])
    write_json(out/'audit/PUBLISHED_COMPARATOR_CALIBRATION_SUMMARY.json',result)
    write_json(out/'audit/READINESS_SUMMARY.json',result)
    (out/'REPORT.md').write_text('# '+NAME+'\n\nThe declared external suite is prepared and frozen. '
        'PADS-O is an explicitly documented native-AHRS input adaptation, not an exact author reproduction. '
        'The Gaussian PME metric-fusion rule is a matched-evidence control, not the original Rothmaier RF detector. '
        'Ceccato and the original RF implementation are excluded with reasons. No held attack was scored.\n',encoding='utf-8')
    log('%s COMPLETED: external comparison models frozen; registered attack evaluation is next.',NAME)
    return result
