"""Named project stages with run records and diagnostic review archives."""
import argparse
import json
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime,timezone
from pathlib import Path
from src.config import load_configuration,is_within,read_config
from src.contracts import ConfigurationError,boundary_smoke_check
from src.utils.provenance import (write_json,source_inventory,git_identity,protected_snapshot,
                                  snapshot_source,make_review_zip,sha256_file)
from src.utils.run_logging import RunLog,append_project_summary
from src.utils.reproducibility import audit_environment

STAGES={'project_setup_and_run_records':'Project Setup and Run Records',
        'verified_data_and_causal_imu_foundation':'Verified Data and Causal IMU Foundation',
        'pme_gsd_and_frozen_reference_reproduction':'PME-GSD and Frozen Reference Reproduction',
        'learning_baselines_and_matched_controls':'Learning, Baselines and Matched Controls',
        'published_comparators_and_external_readiness':'Published Comparators and External Readiness',
        'registered_full_experiments_and_results_release':'Registered Full Experiments and Results Release',
        'independent_detector_comparisons':'Independent Detector Comparisons',
        'urbannav_preprocessing_and_transfer_readiness':'UrbanNav Preprocessing and Transfer Readiness',
        'urbannav_method_and_independent_baseline_evaluation':'UrbanNav Method and Independent Baseline Evaluation',
        'texcup_contribution_ablations':'TEX-CUP Contribution Ablations',
        'texcup_gsd_tradeoff_and_guard_mechanisms':'TEX-CUP GSD Tradeoff and Guard Mechanisms',
        'texcup_effect_across_backbones':'TEX-CUP Effect Across Backbones',
        'texcup_published_detector_comparisons':'TEX-CUP Published Detector Comparisons',
        'texcup_parameter_sensitivity':'TEX-CUP Parameter Sensitivity'}


class Parser(argparse.ArgumentParser):
    def error(self,message):raise ConfigurationError(message)


def parser():
    p=Parser(description='Registered PME-GSD project stages')
    p.add_argument('--config',default='configs/project.yaml')
    p.add_argument('--stage',choices=list(STAGES),default=None)
    p.add_argument('--device',default=None)
    return p


def reviewed_setup(root):
    parents=[]
    for path in (root/'outputs').glob('*/run_manifest.json'):
        try:
            record=json.loads(path.read_text(encoding='utf-8'))
            accepted=record.get('status') in ('STEP01_COMPLETED_REQUIRES_REVIEW','PROJECT_SETUP_AND_RUN_RECORDS_COMPLETED_REQUIRES_REVIEW')
            if not accepted or Path(record.get('project_root','')).resolve()!=root:continue
            environment=json.loads((path.parent/'environment.json').read_text(encoding='utf-8'))
            if not environment.get('later_stage_readiness',{}).get('numpy_smoke_passed'):continue
        except (ValueError,OSError):continue
        parents.append((record.get('ended_utc',''),path,record))
    if not parents:raise ConfigurationError('A completed Project Setup and Run Records run was not found in this project.')
    _,path,record=max(parents,key=lambda item:item[0])
    return dict(stage_name=STAGES['project_setup_and_run_records'],run_id=record['run_id'],
                manifest_path=str(path),manifest_sha256=sha256_file(path),status=record['status'])


def allocate(root,run_id):
    protected_paths=[root/name for name in ('data','test','tests','models','src','configs')]
    try:
        configured=read_config(root/'configs/paths.yaml')['paths']
        for key in ('data','legacy_test','verification_tests','models'):
            value=Path(configured[key]).expanduser()
            protected_paths.append(value if value.is_absolute() else root/value)
    except Exception:pass
    for name in ('outputs','logs'):
        target=(root/name).resolve()
        if not is_within(target,root):raise ConfigurationError('Write directory escapes project: '+str(target))
        for protected in protected_paths:
            if is_within(target,protected) or is_within(protected,target):
                raise ConfigurationError('Write directory overlaps protected content: '+str(target))
    out=root/'outputs'/run_id;out.mkdir(parents=True,exist_ok=False)
    (out/'audit').mkdir();(out/'review').mkdir();(root/'logs').mkdir(exist_ok=True)
    return out,root/'logs/project_runs.txt'


def run_project(project_root,argv=None):
    root=Path(project_root).resolve();argv=list(sys.argv[1:] if argv is None else argv)
    if argv in (['--help'],['-h']):print(parser().format_help());return 0
    key='independent_detector_comparisons'
    try:
        args=parser().parse_args(argv)
        if args.stage:key=args.stage
        else:key=read_config(root/args.config).get('stage',key)
    except Exception:pass
    name=STAGES.get(key,STAGES['verified_data_and_causal_imu_foundation'])
    run_id=name.upper().replace(',','').replace(' ','_')+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:6]
    allocation_error=None
    try:out,summary_path=allocate(root,run_id)
    except Exception:
        allocation_error=traceback.format_exc();out=Path(tempfile.mkdtemp(prefix='GNSS_FOUNDATION_DIAGNOSTIC_'))
        (out/'audit').mkdir();(out/'review').mkdir();summary_path=out/'project_runs.txt'
    transcript=RunLog(out/'run_log.txt',run_id);log=transcript.logger;start=time.perf_counter()
    manifest=dict(release=('GNSS_TEXCUP_PARAMETER_SENSITIVITY_V1' if key=='texcup_parameter_sensitivity' else 'GNSS_TEXCUP_PUBLISHED_COMPARISON_REPAIR_V2' if key=='texcup_published_detector_comparisons' else 'GNSS_TEXCUP_BACKBONE_EFFECT_V1' if key=='texcup_effect_across_backbones' else 'GNSS_TEXCUP_GSD_VALIDATION_V1' if key=='texcup_gsd_tradeoff_and_guard_mechanisms' else 'GNSS_TEXCUP_CONTRIBUTION_ABLATIONS_V1'),stage_name=name,stage_key=key,run_id=run_id,
        project_root=str(root),run_directory=str(out),started_utc=datetime.now(timezone.utc).isoformat(),arguments=argv,
        status='RUNNING',detector_or_training_run=False,next_stage_started=False)
    status=key.upper()+'_FAILED_REQUIRES_REVIEW';exit_code=1;bundle=None;before={};warnings=[]
    try:
        append_project_summary(summary_path,run_id,'STARTED','stage='+name);write_json(out/'run_manifest.json',manifest)
        log.info('%s; only the configured named stage will run.',name);log.info('Results folder: %s',out)
        if allocation_error:raise ConfigurationError('Safe output allocation failed: '+allocation_error)
        args=parser().parse_args(argv);config=Path(args.config);config=config if config.is_absolute() else root/config
        bundle=load_configuration(root,config,args.device,args.stage)
        key=bundle['project']['stage'];name=STAGES[key];manifest.update(stage_name=name,stage_key=key)
        transcript.set_offset(bundle['project']['logging']['utc_offset_minutes']);write_json(out/'config_resolved.yaml',bundle)
        manifest['resolved_config_sha256']=bundle['resolved_config_sha256']
        for protected in ('data','legacy_test'):
            path=Path(bundle['resolved_paths'][protected])
            for writable in (out,summary_path.parent):
                if is_within(writable,path) or is_within(path,writable):raise ConfigurationError('Configured source overlaps write path')
            before[protected]=protected_snapshot(path,bundle['project']['audit']['max_protected_entries'])
        write_json(out/'audit/protected_paths_before.json',before)
        for required in bundle['path_configuration']['required_existing']:
            if not Path(bundle['resolved_paths'][required]).is_dir():raise ConfigurationError('Required existing directory is missing: '+required)
        audit=bundle['project']['audit'];inventory=source_inventory(root,bundle['suite']['scaffold']['expected_files'],audit['max_source_files'],audit['max_source_file_bytes'])
        write_json(out/'audit/source_inventory.json',inventory)
        manifest['source_identity_sha256']=inventory['source_identity_sha256'];manifest['git']=git_identity(root)
        if inventory['missing_expected_files']:warnings.append('Some scaffold files are absent; inspect source_inventory.json.')
        write_json(out/'audit/information_boundary_smoke_check.json',boundary_smoke_check())
        write_json(out/'audit/F5_mechanism_registration.json',dict(status='REGISTERED_NOT_EXECUTED',definition=bundle['suite']['experiment_contract']['F5_declared_span_scale_check']))
        log.info('Auditing current environment; existing packages will remain unchanged.')
        environment=audit_environment(root,bundle['project']['execution'],audit);write_json(out/'environment.json',environment)
        warnings.extend(environment['warnings'])
        log.info('Python %s; NumPy %s; PyTorch %s; available device %s',environment['python']['version'].split()[0],environment['packages']['selected']['numpy'],environment['packages']['selected']['torch'],environment['selected_device'])
        if not environment['requested_device_satisfied']:raise RuntimeError('The explicitly requested CUDA device was not validated')
        if key=='verified_data_and_causal_imu_foundation':
            parent=reviewed_setup(root);manifest['parent_artifact']=parent;write_json(out/'audit/parent_setup.json',parent)
            from src.data.prepare import prepare_foundation
            log.info('Physical data preparation uses CPU NumPy; CUDA is available for later learned models when validated.')
            result=prepare_foundation(root,bundle,out,log.info);manifest['foundation_artifact']=str(out/'foundation/FOUNDATION_MANIFEST.json')
            log.info('Prepared %d variants across %d recordings; no detection experiment ran.',result['attack_variants'],result['original_recordings'])
        elif key=='pme_gsd_and_frozen_reference_reproduction':
            from src.reproduction import reproduce
            manifest['detector_or_training_run']=True
            manifest['training_run']=False
            manifest['execution_mode']='EXACT_SELECTED_CHECKPOINT_REPLAY'
            result=reproduce(root,bundle,out,log.info)
            manifest['parent_artifact']=result['parent_artifact']
            manifest['reproduction_artifact']=str(out/'audit/REPRODUCTION_SUMMARY.json')
        elif key=='learning_baselines_and_matched_controls':
            from src.experiments.runner import run_learning
            manifest.update(detector_or_training_run=True,training_run=True,
                            execution_mode='RECIPE_ALIGNED_LEARNING_AND_REGISTERED_COMPARISONS')
            result=run_learning(root,bundle,out,log.info)
            manifest['parent_artifact']=result['parent_artifact']
            manifest['learning_artifact']=str(out/'audit/LEARNING_SUMMARY.json')
            manifest.update(models_fitted=result['models_fitted'],models_reused=result['models_reused'],
                            models_present=result['models_present'])
        elif key=='texcup_parameter_sensitivity':
            from src.experiments.parameter_sensitivity import run_sensitivity
            manifest.update(stage_number=14,detector_or_training_run=True,
                training_run=False,neural_training_run=False,threshold_calibration_run=True,
                execution_mode='TEXCUP_FROZEN_MODEL_PARAMETER_SENSITIVITY')
            result=run_sensitivity(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],
                sensitivity_artifact=str(out/'audit/SENSITIVITY_SUMMARY.json'),
                sensitivity_passed=result['passed'],original_results_changed=False)
        elif key=='texcup_published_detector_comparisons':
            from src.published_texcup.runner import run_published
            manifest.update(stage_number=13, detector_or_training_run=True,
                training_run=True, neural_training_run=False, threshold_calibration_run=True,
                execution_mode='SOURCE_MAPPED_ADAPTATIONS_AND_FIXED_SENSOR_FOREST_FIT_ONLY')
            result=run_published(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],
                published_comparison_artifact=str(out/'audit/PUBLISHED_COMPARISON_SUMMARY.json'),
                published_comparison_passed=result['passed'], faithful_author_reproductions=0,
                forest_training_run=result.get('forest_training_run', False))
        elif key=='texcup_effect_across_backbones':
            from src.experiments.backbone_effect import run_backbone_effect
            manifest.update(stage_number=12,detector_or_training_run=True,training_run=True,
                execution_mode='FIXED_BACKBONE_MATCHED_SCALE_AND_DECISION_CONTROLS')
            result=run_backbone_effect(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],neural_models_fitted=result['neural_models_fitted'],
                training_run=result['neural_models_fitted']>0,neural_training_run=result['neural_models_fitted']>0,
                threshold_calibration_run=True,
                backbone_effect_artifact=str(out/'audit/BACKBONE_EFFECT_SUMMARY.json'),
                backbone_effect_passed=result['passed'])
        elif key=='texcup_gsd_tradeoff_and_guard_mechanisms':
            from src.experiments.gsd_validation import run_gsd_validation
            manifest.update(stage_number=11, detector_or_training_run=True,
                training_run=False, neural_training_run=False,
                threshold_calibration_run=True, evaluation_threshold_selection=False,
                execution_mode='FROZEN_TEXCUP_GSD_OPERATING_POINTS_AND_GUARD_CONTROLS')
            result=run_gsd_validation(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],
                gsd_validation_artifact=str(out/'audit/GSD_VALIDATION_SUMMARY.json'),
                gsd_validation_passed=result['passed'])
        elif key=='texcup_contribution_ablations':
            from src.experiments.texcup_ablations import run_ablations
            manifest.update(stage_number=10, detector_or_training_run=True,
                training_run=False, neural_training_run=False,
                execution_mode='TEXCUP_FROZEN_MATCHED_COMPONENT_ABLATIONS')
            result=run_ablations(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],
                ablation_artifact=str(out/'audit/TEXCUP_ABLATION_SUMMARY.json'),
                texcup_ablation_checks_passed=result['passed'])
        elif key=='urbannav_method_and_independent_baseline_evaluation':
            from src.experiments.urban_common_evaluation import run_external_comparison
            manifest.update(stage_number=9, detector_or_training_run=True,
                training_run=False, neural_training=False, calibration_fit_run=True,
                execution_mode='FROZEN_WEIGHTS_MEDIUM_NORMAL_CALIBRATION_ALL_384_EXTERNAL_CASES')
            result=run_external_comparison(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],
                external_evaluation_artifact=str(out/'audit/URBANNAV_EXTERNAL_EVALUATION_SUMMARY.json'))
        elif key=='urbannav_preprocessing_and_transfer_readiness':
            from src.data.urban_preprocessing import run_preprocessing
            manifest.update(stage_number=8, detector_or_training_run=True,
                training_run=True, neural_training=False,
                execution_mode='RAW_SENSOR_PREPARATION_MEDIUM_ONLY_CALIBRATION_NO_DETECTOR')
            result=run_preprocessing(root,bundle,out,log.info)
            manifest.update(preprocessing_artifact=str(out/'audit/URBANNAV_PREPROCESSING_SUMMARY.json'),
                context_readiness_checks_passed=result['context_readiness_checks_passed'])
            if not result['context_readiness_checks_passed']:
                warnings.append('Raw preparation completed, but context/plane readiness requires review before detector evaluation.')
        elif key=='independent_detector_comparisons':
            from src.independent.runner import run_independent
            manifest.update(stage_number=7,detector_or_training_run=True,training_run=True,execution_mode='INDEPENDENT_BASELINES_NO_PROPOSED_MODULES')
            result=run_independent(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],independent_comparisons_complete=result['passed'],new_neural_models_fitted=result['new_neural_models_fitted'],independent_artifact=str(out/'audit/COMPETITIVE_BASELINE_SUMMARY.json'))
        elif key=='registered_full_experiments_and_results_release':
            from src.experiments.full_release import run_full_release
            manifest.update(stage_number=6,detector_or_training_run=True,training_run=False,
                execution_mode='FROZEN_MODELS_REGISTERED_FULL_EVALUATION')
            result=run_full_release(root,bundle,out,log.info)
            manifest.update(parent_artifact=result['parent_artifact'],full_experiments_artifact=str(out/'audit/FULL_EXPERIMENT_SUMMARY.json'),
                held_detector_scoring_run=True,neural_training_run=False,full_experiments_completed=result['passed'])
        elif key=='published_comparators_and_external_readiness':
            from src.experiments.readiness import run_readiness
            manifest.update(detector_or_training_run=False,training_run=False)
            result=run_readiness(root,bundle,out,log.info)
            manifest['parent_artifact']=result['parent_artifact']
            manifest['readiness_artifact']=str(out/'audit/READINESS_SUMMARY.json')
            manifest.update(stage_number=5,activity_name=result.get('activity_name'),
                activity_completed=result.get('activity_completed',False),
                readiness_scope=result.get('readiness_scope'),
                published_method_adaptations_calibrated=result.get('published_method_adaptations_calibrated',0),
                faithful_original_detectors_reproduced=result.get('faithful_original_detectors_reproduced',0),
                calibration_fit_run=result.get('calibration_fit_run',False),
                normal_detector_replay_run=result.get('normal_detector_replay_run',False),
                held_detector_scoring_run=result.get('held_detector_scoring_run',False),
                neural_training_run=result.get('neural_training_run',False),
                context_training_run=result.get('context_training_run',False),
                training_run=result.get('training_run',False),
                detector_or_training_run=result.get('training_run',False) or result.get('detector_run',False))
        status=key.upper()+'_COMPLETED_REQUIRES_REVIEW';exit_code=0
        if key=='urbannav_preprocessing_and_transfer_readiness' and not result['context_readiness_checks_passed']:
            status=key.upper()+'_INCOMPLETE_TRANSFER_READINESS';exit_code=2
        if key=='published_comparators_and_external_readiness' and not result['readiness_passed']:
            status=key.upper()+'_INCOMPLETE_REQUIRED_EVIDENCE';exit_code=2
            if result.get('activity_completed',False):
                warnings.append('External Protocol and Normal PME-GSD Calibration completed. Published comparators and held attack scoring remain open; no model retraining ran.')
            else:
                warnings.append('Configured readiness activity saved. Full published comparisons and external detector scoring remain open; no neural training or detector replay ran.')
    except KeyboardInterrupt:
        status=key.upper()+'_INTERRUPTED_REQUIRES_REVIEW';exit_code=130;log.exception('%s interrupted',name)
        write_json(out/'audit/error.json',dict(type='KeyboardInterrupt',traceback=traceback.format_exc()))
    except Exception as error:
        log.exception('%s could not complete: %s',name,error)
        write_json(out/'audit/error.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
    finally:
        try:
            after={k:protected_snapshot(Path(bundle['resolved_paths'][k]),bundle['project']['audit']['max_protected_entries']) for k in before} if bundle else {}
            unchanged={k:before[k]==after[k] for k in before}
            write_json(out/'audit/protected_paths_after.json',dict(top_level_metadata_unchanged=unchanged,after=after,
                       scope='Top-level metadata; full source hashes are verified separately during data preparation.'))
            if unchanged and not all(unchanged.values()):
                status=key.upper()+'_FAILED_REQUIRES_REVIEW';exit_code=1;warnings.append('Protected path metadata changed during execution.')
            snapshot_source(root,out)
        except Exception:
            status=key.upper()+'_FAILED_REQUIRES_REVIEW';exit_code=1;log.exception('Final source/preservation record failed')
        if not (out/'config_resolved.yaml').exists():write_json(out/'config_resolved.yaml',dict(status='NOT_RESOLVED'))
        if not (out/'environment.json').exists():write_json(out/'environment.json',dict(status='NOT_AUDITED',executable=sys.executable))
        for warning in warnings:log.warning('%s',warning)
        manifest.update(status=status,exit_code=exit_code,warnings=warnings,ended_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-start,review_zip=str(out/'review'/(run_id+'_REVIEW.zip')))
        try:append_project_summary(summary_path,run_id,status,'stage='+name+' folder='+str(out))
        except Exception:
            log.exception('Shared log append failed');manifest.update(status=key.upper()+'_FAILED_REQUIRES_REVIEW',exit_code=1);exit_code=1
        write_json(out/'run_manifest.json',manifest)
        log.info('Run status: %s',manifest['status']);log.info('Results folder: %s',out);log.info('REVIEW ZIP to upload: %s',manifest['review_zip'])
        if key=='texcup_parameter_sensitivity':log.info('Parameter sensitivity ended; all settings retained; original results and parameters remain frozen.')
        elif key=='texcup_published_detector_comparisons':log.info('Published comparison ended; original baseline, ablation and backbone outputs remain frozen.')
        elif key=='texcup_effect_across_backbones':log.info('Backbone study ended; original baseline and ablation results remain unchanged.')
        elif key=='texcup_gsd_tradeoff_and_guard_mechanisms':log.info('GSD contribution checks ended; all operating settings retained; no backbone training ran.')
        elif key=='texcup_contribution_ablations':log.info('TEX-CUP ablations ended; original main results and UrbanNav artifacts were not changed.')
        elif key=='urbannav_method_and_independent_baseline_evaluation':log.info('External detector evaluation ended; review the saved tables and evidence.')
        elif key=='urbannav_preprocessing_and_transfer_readiness':log.info('Preprocessing ended; detector evaluation has not started.')
        elif key=='independent_detector_comparisons':log.info('Independent comparison extension ended; original six-stage release remains frozen.')
        elif key=='registered_full_experiments_and_results_release':log.info('Registered suite execution ended; review the saved evidence before making scientific claims.')
        else:log.info('%s has not started.', 'Registered Full Experiments and Results Release' if key=='published_comparators_and_external_readiness' else 'Published Comparators and External Readiness')
        transcript.close()
    try:
        receipt=make_review_zip(out,run_id);print('REVIEW ZIP VERIFIED: {} ({:.2f} MiB)'.format(receipt['path'],receipt['size_bytes']/1048576.))
    except Exception:
        traceback.print_exc();print('Review archive could not be created. Results remain at '+str(out));return 1
    return exit_code
