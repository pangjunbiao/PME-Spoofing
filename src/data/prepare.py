"""Verified Data and Causal IMU Foundation: immutable sources, factors and labels."""
import hashlib
import importlib.util
import io
import json
import math
import unittest
from pathlib import Path

import numpy as np
from src.config import read_config, canonical_hash
from src.data.texcup import (require,read_csv,write_csv,verify_manifest,verify_raw,discover,
                             FrozenEvidence,rtk_normal,child,compare_case_catalogs)
from src.data.operational_loader import load_imu,validate_rtk,load_rtk
from src.imu.calibration import frozen_calibration,FORCE_MEMBER,CONTEXT_MEMBER
from src.imu.factors import causal_prefix,interval_factors
from src.imu.context import motion_context
from src.training.targets import reference_targets,factor_targets
from src.utils.provenance import sha256_file,write_json

NAME='Verified Data and Causal IMU Foundation'


def save_npz(path, values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(str(path),**values)


def load_npz(path):
    with np.load(str(path),allow_pickle=False) as arrays:return {k:arrays[k] for k in arrays.files}


def run_verification_tests(root, out):
    suite=unittest.TestSuite()
    for name in ('test_information_boundary','test_causality_and_support'):
        spec=importlib.util.spec_from_file_location(name,str(root/'tests'/(name+'.py')))
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit'/'verification_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    report=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful())
    write_json(out/'audit'/'verification_tests.json',report)
    require(result.wasSuccessful(), 'Foundation verification tests failed; inspect verification_tests.txt')
    return report


def profile(u, family, rate, direction, cfg):
    u=np.asarray(u,float)
    def smooth(age, duration):
        x=np.clip(age/duration,0.,1.)
        distance=duration*(x**3-.5*x**4)
        distance=np.where(age>=duration,age-.5*duration,distance)
        return np.where(age<=0,0.,distance)
    if family=='LINEAR_RAMP_CONTROL':distance=np.maximum(u,0.)
    else:
        require(family in ('SMOOTH_RAMP','SMOOTH_RATE_CHANGE'), 'Undeclared attack family')
        distance=smooth(u,cfg['ramp_up_s'])
        if family=='SMOOTH_RATE_CHANGE':
            distance=distance+(cfg['rate_change_multiplier']-1)*smooth(u-cfg['rate_change_start_s'],cfg['rate_change_transition_s'])
    return rate*distance[:,None]*np.asarray(direction,float)


def crossing_delay(family, rate, budget, cfg):
    low=0.;high=max(1.,budget/rate+cfg['ramp_up_s'])
    for _ in range(64):
        mid=.5*(low+high)
        value=float(profile([mid],family,rate,[1.,0.],cfg)[0,0])
        if value>=budget:high=mid
        else:low=mid
    return high


def audit_cases(benchmark, roles, normals, cases, cfg, out, log):
    operational=out/'foundation'/'operational'/'RTK';deadline_rows=[];case_rows=[];manifest=[];delay_cache={}
    role_lookup={r['role_id']:r for r in roles}
    for ordinal,row in enumerate(cases,1):
        case_id=row['case_id'];rid=row['role_id'];normal=normals[rid];t=normal['time_ns']
        onset=int(row['protocol_onset_ns']);family=row['family'];rate=float(row['nominal_plateau_rate_mps'])
        require(family in cfg['families'] and rate in cfg['plateau_rates_mps'] and row['direction'] in cfg['directions_EN'], 'Case recipe differs from declared protocol')
        require(int(t[0])<onset<int(t[-1]) and int(t[0])==int(row['first_GNSS_ns']) and int(t[-1])==int(row['last_GNSS_ns']), 'Case history/onset escaped role')
        require(row['base_dependency_group']==rid and row['role']==role_lookup[rid]['role'], 'Case split grouping mismatch')
        labels=load_npz(child(benchmark,row['labels_file']))
        require(np.array_equal(t,labels['time_utc_ns']), 'Label time axis differs: '+case_id)
        expected=profile((t-onset)/1e9,family,rate,cfg['directions_EN'][row['direction']],cfg)
        require(np.allclose(labels['injected_bias_EN_m'],expected,atol=1e-10,rtol=1e-11), 'Declared displacement differs: '+case_id)
        require(np.allclose(labels['injected_bias_norm_m'],np.linalg.norm(expected,axis=1),atol=1e-10,rtol=1e-11), 'Displacement norm differs')
        require(np.all(expected[t<=onset]==0), 'Nonzero pre-onset displacement')
        require(np.array_equal(labels['attack_active'].astype(bool),t>=onset), 'Attack activity label differs')
        values={key:value.copy() for key,value in normal.items()}
        values['position_EN_m']+=expected
        validate_rtk(values)
        # This is OFFLINE dataset generation. Runtime load_rtk receives only this saved five-field view.
        path=operational/'cases'/('case_{:04d}.npz'.format(ordinal));save_npz(path,values);check=load_rtk(path)
        good=normal['usable'];error=float(np.max(np.abs(check['position_EN_m'][good]-normal['position_EN_m'][good]-expected[good])))
        require(error<1e-8, 'Saved RTK injection differs')
        before=t<=onset
        require(np.array_equal(check['position_EN_m'][before],normal['position_EN_m'][before],equal_nan=True),'Pre-onset positions changed')
        require(all(np.array_equal(check[key],normal[key]) for key in ('time_ns','usable','position_scale_m','receiver_mode')), 'Attack changed quality or support')
        relative=path.relative_to(out).as_posix()
        manifest.append(dict(file=relative,bytes=path.stat().st_size,sha256=sha256_file(path),role_id=rid,case_id=case_id))
        case_rows.append(dict(case_id=case_id,role_id=rid,family=family,rate_mps=rate,direction=row['direction'],onset_ns=onset,
                              max_saved_injection_error_m=error,pre_onset_unchanged=True,quality_and_support_unchanged=True,runtime_file=relative))
        for budget in (5.,10.):
            key=(family,rate,budget)
            if key not in delay_cache:delay_cache[key]=crossing_delay(family,rate,budget,cfg)
            delay=delay_cache[key];deadline=onset+int(math.ceil(delay*1e9))
            deadline_rows.append(dict(case_id=case_id,role_id=rid,role=row['role'],family=family,rate_mps=rate,
                                      error_budget_m=budget,onset_ns=onset,deadline_ns=deadline,deadline_delay_s=delay,
                                      recording_end_ns=int(t[-1]),deadline_observed_in_recording=deadline<=int(t[-1]),
                                      observations_strictly_before_deadline=int(np.sum((t>onset)&(t<deadline))),
                                      has_full_180s_followup=onset+int(180e9)<=int(t[-1])))
        if len(case_rows)%96==0:log('Verified and saved RTK histories: %d / %d',len(case_rows),len(cases))
    write_csv(out/'audit'/'attack_case_checks.csv',case_rows)
    write_csv(out/'foundation'/'offline_only'/'case_deadlines.csv',deadline_rows)
    write_csv(out/'foundation'/'operational_manifest.csv',manifest)
    return case_rows,deadline_rows


def prepare_foundation(root, bundle, out, log):
    config=read_config(root/'configs/data/texcup.yaml')
    attack=read_config(root/'configs/attacks/existing_v1.yaml')
    unseen=read_config(root/'configs/attacks/unseen_evaluation.yaml')
    require(config['receiver']=='RTK_ONLY' and config['refitting'] is False,'Selected foundation is frozen and RTK-only')
    require(config['read_only_sources'] is True and config['require_reviewed_setup'] is True,'Source preservation and reviewed setup are required')
    require(config['imu_hold_seconds']==.02 and config['horizons_seconds']==[1.,2.,5.], 'Registered IMU support/horizons differ')
    require(attack['error_budgets_m']==[5.,10.] and attack['maximum_training_target_delay_seconds']==180.,'Registered budget/horizon definition differs')
    require(unseen['status']=='REGISTERED_NOT_GENERATED_OR_SCORED' and unseen['model_selection_permitted'] is False,'Unseen recipes cannot enter fitting or scoring here')
    write_json(out/'audit'/'foundation_configuration.json',dict(data=config,existing_attacks=attack,unseen_attacks=unseen))
    checks=run_verification_tests(root,out);log('Foundation physical/interface checks passed: %d',checks['tests_run'])
    sources=discover(root,bundle['resolved_paths'],config)
    write_json(out/'audit'/'source_locations.json',{k:str(v) for k,v in sources.items()})
    identity=json.loads((sources['benchmark']/'metadata/source_identity.json').read_text(encoding='utf-8'))
    require(identity['manifest_sha256']==config['identities']['foundation_manifest_sha256'],'Benchmark lineage differs from normal foundation')
    raw=verify_raw(sources['raw']);write_json(out/'audit'/'raw_source_verification.json',raw)
    before={}
    for name,marker in [('foundation','PACKAGE_MANIFEST.csv'),('benchmark','DATASET_MANIFEST.csv')]:
        before[name]=verify_manifest(sources[name],marker,log)
        write_csv(out/'audit'/(name+'_source_files.csv'),before[name])
    evidence=FrozenEvidence(sources['evidence'])
    try:
        benchmark=sources['benchmark'];roles=read_csv(benchmark/'metadata/role_support.csv');cases=read_csv(benchmark/'metadata/case_manifest.csv')
        require(len(roles)==3 and len(cases)==attack['expected_cases'],'Expected three roles and all declared variants')
        require(len({r['case_id'] for r in cases})==len(cases),'Duplicate case IDs')
        require(canonical_hash(json.loads((benchmark/'metadata/protocol_config.json').read_text()))==canonical_hash(attack['protocol']), 'Attack protocol identity differs')
        require(evidence.csv('original_protocol_metadata/role_support.csv')==roles,'Frozen role metadata differs')
        frozen_cases=evidence.csv('original_protocol_metadata/case_manifest.csv')
        case_comparison,case_details=compare_case_catalogs(cases,frozen_cases,before['benchmark'])
        case_comparison['current_case_catalog_sha256']=sha256_file(benchmark/'metadata/case_manifest.csv')
        case_comparison['frozen_case_catalog_sha256']=hashlib.sha256(evidence.zip.read('original_protocol_metadata/case_manifest.csv')).hexdigest()
        write_json(out/'audit'/'case_metadata_comparison.json',case_comparison)
        write_csv(out/'audit'/'case_metadata_comparison.csv',case_details)
        require(case_comparison['passed'],'Case metadata/source binding failed: '+'; '.join(case_comparison['errors'][:3]))
        log('Case definitions verified: %d; current files remain bound to their own verified hashes.',case_comparison['compared_cases'])
        models,forest,training=frozen_calibration(evidence,config['identities'])
        destination=out/'foundation'/'frozen_models';destination.mkdir(parents=True,exist_ok=True)
        (destination/'imu_force_model.json').write_bytes(evidence.zip.read(FORCE_MEMBER))
        (destination/'imu_context_model.npz').write_bytes(evidence.zip.read(CONTEXT_MEMBER))
        write_json(destination/'imu_context_training.json',training)
        write_json(destination/'reuse_ledger.json',dict(mode='VERIFIED_FROZEN_REFERENCE_REUSE',force_refitted=False,context_refitted=False,
                  source_evidence_sha256=config['identities']['frozen_evidence_sha256'],training_provenance=training,
                  note='Historical training metadata are retained verbatim, including their original source identity. Numerical factor reproduction is checked separately.'))
        natives={};normals={};role_reports=[];regressions=[];model=models['CALIBRATED_FACTOR']
        fit_roles=[r for r in roles if r['role']=='DEVELOPMENT_FIT'];require(len(fit_roles)==1,'One normal FIT role required')
        fit_end=int(fit_roles[0]['first_GNSS_ns'])+int(.6*(int(fit_roles[0]['last_GNSS_ns'])-int(fit_roles[0]['first_GNSS_ns'])))
        require(int(training['training_boundary_ns'])==fit_end,'Frozen context training boundary differs')
        for role in roles:
            rid=role['role_id'];day=role['source_day'];log('Preparing physical foundation: %s',role['role'])
            require(sum(c['role_id']==rid for c in cases)==attack['cases_per_role'],'Case count differs for '+rid)
            normal=validate_rtk(rtk_normal(benchmark,role,evidence));q=normal['time_ns'];normals[rid]=normal
            require(len(q)==config['required_role_rows'][role['role']],'Role GNSS row count differs')
            frozen_normal=evidence.npz('normal_operational_inputs/RTK/'+rid+'.npz')
            for key in normal:
                if normal[key].dtype.kind in 'fc':
                    require(np.allclose(normal[key],frozen_normal[key],atol=2e-7,rtol=1e-10,equal_nan=True),'RTK source recreation differs: '+key)
                else:require(np.array_equal(normal[key],frozen_normal[key]),'RTK source mask/time differs: '+key)
            save_npz(out/'foundation'/'operational'/'RTK'/'normal'/(rid+'.npz'),normal)
            if day not in natives:
                natives[day]=load_imu(benchmark/'common/IMU'/day/'IMU_native.npz')
                require(len(natives[day]['time_ns'])==config['expected_native_rows'][day],'Native IMU row count differs')
            imu=natives[day];t=imu['time_ns']
            calibration=json.loads((benchmark/'common/startup'/day/'limited_calibration.json').read_text())
            require(all(calibration['gates'].values()),'Trusted startup gates did not pass')
            require(int(calibration['available_time_ns'])<=int(q[0]),'Startup calibration is unavailable at role start')
            calmask=(t>=int(calibration['start_time_ns']))&(t<=int(calibration['available_time_ns']))&((imu['row_flags']&31)==0)
            require(int(calmask.sum())==int(calibration['native_IMU_samples']),'Startup sample accounting differs')
            require(np.allclose(imu['gyro_radps'][calmask].mean(0),calibration['effective_gyro_zero_native_radps'],atol=1e-12,rtol=1e-9),'Startup gyro centering differs')
            first=int(np.searchsorted(t,q[0],side='right')-1);stop=int(np.searchsorted(t,q[-1],side='right'))
            require(first>=0 and int(t[first])>=int(role['requested_start_ns']),'No allowed past IMU at role boundary')
            prefix=causal_prefix(t,imu['force_mps2'],imu['gyro_radps'],imu['row_flags'],q,first,stop,
                                 np.asarray(calibration['effective_gyro_zero_native_radps']),hold_s=config['imu_hold_seconds'],
                                 log=lambda message:log('%s',message))
            factors={h:interval_factors(prefix,model,h) for h in config['horizons_seconds']}
            for horizon,values in factors.items():
                save_npz(out/'foundation'/'factors'/(rid+'__'+str(int(horizon))+'s.npz'),values)
            f=factors[1.];old=evidence.npz('frozen_M1_factors/'+rid+'__1s.npz');tolerance=config['factor_regression_tolerance']
            for key in f:
                require(key in old and f[key].shape==old[key].shape,'Frozen factor schema differs: '+key)
                if f[key].dtype.kind in 'fc':
                    valid=np.isfinite(f[key])&np.isfinite(old[key]);difference=float(np.max(np.abs(f[key][valid]-old[key][valid]))) if valid.any() else 0.
                    passed=bool(np.allclose(f[key],old[key],equal_nan=True,**tolerance))
                else:difference=0.;passed=bool(np.array_equal(f[key],old[key]))
                regressions.append(dict(role_id=rid,field=key,maximum_absolute_difference=difference,passed=passed))
                write_csv(out/'audit'/'factor_regression.csv',regressions)
                require(passed,'Recomputed native factors differ from frozen reference: '+rid+' '+key)
            context=motion_context(f,forest);save_npz(out/'foundation'/'context'/(rid+'.npz'),context)
            supported=f['available'];orth=f['delta_R'][supported]
            ortho_error=float(np.max(np.abs(orth.transpose(0,2,1)@orth-np.eye(3)))) if len(orth) else 0.
            require(ortho_error<1e-6,'Relative rotation lost orthogonality')
            if role['role']=='DEVELOPMENT_FIT':
                reference=reference_targets(benchmark,role,q)
                for horizon,values in factors.items():
                    save_npz(out/'foundation'/'offline_only'/'fit_targets'/(str(int(horizon))+'s_force_targets.npz'),
                             factor_targets(reference,values,calibration['local_normal_gravity_mps2'],fit_end))
                speed=reference['horizontal_speed_mps'];mask=reference['exact']&(q<=fit_end)&((speed<.15)|(speed>1.))&context['feature_context_supported']
                save_npz(out/'foundation'/'offline_only'/'fit_targets'/'imu_context_labels.npz',
                         dict(time_ns=q,fit_target_available=mask,low_motion_label=(speed<.15).astype(np.uint8)))
            dt=np.r_[np.nan,np.diff(q)/1e9];span=(int(q[-1])-int(q[0]))/1e9
            role_reports.append(dict(role_id=rid,role=role['role'],GNSS_rows=len(q),GNSS_supported=int(normal['usable'].sum()),
                normal_span_hours=span/3600,native_IMU_samples_used=stop-first,
                first_native_IMU_ns=int(t[first]),last_native_IMU_ns=int(t[stop-1]),
                factors_available=int(supported.sum()),factor_unavailable=int((~supported).sum()),
                context_supported=int(context['feature_context_supported'].sum()),vertical_proxy_available=int(context['ready'].sum()),
                rotation_orthogonality_error=ortho_error,maximum_GNSS_gap_s=float(np.nanmax(dt)),
                reference_numeric_read=role['role']=='DEVELOPMENT_FIT',shared_trusted_startup=True,independent_blind_test=False))
            log('Completed %s: %d GNSS rows; %d supported local factors; %d available vertical proxies',role['role'],len(q),int(supported.sum()),int(context['ready'].sum()))
        for a in range(len(roles)):
            for b in range(a+1,len(roles)):
                if roles[a]['source_day']==roles[b]['source_day']:
                    require(int(roles[a]['last_GNSS_ns'])<int(roles[b]['first_GNSS_ns']) or int(roles[b]['last_GNSS_ns'])<int(roles[a]['first_GNSS_ns']), 'Same-day role time supports overlap')
                    ra,rb=role_reports[a],role_reports[b]
                    require(ra['last_native_IMU_ns']<rb['first_native_IMU_ns'] or rb['last_native_IMU_ns']<ra['first_native_IMU_ns'], 'Same-day native IMU supports overlap')
        case_rows,deadlines=audit_cases(benchmark,roles,normals,cases,attack['protocol'],out,log)
        write_csv(out/'audit'/'role_summary.csv',role_reports);write_csv(out/'audit'/'factor_regression.csv',regressions)
        write_csv(out/'foundation'/'role_support.csv',roles);write_csv(out/'foundation'/'offline_only'/'case_manifest.csv',cases)
        write_json(out/'audit'/'reference_access.json',dict(numeric_reference_roles=['DEVELOPMENT_FIT'],purposes=['offline normal FIT force/context targets'],
                   held_role_reference_numerically_opened=False,integrity_hashing_is_not_a_predictor_input=True,monitoring_reference_inputs=False))
        write_json(out/'audit'/'unseen_recipe_registration.json',unseen)
    finally:evidence.close()
    log('Rechecking unchanged source contents after preparation...')
    for name,marker in [('foundation','PACKAGE_MANIFEST.csv'),('benchmark','DATASET_MANIFEST.csv')]:
        require(verify_manifest(sources[name],marker,log)==before[name],'Source content changed during preparation')
    require(verify_raw(sources['raw'])==raw,'Raw source changed')
    require(sha256_file(sources['evidence'])==config['identities']['frozen_evidence_sha256'],'Frozen evidence changed')
    evaluation_roles={'DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'}
    summary=dict(stage_name=NAME,status='VERIFIED_DATA_AND_CAUSAL_IMU_FOUNDATION_COMPLETED_REQUIRES_REVIEW',
        source_contents_unchanged=True,original_recordings=2,attack_variants=len(case_rows),
        variants_per_role=attack['cases_per_role'],evaluation_variants=attack['evaluation_cases'],
        independent_attack_drives=False,training_run=False,detector_run=False,fresh_calibration_fit=False,
        normal_exposure_hours_all_roles=sum(r['normal_span_hours'] for r in role_reports),
        normal_exposure_hours_evaluation_roles=sum(r['normal_span_hours'] for r in role_reports if r['role'] in evaluation_roles),
        full_10m_followup_cases=sum(r['deadline_observed_in_recording'] for r in deadlines if r['error_budget_m']==10),
        full_10m_followup_evaluation_cases=sum(r['deadline_observed_in_recording'] for r in deadlines if r['error_budget_m']==10 and r['role'] in evaluation_roles),
        verification_tests=checks,factor_fields_verified=len(regressions),role_summary=role_reports,
        foundation_directory=str(out/'foundation'),sources={k:str(v) for k,v in sources.items()},
        source_identities=config['identities'],later_detector_stage_started=False,
        interpretation='Preparation and regression checks only; no new detection results or universal confidence guarantee.')
    write_json(out/'foundation'/'FOUNDATION_MANIFEST.json',summary)
    write_json(out/'audit'/'foundation_summary.json',summary)
    write_json(out/'foundation'/'INPUT_CONTRACT.json',dict(
        operational_GNSS_fields=['time_ns','position_EN_m','usable','position_scale_m','receiver_mode'],
        position_frame='Fixed role-origin EN coordinates from official unaided RTK; not ATLANS reference.',
        time_units='Recorded UTC int64 nanoseconds; no fitted clock shift or arrival-latency guarantee.',
        IMU_force_units='m/s^2 in native sensor axes',IMU_gyro_units='rad/s in native sensor axes',
        factor_frame='IMU body frame at interval anchor; beta is integrated specific force and retains gravity.',
        factor_velocity_claim=False,force_bias_correction='Fixed effective normal-FIT correction; not online full bias identification.',
        support='Honor availability. Do not turn unsupported evidence into zero-error evidence.',
        empirical_region='Frozen historical empirical shape; not a physical confidence or false-alarm guarantee.',
        offline_only=['fit_targets','case_manifest','case_deadlines','source reference'],
        case_routing='Use operational_manifest.csv. Case IDs/filenames are routing metadata, never model features.'))
    lines=['# Verified Data and Causal IMU Foundation','',
           'Source files were verified before and after preparation. No detector or training ran.','',
           '- Original recordings: 2; synthetic variants: 1152 (384 per role).',
           '- Evaluation variants: 768; these are variants of two inspected drives, not independent attack recordings.',
           '- Native IMU factors were recomputed and compared field by field with the frozen reference.',
           '- Official RTK inputs were recreated from receiver exports; original observations remain unchanged.',
           '- Full generated operational histories remain under foundation/operational/RTK/.',
           '- Offline FIT targets and attack deadlines remain under foundation/offline_only/.',
           '- REVIEW ZIP contains all factor/context outputs and diagnostic tables, excluding duplicate per-case GNSS histories.',
           '- PME-GSD and Frozen Reference Reproduction has not started.','']
    (out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return summary
