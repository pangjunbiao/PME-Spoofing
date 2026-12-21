"""Stage 6: complete registered evaluation, frozen provenance and review release."""
import io
import json
import time
import unittest
from pathlib import Path
import shutil
import numpy as np
from src.config import read_config
from src.utils.provenance import write_json,sha256_file
from src.data.texcup import read_csv,write_csv
from src.experiments.release_support import (require,verify_parent,ChunkCache,source_signature,inference_cache_signature,load_npz)
from src.experiments.external_normal import verify_physical_parent,load_drive,MEDIUM
from src.experiments.published_calibration import verify_normal_parent
from src.experiments.external_evaluation import prepare_models,run_external,representations,unpack
from src.experiments.texcup_release import run_texcup
from src.evidence import pme
from src.training.calibrate import load_frozen
from src.detection import gsd
from src.baselines.published import pads_o_adapted
from src.reporting.release_report import make_tables,figures,final_report

NAME='Registered Full Experiments and Results Release'


def run_tests(out):
    suite=unittest.TestSuite()
    for name in ['test_release_protocol','test_budget_and_delay_metrics','test_alarm_state_rules','test_pads_source_core','test_published_execution']:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/full_release_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    record=dict(tests_run=result.testsRun,passed=result.wasSuccessful(),errors=len(result.errors),failures=len(result.failures))
    write_json(out/'audit/full_release_tests.json',record);require(result.wasSuccessful(),'Registered release tests failed')
    return record


def verify_f5(parent,out):
    rows=read_csv(parent/'audit/F5_declared_span_scale.csv');verified=[]
    for r in rows:
        role=r['role'];name=r['matrix_artifact'];path=parent/'audit/F5_fixed_design'/role/name
        if not path.is_file():
            hits=list((parent/'audit/F5_fixed_design').rglob(name));hits=[p for p in hits if role in str(p)]
            require(len(hits)==1,'Ambiguous F5 artifact');path=hits[0]
        a=load_npz(path);q=a['noise_basis'];before=a['B_before'];after=a['B_after']
        rb=before-q@(q.T@before);ra=after-q@(q.T@after)
        require(np.allclose(rb,a['projected_before'],rtol=1e-7,atol=1e-8) and np.allclose(ra,a['projected_after'],rtol=1e-7,atol=1e-8),'Stored F5 projection differs')
        error=float(np.max(np.abs(ra-rb)));require(error<=float(r['numeric_tolerance']),'F5 declared-span invariance failed')
        x=dict(r);x['release_matrix_recomputed']=True;x['release_projection_max_difference']=error;verified.append(x)
    require(len(verified)==81,'Expected 81 accepted TEX-CUP F5 matrix checks')
    write_csv(out/'results/F5_TEX_CUP_DECLARED_SPAN_SCALE.csv',verified)
    return verified


def runtime_benchmarks(root,out,physical,comparator,prepared,log):
    models,nets,rules,nc=prepared;model=models[1.][0]
    g,f,c=load_drive(physical,MEDIUM,nc['receiver_protocol'])
    rows=[]
    for repeat in range(3):
        start=time.perf_counter()
        geometry=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
        rep=representations(g,f,c,g['position_EN_m'][None],model['scale_floors'],geometry,nets,model['normal_transform'])
        result=gsd.run(rep['short_time_ns'],rep['long_time_ns'],unpack(rep),rep['long_positive'],rep['short_positive'],rep['long_motion_bin'],model)
        elapsed=time.perf_counter()-start
        rows.append(dict(method='PME_GSD_SELECTED',repeat=repeat+1,epochs=len(g['time_ns']),wall_s=elapsed,ms_per_receiver_epoch=elapsed*1000/len(g['time_ns']),
            scope='Offline one-history PME+MLP+GSD processing, including geometry construction; cached causal M1/context; not certified sensor-to-alarm latency'))
    write_csv(out/'results/PROCESSING_COST.csv',rows)
    model_rows=[]
    for branch,ensemble in nets.items():
        count=sum(v.size for n in ensemble for v in n.values());size=sum(v.nbytes for n in ensemble for v in n.values())
        model_rows.append(dict(model='SELECTED_MLP_'+branch.upper(),replicas=len(ensemble),parameters=count,array_bytes=size,representation='float64 deployed NumPy tensors'))
    write_csv(out/'results/SELECTED_MODEL_SIZE.csv',model_rows)
    # Readout-only latency is separately named; histories are already formed.
    from src.models.readouts import predict,pack_inputs,expose_quality_factors,windows
    long_n=nets['long'][0]['W1'].shape[0];short_n=nets['short'][0]['W1'].shape[0]
    samples=[]
    for name,n,ensemble in [('LONG',long_n,nets['long']),('SHORT',short_n,nets['short'])]:
        if name=='LONG':
            runtime={k[5:]:v for k,v in rep.items() if k.startswith('long_')};runtime['time_ns']=rep['long_time_ns']
            inp=pack_inputs(runtime,model['normal_transform'],'heading_first_protected',True)
            expose_quality_factors(inp,runtime,model['normal_transform']);history,ok=windows(inp)
            index=int(np.flatnonzero(ok[0])[-1]);x=history[:,index:index+1]
        else:
            index=int(np.flatnonzero(rep['short_available'][0])[-1]);x=rep['short_features'][:,index-12:index+1][:,None]
        require(x.shape[-2]*x.shape[-1]==n,'Runtime benchmark history dimension differs')
        times=[]
        for i in range(220):
            start=time.perf_counter();predict(ensemble,x);elapsed=time.perf_counter()-start
            if i>=20:times.append(elapsed*1000)
        samples.append(dict(component=name+'_MLP_ENSEMBLE',median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),samples=len(times),scope='Readout only; one already-formed feature history; excludes sensors, physical evidence and sequential state'))
    write_csv(out/'results/READOUT_ONLY_LATENCY.csv',samples)
    log('Processing cost and exact deployed MLP parameter/byte counts saved; CPU NumPy inference, no new training.')


def run_full_release(root,bundle,out,log):
    log('Stage 6 activity: %s',NAME)
    config=read_config(root/'configs/experiments/full_release.yaml')
    require(config['stage_number']==6 and config['activity_name']==NAME,'Full release identity differs')
    free=shutil.disk_usage(root).free/(1024.**3)
    require(free>=config['minimum_free_space_GiB'],'Full replay needs at least %.1f GiB free; %.2f GiB available. Existing runs remain unchanged.'%(config['minimum_free_space_GiB'],free))
    require(config['representation_batch_streams'] in range(1,33) and config['PADS_workers'] in range(1,9),'Invalid execution batch/workers')
    require(config['weight_sensitivity_scales_m']==[.5,1.,2.],'Declared weight sensitivity changed')
    operating=read_config(root/'configs/evaluation/operating_points.yaml')
    require(config['GSD_long_guard_multipliers']==operating['GSD_long_guard_multipliers'],'Registered guard grid differs')
    tests=run_tests(out)
    comparator,cr=verify_parent(root,config['accepted_comparator_parent'],log)
    learning,lr=verify_parent(root,config['accepted_learning_parent'],log)
    require(json.loads((comparator/'audit/PUBLISHED_COMPARATOR_CALIBRATION_SUMMARY.json').read_text())['readiness_passed'],'Comparator preparation was not accepted')
    pcfg=read_config(root/'configs/comparisons/published_execution.yaml')
    normal,ns,nr=verify_normal_parent(root,pcfg['accepted_normal_parent'],log)
    nc=read_config(root/'configs/data/external_normal.yaml')
    physical,ps,pr=verify_physical_parent(root,nc['accepted_physical_parent'],log)
    fc=read_config(root/'configs/method/frozen_reference.yaml')
    foundation,fr=verify_parent(root,fc['accepted_parent'],log)
    # The fixed comparator inference source itself must match its accepted run.
    critical=['src/baselines/published/loda.py','src/baselines/published/pads_o_adapted.py','src/baselines/published/pads_core.py',
        'src/baselines/published/metric_fusion.py','src/models/readouts.py','src/detection/gsd.py','src/evidence/pme.py','src/evidence/short_physics.py']
    for name in critical:require(sha256_file(root/name)==sha256_file(comparator/'code_snapshot'/name),'Frozen inference code changed: '+name)
    prepared=prepare_models(root,out,normal,physical,learning,config,log)
    parents=dict(comparator=cr,learning=lr,normal=nr,physical=pr,foundation=fr)
    signature=source_signature(root,config,parents)
    ledger=out/'protocol/REGISTRATION_FROZEN_BEFORE_HELD_SCORES.json'
    write_json(ledger,dict(signature=signature,parents=parents,configuration=config,operating_points=operating,
        external_calibration_variants_sha256=sha256_file(out/'calibration/EXTERNAL_FROZEN_VARIANTS.json'),
        primary_model_selection='Original selected checkpoint and original primary guards; no held-outcome selection.',
        inference_receives_reference_labels_onset=False,attack_generation_uses_declared_recipes=True,
        held_attack_scores_used_for_fitting=False,reference_evaluation_scheduled_after_inference=True,
        synthetic_attack_variants_not_independent_vehicle_drives=True))
    frozen_sha=sha256_file(ledger)
    cache_signature=inference_cache_signature(root,config,parents,sha256_file(out/'calibration/EXTERNAL_FROZEN_VARIANTS.json'))
    cache=ChunkCache(root,out,cache_signature,config['resume_verified_chunks'])
    write_json(out/'protocol/INFERENCE_CACHE_IDENTITY.json',dict(signature=cache_signature,
        report_only_changes_excluded=True,full_run_source_immutability_checked_separately=True))
    write_json(out/'audit/PARENT_BINDINGS.json',parents)
    shutil.copyfile(comparator/'comparators/FROZEN_EXTERNAL_COMPARISON_SUITE.json',out/'protocol/PUBLISHED_COMPARATOR_COVERAGE_AND_EXCLUSIONS.json')
    shutil.copyfile(normal/'external_normal/TRANSFER_SCOPE.json',out/'protocol/EXTERNAL_TRANSFER_SCOPE.json')
    log('Stage 6 registration frozen. Replaying all TEX-CUP policies, then all 384 registered Deep attacks; no seed/threshold selection on evaluation.')
    texcup=run_texcup(root,out,learning,config,log)
    f5=verify_f5(learning,out)
    external=run_external(root,out,(normal,physical,comparator),config,cache,prepared,log)
    require(sha256_file(ledger)==frozen_sha,'Registered protocol changed during inference')
    # Explicit inference-completion boundary before held reference values open.
    write_json(out/'audit/OPERATIONAL_INFERENCE_COMPLETED.json',dict(completed=True,protocol_sha256=frozen_sha,
        external_registered_cases=384,TEX_CUP_method_cohort_regressions=texcup['regression_checks'],
        reference_not_supplied_to_inference=True,models_or_settings_selected_from_held_results=False))
    from src.evaluation.reference_error import run_reference_evaluation
    reference=run_reference_evaluation(root,out,foundation,physical,external,texcup,config,log)
    runtime_benchmarks(root,out,physical,comparator,prepared,log)
    from src.reporting.release_diagnostics import diagnostic_tables
    diagnostic=diagnostic_tables(root,out,foundation,physical,comparator,learning,external)
    # Copy fields common to the independent fixed-design checks for plot sources.
    ext_f5=read_csv(out/'results/F5_EXTERNAL_DECLARED_SPAN_SCALE.csv')
    common=[k for k in f5[0] if k in ext_f5[0]]
    write_csv(out/'results/F5_ALL_DECLARED_SPAN_SCALE.csv',[{k:r[k] for k in common} for r in f5+ext_f5])
    make_tables(out);made=figures(out) if config['generate_figures'] else []
    write_json(out/'audit/F5_mechanism_registration.json',dict(status='EXECUTED_PASSED',TEX_CUP_checks=len(f5),external_checks=len(ext_f5),
        total=len(f5)+len(ext_f5),protected_unfloored_floor_and_final_scales_reported=True,matrix_projection_rechecked=True))
    # Verify protocol/config/model immutability once more after offline evaluation.
    require(sha256_file(ledger)==frozen_sha,'Offline evaluation changed the protocol')
    registration=json.loads(ledger.read_text())
    require(sha256_file(out/'calibration/EXTERNAL_FROZEN_VARIANTS.json')==registration['external_calibration_variants_sha256'],'Frozen calibration variants changed')
    require(source_signature(root,config,parents)==signature,'Code or configuration changed while the run was active; restart with the final source')
    summary=dict(stage_number=6,stage_name=NAME,passed=True,parent_artifact=cr,parents=parents,tests=tests,
        TEX_CUP_policy_regression_checks=texcup['regression_checks'],TEX_CUP_registered_methods_per_repetition=31,TEX_CUP_complete_repetitions=3,
        selected_checkpoint_preserved_separately=True,external_registered_attack_variants=384,external_onset_groups=8,
        external_physical_drives=1,external_primary_summary=external['summary'],
        neural_training_run=False,normal_calibration_variants_fit_on_Medium_only=True,held_results_used_for_selection=False,
        protocol_sha256=frozen_sha,resumed_verified_chunks=cache.reused,reference_evaluation=reference,figures=made,diagnostic_tables=diagnostic,
        F5_checks=len(f5)+len(ext_f5),scope='COMPLETE_DECLARED_SUITE_WITH_PUBLISHED_INPUT_ADAPTATION_AND_EXCLUSIONS',
        faithful_original_detectors_reproduced=0,universal_SOTA_superiority_established=False,
        independent_blind_RF_attack_validation=False,scientific_conclusion_requires_result_review=True,next_stage_started=False)
    write_json(out/'audit/FULL_EXPERIMENT_SUMMARY.json',summary);final_report(out,summary)
    log('Registered full experiment suite completed: %d TEX-CUP regressions, 384 Deep attack recipes, %d F5 checks and %d figures.',texcup['regression_checks'],len(f5)+len(ext_f5),len(made))
    return summary
