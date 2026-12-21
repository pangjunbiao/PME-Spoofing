"""Frozen-weight external evaluation after the reviewed raw-data preparation.

Medium calibrates normal nuisance quantities and guards. All source architecture,
weights, statistical windows and working parameters stay fixed. Independent
baselines run in a clean subprocess without proposed features or modules.
"""
import copy
import io
import json
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

from src.config import read_config, canonical_hash
from src.utils.provenance import write_json, sha256_file
from src.data.texcup import read_csv, write_csv
from src.experiments.release_support import verify_parent, load_npz, save_npz
from src.experiments.external_normal import fit_floors, fit_decision_model, MEDIUM, DEEP
from src.experiments.external_evaluation import representations, unpack
from src.evidence import pme
from src.evidence.mechanism import declared_span_check
from src.models import readouts
from src.detection import gsd
from src.training.calibrate import load_frozen, fit_normal_transform
from src.evaluation.release_metrics import evaluate, curves, deadlines_for
from src.evaluation.conditions import motion_proxy

NAME = 'UrbanNav Method and Independent Baseline Evaluation'
METHODS = ('CUSUM','EWMA','SR','DIRECT','MLP','CFC','PME_GSD_SELECTED')
LABELS = dict(CUSUM='CUSUM', EWMA='EWMA', SR='Shiryaev–Roberts', DIRECT='Single-window',
              MLP='MLP', CFC='CfC', PME_GSD_SELECTED='PME–GSD')


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def tests(root, out):
    suite = unittest.TestSuite()
    for module in ('test_urban_common_evaluation','test_receiver_stream',
                   'test_external_normal','test_causality_and_support','test_release_protocol'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+module))
    stream = io.StringIO(); result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    (out/'audit/EXTERNAL_EVALUATION_TESTS.txt').write_text(stream.getvalue(), encoding='utf-8')
    record = dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
                  failures=len(result.failures), errors=len(result.errors))
    write_json(out/'audit/EXTERNAL_EVALUATION_TESTS.json', record)
    require(record['passed'], 'External evaluation checks failed; inspect the test transcript')
    return record


def load_prepared(parent, name):
    folder = parent/'prepared/operational'/name
    g = load_npz(folder/'GNSS_NORMAL.npz')
    f = load_npz(folder/'CAUSAL_IMU_FACTORS_1s.npz')
    c = load_npz(folder/'IMU_ONLY_CONTEXT.npz')
    require(np.array_equal(g['time_ns'],f['time_ns']) and np.array_equal(g['time_ns'],c['time_ns']),
            'Prepared method input clocks differ')
    return g, f, c


def load_cases(parent, g):
    records = read_csv(parent/'prepared/offline_only/CASE_MANIFEST.csv')
    require(len(records) == 384 and len({r['case_id'] for r in records}) == 384,
            'All 384 accepted external histories are required')
    cases = []
    for r in records:
        r = dict(r, role_id='urbannav_hk_deep_urban_1__INSPECTED_EXTERNAL_EVALUATION',
                 role='INSPECTED_EXTERNAL_EVALUATION')
        r['protocol_onset_ns'] = int(r['protocol_onset_ns'])
        r['nominal_plateau_rate_mps'] = float(r['nominal_plateau_rate_mps'])
        r.update(motion_proxy(g['time_ns'],g['position_EN_m'],g['usable'],r['protocol_onset_ns']))
        cases.append(r)
    require(len({r['onset_group_id'] for r in cases}) == 8, 'Onset population changed')
    return cases


def case_positions(parent, g, cases):
    """Only the five operational receiver fields leave the dataset loader."""
    values = [g['position_EN_m']]
    for case in cases:
        path = parent/case['runtime_file']
        require(sha256_file(path) == case['runtime_sha256'], 'Prepared receiver history changed')
        a = load_npz(path)
        require(set(a) == set(g), 'Operational receiver schema changed')
        for key in ('time_ns','usable','position_scale_m','receiver_mode'):
            require(np.array_equal(a[key],g[key]), 'Attack changed sensor timing/support/quality')
        values.append(a['position_EN_m'])
    return np.stack(values)


def normal_calibration(root, parent, out, cutoff, log):
    original, nets = load_frozen(root, read_config(root/'configs/method/frozen_reference.yaml')['payload_manifest_sha256'])
    g,f,c = load_prepared(parent, MEDIUM)
    geom = pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    require(geom, 'No normal calibration geometry')
    bank = pme.bank_error(g['position_EN_m'],g['time_ns'],geom)[0]
    times = g['time_ns'][[w['k'] for w in geom]]
    bins = np.array([w['motion_bin'] for w in geom])
    settings = read_config(root/'configs/data/external_normal.yaml')['calibration']
    floors = fit_floors(bank,bins,times<cutoff,settings)
    raw = pme.score_positions(g['position_EN_m'],g['time_ns'],geom,floors)
    runtime, lt = pme.scheduled(raw,geom,g['time_ns']); runtime['time_ns'] = lt
    transform = fit_normal_transform(runtime['heading_first_protected'][0],runtime['motion_bin'][0],
        runtime['available'][0]&(lt<cutoff),runtime['persistent_gain_min_eigenvalue'][0],runtime['remaining_rms'][0])
    rep = representations(g,f,c,g['position_EN_m'][None],floors,geom,nets,transform)
    model, diagnostics = fit_decision_model(unpack(rep),rep['long_motion_bin'],g['time_ns'],
        rep['long_positive'],rep['short_positive'],cutoff,original)
    model.update(scale_floors=floors, normal_transform=transform)
    diagnostics.update(fit_cutoff_ns=int(cutoff), normalization_history='FIRST_85_PERCENT_MEDIUM_ONLY',
        final_Medium_15_percent_used_for_fitting=False, Deep_reference_or_scores_used=False,
        neural_weights_changed=False)
    write_json(out/'calibration/PME_GSD.json',model)
    write_json(out/'calibration/PME_GSD_DIAGNOSTICS.json',diagnostics)
    trace = gsd.run(g['time_ns'],rep['long_time_ns'],unpack(rep),rep['long_positive'],
        rep['short_positive'],rep['long_motion_bin'],model)
    save_npz(out/'traces/PME_GSD_SELECTED/MEDIUM.npz',dict(stream_ids=np.array(['NORMAL']),**trace))
    checks = declared_span_check(g['position_EN_m'],g['time_ns'],
        [w for w in geom if g['time_ns'][w['k']]<cutoff],floors,'MEDIUM_NORMAL_CALIBRATION',
        out/'audit/F5_FIXED_DESIGN')
    require(all(r['passed'] for r in checks),'Protected-scale mechanism check failed')
    write_csv(out/'results/F5_DECLARED_SPAN_SCALE.csv',checks)
    log('PME–GSD normal calibration frozen: %d long windows; neural weights unchanged.',
        floors['training_windows'])
    return model,nets,diagnostics


def worker(request, phase, root, out, log):
    path = out/'protocol'/('BASELINE_'+phase.upper()+'_REQUEST.json')
    write_json(path,request)
    process = subprocess.Popen([sys.executable,'-u','-m','src.independent.external_transfer',phase,str(path)],
        cwd=str(root),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=1,
        text=True,encoding='utf-8',errors='replace')
    try:
        for line in process.stdout:
            log('%s',line.rstrip())
        code = process.wait()
        require(code == 0,'Independent baseline worker failed; see the saved transcript')
    finally:
        if process.poll() is None:
            process.terminate(); process.wait()


def baseline_request(root, parent, baseline, config, out, fit_end, cal_end, device):
    source = json.loads((baseline/'calibration/BASELINE_CALIBRATION.json').read_text(encoding='utf-8'))
    settings = read_config(baseline/'code_snapshot/configs/experiments/independent_detectors.yaml')
    neural = {}
    for kind in ('MLP','CFC'):
        r = source['neural'][kind]; members = []
        for m in r['members']:
            path = baseline/'baselines/models'/kind/m['checkpoint']
            require(sha256_file(path) == m['sha256'],'Selected independent neural checkpoint changed')
            members.append(dict(path=str(path),sha256=m['sha256'],seed=m['seed']))
        require([m['seed'] for m in members] == [17,29,43],'Frozen ensemble seeds differ')
        neural[kind] = dict(profile=r['profile'],members=members,selected_epoch=r['selected_epoch'])
    def inputs(name):
        folder = parent/'prepared/operational'/name
        return dict(gnss=str(folder/'GNSS_NORMAL.npz'),imu=str(folder/'IMU_NATIVE_CANONICAL.npz'))
    classical = {kind:{key:source['classical'][kind][key] for key in (
        'whitener','parameter','persistence')} for kind in ('DIRECT','CUSUM','EWMA','SR')}
    return dict(project_root=str(root),run_directory=str(out),medium=inputs(MEDIUM),deep=inputs(DEEP),
        physical_fit_end_ns=int(fit_end),normal_calibration_end_ns=int(cal_end),
        physical_settings=settings['physical'],neural_settings=settings['neural'],
        neural_scaler=json.loads((baseline/'calibration/NEURAL_TRAINING_SCALER.json').read_text(encoding='utf-8')),
        neural=neural,classical=classical,device=device,case_batch_size=config['case_batch_size'],
        detector_inputs='GNSS_POSITION_TIME_QUALITY_AND_NATIVE_IMU_ONLY',
        neural_training=False,parameter_search=False)


def proposed_external(parent, g, f, c, cases, model, nets, out, config, log):
    geom = pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    require(geom,'No external method geometry')
    parts = []; batch = int(config['case_batch_size'])
    for start in range(0,len(cases),batch):
        chosen = cases[start:start+batch]
        positions = case_positions(parent,g,chosen)
        rep = representations(g,f,c,positions,model['scale_floors'],geom,nets,model['normal_transform'])
        trace = gsd.run(g['time_ns'],rep['long_time_ns'],unpack(rep),rep['long_positive'],
            rep['short_positive'],rep['long_motion_bin'],model)
        save_npz(out/'inference/full/proposed_chunks'/('%04d.npz' % start),trace)
        parts.append(trace)
        log('Frozen PME–GSD: %d / 384 attack histories completed.',min(start+batch,len(cases)))
    result = {key:parts[0][key] if key.endswith('time_ns') else np.concatenate(
        [p[key] if i == 0 else p[key][1:] for i,p in enumerate(parts)],axis=0) for key in parts[0]}
    save_npz(out/'traces/PME_GSD_SELECTED/DEEP.npz',
        dict(stream_ids=np.asarray(['NORMAL']+[r['case_id'] for r in cases]),**result))


def report(out, parent, cases, recipe, cutoff, config, log):
    medium,_,_ = load_prepared(parent,MEDIUM); deep,_,_ = load_prepared(parent,DEEP)
    deadlines = deadlines_for(cases,recipe)
    require(max(deadlines.values()) <= int(deep['time_ns'][-1]),'Full 10 m follow-up missing')
    primary = []; normal_rows = []; records = []; score_rows = []
    bounds = (int(deep['time_ns'][0]),int(deep['time_ns'][-1]))
    for method in METHODS:
        a = load_npz(out/'traces'/method/'DEEP.npz'); ids = a.pop('stream_ids')
        rr,mm,_ = evaluate(out,'URBANNAV_DEEP',method,'INDEPENDENT_FULL_PIPELINE' if method != 'PME_GSD_SELECTED'
            else 'PROPOSED_NORMAL_CALIBRATED_TRANSFER','FROZEN_17_29_43' if method in ('MLP','CFC','PME_GSD_SELECTED')
            else 'TEXCUP_SELECTED_WORKING_PARAMETERS',a,ids,cases,deadlines,recipe,exposure_bounds=bounds)
        records.extend(rr); m = next(r for r in mm if r['cohort'] == 'ALL')
        primary.append(dict(detector=LABELS[method],**m))
        rank = a['ranking_score_pre_shared_holdoff']
        for label,values in [('DEEP_CLEAN_NORMAL',rank[0]),('DEEP_ALL_ATTACK_HISTORIES',rank[1:].reshape(-1))]:
            finite = values[np.isfinite(values)]
            score_rows.append(dict(method=method,partition=label,finite_scores=len(finite),
                total_outputs=values.size,score_median=float(np.median(finite)) if len(finite) else None,
                score_p99=float(np.quantile(finite,.99)) if len(finite) else None,
                score_max=float(finite.max()) if len(finite) else None,
                normalized_scores_above_one=int(np.sum(finite>1.)),attack_probability_claim=False))
        write_csv(out/'results'/('CURVES_'+method+'.csv'),curves(rr,recipe))
        ii,jj = np.where(a['alarm'])
        write_csv(out/'results'/('EVENTS_'+method+'.csv'),[dict(stream_id=str(ids[i]),time_ns=int(a['time_ns'][j]))
            for i,j in zip(ii,jj)])
        n = load_npz(out/'traces'/method/'MEDIUM.npz'); t = n['time_ns']
        for label,start,end in [('NORMAL_CALIBRATION',int(medium['time_ns'][0]),int(cutoff)),
                                ('NORMAL_CHECK_NO_REFIT',int(cutoff),int(medium['time_ns'][-1]))]:
            mask = (t>=start)&((t<end) if label=='NORMAL_CALIBRATION' else (t<=end))
            hours = (end-start)/3.6e12; count = int(n['alarm'][0,mask].sum())
            normal_rows.append(dict(method=method,detector=LABELS[method],partition=label,
                normal_alarms=count,normal_hours=hours,FA_per_hour=count/hours,
                supported_outputs=int(n['available'][0,mask].sum()),outputs=int(mask.sum()),
                reset_at_partition_boundary=False))
        log('%s: before 5 m %d/384; before 10 m %d/384; within 180 s %d/384; normal alarms %d; FA/h %.5f; delay %.2f s.',
            LABELS[method],m['before5m'],m['before10m'],m['detected_180s'],m['normal_alarms'],m['FA_per_hour'],m['capped_mean_delay_180s'])
    require(len(records)==7*384,'Incomplete seven-method external comparison')
    write_csv(out/'tables/URBANNAV_MAIN_COUNTS.csv',primary)
    write_csv(out/'tables/MEDIUM_NORMAL_CALIBRATION_AND_CHECK.csv',normal_rows)
    write_csv(out/'results/SCORE_SUPPORT_DIAGNOSTICS.csv',score_rows)
    text = '# UrbanNav Deep — normal-calibrated frozen-weight transfer\n\n'
    text += '| Detector | Before 5 m | Before 10 m | Within 180 s | Normal alarms | FA/h | Delay (s)* |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for r in primary:
        text += '| %s | %d/384 | %d/384 | %d/384 | %d | %.5f | %.2f |\n' % (
            r['detector'],r['before5m'],r['before10m'],r['detected_180s'],r['normal_alarms'],r['FA_per_hour'],r['capped_mean_delay_180s'])
    text += '\n*Delay averages every case; misses/later detections contribute 180 s. '
    text += 'Budget success uses full follow-up and strict continuous added-displacement deadlines. '
    text += 'Normal exposure is the one clean Deep history (%.6f h), never duplicated attack prefixes.\n\n' % primary[0]['normal_hours']
    text += 'All 384 variants and 8 onset groups remain. They share one physical evaluation drive. '
    text += 'Medium normal data calibrate each detector before Deep scoring; no neural training or parameter search ran. '
    text += 'This is normal-calibrated transfer, not a new blind test or zero-shot result. '
    text += 'The receiver product is original DGNSS, not RTK. Independent detectors receive no PME/GSD features. '
    text += 'Zero observed alarms do not establish a zero population false-alarm rate.\n'
    (out/'tables/URBANNAV_MAIN_COUNTS.md').write_text(text,encoding='utf-8')
    return primary,normal_rows,records


def run_external_comparison(root,bundle,out,log):
    root = Path(root); out = Path(out)
    config = read_config(root/'configs/experiments/urban_common_evaluation.yaml')
    require(not config['neural_training'] and not config['parameter_or_checkpoint_search'] and
            not config['held_reference_read'],'This frozen-transfer activity cannot train/search/read Deep references')
    require(config['methods']==list(METHODS) and config['normal_decision_calibration_fraction']==.85,
            'Declared external comparison protocol changed')
    verification = tests(root,out)
    log('Stage 9 activity: %s; %d checks passed. No neural training or search.',NAME,verification['tests_run'])
    parent, parent_record = verify_parent(root,config['accepted_preprocessing_parent'],log)
    summary = json.loads((parent/'audit/URBANNAV_PREPROCESSING_SUMMARY.json').read_text(encoding='utf-8'))
    require(summary['preprocessing_completed'] and summary['physical_checks_passed'] and
            summary['context_readiness_checks_passed'] and not summary['Deep_reference_numeric_read'],
            'Reviewed preprocessing was not ready for this transfer experiment')
    baseline, baseline_record = verify_parent(root,config['accepted_baseline_parent'],log)
    source_ledger = {r['path']:r for r in json.loads((baseline/'audit/source_snapshot.json').read_text(encoding='utf-8'))}
    for rel in ('src/independent/navigation.py','src/independent/statistics.py','src/independent/networks.py','src/independent/io.py'):
        require(sha256_file(root/rel)==source_ledger[rel]['sha256'],'Frozen independent baseline core changed: '+rel)
    medium,_,_ = load_prepared(parent,MEDIUM)
    start,end = int(medium['time_ns'][0]),int(medium['time_ns'][-1])
    fit_end = json.loads((parent/'prepared/calibration/FORCE_MODEL.json').read_text())['fit_cutoff_ns']
    cal_end = start+int(.85*(end-start))
    require(start<int(fit_end)<cal_end<end,'Medium time partitions are inconsistent')
    require(int(fit_end)==start+int(config['physical_fit_fraction']*(end-start)),
            'Physical calibration partition differs from the accepted preparation')
    require(config['receiver_weight_scale_m']==1. and np.all(medium['position_scale_m']==1.),
            'Receiver weighting differs from the accepted numerical convention')
    model,nets,_ = normal_calibration(root,parent,out,cal_end,log)
    import torch
    requested = bundle['project']['execution']['device']
    device = ('cuda:0' if torch.cuda.is_available() else 'cpu') if requested=='auto' else requested
    request = baseline_request(root,parent,baseline,config,out,fit_end,cal_end,device)
    worker(request,'calibrate',root,out,log)
    protocol = dict(version=config['version'],preprocessing_parent=parent_record,
        baseline_parent=baseline_record,configuration=config,physical_fit_end_ns=int(fit_end),
        normal_calibration_end_ns=int(cal_end),
        proposed_calibration_sha256=sha256_file(out/'calibration/PME_GSD.json'),
        baseline_calibration_sha256=sha256_file(out/'calibration/INDEPENDENT_BASELINES.json'),
        neural_weights_frozen=True,Deep_scores_used_for_calibration=False,
        Deep_references_opened=False,case_population='ALL_384_ORIGINAL_UTC_ONSETS',
        originally_inspected_dataset=True)
    frozen = out/'protocol/FROZEN_BEFORE_DEEP_SCORING.json'; write_json(frozen,protocol)
    digest = sha256_file(frozen)
    request.update(calibration_sha256=protocol['baseline_calibration_sha256'],
        frozen_protocol_path=str(frozen),frozen_protocol_sha256=digest)
    deep,factors,context = load_prepared(parent,DEEP)
    cases = load_cases(parent,deep)
    write_csv(out/'protocol/EXTERNAL_CASES.csv',cases)
    request['case_jobs'] = [dict(case_id=c['case_id'],path=str(parent/c['runtime_file'])) for c in cases]
    log('All seven normal calibrations and the 384-case protocol are frozen; starting external inference.')
    worker(request,'evaluate',root,out,log)
    proposed_external(parent,deep,factors,context,cases,model,nets,out,config,log)
    require(sha256_file(frozen)==digest,'Comparison protocol changed during scoring')
    recipe = read_config(root/'configs/attacks/existing_v1.yaml')['protocol']
    primary,normal,records = report(out,parent,cases,recipe,cal_end,config,log)
    # Explicit post-run byte checks, rather than assuming read-only routines
    # preserved the prepared inputs and source checkpoints.
    prepared_manifest = json.loads((parent/'prepared/DATASET_MANIFEST.json').read_text(encoding='utf-8'))
    for entry in prepared_manifest['files']:
        require(sha256_file(parent/entry['path'])==entry['sha256'],
                'Prepared source changed during evaluation: '+entry['path'])
    for kind,spec in request['neural'].items():
        for member in spec['members']:
            require(sha256_file(Path(member['path']))==member['sha256'],'Source baseline weights changed')
            payload = out/'frozen_baseline_models'/kind/Path(member['path']).name
            payload.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(member['path'],payload)
            require(sha256_file(payload)==member['sha256'],'Review checkpoint copy changed bytes')
    frozen_weights = root/'models/frozen_reference'
    for entry in json.loads((frozen_weights/'PAYLOAD_MANIFEST.json').read_text(encoding='utf-8'))['files']:
        require(sha256_file(frozen_weights/entry['file'])==entry['sha256'],'Original PME–GSD payload changed')
    record = dict(passed=True,stage_number=9,stage_name=NAME,verification_tests=verification,
        parent_artifact=parent_record,baseline_parent=baseline_record,methods=list(METHODS),
        cases_per_method=384,primary_case_records=len(records),primary_table_rows=len(primary),
        normal_calibration_rows=len(normal),calibrated_on='FIRST_85_PERCENT_MEDIUM_ONLY',
        neural_training=False,parameter_search=False,Deep_reference_read=False,
        all_pre_onset_alarm_and_support_prefixes_checked=True,
        baseline_proposed_module_dependencies=False,prepared_sources_changed=False,
        original_TEXCUP_results_changed=False,blind_test_claim=False,
        source_receiver_product='DGNSS_QUALITY_2',guaranteed_method_winner=False,
        frozen_protocol_sha256=digest)
    write_json(out/'audit/URBANNAV_EXTERNAL_EVALUATION_SUMMARY.json',record)
    log('External comparison complete: seven detectors × 384 cases. Tables: tables/URBANNAV_MAIN_COUNTS.md')
    return record
