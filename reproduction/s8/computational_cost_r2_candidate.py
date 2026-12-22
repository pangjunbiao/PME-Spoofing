"""Frozen TEX-CUP numerical replay cost; no fitting or attack selection.

The batch reference implementation yields amortized cost, not per-update
online latency. Each method/role runs in its own process on the CPU.
"""
import argparse
import csv
import ctypes
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

import numpy as np

NAME = 'TEX-CUP Final B (r=2) Computational Cost and Footprint'
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
METHODS = ('DIRECT', 'CUSUM', 'EWMA', 'SR', 'MLP', 'CFC', 'PME_GSD')
LABELS = dict(DIRECT='Single-window', CUSUM='CUSUM', EWMA='EWMA',
              SR='Shiryaev-Roberts', MLP='Standalone MLP',
              CFC='Standalone CfC', PME_GSD='PME-GSD')
FOUNDATION = dict(run_id='VERIFIED_DATA_AND_CAUSAL_IMU_FOUNDATION_20261201T054612544538Z_40c8ac',
                  manifest_sha256='89c686e061d3955be2485b5d146e1041a184be738a3e87de7f509bb4d18e5c87',
                  package_manifest_sha256='e7292e27a77e30ada8b604416f0e85e13fce586a8e34983d0f3867b27714bf71')
CLASSICAL = dict(run_id='INDEPENDENT_DETECTOR_COMPARISONS_20261202T235113470577Z_f79968',
                 manifest_sha256='e0839337ad2763964b85e51b6aae4cd715e9c50a2a34c2fcbf1fd5110c74a657',
                 package_manifest_sha256='31b1d1c2852e161452ee0f0f6a6227c464d8d150aed365a724fad15227056235')
NEURAL = dict(run_id='INDEPENDENT_DETECTOR_COMPARISONS_20261203T024442593778Z_f98843',
              manifest_sha256='347d0ff4107cd4babfe6676378d9693ec64ef1832f831684d5ac5ea72fca85a9',
              package_manifest_sha256='3b5ec2ea6754f9d04be0cb156bd410d56e8e08ecf2da93e671c67a7d406dba5b')
PAYLOAD = '632b28de83588a1d24e1f8d5bc93b2c0d13129d15c344c80c6bbaed1800e632e'
RESUME_RUN = 'TEX-CUP_COMPUTATIONAL_COST_AND_FOOTPRINT_20261204T220958710334Z_9a4fd8'
RESUME_PACKAGE_SHA = 'c71ef9ff7d1a37cedf3dc5b2d08e3669338b0c3dda5b06cd2069ad4e82b5eb3c'
# Audit tolerances only: no predictor, score, guard or alarm rule is changed.
# CfC's float32 recurrence can amplify backend rounding at an isolated output.
# Exact support, final alarms AND pre-holdoff crossings are still required.
CFC_SCORE_ATOL = 2e-4
CFC_SCORE_RTOL = 2e-4
CFC_SCORE_RMS_LIMIT = 1e-5
CORE_HASHES = {
    "src/imu/factors.py": "abf372f917213c9b637916393522777fd4cdf9b0851da77a82674737010e10a8",
    "src/imu/context.py": "726280edfbc25dda94c418d131002d720aa6e4f09519669e94f11106501c95c2",
    "src/data/operational_loader.py": "8ea5072a88d106c166b33381e95eb7c4c35919cd709ed42eb7a60a24b4fd7412",
    "src/evidence/pme.py": "d7b8db20d1636b5de2e622a2303749f027affac446e734e88e15434bb710983f",
    "src/evidence/short_physics.py": "3b016d971d7cd3e5e5baae62a82afe1e1e4bbcbf7942f5b585e229491ae7191e",
    "src/models/readouts.py": "5fae5080779401c1f6562c40761d24a84ce8f4baf17d6e38cf80c07ff41d090f",
    "src/detection/gsd.py": "d9abc256642b75c5252587be03ad8d682bfbe473680c3054588d5c792c1032ae",
    "src/independent/navigation.py": "04eb8906c657946dcb4cf1ea454843540435cc90650eee901e36a53a3906274e",
    "src/independent/statistics.py": "3f81c5051602be0b7cdc305af0cfc0c46d963339e47546c611cb1d2d124a8bff",
    "src/independent/networks.py": "2435bfd353674aafe0b976af2cbdd7ab7b41370706804e57080b74e41a4b335d",
    "src/independent/io.py": "bf7c5f1efe67e3a130edbed9253844d2ba2bd5955ef6c638831c4da849e34ab9",
    "src/training/calibrate.py": "009977e41acdac704a53d58b7e48ea8670870292445f2d96bdd6531c2f7e7c8a"
}
SCOPE = ('Complete normal-history numerical replay from native IMU and prepared GNSS '
         'to emitted decisions; one history per batch; CPU, one BLAS/PyTorch thread. '
         'Input decoding, model loading, verification, fitting and output writing are excluded. '
         'Amortized milliseconds per GNSS epoch are throughput cost, not online-update latency. '
         'Peak process working set includes interpreter/framework and whole-history arrays; '
         'it is not bounded streaming-state RAM. Normal histories only; no worst-case claim.')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, data):
    """Unique, closed temp file and short retries for Windows scanner locks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        for attempt in range(7):
            try:
                os.replace(str(temp), str(path))
                break
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(.05 * (attempt + 1))
    finally:
        if temp.exists():
            temp.unlink()


def write_csv(path, rows):
    require(bool(rows), 'Empty evidence table')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def checked_core(root):
    ledger = []
    for name, expected in CORE_HASHES.items():
        p = Path(root) / name
        require(p.is_file() and sha(p) == expected, 'Reviewed numerical code differs: ' + name)
        ledger.append(dict(path=name, sha256=expected))
    return ledger


def raw_file(root, foundation, relative):
    from src.independent.io import benchmark_file
    p, row = benchmark_file(root, foundation, relative)
    return p, dict(path=str(p), sha256=row['sha256'], bytes=int(row['bytes']))


def check_arrays(actual, expected, fields, atol=2e-7, rtol=1e-8):
    records = []
    for key in fields:
        a, b = np.asarray(actual[key]), np.asarray(expected[key])
        same_shape = a.shape == b.shape
        finite = np.isfinite(a) & np.isfinite(b) if same_shape else np.zeros(0, bool)
        exact = a.dtype.kind in 'biu' and b.dtype.kind in 'biu'
        passed = same_shape and (np.array_equal(a, b) if exact else np.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True))
        records.append(dict(field=key, passed=bool(passed),
                            maximum_absolute_difference=float(np.max(np.abs(a[finite].astype(float) - b[finite].astype(float)))) if finite.any() else 0.,
                            root_mean_squared_difference=float(np.sqrt(np.mean((a[finite].astype(float) - b[finite].astype(float))**2))) if finite.any() else 0.,
                            absolute_tolerance=0. if exact else atol,
                            relative_tolerance=0. if exact else rtol))
    return records


def trace_diagnostics(actual, expected, method=None):
    # Expected outputs are accessed only after the timed numerical computation.
    records = check_arrays(actual, expected, ('time_ns',), atol=0., rtol=0.)
    ref = {k: expected[k][:1] for k in ('score', 'alarm', 'available')}
    records += check_arrays(actual, ref, ('alarm', 'available'), atol=0., rtol=0.)
    atol, rtol = (CFC_SCORE_ATOL, CFC_SCORE_RTOL) if method == 'CFC' else (2e-5, 2e-5)
    score_check = check_arrays(actual, ref, ('score',), atol=atol, rtol=rtol)[0]
    a, b = np.asarray(actual['score']), np.asarray(ref['score'])
    score_check['same_shape'] = bool(a.shape == b.shape)
    if a.shape == b.shape:
        finite = np.isfinite(a) & np.isfinite(b)
        diff = np.where(finite, np.abs(np.nan_to_num(a) - np.nan_to_num(b)), 0.)
        worst = np.unravel_index(int(np.argmax(diff)), diff.shape)
        score_check.update(finite_mask_mismatches=int(np.count_nonzero(np.isfinite(a) != np.isfinite(b))),
                           worst_output_index=int(worst[-1]),
                           actual_at_worst=float(a[worst]) if np.isfinite(a[worst]) else None,
                           expected_at_worst=float(b[worst]) if np.isfinite(b[worst]) else None,
                           outputs_outside_tolerance=int(np.count_nonzero(finite & (diff > atol + rtol * np.abs(b)))))
        require(a.shape[0] == 1, 'Cost regression expects one normal history')
        candidate_a = np.isfinite(a) & (a > 1.)
        candidate_b = np.isfinite(b) & (b > 1.)
        candidates_match = bool(np.array_equal(candidate_a, candidate_b))
        if method == 'CFC':
            # The score audit must not silently authorize a changed decision.
            records.append(dict(field='pre_holdoff_threshold_crossings', passed=candidates_match,
                                maximum_absolute_difference=float(np.count_nonzero(candidate_a != candidate_b))))
            if 'raw_candidate' in expected:
                records.append(dict(field='accepted_raw_candidates',
                                    passed=bool(np.array_equal(candidate_a, expected['raw_candidate'][:1])),
                                    maximum_absolute_difference=float(np.count_nonzero(candidate_a != expected['raw_candidate'][:1]))))
    if method == 'CFC':
        score_check['rms_limit'] = CFC_SCORE_RMS_LIMIT
        score_check['passed'] = score_check['passed'] and score_check['root_mean_squared_difference'] <= CFC_SCORE_RMS_LIMIT
    records.append(score_check)
    return records


def check_trace(actual, expected, method=None):
    records = trace_diagnostics(actual, expected, method)
    failures = [r for r in records if not r['passed']]
    require(not failures, 'Normal decision regression differs: ' + json.dumps(failures, allow_nan=False))
    return records


def trace_signature(result):
    h = hashlib.sha256()
    for key in (('time_ns', 'score', 'alarm', 'available') if 'score' in result else ('time_ns', 'alarm', 'available')):
        value = np.asarray(result[key])
        h.update(key.encode('ascii'))
        h.update(str(value.shape).encode('ascii'))
        if value.dtype.kind == 'f':
            h.update(np.isfinite(value).tobytes())
            value = np.nan_to_num(value, nan=0.)
        h.update(value.tobytes())
    return h.hexdigest()


def peak_rss():
    """OS process high-water mark, measured before reference-output loading."""
    if sys.platform == 'win32':
        from ctypes import wintypes
        size = ctypes.c_size_t
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                        ('PeakWorkingSetSize', size), ('WorkingSetSize', size),
                        ('QuotaPeakPagedPoolUsage', size), ('QuotaPagedPoolUsage', size),
                        ('QuotaPeakNonPagedPoolUsage', size), ('QuotaNonPagedPoolUsage', size),
                        ('PagefileUsage', size), ('PeakPagefileUsage', size)]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == 'darwin' else value * 1024)


def phase(rows, name, function):
    start = time.perf_counter()
    result = function()
    rows.append(dict(component=name, seconds=time.perf_counter() - start))
    return result


def proposed_compute(g, imu, startup, force_model, forest, model, nets, log):
    from src.imu.factors import causal_prefix, interval_factors
    from src.imu.context import motion_context
    from src.evidence import pme, short_physics
    from src.models import readouts
    from src.experiments.backbone_r2_reference import replay
    rows = []
    q, t = g['time_ns'], imu['time_ns']
    first = int(np.searchsorted(t, q[0], side='right') - 1)
    stop = int(np.searchsorted(t, q[-1], side='right'))
    prefix = phase(rows, 'Native IMU integration', lambda: causal_prefix(
        t, imu['force_mps2'], imu['gyro_radps'], imu['row_flags'], q, first, stop,
        np.asarray(startup['effective_gyro_zero_native_radps']), hold_s=.02, log=log))
    factor = phase(rows, 'IMU factors', lambda: interval_factors(prefix, force_model['CALIBRATED_FACTOR'], 1.))
    context = phase(rows, 'IMU-only context', lambda: motion_context(factor, forest))
    geometry = phase(rows, 'Long geometry', lambda: pme.add_noise_geometry(pme.make_geometry(q, g['usable'], g['position_scale_m'], context)))
    raw = phase(rows, 'Long evidence', lambda: pme.score_positions(g['position_EN_m'][None], q, geometry, model['scale_floors']))
    runtime, lt = phase(rows, 'Long scheduling', lambda: pme.scheduled(raw, geometry, q))
    runtime['time_ns'] = lt
    features, support = phase(rows, 'Short physical features', lambda: short_physics.features(g, factor, context, g['position_EN_m'][None]))
    inputs, long_score = phase(rows, 'Long MLP ensemble', lambda: readouts.predict_long(nets['long'], runtime, model['normal_transform']))
    short_score = phase(rows, 'Short MLP ensemble', lambda: readouts.predict_short(nets['short'], features, support))
    result = phase(rows, 'GSD decisions', lambda: replay(dict(
        inputs=inputs, bins=runtime['motion_bin'], short_time=q,
        long_normalized=long_score/model['long_guard'],
        short_normalized=short_score/model['short_guard']), model, 2))
    return result, rows, factor, context, stop - first


def independent_compute(g, imu, physical, chosen, method, scaler, models, neural_config):
    from src.independent import navigation as nav, statistics as stats
    rows = []
    phys = phase(rows, 'Independent native IMU frontend', lambda: nav.physical(g, imu, physical))
    rep = phase(rows, 'Independent motion residuals', lambda: nav.residuals(g, phys, g['position_EN_m'][None], physical['settings']))
    if method in stats.METHODS:
        rec = chosen['classical'][method]
        evidence = phase(rows, 'Independent evidence normalization', lambda: nav.statistical_input(rep, rec['whitener']))
        result = phase(rows, 'Statistical decisions', lambda: stats.run(evidence, method, rec['parameter'], rec['persistence'], rec['guard']))
    else:
        from src.independent import networks
        rec = chosen['neural'][method]
        score = phase(rows, 'Standalone neural ensemble', lambda: networks.predict(rep, scaler, models, rec['profile'], neural_config, 'cpu'))
        result = phase(rows, 'Standalone decisions', lambda: stats.trace(g['time_ns'], score, rec['guard']))
    return result, rows


def asset_rows(method, paths, parameter_paths=()):
    records, params = [], 0
    param_set = {str(Path(p)) for p in parameter_paths}
    for role, path in paths:
        p = Path(path)
        require('expected' not in p.parts, 'Reference arrays are not deployable assets')
        row = dict(method=method, component=role, filename=p.name, stored_bytes=p.stat().st_size,
                   array_bytes=0, neural_parameters=0, sha256=sha(p))
        if p.suffix == '.npz':
            a = arrays(p)
            row['array_bytes'] = sum(v.nbytes for v in a.values())
            if str(p) in param_set:
                row['neural_parameters'] = sum(v.size for v in a.values())
                params += row['neural_parameters']
        records.append(row)
    return records, params


def worker(root, method, role_name, repeats, output):
    from src.independent.io import Reviewed
    from src.data.operational_loader import load_rtk, load_imu
    log = lambda message, *args: print(message % args if args else message, flush=True)
    foundation = Reviewed(root, FOUNDATION, log)
    classical = Reviewed(root, CLASSICAL, log)
    neural = Reviewed(root, NEURAL, log)
    roles = foundation.csv('foundation/role_support.csv')
    role = next(r for r in roles if r['role'] == role_name)
    rid, day = role['role_id'], role['source_day']
    g = load_rtk(foundation.file('foundation/operational/RTK/normal/' + rid + '.npz'))
    imu_path, binding = raw_file(root, foundation, 'common/IMU/' + day + '/IMU_native.npz')
    imu = load_imu(imu_path)
    assets, parameter_paths = [], []
    if method == 'PME_GSD':
        from src.training.calibrate import load_frozen
        startup_path, startup_binding = raw_file(root, foundation, 'common/startup/' + day + '/limited_calibration.json')
        startup = read_json(startup_path)
        require(int(role['calibration_available_ns']) <= int(g['time_ns'][0]), 'Calibration uses unavailable future context')
        first = int(np.searchsorted(imu['time_ns'], g['time_ns'][0], side='right') - 1)
        require(first >= 0 and int(imu['time_ns'][first]) >= int(role['requested_start_ns']), 'Native role boundary differs')
        force_path = foundation.file('foundation/frozen_models/imu_force_model.json')
        forest_path = foundation.file('foundation/frozen_models/imu_context_model.npz')
        force_model, forest = read_json(force_path), arrays(forest_path)
        original, nets = load_frozen(root, PAYLOAD)
        from src.experiments.backbone_r2 import AcceptedR2, reference_values
        cfg = read_json(Path(root) / 'configs/experiments/backbone_r2.json')
        require(cfg['parameters'] == reference_values(), 'Final B configuration changed')
        accepted = AcceptedR2(root, cfg['accepted_r2_ablation'], log)
        frozen = accepted.json('calibration/FROZEN_BEFORE_EVALUATION.json')
        model = frozen['models']['PROTECTED']
        require(model['scale_floors'] == original['scale_floors']
                and model['normal_transform'] == original['normal_transform'],
                'Protected physical/model identity differs')
        require(all(model['accumulation'][k] == cfg['parameters'][k] for k in ('tau_s','kappa','eta')),
                'Accepted final accumulation parameters differ')
        deployment_path = Path(output).with_suffix('.deployment.json')
        write_json(deployment_path, dict(model=model, persistence_rows=2))
        payload_dir = Path(root) / 'models/frozen_reference'
        parameter_paths = [payload_dir / ('%s_seed%d.npz' % (b, seed)) for b in ('long', 'short') for seed in (17, 29, 43)]
        assets = [('Readout replica', p) for p in parameter_paths] + [('Final B frozen protected calibration and persistence', deployment_path), ('IMU force calibration', force_path), ('IMU context forest', forest_path), ('Trusted startup constants', startup_path)]
        run = lambda: proposed_compute(g, imu, startup, force_model, forest, model, nets, log)
        dtype = 'NumPy float64; exported forest float32 inputs'
    else:
        from src.independent import io as independent_io
        imu = independent_io.validate_imu(imu['time_ns'], imu['force_mps2'], imu['gyro_radps'], (imu['row_flags'] & 31) == 0)
        physical_path = classical.file('calibration/PHYSICAL_CALIBRATION.json')
        physical = read_json(physical_path)
        chosen = neural.json('calibration/BASELINE_CALIBRATION.json')
        scaler, models, config = None, None, None
        assets = [('Independent physical calibration', physical_path)]
        if method in ('MLP', 'CFC'):
            import torch
            from src.independent import networks, navigation as nav
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
            config = neural.json('protocol/FROZEN_BEFORE_CROSS_DAY.json')['config']['neural']
            scaler_path = neural.file('calibration/NEURAL_TRAINING_SCALER.json')
            scaler = read_json(scaler_path)
            profile = chosen['neural'][method]['profile']
            parameter_paths = [neural.file('baselines/models/' + method + '/' + method + '_seed%d.npz' % seed) for seed in (17, 29, 43)]
            models = [networks.load_model(p, method, len(nav.FEATURE_NAMES), profile, 'cpu', config['dropout']) for p in parameter_paths]
            assets += [('Independent scaler', scaler_path)] + [('Standalone replica', p) for p in parameter_paths]
            dtype = 'Native frontend float64; independent features and neural weights float32'
        else:
            dtype = 'NumPy float64; independent feature storage float32'
        run = lambda: independent_compute(g, imu, physical, chosen, method, scaler, models, config)
    # Imports, sensor decoding and model loading have all finished before timing.
    timing, components, result, factor, context = [], [], None, None, None
    memory_before = peak_rss()
    first_signature = None
    for repetition in range(1, repeats + 1):
        result, factor, context = None, None, None
        gc.collect()
        start = time.perf_counter()
        value = run()
        elapsed = time.perf_counter() - start
        result, phases = value[:2]
        if method == 'PME_GSD':
            factor, context, native_count = value[2:]
        else:
            native_count = int(np.searchsorted(imu['time_ns'], g['time_ns'][-1], side='right') - max(0, np.searchsorted(imu['time_ns'], g['time_ns'][0], side='right') - 1))
        del value
        signature = trace_signature(result)
        if first_signature is None:
            first_signature = signature
        require(signature == first_signature, 'Repeated numerical replay changed normal decisions or scores')
        timing.append(dict(method=method, role=role_name, repetition=repetition,
                           GNSS_epochs=len(g['time_ns']), native_IMU_samples=native_count,
                           numerical_replay_s=elapsed, amortized_ms_per_epoch=1000 * elapsed / len(g['time_ns']),
                           decision_trace_sha256=signature))
        components.extend(dict(method=method, role=role_name, repetition=repetition, **r) for r in phases)
        log('%s | %s | replay %d/%d: %.3f s, %.4f amortized ms/GNSS epoch', LABELS[method], role_name, repetition, repeats, elapsed, timing[-1]['amortized_ms_per_epoch'])
    memory_after = peak_rss()
    # No expected array was a predictor input or a timed computation.
    if method == 'PME_GSD':
        from src.experiments.gsd_controls import load_decisions
        ids, expected = load_decisions(accepted.file('decisions/' + role_name + '/PME_GSD_FULL.npz'))
        require(str(ids[0]) == rid, 'Accepted B normal history identity differs')
        expected = {k: v if k == 'time_ns' else v[:1] for k,v in expected.items()}
        regression = check_arrays(result, expected, ('time_ns','alarm','available'), atol=0., rtol=0.)
        require(int(result['alarm'][0].sum()) == 0, 'Final B normal alarms differ from paper')
        expected_factor = foundation.arrays('foundation/factors/' + rid + '__1s.npz')
        expected_context = foundation.arrays('foundation/context/' + rid + '.npz')
        regression += check_arrays(factor, expected_factor, tuple(expected_factor))
        regression += check_arrays(context, expected_context, tuple(expected_context))
    else:
        source = neural if method in ('MLP', 'CFC') else classical
        label = 'DEVELOPMENT' if role_name == ROLES[0] else 'CROSS_DAY'
        regression = trace_diagnostics(result, source.arrays('inference/samples/' + method + '/' + label + '.npz'), method)
    regression_passed = all(r['passed'] for r in regression)
    if not regression_passed:
        log('REGRESSION REQUIRES REVIEW | %s | %s: %s', method, role_name,
            json.dumps([r for r in regression if not r['passed']], allow_nan=False))
    asset_records, parameters = asset_rows(method, assets, parameter_paths)
    # A canonical monitoring-only record avoids counting training grids or labels.
    if method != 'PME_GSD':
        rec = chosen['neural' if method in ('MLP', 'CFC') else 'classical'][method]
        deployment = {k: rec[k] for k in (('guard', 'persistence', 'profile') if method in ('MLP', 'CFC') else ('guard', 'persistence', 'parameter', 'whitener'))}
        deployment_path = Path(output).with_suffix('.deployment.json')
        write_json(deployment_path, deployment)
        extra, _ = asset_rows(method, [('Monitoring decision constants', deployment_path)])
        asset_records.extend(extra)
    summary = dict(method=method, detector=LABELS[method], role=role_name,
                   GNSS_epochs=len(g['time_ns']), repetitions=repeats,
                   median_numerical_replay_s=float(np.median([r['numerical_replay_s'] for r in timing])),
                   median_amortized_ms_per_epoch=float(np.median([r['amortized_ms_per_epoch'] for r in timing])),
                   process_peak_MiB=memory_after / 2**20, precompute_process_peak_MiB=memory_before / 2**20,
                   deployed_payload_stored_bytes=sum(r['stored_bytes'] for r in asset_records),
                   deployed_npz_array_bytes=sum(r['array_bytes'] for r in asset_records),
                   neural_parameters=parameters, dtype=dtype,
                   normal_alarms=int(result['alarm'][0].sum()), regression_passed=regression_passed)
    write_json(output, dict(summary=summary, timing=timing, components=components, assets=asset_records,
                            regression=regression, raw_binding=binding,
                            parents={p.run['run_id']: p.record for p in (foundation, classical, neural)},
                            scope=SCOPE, expected_arrays_used_in_inference=False, fitting_run=False,
                            final_B=(dict(parameters=cfg['parameters'], accepted_parent=accepted.record)
                                     if method == 'PME_GSD' else None)))


def resume_records(root, env, repeats, out, log):
    source = Path(root) / 'outputs' / RESUME_RUN
    if not source.exists():
        return {}
    package_file = source / 'review/package_manifest.json'
    require(package_file.is_file() and sha(package_file) == RESUME_PACKAGE_SHA,
            'Known previous cost package changed; use --no-resume for a fresh measurement')
    entries = {r['path']: r for r in read_json(package_file)['files']}
    def verified(name):
        p, row = source / name, entries.get(name)
        require(row is not None and p.is_file() and not p.is_symlink(), 'Missing previous verified cost artifact: ' + name)
        require(p.stat().st_size == row['size_bytes'] and sha(p) == row['sha256'], 'Previous cost artifact changed: ' + name)
        return p
    previous_env = read_json(verified('audit/ENVIRONMENT.json'))
    for key in ('CPU', 'logical_CPUs', 'platform', 'versions', 'device', 'torch_threads', 'BLAS_threads'):
        require(previous_env[key] == env[key], 'Cost resume environment differs: ' + key + '; use --no-resume')
    result = {}
    for method in METHODS:
        for role in ROLES:
            name = 'audit/workers/' + method + '__' + role + '.json'
            if name not in entries:
                continue
            old = read_json(verified(name))
            summary = old['summary']
            require(summary['method'] == method and summary['role'] == role, 'Previous worker identity differs')
            require(summary['regression_passed'] and all(r['passed'] for r in old['regression']), 'Cannot resume an unsuccessful regression')
            require(old['fitting_run'] is False and old['expected_arrays_used_in_inference'] is False, 'Previous measurement scope differs')
            if summary['repetitions'] != repeats:
                continue
            for suffix in ('.json', '.deployment.json'):
                rel = 'audit/workers/' + method + '__' + role + suffix
                if rel in entries:
                    target = out / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(verified(rel), target)
            result[(method, role)] = old
    write_json(out / 'audit/RESUMED_MEASUREMENTS.json', dict(source_run=RESUME_RUN,
               source_package_sha256=RESUME_PACKAGE_SHA, copied_workers=len(result),
               criterion='Verified completed workers, identical numerical code, models, recorded hardware/software and repetition count'))
    log('Reusing %d verified completed workers from the previous measurement; no refitting.', len(result))
    return result


def environment():
    versions = {}
    for name in ('numpy', 'torch', 'ncps'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    cpu = platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER', 'unreported')
    if sys.platform.startswith('linux') and Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    return dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                CPU=cpu, logical_CPUs=os.cpu_count(), versions=versions, device='CPU',
                torch_threads=1, BLAS_threads=1, scope=SCOPE)


def report(out, records):
    summaries = [r['summary'] for r in records]
    write_csv(out / 'results/ROLE_COMPUTATIONAL_COST.csv', summaries)
    write_csv(out / 'results/ALL_REPLAY_TIMES.csv', [v for r in records for v in r['timing']])
    write_csv(out / 'results/COMPONENT_TIMES.csv', [v for r in records for v in r['components']])
    write_csv(out / 'results/DEPLOYMENT_ASSETS.csv', [dict(role=r['summary']['role'], **v) for r in records for v in r['assets']])
    all_passed = all(r.get('regression_passed', False) for r in summaries)
    for role in ROLES:
        rows = [r for r in summaries if r['role'] == role]
        text = ['| Detector | Readout parameters | Payload (KiB) | Amortized cost (ms/epoch) | Process peak (MiB) |',
                '|---|---:|---:|---:|---:|']
        for r in rows:
            text.append('| %s | %s | %.2f | %.4f | %.1f |' % (r['detector'], format(r['neural_parameters'], ','), r['deployed_payload_stored_bytes'] / 1024, r['median_amortized_ms_per_epoch'], r['process_peak_MiB']))
        warning = '' if all_passed else '**Incomplete verification: do not use this as a final paper table.**\n\n'
        (out / 'results' / (role + '_COST_TABLE.md')).write_text(warning + '\n'.join(text) + '\n\n' + SCOPE + '\n', encoding='utf-8')
    # One compact main-paper table; detailed phase/RAM accounting stays separate.
    main_rows = []
    for method in METHODS:
        pair = [next(r for r in summaries if r['method'] == method and r['role'] == role) for role in ROLES]
        require(pair[0]['neural_parameters'] == pair[1]['neural_parameters'], 'Role-dependent readout parameter count')
        main_rows.append(dict(detector=LABELS[method], neural_parameters=pair[0]['neural_parameters'],
                              payload_KiB=max(r['deployed_payload_stored_bytes'] for r in pair) / 1024,
                              amortized_ms_9_May=pair[0]['median_amortized_ms_per_epoch'],
                              amortized_ms_12_May=pair[1]['median_amortized_ms_per_epoch']))
    table_name = 'MAIN_COST_TABLE' if all_passed else 'INCOMPLETE_COST_TABLE'
    write_csv(out / ('results/' + table_name + '.csv'), main_rows)
    text = ['| Detector | Readout parameters | Payload (KiB) | 9 May (ms/epoch) | 12 May (ms/epoch) |',
            '|---|---:|---:|---:|---:|']
    latex = []
    for r in main_rows:
        cells = [r['detector'], format(r['neural_parameters'], ','), '%.2f' % r['payload_KiB'],
                 '%.4f' % r['amortized_ms_9_May'], '%.4f' % r['amortized_ms_12_May']]
        text.append('| ' + ' | '.join(cells) + ' |')
        latex.append(' & '.join(cells) + r' \\')
    note = ('Times are medians of complete normal-history CPU replays divided by GNSS epoch count; '
            'they describe amortized numerical cost, not per-update online latency. Payload is '
            'the larger exported-file footprint across the two roles, including frozen physical/context '
            'calibration. All deployed neural replicas are counted. Process-memory and phase details '
            'are reported separately.')
    (out / ('results/' + table_name + '.md')).write_text(('' if all_passed else '**Verification incomplete; not a final paper table.**\n\n') + '\n'.join(text) + '\n\n' + note + '\n', encoding='utf-8')
    tex = ('\\begin{table*}[t]\n\\centering\n\\caption{Reference implementation cost on normal TEX-CUP histories.}\n'
           '\\label{tab:computational_cost}\n\\begin{tabular}{lrrrr}\n\\hline\n'
           'Detector & Readout parameters & Payload (KiB) & 9 May (ms/epoch) & 12 May (ms/epoch) \\\\\n\\hline\n'
           + '\n'.join(latex) + '\n\\hline\n\\end{tabular}\n\\par\\smallskip\n'
           '\\begin{minipage}{0.96\\textwidth}\\footnotesize ' + note + '\\end{minipage}\n\\end{table*}\n')
    if all_passed:
        (out / 'results/MAIN_COST_TABLE.tex').write_text(tex, encoding='utf-8')
    (out / 'REPORT.md').write_text(
        '# TEX-CUP computational cost and footprint\n\n'
        'All seven frozen detectors were measured on the two accepted normal histories. '
        'No fitting, guard change or attack scoring occurred. The table reports the median '
        'of complete numerical replays; the per-epoch quantity divides that time by all GNSS epochs, '
        'including unsupported epochs. No p95 online latency is inferred from batch timings.\n\n'
        + SCOPE + '\n\n'
        'Payload size counts the selected three-replica ensemble, required frozen calibration '
        'and, for PME-GSD, its IMU context forest and force/startup calibration files. '
        'Neural parameter counts cover every deployed readout replica; they do not count forest '
        'nodes as neural weights. Payload bytes describe the exported files, not an optimized '
        'embedded deployment. Expected score arrays are excluded.\n\n'
        'CfC uses an explicit float32 backend audit tolerance of 2e-4 absolute plus '
        '2e-4 relative in normalized score, with RMS error at most 1e-5. Its support, '
        'pre-holdoff crossings and emitted alarms must still agree exactly. These are '
        'comparison tolerances only; predictor outputs and thresholds are unchanged.\n\n'
        'Peak working set is measured in separate workers before reference arrays are read. '
        'It includes loaded full sensor histories and frameworks, so it must not be described '
        'as streaming-state memory. Model capacity was measured, not matched or retuned.\n', encoding='utf-8')


def package(out):
    files = [p for p in out.rglob('*') if p.is_file() and 'review' not in p.relative_to(out).parts]
    manifest = out / 'review/package_manifest.json'
    write_json(manifest, dict(files=[dict(path=p.relative_to(out).as_posix(), size_bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(files)]))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files + [manifest]:
            z.write(p, p.relative_to(out).as_posix())
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'Review archive CRC verification failed')
        for row in read_json(manifest)['files']:
            require(hashlib.sha256(z.read(row['path'])).hexdigest() == row['sha256'], 'Review archive hash differs')
    return archive


def main(root, arguments=None):
    parser = argparse.ArgumentParser(description=NAME)
    parser.add_argument('--repeats', type=int, default=3, choices=range(1, 6))
    parser.add_argument('--no-resume', action='store_true', help='Measure all workers again instead of reusing the verified prior run')
    parser.add_argument('--worker', nargs=4, metavar=('METHOD', 'ROLE', 'REPEATS', 'OUTPUT'), help=argparse.SUPPRESS)
    args = parser.parse_args(arguments)
    root = Path(root).resolve()
    if args.worker:
        method, role, repeats, output = args.worker
        require(method in METHODS and role in ROLES and 1 <= int(repeats) <= 5, 'Invalid worker task')
        checked_core(root)
        worker(root, method, role, int(repeats), Path(output))
        return 0
    run_id = 'TEX-CUP_FINAL_B_CPU_COST_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_') + uuid.uuid4().hex[:6]
    out = root / 'outputs' / run_id
    (out / 'audit/workers').mkdir(parents=True, exist_ok=False)
    log = logging.getLogger(run_id)
    log.setLevel(logging.INFO)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(out / 'run_log.txt', encoding='utf-8')]
    for h in handlers:
        h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        log.addHandler(h)
    manifest = dict(run_id=run_id, activity=NAME, repeats=args.repeats, scope=SCOPE,
                    started_utc=datetime.now(timezone.utc).isoformat(), fitting_run=False,
                    status='RUNNING', exit_code=1)
    code = 1
    try:
        log.info('%s: frozen models only; %d full numerical replays per normal history.', NAME, args.repeats)
        write_json(out / 'audit/NUMERICAL_SOURCE_IDENTITY.json', checked_core(root))
        env = environment()
        write_json(out / 'audit/ENVIRONMENT.json', env)
        require(env['versions']['torch'] is not None and env['versions']['ncps'] == '1.0.1',
                'Use the audited project environment with PyTorch and ncps 1.0.1; no packages were changed.')
        # Fail before costly integration if an accepted parent/checkpoint is absent.
        from src.independent.io import Reviewed
        parents = [Reviewed(root, p, log.info) for p in (FOUNDATION, CLASSICAL, NEURAL)]
        for method in ('MLP', 'CFC'):
            for seed in (17, 29, 43):
                parents[2].file('baselines/models/' + method + '/' + method + '_seed%d.npz' % seed)
        from src.training.calibrate import load_frozen
        load_frozen(root, PAYLOAD)
        tests = subprocess.run([sys.executable, '-m', 'unittest', 'tests.test_computational_cost', '-v'], cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out / 'audit/VERIFICATION_TESTS.txt').write_text(tests.stdout, encoding='utf-8')
        require(tests.returncode == 0, 'Cost verification tests failed; inspect audit/VERIFICATION_TESTS.txt')
        records = []
        require(args.no_resume, 'Final B requires fresh measurements, use --no-resume')
        resumed = {}
        write_json(out / 'audit/NUMERICAL_AUDIT_TOLERANCES.json', dict(
            normal_score_default_atol=2e-5, normal_score_default_rtol=2e-5,
            CFC_score_atol=CFC_SCORE_ATOL, CFC_score_rtol=CFC_SCORE_RTOL,
            CFC_score_rms_limit=CFC_SCORE_RMS_LIMIT,
            CFC_alarm_support_and_pre_holdoff_crossings='Exact agreement required',
            monitoring_scores_or_guards_changed=False,
            rationale='Independent float64 and float32 evaluation of the accepted CfC weights reproduced an isolated normalized-score discrepancy at output 133, below its guard. Backend rounding is audited separately from operational decision equality.'))
        for method in METHODS:
            for role in ROLES:
                if (method, role) in resumed:
                    record = resumed[(method, role)]
                    record['summary'].update(timing_origin_run_id=RESUME_RUN, reused_timing=True)
                    records.append(record)
                    log.info('Reused %s | %s: %.4f amortized ms/epoch; accepted regression passed.', LABELS[method], role, record['summary']['median_amortized_ms_per_epoch'])
                    continue
                output = out / 'audit/workers' / (method + '__' + role + '.json')
                command = [sys.executable, '-u', '-m', 'src.experiments.computational_cost_r2_candidate', '--worker', method, role, str(args.repeats), str(output)]
                log.info('Measuring %s | %s in an isolated CPU process.', LABELS[method], role)
                with subprocess.Popen(command, cwd=str(root), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
                    for line in proc.stdout:
                        log.info('%s', line.rstrip())
                    rc = proc.wait()
                require(rc == 0 and output.is_file(), 'Worker failed: ' + method + ' / ' + role + '; see run_log.txt')
                record = read_json(output)
                record['summary'].update(timing_origin_run_id=run_id, reused_timing=False)
                records.append(record)
                write_json(out / 'audit/COMPLETED_WORKERS.json', [r['summary'] for r in records])
        report(out, records)
        passed = all(r['summary']['regression_passed'] for r in records)
        manifest.update(status='COMPLETED_REQUIRES_REVIEW' if passed else 'INCOMPLETE_REGRESSION_REQUIRES_REVIEW',
                        exit_code=0 if passed else 1, workers=len(records), regression_passed=passed,
                        reused_workers=len(resumed), new_workers=len(records) - len(resumed))
        code = 0 if passed else 1
        log.info('All measurements saved. Normal regression status: %s. No monitoring score or guard changed.', 'PASSED' if passed else 'REQUIRES REVIEW; inspect worker diagnostics')
    except Exception:
        manifest['status'] = 'FAILED_REQUIRES_REVIEW'
        manifest['error'] = traceback.format_exc()
        log.exception('%s could not complete.', NAME)
    finally:
        manifest['ended_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'run_manifest.json', manifest)
        log.info('Run status: %s. Results: %s', manifest['status'], out)
        for h in handlers:
            h.flush()
            h.close()
            log.removeHandler(h)
        archive = package(out)
        print('REVIEW ZIP VERIFIED: ' + str(archive), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main(Path.cwd(), sys.argv[1:]))
