"""Reproduce the TEX-CUP stereo detector comparison with two new baselines."""
from __future__ import annotations
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')
import argparse
import datetime
import hashlib
import io
import json
import shutil
import sys
import traceback
import unittest
import uuid
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFERENCE = HERE/'reference'
sys.path[:0] = [str(HERE), str(REFERENCE), str(REFERENCE/'source')]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def js(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def source_checks():
    package = HERE/'PACKAGE_BINDING.json'
    if not package.exists():
        raise IOError('Complete package binding is missing')
    binding = json.loads(package.read_text())
    for entry in binding['files']:
        if sha(HERE/entry['path']) != entry['sha256']:
            raise IOError('Delivered package file changed: '+entry['path'])
    original = json.loads((REFERENCE/'assets/PACKAGE_BINDING.json').read_text())
    for entry in original['files']:
        if sha(REFERENCE/entry['path']) != entry['sha256']:
            raise IOError('Frozen sensor-transfer file changed: '+entry['path'])
    from experiment import verify_source
    verify_source()
    protocol = json.loads((HERE/'PROTOCOL.json').read_text())
    if sha(HERE/'source_cusum.py') != protocol['cusum']['source_rule_sha256']:
        raise IOError('Original independent CUSUM rule changed')
    return len(binding['files']), len(original['files'])


def write_lock(folder):
    folder = Path(folder)
    files = ['baselines.py','calibrate.py','source_cusum.py','PROTOCOL.json']
    lock = dict(locked_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        baseline_models_sha256=sha(folder/'BASELINE_MODELS.json'),
        source_files=[dict(path=name, sha256=sha(HERE/name)) for name in files],
        FIT_inputs=[dict(path=str(p.relative_to(REFERENCE)), sha256=sha(p)) for p in
            [REFERENCE/'assets/inputs/FIT_gnss.npz', REFERENCE/'assets/visual/FIT_VISUAL_MOTION.npz']],
        reference_package_binding_sha256=sha(REFERENCE/'assets/PACKAGE_BINDING.json'),
        calibration_and_selection_role='2019May09 FIT only',
        new_baseline_CHECK_performance_used=False,
        original_proposed_CHECK_outcomes_already_known=True)
    js(folder/'MODEL_LOCK.json', lock)
    return lock


def verify_lock(folder):
    folder = Path(folder)
    lock = json.loads((folder/'MODEL_LOCK.json').read_text())
    if sha(folder/'BASELINE_MODELS.json') != lock['baseline_models_sha256']:
        raise IOError('Locked baseline model changed')
    for entry in lock['source_files']:
        if sha(HERE/entry['path']) != entry['sha256']:
            raise IOError('Locked detector source changed: '+entry['path'])
    for entry in lock['FIT_inputs']:
        if sha(REFERENCE/entry['path']) != entry['sha256']:
            raise IOError('Locked FIT observation changed')
    if sha(REFERENCE/'assets/PACKAGE_BINDING.json') != lock['reference_package_binding_sha256']:
        raise IOError('Frozen reference bundle changed')
    return lock


def unit_checks(root):
    stream = io.StringIO()
    tests = unittest.defaultTestLoader.discover(str(HERE), pattern='test_baselines.py')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(tests)
    (root/'UNIT_CHECKS.log').write_text(stream.getvalue(), encoding='utf-8')
    if not result.wasSuccessful():
        raise AssertionError(stream.getvalue())
    return result.testsRun


class Tee:
    def __init__(self, stream, handle):
        self.stream = stream; self.handle = handle
    def write(self, text):
        self.stream.write(text); self.handle.write(text); self.handle.flush()
    def flush(self):
        self.stream.flush(); self.handle.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=HERE.parents[1]/'outputs')
    parser.add_argument('--refit-baselines', action='store_true',
                        help='Repeat all 9 May baseline calibration and selection; proposed models remain fixed')
    args = parser.parse_args()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root = args.output_root.resolve()/('TEX_VO_'+stamp+'_'+uuid.uuid4().hex[:6])
    root.mkdir(parents=True)
    archive = root.with_name(root.name+'_REVIEW.zip')
    stdout, stderr = sys.stdout, sys.stderr
    log = (root/'CONSOLE.log').open('w', encoding='utf-8')
    sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
    status = 'BLOCKED_REQUIRES_REVIEW'
    try:
        import numpy as np
        import pandas as pd
        from experiment import load, evaluate
        from visual_odometry import align_visual_to_gnss
        from benchmark import cases_and_positions, metrics
        from baselines import cusum_trace, ptc_trace
        from calibrate import select_models
        from audit import validate
        import report
        import validate as original_validation
        counts = source_checks()
        print('Verified delivered source and original sensor-transfer binding:', counts, flush=True)
        print('Camera-only image-derived motion factors reused; no native-image rebuild in this stage.', flush=True)
        checks = unit_checks(root)
        print('Algorithm checks passed:', checks, flush=True)
        protocol = json.loads((HERE/'PROTOCOL.json').read_text())
        calibration = root/'calibration'
        if args.refit_baselines:
            models = select_models(REFERENCE, protocol, calibration)
            lock = write_lock(calibration)
        else:
            verify_lock(HERE/'calibration')
            shutil.copytree(HERE/'calibration', calibration)
            models = json.loads((calibration/'BASELINE_MODELS.json').read_text())
            lock = verify_lock(calibration)
        print('9 May baseline settings locked BEFORE this run\'s CHECK replay:',
              models['CUSUM']['candidate'], models['PTC']['candidate'], flush=True)
        results_dir = root/'results'
        original_protocol = json.loads((REFERENCE/'assets/PROTOCOL.json').read_text())
        rows = evaluate(REFERENCE/'assets/inputs', REFERENCE/'assets/visual/CHECK_VISUAL_MOTION.npz',
                        REFERENCE/'assets/camera_model', original_protocol, results_dir)
        expected = json.loads((REFERENCE/'assets/EXPECTED_RESULTS.json').read_text())
        for got, want in zip(rows, expected):
            for name in ('method','cases','before5m','before10m','within180s','normal_alarms'):
                if got[name] != want[name]:
                    raise AssertionError('Original detector replay changed: '+got['method']+' '+name)
            np.testing.assert_allclose(got['capped_delay_s'], want['capped_delay_s'], rtol=0, atol=1e-8)
        original_review = original_validation.run(REFERENCE/'assets/inputs', REFERENCE/'assets/camera_model',
                                                   results_dir, original_protocol)
        (results_dir/'INDEPENDENT_VALIDATION.json').rename(results_dir/'ORIGINAL_DETECTORS_VALIDATION.json')
        g = load(REFERENCE/'assets/inputs/CHECK_gnss.npz')
        camera = align_visual_to_gnss(load(REFERENCE/'assets/visual/CHECK_VISUAL_MOTION.npz'), g['time_ns'])
        cases, positions = cases_and_positions(g, original_protocol)
        js(results_dir/'ATTACK_CASES.json', cases)
        for name, function in [('CUSUM',cusum_trace), ('PTC',ptc_trace)]:
            print('Locked '+name+' replay: one normal history and all 384 attacks', flush=True)
            trace = function(g, camera, positions, models[name]['model'])
            np.savez_compressed(results_dir/(name+'_DECISIONS.npz'), **trace)
            total, detail = metrics(trace, cases, g['time_ns'][0], g['time_ns'][-1])
            rows.append(dict(method=name, **total))
            js(results_dir/(name+'_CASE_METRICS.json'), detail)
            print(json.dumps(rows[-1],indent=2), flush=True)
        js(results_dir/'RESULTS.json', rows)
        validation, paired = validate(rows, cases, g, camera, positions, models, results_dir)
        # Recheck both data and source identities after the entire replay.
        source_checks(); verify_lock(calibration)
        report.write(root, rows, models, paired)
        status = 'COMPLETED_REQUIRES_REVIEW'
        js(root/'RUN_MANIFEST.json', dict(status=status, created_UTC=stamp,
            refit_baselines=args.refit_baselines, unit_checks=checks,
            baseline_models_sha256=lock['baseline_models_sha256'],
            original_rows_reproduced=True, baseline_comparison_validation=validation,
            original_detector_validation=original_review, results=rows,
            input_scope='Same frozen 480 s sensor-adaptation clips; 384 cases per role',
            original_proposed_models_changed=False, native_images_recomputed=False,
            final_review_zip=str(archive)))
        print(pd.read_csv(results_dir/'VISUAL_BASELINE_COMPARISON.csv').to_string(index=False), flush=True)
    except Exception:
        message = traceback.format_exc()
        print(message, file=sys.stderr)
        (root/'ERROR.txt').write_text(message, encoding='utf-8')
        js(root/'RUN_MANIFEST.json', dict(status=status, error=message))
    finally:
        try:
            snapshot = root/'code_snapshot'
            shutil.copytree(HERE, snapshot, ignore=shutil.ignore_patterns('__pycache__'))
            if (root/'calibration').exists():
                shutil.copytree(root/'calibration', snapshot/'calibration', dirs_exist_ok=True)
            print('STATUS:', status, flush=True)
            print('RESULTS FOLDER:', root, flush=True)
            if status == 'COMPLETED_REQUIRES_REVIEW':
                print('RESULT TABLE CSV:', root/'results/VISUAL_BASELINE_COMPARISON.csv', flush=True)
                print('RESULT TABLE PDF:', root/'VISUAL_BASELINE_COMPARISON.pdf', flush=True)
            print('REVIEW ZIP:', archive, flush=True)
        finally:
            sys.stdout, sys.stderr = stdout, stderr
            log.close()
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob('*')):
                if f.is_file():
                    z.write(f, str(f.relative_to(root)))
    return 0 if status == 'COMPLETED_REQUIRES_REVIEW' else 1


if __name__ == '__main__':
    raise SystemExit(main())
