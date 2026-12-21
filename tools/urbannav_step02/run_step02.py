"""PyCharm/terminal entry point; preserves every step-01 source file."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import io
import json
import logging
from pathlib import Path
import platform
import shutil
import sys
import traceback
import unittest
import uuid
from zipfile import ZipFile, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def find_root(explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    for p in [HERE.parents[1],Path.cwd()]+list(HERE.parents):
        if (p/'data/external').is_dir():return p
    return HERE.parents[1]


def choose_step01(root,explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    choices=[]
    for p in (root/'outputs').glob('URBANNAV_STEP01_*'):
        if not p.is_dir() or not (p/'run_manifest.json').is_file():continue
        try:
            m=json.loads((p/'run_manifest.json').read_text(encoding='utf-8'))
            if m.get('status')=='COMPLETED_REQUIRES_REVIEW':choices.append(p)
        except (OSError,ValueError):continue
    if not choices:raise FileNotFoundError('No completed step-01 output found. Use --step01-dir PATH or --step01-zip PATH.')
    return sorted(choices,key=lambda p:p.name)[-1]


def write_report(run,result,status,errors):
    text=['# UrbanNav step 02: normal sensor calibration','', 'Status: **'+status+'**','',
      'This stage fits sensor calibration only. It creates no synthetic attacks, fits no detector readouts, and selects no alarm threshold.','',
      '## Protocol','',
      '- Shared force correction and the HDOP-to-metre multiplier use only the first 60% of Medium-Urban-1, with a 10 s purge at boundaries.',
      '- The later Medium normal portion checks the frozen correction; it is not used to change the fit.',
      '- Deep-Urban-1 reference navigation is never opened. Its GNSS positions cannot influence the shared calibration.',
      '- Each recording uses the same prescribed 3 s trusted startup procedure on native IMU samples only. Its plausibility gates are not certified standstill detection.',
      '- Original positions, timestamps, quality reports and native IMU data are preserved. The reference is never used to correct operational GNSS positions.','',
      '## Coordinate conventions','',
      'Native axes are x right, y forward, z up. The reference attitude is Rz(-heading) Rx(pitch) Ry(roll), checked against the authors\' pose-conversion code and against Medium reference position/velocity.',
      'Published names denote FROM-first TO-second transforms. ANTENNA_T_IMU is used directly; body_T_SPAN is inverted. The independent +0.28 m and +0.14 m chain reproduces the authors\' LiDAR-to-SPAN +0.42 m translation.',
      'Reference velocity is transferred to the IMU point using angular motion and the reference/IMU offset, for offline calibration targets only.','']
    if result:
        q=result['quality_calibration'];f=result['force_fit_and_normal_check']
        text+=['## Fitted quantities','',
          '- HDOP multiplier: **'+format(q['multiplier_m_per_hdop'],'.8g')+' m per unit HDOP**.',
          '- Effective force correction (native axes, m/s²): `'+str(result['force_correction_mps2'])+'`.',
          '- Force fit: '+str(result['force_fit']['intervals'])+' supported 1, 2 and 5 s intervals.','',
          '| Normal partition | Force-target RMS before (m/s²) | Force-target RMS after (m/s²) |',
          '|---|---:|---:|']
        for part in ['FIT','NORMAL_CHECK']:
            text.append('| '+part+' | '+format(f[part]['before_mps2']['rms'],'.6f')+' | '+format(f[part]['after_mps2']['rms'],'.6f')+' |')
        text+=['','| Recording | GNSS epochs | Metric scales | Supported causal factors |','|---|---:|---:|---:|']
        for r in result['recordings']:
            text.append('| '+r['recording']+' | '+str(r['gnss_epochs'])+' | '+str(r['calibrated_quality_epochs'])+' | '+str(r['valid_imu_factors'])+' |')
        text+=['','The empirical scale is `max(0.02, kappa * HDOP)` metres. Kappa is the uncentered RMS of horizontal receiver/reference-antenna residuals divided by HDOP on eligible normal fitting epochs.',
               'It includes ordinary offsets and reference/model errors. It is not a receiver-reported standard deviation, exact whitening, or a guaranteed confidence bound. HDOP alone cannot represent every urban multipath effect.','',
               'The duration-normalized force correction follows the paper\'s ridge fit. Specific force retains gravity; neither absolute IMU trajectories nor reference attitudes enter the operational factors.','',
               'All normal-check diagnostics are reported without selecting a new fit. Review any distribution change before making a detector-performance claim.','',
               '## Next step','',
               'Review this calibration package, then build the same registered synthetic attack profiles and replay the frozen TEX-CUP detector. Any later detector recalibration must be identified separately. This is normal-calibrated sensor transfer, not completely zero-shot transfer.']
    if errors:text+=['','## Errors','',*['- '+e['message'] for e in errors]]
    (run/'review/REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description='UrbanNav step 02: uncertainty and force-sensor calibration only')
    ap.add_argument('--project-root');ap.add_argument('--step01-dir');ap.add_argument('--step01-zip')
    ap.add_argument('--output-root');ap.add_argument('--settings',default=str(HERE/'settings.json'))
    args=ap.parse_args()
    if args.step01_dir and args.step01_zip:ap.error('Choose --step01-dir or --step01-zip, not both')
    root=find_root(args.project_root)
    parent=Path(args.output_root).expanduser().resolve() if args.output_root else root/'outputs'
    input_tree=(root/'data/external').resolve()
    try:parent.resolve().relative_to(input_tree)
    except ValueError:pass
    else:ap.error('Output root must be outside data/external')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id='URBANNAV_STEP02_'+stamp+'_'+uuid.uuid4().hex[:8]
    run=parent/run_id;run.mkdir(parents=True,exist_ok=False);(run/'review').mkdir()
    log=logging.getLogger(run_id);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.FileHandler(run/'console.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='BLOCKED_REQUIRES_REVIEW';result={};errors=[];versions={};test_summary={};step01=None;cfg={}
    try:
        for name in ['numpy','pandas','scipy','matplotlib']:versions[name]=importlib.import_module(name).__version__
        cfg=json.loads(Path(args.settings).read_text(encoding='utf-8'));save_json(run/'settings_resolved.json',cfg)
        snapshot=run/'source_snapshot';snapshot.mkdir()
        for p in HERE.iterdir():
            if p.is_file() and p.suffix in ['.py','.json','.md','.txt']:shutil.copyfile(p,snapshot/p.name)
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_calibrate.py')
        stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (run/'review/SELF_TESTS.txt').write_text(stream.getvalue(),encoding='utf-8')
        test_summary=dict(run=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors),passed=tests.wasSuccessful())
        save_json(run/'review/SELF_TESTS.json',test_summary)
        if not tests.wasSuccessful():raise ValueError('Calibration scientific tests failed; inspect SELF_TESTS.txt')
        log.info('Calibration tests passed: %d',tests.testsRun)
        if args.step01_zip:
            step01=run/'input_cache/step01';step01.mkdir(parents=True)
            with ZipFile(Path(args.step01_zip).expanduser()) as z:
                for info in z.infolist():
                    target=(step01/info.filename).resolve()
                    try:target.relative_to(step01.resolve())
                    except ValueError:raise ValueError('Unsafe path in step-01 ZIP')
                z.extractall(step01)
        else:step01=choose_step01(root,args.step01_dir)
        log.info('Step-01 package: %s',step01)
        from calibrate import run_calibration
        result=run_calibration(step01,run,cfg,log)
        status=result['status']
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        log.exception('Step 02 stopped; no detector result was produced')
    finally:
        save_json(run/'review/ERRORS.json',errors)
        write_report(run,result,status,errors)
        save_json(run/'run_manifest.json',dict(run_id=run_id,status=status,project_root=str(root),
            step01_directory=str(step01) if step01 else None,python=sys.version,platform=platform.platform(),
            dependency_versions=versions,self_tests=test_summary,detector_ready=False,detector_fitted=False,
            attacks_generated=False,deep_reference_read=False,
            fitted_quantities='Medium-only sensor correction and empirical quality scale; IMU-only startup per drive',
            detector_weights_changed=False,alarm_thresholds_selected=False,
            settings_sha256=digest(Path(args.settings)) if Path(args.settings).is_file() else None))
        log.info('Run status: %s',status)
        for h in handlers:h.flush();h.close();log.removeHandler(h)
        files=[]
        for p in sorted(run.rglob('*')):
            relative=p.relative_to(run)
            if p.is_file() and p.suffix!='.zip' and relative.parts[0]!='input_cache':
                files.append(dict(path=relative.as_posix(),size_bytes=p.stat().st_size,sha256=digest(p)))
        save_json(run/'review/package_manifest.json',dict(files=files,source_inputs_duplicated=False))
        archive=run/'review'/(run_id+'_REVIEW.zip')
        with ZipFile(archive,'w',compression=ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for p in sorted(run.rglob('*')):
                relative=p.relative_to(run)
                if p.is_file() and p!=archive and relative.parts[0]!='input_cache':z.write(p,relative.as_posix())
        print('REVIEW ZIP:',archive)
        print('RESULTS FOLDER:',run)
        print('No detector fitting, alarm-threshold selection, or synthetic attacks in this stage.')
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':
    raise SystemExit(main())
