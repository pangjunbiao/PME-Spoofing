"""Build the external evaluation benchmark without fitting or scoring a detector."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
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
from zipfile import ZipFile,ZIP_DEFLATED

HERE=Path(__file__).resolve().parent


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def root_dir(explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    for p in [HERE.parents[1],Path.cwd()]+list(HERE.parents):
        if (p/'data/external').is_dir():return p
    return HERE.parents[1]


def choose_step02(root,explicit):
    if explicit:return Path(explicit).expanduser().resolve()
    choices=[]
    for p in (root/'outputs').glob('URBANNAV_STEP02_*'):
        if not (p/'run_manifest.json').is_file():continue
        try:
            m=json.loads((p/'run_manifest.json').read_text(encoding='utf-8'))
            if m['status']=='COMPLETED_REQUIRES_REVIEW':choices.append(p)
        except (OSError,ValueError,KeyError):continue
    if not choices:raise FileNotFoundError('No completed Step-02 output found; use --step02-dir PATH or --step02-zip PATH')
    return sorted(choices,key=lambda p:p.name)[-1]


def report(run,result,status,errors):
    text=['# UrbanNav step 03: external attack benchmark','', 'Status: **'+status+'**','',
      'Step-02 sensor-calibration inputs are verified before use. A successful run preserves their source files and fitted parameters.','',
      '## Evaluation design','',
      '- Medium-Urban-1 remains normal calibration/check data. Only Deep-Urban-1 supplies external attack evaluation cases.',
      '- The original TEX-CUP attack-profile implementation and recipe are retained byte for byte. The three profiles, four rates, four cardinal directions, 5/10 m budgets and 180 s cap are unchanged.',
      '- New-dataset onsets are eight equally spaced ranks in the ordered eligible GNSS epochs. Eligibility uses only sensor timestamps and support. It never uses reference positions, motion scores, neural scores or detection outcomes.',
      '- Each onset has 120 s of supported prior data and follow-up through 180 s and the slowest first 10 m crossing (205 s).',
      '- Every attack file retains the full recording, including its normal prefix. Injection continues beyond 180 s; replay must not reset at the known offline onset.',
      '- Operational files contain only the original detector\'s five GNSS fields. Attack parameters, offsets, onsets and deadlines are saved only under offline_only.',
      '- Native IMU factors, GNSS timestamps, support flags, receiver modes and the frozen metric scale remain unchanged.','']
    if result:
        text+=['## Prepared benchmark','',
            '- Recording: **'+result['recording']+'**.',
            '- Eligible onset epochs: **'+str(result['eligible_onset_epochs'])+'**.',
            '- Attack cases: **384 = 8 onsets × 3 profiles × 4 rates × 4 directions**.',
            '- GNSS observations per complete case: **'+str(result['gnss_epochs'])+'**.',
            '- Shared supported IMU factors: **'+str(result['supported_imu_factors'])+'**.',
            '- Every saved case was reloaded and checked against its injection labels and normal prefix.','',
            'The displacement limits refer to the added spoofing offset, not ordinary vehicle travel distance or total GNSS error. Budget deadlines are continuous first crossings; eligible alarms must be strictly after onset and strictly before the displacement deadline. The 180 s endpoint is inclusive.',
            '', 'The 384 variants share one drive and eight onset groups. They are not 384 independent drives. All cases stay in the evaluation denominator, including any case for which the detector later has unavailable evidence.','',
            '## Next stage','',
            'Run the frozen source PME-GSD implementation with its registered context model, readouts, normalizers and r=2 decision policy. Verify input compatibility and normal replay before interpreting attack results. No threshold, onset or calibration should be selected from external attack outcomes.',
            '', 'This stage contains **no detector performance results** and establishes no winning result or generalization claim.']
    if errors:text+=['','## Errors','',*['- '+e['message'] for e in errors]]
    (run/'review/REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description='UrbanNav step 03: registered external attack benchmark, no detector fitting/scoring')
    ap.add_argument('--project-root');ap.add_argument('--step02-dir');ap.add_argument('--step02-zip');ap.add_argument('--output-root')
    ap.add_argument('--settings',default=str(HERE/'settings.json'));args=ap.parse_args()
    if args.step02_dir and args.step02_zip:ap.error('Use --step02-dir or --step02-zip, not both')
    root=root_dir(args.project_root);parent=Path(args.output_root).expanduser().resolve() if args.output_root else root/'outputs'
    try:parent.resolve().relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must be outside the raw input tree')
    run_id='URBANNAV_STEP03_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'_'+uuid.uuid4().hex[:8]
    run=parent/run_id;run.mkdir(parents=True,exist_ok=False);(run/'review').mkdir()
    log=logging.getLogger(run_id);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.FileHandler(run/'console.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='BLOCKED_REQUIRES_REVIEW';result={};errors=[];versions={};test_record={};source=None
    try:
        for name in ['numpy','pandas','matplotlib']:versions[name]=importlib.import_module(name).__version__
        cfg=json.loads(Path(args.settings).read_text(encoding='utf-8'))
        recipe=json.loads((HERE/'texcup_source_recipe.json').read_text(encoding='utf-8'))
        source_protocol=json.loads((HERE/'SOURCE_PROTOCOL_IDENTITY.json').read_text(encoding='utf-8'))
        for f in source_protocol['files']:
            if digest(HERE/f['delivered_file'])!=f['sha256']:raise ValueError('Original TEX-CUP profile/recipe source changed')
        save_json(run/'settings_resolved.json',cfg)
        (run/'source_snapshot').mkdir()
        for f in HERE.iterdir():
            if f.is_file() and f.suffix in ['.py','.json','.md','.txt']:shutil.copyfile(f,run/'source_snapshot'/f.name)
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_build_attacks.py')
        stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        test_record=dict(run=tests.testsRun,failures=len(tests.failures),errors=len(tests.errors),passed=tests.wasSuccessful())
        save_json(run/'review/SELF_TESTS.json',test_record)
        (run/'review/SELF_TESTS.txt').write_text(stream.getvalue(),encoding='utf-8')
        if not tests.wasSuccessful():raise ValueError('Attack protocol/causality tests failed')
        log.info('Attack protocol tests passed: %d',tests.testsRun)
        if args.step02_zip:
            source=run/'input_cache/step02';source.mkdir(parents=True)
            with ZipFile(Path(args.step02_zip).expanduser()) as z:
                for f in z.infolist():
                    try:(source/f.filename).resolve().relative_to(source.resolve())
                    except ValueError:raise ValueError('Unsafe Step-02 archive path')
                z.extractall(source)
        else:source=choose_step02(root,args.step02_dir)
        log.info('Using completed Step-02 package: %s',source)
        from build_attacks import build_benchmark
        result=build_benchmark(source,run,cfg,recipe,log);status=result['status']
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        log.exception('Step 03 stopped; no detector run was performed')
    finally:
        save_json(run/'review/ERRORS.json',errors);report(run,result,status,errors)
        save_json(run/'run_manifest.json',dict(run_id=run_id,status=status,project_root=str(root),
            step02_directory=str(source) if source else None,python=sys.version,platform=platform.platform(),
            dependency_versions=versions,self_tests=test_record,attack_benchmark_generated=bool(result),
            detector_fitted=False,detector_evaluated=False,external_reference_read=False,
            fitted_parameters_changed=False,alarm_thresholds_selected=False,reset_at_onset=False,
            settings_sha256=digest(Path(args.settings)) if Path(args.settings).exists() else None))
        log.info('Run status: %s',status)
        for h in handlers:h.flush();h.close();log.removeHandler(h)
        files=[]
        for f in sorted(run.rglob('*')):
            rel=f.relative_to(run)
            if f.is_file() and f.suffix!='.zip' and rel.parts[0]!='input_cache':
                files.append(dict(path=rel.as_posix(),size_bytes=f.stat().st_size,sha256=digest(f)))
        save_json(run/'review/package_manifest.json',dict(files=files,raw_sources_duplicated=False,
            full_generated_benchmark_included=True))
        archive=run/'review'/(run_id+'_REVIEW.zip')
        with ZipFile(archive,'w',ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for f in sorted(run.rglob('*')):
                rel=f.relative_to(run)
                if f.is_file() and f!=archive and rel.parts[0]!='input_cache':z.write(f,rel.as_posix())
        print('REVIEW ZIP:',archive);print('RESULTS FOLDER:',run)
        print('Synthetic benchmark only; no detector performance result or external outcome-based selection.')
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
