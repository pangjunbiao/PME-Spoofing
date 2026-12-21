"""Run from PyCharm or project root. All input files remain read-only."""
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
import zipfile

HERE = Path(__file__).resolve().parent


def emergency_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def emergency_json(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')


def project_root(explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    for candidate in [HERE.parents[1], Path.cwd()] + list(HERE.parents):
        if (candidate/'data'/'external').is_dir():
            return candidate
    return HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description='UrbanNav step 01: audit and base preparation; no detector fitting or synthetic attacks.')
    parser.add_argument('--project-root', help='Path containing data/external; normally detected automatically')
    parser.add_argument('--input-root', help='Optional override containing Medium-Urban-1 and Deep-Urban-1')
    parser.add_argument('--output-root', help='Optional override; default PROJECT/outputs')
    parser.add_argument('--settings', default=str(HERE/'settings.json'))
    args = parser.parse_args()
    root = project_root(args.project_root)
    raw = Path(args.input_root).expanduser().resolve() if args.input_root else root/'data'/'external'
    parent = Path(args.output_root).expanduser().resolve() if args.output_root else root/'outputs'
    # Generated files must never be placed under the read-only source tree.
    try:
        parent.resolve().relative_to(raw.resolve())
    except ValueError:
        pass
    else:
        parser.error('--output-root must be outside the read-only input tree')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_id = 'URBANNAV_STEP01_' + stamp + '_' + uuid.uuid4().hex[:8]
    run = parent/run_id
    run.mkdir(parents=True, exist_ok=False)
    (run/'review').mkdir()
    log = logging.getLogger(run_id); log.setLevel(logging.INFO); log.propagate=False
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')
    file_handler = logging.FileHandler(run/'console.log',encoding='utf-8')
    stream_handler = logging.StreamHandler(sys.stdout)
    for handler in (file_handler,stream_handler):
        handler.setFormatter(formatter); log.addHandler(handler)
    checks=[]; summaries=[]; input_bindings=[]; errors=[]; status='BLOCKED_REQUIRES_REVIEW'; exit_code=1
    cfg={}; versions={}; test_result={}
    try:
        for package in ('numpy','pandas','matplotlib'):
            module = importlib.import_module(package)
            versions[package] = module.__version__
        from prepare import (write_json, write_csv, sha256, prepare_recording, add_check, write_report)
        cfg=json.loads(Path(args.settings).read_text(encoding='utf-8'))
        write_json(run/'settings_resolved.json',cfg)
        source=run/'source_snapshot'; source.mkdir()
        for p in HERE.iterdir():
            if p.is_file() and p.suffix in ('.py','.json','.txt','.md'):
                shutil.copyfile(p,source/p.name)
        suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_prepare.py')
        stream=io.StringIO(); result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
        (run/'review'/'SELF_TESTS.txt').write_text(stream.getvalue(),encoding='utf-8')
        test_result=dict(run=result.testsRun,failures=len(result.failures),errors=len(result.errors),passed=result.wasSuccessful())
        write_json(run/'review'/'SELF_TESTS.json',test_result)
        if not result.wasSuccessful(): raise ValueError('Parser/causality self-tests failed; inspect review/SELF_TESTS.txt')
        log.info('Scientific self-tests passed: %d',result.testsRun)
        log.info('Project: %s',root); log.info('Read-only inputs: %s',raw)
        prepared=run/'prepared'; prepared.mkdir()
        for spec in cfg['recordings']:
            try:
                summary,bindings=prepare_recording(raw,prepared,spec,cfg,checks,log)
                summaries.append(summary); input_bindings.extend(bindings)
            except Exception as exc:
                errors.append(dict(recording=spec['name'],type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
                add_check(checks,spec['name'],'recording_prepared',False,str(exc))
                log.exception('%s could not be prepared',spec['name'])
        # If official files differ, retain the audit and identify the difference.
        pins_path=HERE/'official_sources.json'
        pins=json.loads(pins_path.read_text(encoding='utf-8')) if pins_path.exists() else []
        identities=[]
        for pin in pins:
            p=raw/pin['folder']/pin['name']
            if p.is_file():
                actual=sha256(p)
                identities.append(dict(recording=pin['folder'],name=pin['name'],sha256=actual,
                                       validation_copy_sha256=pin['sha256'],matches_validation_copy=actual==pin['sha256']))
                if actual!=pin['sha256']:
                    add_check(checks,pin['folder'],'official_validation_copy_identity',False,
                              pin['name']+' differs from the validation copy; review the input version','WARNING')
        write_csv(run/'review'/'SOURCE_IDENTITY_CHECKS.csv',identities)
        for path,digest in input_bindings:
            if sha256(path)!=digest:
                add_check(checks,path.parent.name,'original_file_unchanged',False,path.name)
        if input_bindings and not any(c['check']=='original_file_unchanged' for c in checks):
            add_check(checks,'ALL','original_files_unchanged',True,f'{len(input_bindings)} files verified before and after processing')
        failed=[c for c in checks if c['severity']=='ERROR' and not c['passed']]
        if len(summaries)==len(cfg['recordings']) and not failed:
            status='COMPLETED_REQUIRES_REVIEW'; exit_code=0
        write_report(run,summaries,checks,status)
        write_json(run/'review'/'AUDIT_SUMMARIES.json',summaries)
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        log.exception('Step 01 stopped')
    finally:
        # Even an unsuccessful run is packaged so the cause can be reviewed.
        # This path also works if a Python dependency is missing.
        sha256=emergency_sha; write_json=emergency_json
        write_json(run/'review'/'ERRORS.json',errors)
        manifest=dict(run_id=run_id,status=status,exit_code=exit_code,
                      project_root=str(root),input_root=str(raw),python=sys.version,platform=platform.platform(),
                      dependency_versions=versions,completed_recordings=[s['name'] for s in summaries],
                      self_tests=test_result,detector_ready=False,detector_fitted=False,attacks_generated=False,
                      fitted_parameters_changed=False,reference_in_operational_inputs=False,
                      stage='AUDIT_AND_BASE_PREPARATION_ONLY',
                      next_stage='Review audit; harmonize quality and reference-frame calibration; then construct registered attacks',
                      settings_sha256=sha256(Path(args.settings)) if Path(args.settings).is_file() else None)
        write_json(run/'run_manifest.json',manifest)
        log.info('Run status: %s',status)
        for handler in list(log.handlers):
            handler.flush(); handler.close(); log.removeHandler(handler)
        package_files=[]
        for p in sorted(run.rglob('*')):
            if p.is_file() and p.suffix.lower()!='.zip':
                package_files.append(dict(path=p.relative_to(run).as_posix(),size_bytes=p.stat().st_size,sha256=sha256(p)))
        write_json(run/'review'/'package_manifest.json',dict(files=package_files,raw_sources_included=False,
                   scope='All generated results and prepared arrays, logs and source snapshot; original input files are not duplicated'))
        archive=run/'review'/(run_id+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p!=archive:
                    z.write(p,p.relative_to(run).as_posix())
        print('REVIEW ZIP:',archive)
        print('RESULTS FOLDER:',run)
        print('This stage contains no detector results and no synthetic attacks.')
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
