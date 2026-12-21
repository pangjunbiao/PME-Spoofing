"""Launch the unchanged Step-12 replay with an isolated numerical preflight.

Only child-process threading/backend environment variables are changed.
No model, threshold, source data, DLL, or installed package is modified.
"""
from pathlib import Path
import argparse
from datetime import datetime,timezone
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE=Path(__file__).resolve().parent
THREAD_KEYS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')


def child_environment(parent):
    env=dict(parent)
    env['MKL_THREADING_LAYER']='SEQUENTIAL'
    for key in THREAD_KEYS:env[key]='1'
    # Preserve the runtime's duplicate-initialization check.
    env['KMP_DUPLICATE_LIB_OK']='FALSE'
    return env


def command(args,log,env):
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace',env=env)
        for line in p.stdout:
            print(line,end='',flush=True);f.write(line);f.flush()
        return p.wait()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root');ap.add_argument('--output-root')
    ap.add_argument('--probe-only',action='store_true')
    ap.add_argument('--existing-run',help='Optional completed Step-12 run; never use a blocked run')
    for k in range(1,5):ap.add_argument('--step%02d-dir'%k)
    args=ap.parse_args();root=Path(args.project_root).resolve() if args.project_root else Path.cwd().resolve()
    parent=Path(args.output_root).resolve() if args.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must be outside data/external')
    # Compact names keep nested calibration and review files below Windows MAX_PATH.
    run=parent/('U12W_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True,exist_ok=False);status='BLOCKED_REQUIRES_REVIEW';errors=[];table=None
    env=child_environment(os.environ)
    info=dict(python_executable=sys.executable,platform=sys.platform,
        child_environment={k:env[k] for k in (*THREAD_KEYS,'MKL_THREADING_LAYER','KMP_DUPLICATE_LIB_OK')},
        installed_packages_modified=False,DLL_files_modified=False,model_or_threshold_changed=False)
    (run/'LAUNCH_ENVIRONMENT.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    try:
        if not (HERE/'run_comparison.py').is_file():raise FileNotFoundError('Original Step-12 tools are missing. Merge this patch into tools/urbannav_step12.')
        print('Checking numerical libraries before replay; duplicate-runtime override is disabled.',flush=True)
        code=command([HERE/'windows_probe.py','--output',run/'probe'],run/'PREFLIGHT_CONSOLE.log',env)
        if code:
            raise RuntimeError('Numerical preflight failed (exit %s). No detector results were produced. '
                'Keep this review ZIP; use the isolated-environment instructions in WINDOWS_REPLAY_README.md.'%code)
        probe=json.loads((run/'probe/PROBE_RESULT.json').read_text())
        if not probe.get('passed'):raise RuntimeError('Numerical preflight did not pass')
        if args.probe_only:
            status='PROBE_PASSED_NO_DETECTOR_REPLAY'
        else:
            replay_parent=run/'r'
            cmd=[HERE/'run_comparison.py','--project-root',root,'--output-root',replay_parent]
            for k in range(1,5):
                value=getattr(args,'step%02d_dir'%k)
                if value:cmd.extend(['--step%02d-dir'%k,value])
            if args.existing_run:cmd.extend(['--existing-run',args.existing_run])
            code=command(cmd,run/'COMPARISON_CONSOLE.log',env)
            if code:raise RuntimeError('Comparison stopped (exit %s). Inspect COMPARISON_CONSOLE.log; a blocked replay is not a result.'%code)
            choices=list(replay_parent.glob('U12C_*'))
            if len(choices)!=1:raise RuntimeError('Expected exactly one newly created comparison run')
            completed=choices[0]
            if json.loads((completed/'run_manifest.json').read_text())['status']!='COMPLETED_REQUIRES_REVIEW':
                raise RuntimeError('Comparison status is not complete')
            source=completed/'comparison'
            if not (source/'URBANNAV_COMPARISON.csv').is_file():raise RuntimeError('Final comparison table is missing')
            shutil.copytree(source,run/'comparison')
            table=run/'comparison/URBANNAV_COMPARISON.csv'
            status='COMPLETED_REQUIRES_REVIEW'
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc)));print('Stopped:',str(exc),flush=True)
    finally:
        (run/'run_manifest.json').write_text(json.dumps(dict(status=status,errors=errors,
            numerical_preflight_only=args.probe_only,result_table_created=table is not None,
            reused_completed_run=bool(args.existing_run),fresh_detector_replay=bool(table is not None and not args.existing_run),
            replay_settings_or_fitted_parameters_changed=False,Windows_specific_fix_verified_on_this_machine=(sys.platform=='win32' and status=='COMPLETED_REQUIRES_REVIEW' and not args.existing_run)),
            indent=2),encoding='utf-8')
        archive=run/(run.name+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(run.rglob('*')):
                if p.is_file() and p.suffix not in ('.zip','.pyc') and '__pycache__' not in p.parts:z.write(p,p.relative_to(run).as_posix())
        print('STATUS:',status,flush=True)
        if table:
            print('RESULT TABLE CSV:',table,flush=True)
            for suffix in ('.pdf','.tex','.png'):
                p=table.with_suffix(suffix)
                if p.is_file():print('RESULT TABLE '+suffix[1:].upper()+':',p,flush=True)
        print('REVIEW ZIP:',archive,flush=True);print('RESULTS FOLDER:',run,flush=True)
    return 0 if status in ('COMPLETED_REQUIRES_REVIEW','PROBE_PASSED_NO_DETECTOR_REPLAY') else 1


if __name__=='__main__':raise SystemExit(main())
