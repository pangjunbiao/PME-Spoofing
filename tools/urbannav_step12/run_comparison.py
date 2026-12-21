"""One-command frozen reproduction, including original strong neural controls."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,zipfile,hashlib
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent


def command(args,log):
    with log.open('w',encoding='utf-8') as f:
        process=subprocess.Popen([sys.executable,*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
            text=True,encoding='utf-8',errors='replace')
        for line in process.stdout:print(line,end='',flush=True);f.write(line)
        if process.wait():raise RuntimeError('Command failed; inspect '+str(log))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root');ap.add_argument('--output-root')
    for k in range(1,5):ap.add_argument('--step%02d-dir'%k)
    ap.add_argument('--existing-run',type=Path,help='Verify/package a completed fit or frozen run instead of replaying it again')
    a=ap.parse_args();root=Path(a.project_root).resolve() if a.project_root else Path.cwd().resolve()
    parent=Path(a.output_root).resolve() if a.output_root else root/'outputs'
    try:parent.relative_to((root/'data/external').resolve())
    except ValueError:pass
    else:ap.error('Outputs must be outside raw inputs')
    review=parent/('U12C_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));review.mkdir(parents=True)
    status='BLOCKED_REQUIRES_REVIEW';errors=[]
    try:
        if a.existing_run:
            run=a.existing_run.resolve()
            if json.loads((run/'run_manifest.json').read_text())['status']!='COMPLETED_REQUIRES_REVIEW':raise ValueError('Input run incomplete')
        else:
            args=[HERE/'replay_locked.py','--project-root',root,'--output-root',review/'r']
            for k in range(1,5):
                value=getattr(a,'step%02d_dir'%k)
                if value:args += ['--step%02d-dir'%k,value]
            command(args,review/'FROZEN_REPLAY_CONSOLE.log')
            choices=list((review/'r').glob('U12F_*'))
            if len(choices)!=1:raise ValueError('Ambiguous frozen replay output')
            run=choices[0]
        if not (run/'review/ORIGINAL_NEURAL_CONTROLS.json').exists():
            command([HERE/'original_controls.py',run],review/'ORIGINAL_CONTROLS_CONSOLE.log')
        command([HERE/'audit_results.py',run],review/'AUDIT_CONSOLE.log')
        locks=json.loads((run/'calibration/ALL_METHODS_LOCK.json').read_text())['files']
        for path,expected in locks.items():
            if hashlib.sha256((run/'calibration'/path).read_bytes()).hexdigest()!=expected:raise ValueError('Fitted parameter changed: '+path)
        if a.existing_run:shutil.copytree(run,review/'d',ignore=shutil.ignore_patterns('*.zip','__pycache__','*.pyc'))
        shutil.copytree(HERE,review/'src',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        shutil.copytree(run/'comparison_with_original_controls',review/'comparison')
        status='COMPLETED_REQUIRES_REVIEW'
    except Exception as exc:
        errors.append(dict(type=type(exc).__name__,message=str(exc)));print('Stopped:',str(exc),flush=True)
    finally:
        (review/'run_manifest.json').write_text(json.dumps(dict(status=status,errors=errors,new_fitting=False,
            reused_completed_run=bool(a.existing_run),main_variant='Paired fitting with learned attenuation',
            original_MLP_CfC_always_retained=True,prior_Deep_results_known=True),indent=2))
        files=[dict(path=p.relative_to(review).as_posix(),size_bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for p in sorted(review.rglob('*')) if p.is_file() and p.suffix not in ('.zip','.pyc') and '__pycache__' not in p.parts]
        (review/'PACKAGE_MANIFEST.json').write_text(json.dumps(dict(files=files),indent=2))
        archive=review/(review.name+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(review.rglob('*')):
                if p.is_file() and p.suffix not in ('.zip','.pyc') and '__pycache__' not in p.parts:z.write(p,p.relative_to(review).as_posix())
        print('STATUS:',status,flush=True);print('REVIEW ZIP:',archive,flush=True)
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
