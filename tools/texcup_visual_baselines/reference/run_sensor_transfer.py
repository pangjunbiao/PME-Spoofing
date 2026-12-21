"""Replay the verified TEX-CUP IMU-to-stereo sensor-replacement pilot."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_key,'1')
import argparse,datetime,json,shutil,sys,traceback,zipfile
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from experiment import load,sha,js,verify_source,fit_camera_model,evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=HERE.parents[1]/'outputs')
    p.add_argument('--refit',action='store_true',help='Repeat camera training on packaged 9 May observations; requires PyTorch')
    a=p.parse_args()
    tag=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root=a.output_root.resolve()/('TEX_SENSOR_'+tag);root.mkdir(parents=True)
    status='BLOCKED_REQUIRES_REVIEW'
    try:
        manifest=json.loads((HERE/'assets/PACKAGE_BINDING.json').read_text())
        for r in manifest['files']:
            if sha(HERE/r['path'])!=r['sha256']:
                raise IOError('Experiment input/source changed: '+r['path'])
        verify_source()
        protocol=json.loads((HERE/'assets/PROTOCOL.json').read_text())
        model_folder=HERE/'assets/camera_model'
        if a.refit:
            model_folder=root/'camera_model'
            fit_camera_model(HERE/'assets/inputs',HERE/'assets/visual/FIT_VISUAL_MOTION.npz',model_folder,protocol)
        print('Verified inputs and frozen source. Stereo motion was derived from native images without GNSS, IMU or reference assistance.',flush=True)
        result=evaluate(HERE/'assets/inputs',HERE/'assets/visual/CHECK_VISUAL_MOTION.npz',model_folder,protocol,root/'results')
        from validate import run as validate_run
        validate_run(HERE/'assets/inputs',model_folder,root/'results',protocol)
        from report import write_report
        write_report(root,result,HERE/'assets')
        from motion_audit import build as motion_audit
        motion_audit(HERE/'assets',root/'motion_audit')
        if not a.refit:
            expected=json.loads((HERE/'assets/EXPECTED_RESULTS.json').read_text())
            for got,want in zip(result,expected):
                for key in ('method','cases','before5m','before10m','within180s','normal_alarms'):
                    if got[key]!=want[key]:raise AssertionError('Replay count differs: '+got['method']+' '+key)
        status='COMPLETED_REQUIRES_REVIEW'
        js(root/'RUN_MANIFEST.json',dict(status=status,source=str(HERE),refit=a.refit,
            default_mode='Frozen motion-factor replay, not raw image recomputation',
            test_recording='2019May12',input_binding_sha256=sha(HERE/'assets/PACKAGE_BINDING.json'),
            results=result))
    except Exception:
        message=traceback.format_exc();print(message,file=sys.stderr)
        (root/'ERROR.txt').write_text(message)
        js(root/'RUN_MANIFEST.json',dict(status=status,error=message))
    finally:
        shutil.copytree(HERE/'assets',root/'experiment_assets',ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        shutil.copytree(HERE,root/'code_snapshot',ignore=shutil.ignore_patterns('assets','__pycache__'),dirs_exist_ok=True)
        archive=root.with_name(root.name+'_REVIEW.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for f in sorted(root.rglob('*')):
                if f.is_file():z.write(f,str(f.relative_to(root)))
        print('STATUS:',status,flush=True)
        if status=='COMPLETED_REQUIRES_REVIEW':
            print('RESULT TABLE CSV:',root/'results/SENSOR_COMPARISON.csv',flush=True)
            print('RESULT TABLE PDF:',root/'SENSOR_COMPARISON.pdf',flush=True)
        print('RESULTS FOLDER:',root,flush=True);print('REVIEW ZIP:',archive,flush=True)
    return 0 if status=='COMPLETED_REQUIRES_REVIEW' else 1


if __name__=='__main__':raise SystemExit(main())
