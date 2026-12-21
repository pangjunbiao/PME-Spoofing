"""Re-acquire selected native images and recompute camera-only motion."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(_key,'1')
import argparse,json
from pathlib import Path
from acquire import acquire_clip
from run_vision import process
from experiment import load
HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-root',type=Path,default=HERE.parents[1]/'outputs/TEX_SENSOR_RAW')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--role',choices=['FIT','CHECK','BOTH'],default='BOTH')
    a=p.parse_args();root=a.work_root.resolve();root.mkdir(parents=True,exist_ok=True)
    for role,kind in [('FIT','may09'),('CHECK','may12')]:
        if a.role not in (role,'BOTH'):continue
        g=load(HERE/'assets/inputs'/(role+'_gnss.npz'))
        folder=root/'frames'/kind
        acquire_clip(kind,int(g['time_ns'][0]),int(g['time_ns'][-1]),root/'range_cache',folder,
            stride=5,workers=a.workers,budget=6*1024**3)
        process(folder,HERE/'assets/calibration/STEREO_CALIBRATION.npz',root/'visual'/role)
    print('Raw-image recomputation complete. These are motion outputs, not detector performance.',flush=True)
    print('OUTPUT:',root,flush=True)


if __name__=='__main__':main()
