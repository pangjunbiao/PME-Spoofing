"""Recompute native stereo motion for a fixed selected clip, without other sensors."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import cv2
import numpy as np
from visual_odometry import StereoOdometry


def process(folder, calibration, destination, indices=None, wait_seconds=0):
    folder, destination = Path(folder), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with np.load(calibration, allow_pickle=False) as z:
        cal = {k:z[k] for k in z.files}
    if indices is None:
        manifest = json.loads((folder/'FRAME_MANIFEST.json').read_text())
        indices = [r['index'] for r in manifest['frames']]
    vo = StereoOdometry(cal)
    records = []
    started = time.perf_counter()
    for index in indices:
        meta = folder/('%06d.json'%index)
        deadline = time.perf_counter()+wait_seconds
        while not meta.exists() and time.perf_counter()<deadline:
            time.sleep(1.)
        if not meta.exists():
            raise FileNotFoundError('Selected stereo pair is not acquired: '+str(meta))
        record = json.loads(meta.read_text())
        if record.get('missing'):
            # The next successful observation will exceed the allowed gap;
            # no visual displacement is imputed for a missing observation.
            continue
        images = []
        for side in ('port','star'):
            im = cv2.imread(str(folder/(side+'_%06d.png'%index)),cv2.IMREAD_GRAYSCALE)
            if im is None or hashlib.sha256(im.tobytes()).hexdigest()!=record['cameras'][side]['decoded_sha256']:
                raise IOError('Source image identity mismatch for '+str(index))
            images.append(im)
        records.append(vo.step(*images,int(record['available_ns']),index))
        if len(records)%40==0:
            print('Stereo-only motion: %d/%d pairs; %d supported steps; %d resets'%(
                len(records),len(indices),sum(r['step_supported'] for r in records),vo.segment),flush=True)
            save(destination, records, started, len(indices), final=False)
    return save(destination, records, started, len(indices), final=True)


def save(destination, records, started, expected, final):
    if not records:
        raise RuntimeError('No visual observations')
    result={k:np.asarray([r[k] for r in records]) for k in records[0]}
    p=destination/'VISUAL_MOTION.npz'
    with (destination/'VISUAL_MOTION.partial').open('wb') as f:
        np.savez_compressed(f,**result)
    (destination/'VISUAL_MOTION.partial').replace(p)
    times=result['time_ns'];ok=result['step_supported']
    segments,counts=np.unique(result['segment'],return_counts=True)
    report=dict(status='COMPLETE' if final else 'IN_PROGRESS',observations=len(records),selected_pairs=expected,
        supported_steps=int(ok.sum()),supported_step_fraction=float(ok[1:].mean()),
        resets=int(result['segment'].max()),longest_segment_pairs=int(counts.max()),
        duration_s=(int(times[-1])-int(times[0]))/1e9,elapsed_s=time.perf_counter()-started,
        GNSS_used=False,IMU_used=False,reference_used=False,
        parameters=dict(image_scale=.5,stereo_depth_m=[3,100],minimum_inliers=20,minimum_inlier_fraction=.15,
            maximum_reprojection_RMS_px=1.5,maximum_keyframe_gap_s=1.1,maximum_relative_stereo_error=.10,
            maximum_speed_mps=60.,maximum_angular_rate_rps=1.5,minimum_image_coverage=.05))
    (destination/'VISUAL_MOTION_REVIEW.json').write_text(json.dumps(report,indent=2))
    if final: print(json.dumps(report,indent=2),flush=True)
    return result,report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('calibration',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();process(a.folder,a.calibration,a.destination)
