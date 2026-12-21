"""Stereo-only observations and calibration; no GNSS/IMU/reference inputs."""
from __future__ import annotations
import hashlib
import json
import zlib
from pathlib import Path
import cv2
import h5py
import numpy as np
from remote_hdf5 import RangeFile, prefetch_dataset

URLS = {
    'calibration': 'https://rnl-data.ae.utexas.edu/texcup/camera-calibration-stereo/camera/images.h5',
    'may09': 'https://rnl-data.ae.utexas.edu/texcup/2019May09-rover/camera/images.h5',
    'may12': 'https://rnl-data.ae.utexas.edu/texcup/2019May12-rover/camera/images.h5',
}


class StereoSource:
    def __init__(self, kind, cache, budget=1024**3, local_path=None):
        self.raw = None if local_path else RangeFile(URLS[kind], cache, max_download_bytes=budget)
        self.h5 = h5py.File(str(local_path) if local_path else self.raw, 'r')
        self.kind = kind
        self.local_path = None if local_path is None else str(local_path)

    def close(self):
        self.h5.close()
        if self.raw is not None:
            self.raw.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def exists(self, index):
        key = '%06d' % index
        return key in self.h5['port'] and key in self.h5['star']

    def observation(self, index, pixels=True):
        key = '%06d' % index
        if not self.exists(index):
            raise KeyError('Stereo pair unavailable: ' + key)
        result = dict(index=int(index), key=key, cameras={})
        datasets = {}
        for side in ('port', 'star'):
            d = self.h5[side][key]
            datasets[side] = d
            attrs = {k: float(v) for k, v in d.attrs.items()}
            result['cameras'][side] = dict(shape=list(d.shape), attributes=attrs)
        decoded = None
        if pixels and self.raw is not None:
            try:
                decoded = self._multipart_images(datasets)
            except (IOError, ValueError, zlib.error):
                decoded = None
        if pixels:
            for side in ('port', 'star'):
                d = datasets[side]
                if decoded is not None:
                    a = decoded[side]
                else:
                    if self.raw is not None:prefetch_dataset(self.raw, d)
                    a = np.ascontiguousarray(d[:])
                if a.ndim != 2 or a.dtype != np.uint8:
                    raise ValueError('Expected native 2-D monochrome byte image')
                result[side] = a
                result['cameras'][side]['decoded_sha256'] = hashlib.sha256(a.tobytes()).hexdigest()
                result['cameras'][side]['pixel_transport'] = 'verified_deflate_chunks' if decoded is not None else 'HDF5_reader'
        a, b = [result['cameras'][s]['attributes'] for s in ('port', 'star')]
        if 'frame_id' in a and 'frame_id' in b and a['frame_id'] != b['frame_id']:
            raise ValueError('Stereo frame identifiers disagree')
        result['receipt_skew_s'] = abs(a['tstamp'] - b['tstamp'])
        result['available_ns'] = int(round(max(a['tstamp'], b['tstamp']) * 1e9))
        result['stereo_supported'] = result['receipt_skew_s'] <= .01
        return result

    def _multipart_images(self, datasets):
        specifications=[];extents=[]
        for side,d in datasets.items():
            if d.dtype!=np.uint8 or d.ndim!=2 or d.chunks is None or d.fletcher32:
                raise ValueError('Direct compressed reader does not support this image layout')
            filters=[d.id.get_create_plist().get_filter(i)[0] for i in range(d.id.get_create_plist().get_nfilters())]
            if any(f not in (1,2) for f in filters):raise ValueError('Unsupported compression filter')
            for i in range(d.id.get_num_chunks()):
                c=d.id.get_chunk_info(i)
                if c.byte_offset is None or c.size<=0:continue
                specifications.append((side,d.shape,d.chunks,c.chunk_offset,c.filter_mask,filters))
                extents.append((c.byte_offset,c.byte_offset+c.size-1))
        chunks=self.raw.read_ranges(extents)
        images={side:np.full(d.shape,d.fillvalue or 0,dtype=np.uint8) for side,d in datasets.items()}
        filled={side:np.zeros(d.shape,bool) for side,d in datasets.items()}
        for specification,data in zip(specifications,chunks):
            side,shape,chunkshape,offset,mask,filters=specification
            for j in range(len(filters)-1,-1,-1):
                if mask&(1<<j):continue
                if filters[j]==1:data=zlib.decompress(data)
                # Byte-sized pixels are unchanged by the shuffle filter.
            if len(data)!=int(np.prod(chunkshape)):raise IOError('Decoded chunk size differs from HDF5 layout')
            a=np.frombuffer(data,np.uint8).reshape(chunkshape)
            r,c=offset;rr=min(shape[0]-r,chunkshape[0]);cc=min(shape[1]-c,chunkshape[1])
            images[side][r:r+rr,c:c+cc]=a[:rr,:cc];filled[side][r:r+rr,c:c+cc]=True
        if not all(v.all() for v in filled.values()):raise IOError('Compressed chunks do not cover the entire native image')
        return images

    def statistics(self):
        return self.raw.statistics() if self.raw else dict(local_path=self.local_path, network_bytes_read=0)


def board_corners(image):
    small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    ok, corners = cv2.findChessboardCornersSB(small, (16, 6), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    corners = (corners * 2).astype(np.float32)
    # Fix the 180-degree ambiguity consistently in both images.
    if corners[0, 0].sum() > corners[-1, 0].sum():
        corners = corners[::-1].copy()
    return cv2.cornerSubPix(image, corners, (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-4))


def calibrate(cache, out, indices=None, budget=512*1024**2, emit=print):
    if indices is None:
        indices = sorted(set(range(400, 1121, 40)) | {510, 590, 670, 830, 910, 990, 1070})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'corners').mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    successful, audit = [], []
    image_size = None
    with StereoSource('calibration', cache, budget) as source:
        for idx in indices:
            stem = '%06d' % idx
            saved = out/'corners'/(stem+'.npz')
            if saved.exists():
                with np.load(saved, allow_pickle=False) as z:
                    left, right, shape = z['left'], z['right'], z['shape']
                image_size = tuple(map(int, shape[::-1]))
                successful.append((idx, left, right))
                continue
            if not source.exists(idx):
                audit.append(dict(index=idx, available=False))
                continue
            pair = source.observation(idx)
            left, right = board_corners(pair['port']), board_corners(pair['star'])
            ok = left is not None and right is not None and pair['stereo_supported']
            audit.append(dict(index=idx, available=True, paired_board=ok,
                              source=pair['cameras'], receipt_skew_s=pair['receipt_skew_s']))
            emit('Calibration pair %s: %s' % (stem, 'board detected in both views' if ok else 'not used'), flush=True)
            if ok:
                image_size = pair['port'].shape[::-1]
                np.savez_compressed(saved, left=left, right=right, shape=pair['port'].shape)
                successful.append((idx, left, right))
            (out/'SOURCE_AUDIT.json').write_text(json.dumps(dict(frames=audit, remote=source.statistics()), indent=2))
        remote = source.statistics()
    if len(successful) < 12:
        raise RuntimeError('Insufficient paired checkerboard views: %d; need 12' % len(successful))
    held = [r for i, r in enumerate(successful) if i % 5 == 4]
    fit = [r for i, r in enumerate(successful) if i % 5 != 4]
    obj = np.zeros((16*6, 3), np.float32)
    obj[:, :2] = np.mgrid[0:16, 0:6].T.reshape(-1, 2) * .1215
    objects = [obj.copy() for _ in fit]
    left, right = [r[1] for r in fit], [r[2] for r in fit]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 150, 1e-9)
    rms0, K0, d0, _, _ = cv2.calibrateCamera(objects, left, image_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=criteria)
    rms1, K1, d1, _, _ = cv2.calibrateCamera(objects, right, image_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=criteria)
    rms, K0, d0, K1, d1, R, T, E, F = cv2.stereoCalibrate(objects, left, right, K0, d0, K1, d1, image_size,
                                                        flags=cv2.CALIB_FIX_INTRINSIC, criteria=criteria)
    errors = []
    for _, l, r in held:
        h0 = cv2.undistortPoints(l, K0, d0).reshape(-1, 2)
        h1 = cv2.undistortPoints(r, K1, d1).reshape(-1, 2)
        h0 = np.column_stack((h0, np.ones(len(h0))))
        h1 = np.column_stack((h1, np.ones(len(h1))))
        el = h0 @ E.T
        er = h1 @ E
        sampson = np.sum(h1*el, axis=1)**2 / np.maximum(1e-15, el[:, 0]**2+el[:, 1]**2+er[:, 0]**2+er[:, 1]**2)
        errors.extend((np.sqrt(sampson) * np.mean([K0[0, 0], K1[0, 0]])).tolist())
    baseline = float(np.linalg.norm(T))
    passes = bool(rms < 1.5 and .25 < baseline < .85 and np.quantile(errors, .95) < 2.0
                  and min(K0[0, 0], K1[0, 0]) > 100 and np.linalg.det(R) > .999)
    np.savez_compressed(out/'STEREO_CALIBRATION.npz', K0=K0, d0=d0, K1=K1, d1=d1, R=R, T=T, E=E, F=F,
                        image_size=np.asarray(image_size), fitting_frame_ids=[r[0] for r in fit], held_frame_ids=[r[0] for r in held])
    report = dict(passed=passes, fitting_views=len(fit), held_views=len(held), native_image_size=image_size,
                  left_RMS_px=float(rms0), right_RMS_px=float(rms1), stereo_RMS_px=float(rms),
                  baseline_m=baseline, held_epipolar_95th_px=float(np.quantile(errors, .95)),
                  checkerboard_internal_corners=[16, 6], square_size_m=.1215,
                  GNSS_used=False, IMU_used=False, reference_trajectory_used=False, remote=remote)
    (out/'CALIBRATION_REVIEW.json').write_text(json.dumps(report, indent=2))
    if not passes:
        raise RuntimeError('Stereo calibration did not pass the declared physical/held-view checks')
    return report
