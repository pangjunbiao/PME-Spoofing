"""Sequential metric stereo odometry. Inputs: images, timestamps, camera calibration."""
from __future__ import annotations
import cv2
import numpy as np


class StereoOdometry:
    def __init__(self, calibration):
        cv2.setNumThreads(1)
        size = tuple(int(x//2) for x in calibration['image_size'])
        K0, K1 = calibration['K0'].copy(), calibration['K1'].copy()
        K0[:2] *= .5
        K1[:2] *= .5
        R0, R1, P0, P1, Q, _, _ = cv2.stereoRectify(
            K0, calibration['d0'], K1, calibration['d1'], size,
            calibration['R'], calibration['T'], flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.)
        self.maps = [cv2.initUndistortRectifyMap(K, d, R, P, size, cv2.CV_32FC1)
                     for K, d, R, P in ((K0, calibration['d0'], R0, P0), (K1, calibration['d1'], R1, P1))]
        self.K, self.Q = P0[:3, :3], Q
        self.size = size
        minimum = 0 if P1[0, 3] < 0 else -128
        self.matcher = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=128,
            blockSize=5, P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=50, speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.prev = None
        self.position = np.zeros(3)
        self.rotation = np.eye(3)
        self.segment = 0
        self.previous_receipt = None

    def step(self, port, star, time_ns, frame_id):
        if self.previous_receipt is not None and int(time_ns) <= self.previous_receipt:
            raise ValueError('Visual receipts must strictly increase')
        self.previous_receipt = int(time_ns)
        cv2.setRNGSeed(int((1729 + int(frame_id)) % 2147483647))
        rectified = [cv2.remap(cv2.resize(image, self.size, interpolation=cv2.INTER_AREA), *maps,
                              interpolation=cv2.INTER_LINEAR)
                     for image, maps in zip((port, star), self.maps)]
        left, right = rectified
        disparity = self.matcher.compute(left, right).astype(np.float32) / 16.
        points = cv2.goodFeaturesToTrack(left, 1000, .01, 7, blockSize=7)
        if points is None:
            points = np.zeros((0, 1, 2), np.float32)
        p = points[:, 0]
        xy = np.rint(p).astype(int)
        d = disparity[xy[:, 1], xy[:, 0]] if len(xy) else np.array([])
        homogeneous = np.column_stack((p, d, np.ones(len(p)))) @ self.Q.T
        xyz = homogeneous[:, :3] / np.where(np.abs(homogeneous[:, 3:4]) > 1e-12, homogeneous[:, 3:4], np.nan)
        good = np.isfinite(xyz).all(1) & (xyz[:, 2] > 3.) & (xyz[:, 2] < 100.)
        current = dict(image=left, points=points[good], xyz=xyz[good], time_ns=int(time_ns))
        supported, inliers, ratio, rms = False, 0, 0., np.nan
        stereo_consistency = np.nan
        tracking = None
        pose_supported = self.prev is None
        if self.prev is not None:
            dt = (int(time_ns)-self.prev['time_ns']) / 1e9
            if dt <= 0:
                raise ValueError('Visual observation timestamps must strictly increase')
            if dt <= 1.1 and len(self.prev['points']) >= 30:
                a = self.prev['points']
                lk = dict(winSize=(25, 25), maxLevel=4,
                          criteria=(cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_COUNT, 40, .001))
                b, ok1, _ = cv2.calcOpticalFlowPyrLK(self.prev['image'], left, a, None, **lk)
                back, ok2, _ = cv2.calcOpticalFlowPyrLK(left, self.prev['image'], b, None, **lk)
                valid = (ok1[:, 0] > 0) & (ok2[:, 0] > 0) & (np.linalg.norm(back[:, 0]-a[:, 0], axis=1) < 1.)
                valid &= np.isfinite(b[:, 0]).all(1)
                valid &= (b[:, 0, 0] >= 0) & (b[:, 0, 0] < self.size[0]) & (b[:, 0, 1] >= 0) & (b[:, 0, 1] < self.size[1])
                obj = np.ascontiguousarray(self.prev['xyz'][valid], np.float64)
                img = np.ascontiguousarray(b[valid], np.float64)
                tracking = dict(image=left, points=b[valid].copy(), xyz=self.prev['xyz'][valid].copy(),
                                time_ns=self.prev['time_ns'])
                if len(obj) >= 30:
                    ok, r, t, chosen = cv2.solvePnPRansac(obj, img, self.K, None,
                        iterationsCount=2000, reprojectionError=1.5, confidence=.999, flags=cv2.SOLVEPNP_EPNP)
                    if ok and chosen is not None and len(chosen) >= 20:
                        keep = chosen[:, 0]
                        ok, r, t = cv2.solvePnP(obj[keep], img[keep], self.K, None, r, t, True, flags=cv2.SOLVEPNP_ITERATIVE)
                        reprojected, _ = cv2.projectPoints(obj[keep], r, t, self.K, None)
                        rms = float(np.sqrt(np.mean(np.sum((reprojected[:, 0]-img[keep, 0])**2, axis=1))))
                        R, _ = cv2.Rodrigues(r)
                        angle = float(np.linalg.norm(r))
                        inliers, ratio = len(keep), len(keep)/len(obj)
                        uv = np.rint(img[keep, 0]).astype(int)
                        uv[:, 0] = np.clip(uv[:, 0], 0, self.size[0]-1)
                        uv[:, 1] = np.clip(uv[:, 1], 0, self.size[1]-1)
                        dc = disparity[uv[:, 1], uv[:, 0]]
                        hc = np.column_stack((img[keep, 0], dc, np.ones(len(keep)))) @ self.Q.T
                        current_xyz = hc[:, :3] / np.where(np.abs(hc[:, 3:4]) > 1e-12, hc[:, 3:4], np.nan)
                        predicted_xyz = obj[keep] @ R.T + t[:, 0]
                        valid3 = np.isfinite(current_xyz).all(1) & (current_xyz[:, 2] > 3.) & (current_xyz[:, 2] < 100.)
                        if valid3.sum() >= 15:
                            stereo_consistency = float(np.median(np.linalg.norm(current_xyz[valid3]-predicted_xyz[valid3], axis=1)
                                                                 / np.maximum(current_xyz[valid3, 2], 1.)))
                        extent = np.ptp(img[keep, 0], axis=0)
                        spatial_support = float(np.prod(extent)/np.prod(self.size))
                        supported = bool(ok and ratio >= .15 and rms <= 1.5 and np.linalg.norm(t)/dt <= 60.
                                         and angle/dt <= 1.5 and stereo_consistency <= .10 and spatial_support >= .05)
                        if supported:
                            self.position -= self.rotation @ R.T @ t[:, 0]
                            self.rotation = self.rotation @ R.T
            if not supported:
                if dt > 1.1 or tracking is None or len(tracking['points']) < 30:
                    self.segment += 1
                    self.position = np.zeros(3)
                    self.rotation = np.eye(3)
                    self.prev = current
                    pose_supported = True
                else:
                    # Retain the last metric keyframe and track its points
                    # through the current image. No pose is invented here.
                    self.prev = tracking
            else:
                self.prev = current
                pose_supported = True
        else:
            self.prev = current
        return dict(time_ns=int(time_ns), position=self.position.copy() if pose_supported else np.full(3,np.nan),
                    rotation=self.rotation.copy() if pose_supported else np.full((3,3),np.nan),pose_supported=pose_supported,
                    segment=self.segment, step_supported=supported, inliers=inliers,
                    inlier_fraction=ratio, reprojection_RMS_px=rms, stereo_features=len(current['points']),
                    stereo_consistency=stereo_consistency)


def align_visual_to_gnss(visual, gnss_time_ns):
    """Bracket poses, and report only at the later pair's actual receipt time."""
    keep = visual.get('pose_supported',np.isfinite(visual['position']).all(axis=1))
    visual = {k:np.asarray(v)[keep] for k,v in visual.items()}
    vt = np.asarray(visual['time_ns'], np.int64)
    gt = np.asarray(gnss_time_ns, np.int64)
    n = len(gt)
    position = np.full((n, 3), np.nan)
    rotation = np.full((n, 3, 3), np.nan)
    supported = np.zeros(n, bool)
    available_ns = gt.copy()
    segment = np.full(n, -1, int)
    quality = np.zeros(n)
    j = np.searchsorted(vt, gt)
    for k, b in enumerate(j):
        if b == 0 or b >= len(vt) or vt[b] > gt[-1]:
            continue
        a = b-1
        if vt[b]-vt[a] > 1100000000 or visual['segment'][a] != visual['segment'][b] or not visual['step_supported'][b]:
            continue
        w = (int(gt[k])-int(vt[a])) / (int(vt[b])-int(vt[a]))
        position[k] = (1-w)*visual['position'][a]+w*visual['position'][b]
        M = (1-w)*visual['rotation'][a]+w*visual['rotation'][b]
        u, _, v = np.linalg.svd(M)
        rotation[k] = u @ v
        available_ns[k] = vt[b]
        supported[k] = True
        segment[k] = visual['segment'][b]
        quality[k] = min(visual['inlier_fraction'][a], visual['inlier_fraction'][b])
    interval_ok = np.r_[False, supported[1:] & supported[:-1] & (segment[1:] == segment[:-1])]
    velocity = np.full((n, 3), np.nan)
    dt = np.diff(gt)/1e9
    velocity[1:] = np.diff(position, axis=0)/dt[:, None]
    interval_ok &= np.isfinite(velocity).all(1)
    if np.any(np.diff(available_ns)<=0):
        raise RuntimeError('Camera receipts coalesce multiple GNSS outputs; finer image sampling is required')
    return dict(time_ns=gt, available_ns=available_ns, position=position, rotation=rotation,
                supported=supported, interval_supported=interval_ok, segment=segment,
                velocity=velocity, quality=quality)
