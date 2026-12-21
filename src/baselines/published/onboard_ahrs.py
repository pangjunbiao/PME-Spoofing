"""Comparator-only AHRS adapter. No PME, GSD or held reference is used.

The Xsens ROS quaternion is read from the original, pinned IMU CSV. A single
proper world-frame alignment is fitted from Medium normal-FIT orientation
targets. No alignment is estimated on Deep. Sensor queries use past samples.
"""
import csv
from pathlib import Path
import numpy as np
from src.data.urbannav_inputs import integer_ns
from src.data.urbannav_reference import exact_reference, enu_from_body
from src.utils.provenance import sha256_file


def quaternion_rotation(q):
    q=np.asarray(q,float)
    if q.ndim!=2 or q.shape[1]!=4:raise ValueError('ROS xyzw quaternion rows required')
    norm=np.linalg.norm(q,axis=1)
    if not np.isfinite(q).all() or np.any(norm<1e-8):raise ValueError('Invalid quaternion')
    x,y,z,w=(q/norm[:,None]).T
    return np.stack([1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],axis=-1).reshape(-1,3,3)


def locate_pinned_csv(root,filename,expected_sha):
    folder=Path(root)/'data/external'
    paths=sorted(p for p in folder.rglob(filename) if p.is_file() and not p.is_symlink())
    matched=[p for p in paths if sha256_file(p)==expected_sha]
    if not matched:raise ValueError('Pinned original IMU CSV missing or changed: '+filename)
    return matched[0],dict(filename=filename,sha256=expected_sha,
        selected_path=str(matched[0]),identical_copies=len(matched),candidate_files=len(paths))


def sample_csv(path,query_ns,maximum_age_s=.05):
    q=np.asarray(query_ns,np.int64)
    if len(q)<2 or np.any(np.diff(q)<=0):raise ValueError('Ordered receiver queries required')
    cols=['field.orientation.'+a for a in 'xyzw']
    cov=['field.orientation_covariance'+str(i) for i in (0,4,8)]
    time=[];quat=[];valid=[];previous=None
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        if any(k not in (reader.fieldnames or []) for k in cols+cov+['field.header.stamp']):
            raise ValueError('Original ROS AHRS columns required; no reference orientation substitution')
        for row in reader:
            t=integer_ns(row['field.header.stamp'])
            if previous is not None and t<=previous:raise ValueError('AHRS timestamps not strictly increasing')
            previous=t;v=np.asarray([float(row[k]) for k in cols]);cv=np.asarray([float(row[k]) for k in cov])
            norm=float(np.linalg.norm(v));ok=np.isfinite(v).all() and np.isfinite(cv).all() and np.all(cv>=0) and abs(norm-1.)<=.01
            time.append(t);quat.append(v);valid.append(bool(ok))
    t=np.asarray(time,np.int64);v=np.asarray(quat,float);valid=np.asarray(valid,bool)
    ix=np.searchsorted(t,q,side='right')-1;safe=np.maximum(ix,0);age=q-t[safe]
    support=(ix>=0)&(age>=0)&(age<=int(maximum_age_s*1e9))&valid[safe]
    sampled=np.full((len(q),4),np.nan);sampled[support]=v[safe[support]]
    return dict(time_ns=q,quaternion_xyzw=sampled,available=support,
        latest_native_ns=t[safe],native_rows=np.array(len(t),np.int64),
        invalid_native_quaternions=np.array(int((~valid).sum()),np.int64))


def fit_alignment(sample,reference,cutoff_ns,role):
    if role!='CALIBRATION_ONLY':raise ValueError('AHRS alignment accepts calibration role only')
    ref,exact=exact_reference(reference,sample['time_ns'])
    support=sample['available'];R=np.full((len(support),3,3),np.nan)
    R[support]=quaternion_rotation(sample['quaternion_xyzw'][support])
    target=enu_from_body(ref['roll_pitch_heading_deg'])
    good=support&exact&np.isin(ref['quality'],[1,2])
    fit=good&(sample['time_ns']<int(cutoff_ns));check=good&~fit
    if fit.sum()<30:raise ValueError('Insufficient normal-FIT AHRS alignment targets')
    U,_,V=np.linalg.svd(np.einsum('nij,nkj->ik',target[fit],R[fit]))
    A=U@np.diag([1.,1.,np.linalg.det(U@V)])@V
    aligned=np.einsum('ij,njk->nik',A,R)
    error=np.einsum('nji,njk->nik',target,aligned)
    angle=np.rad2deg(np.arccos(np.clip((np.trace(error,axis1=1,axis2=2)-1)/2,-1,1)))
    def stats(mask):
        return dict(rows=int(mask.sum()),median_deg=float(np.median(angle[mask])) if mask.any() else None,
            p95_deg=float(np.quantile(angle[mask],.95)) if mask.any() else None)
    return dict(world_alignment=A.tolist(),fit_cutoff_ns=int(cutoff_ns),fit=stats(fit),check=stats(check),
        fitting_role='CALIBRATION_ONLY',held_reference_used=False,
        interpretation='Fixed frame/heading alignment of original AHRS; CHECK diagnostics do not select the alignment or detector settings.')


def motion_from_factors(sample,factors,alignment,gravity=9.80665):
    t=sample['time_ns']
    if not np.array_equal(t,factors['time_ns']):raise ValueError('AHRS/factor clocks differ')
    ok=sample['available'];R=np.full((len(t),3,3),np.nan)
    R[ok]=np.einsum('ij,njk->nik',np.asarray(alignment['world_alignment']),quaternion_rotation(sample['quaternion_xyzw'][ok]))
    a=factors['anchor_index'];h=factors['actual_duration_s'];C=np.diag([-1.,1.,-1.])
    beta_RF=np.asarray(factors['beta_corrected_mps'])@C.T
    dv=np.einsum('nij,nj->ni',R[a],beta_RF)+np.array([0.,0.,-gravity])*h[:,None]
    supported=ok&ok[a]&factors['available']&np.isfinite(dv).all(1)&(h>0)&(h<=2.5)
    acc=np.full((len(t),2),np.nan);acc[supported]=dv[supported,:2]/h[supported,None]
    return dict(time_ns=t,acceleration_EN_mps2=acc,available=supported,
        AHRS_available=ok,body_to_ENU=R,latest_native_ns=sample['latest_native_ns'])
