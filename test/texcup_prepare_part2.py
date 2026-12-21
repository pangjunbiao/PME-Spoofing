#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TEX-CUP preparation PART 2: limited calibration + sensor-level features.

Keep beside the ORIGINAL texcup_prepare_part1.py in <project>/test/.
Run this file in PyCharm. NumPy is required; no other package is required.
Keep the approved Part1 output folder including both IMU_native.npz files.
Default approved run: TEXCUP_PREP_PART1_20261125T141653_365668Z.
--part1-run PATH allows an explicitly selected, hash-verified equivalent run.

This is data preparation, not a new research methodology. No classifier,
attack generation, full navigation trajectory, hard zero-velocity updates,
reference-corrected observations, reference-driven tuning or automatic Part3.

Outputs: test/outputs/TEXCUP_PREP_PART2_<UTC>/ and test/<run>_REVIEW.zip.
Large native feature NPZ arrays remain in outputs/; the default review ZIP
includes all reports, window features, audits, previews and file hashes.
--full-review-zip includes those native arrays too.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import importlib.util
import json
import math
import platform
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

np=None
P=None
VERSION="1.0.0"
P1_HASH="d741b612ec7ef8c7f87c00936bea384be8736455e51126cd05458c2013d166ee"
APPROVED_RUN="TEXCUP_PREP_PART1_20261125T141653_365668Z"
APPROVED_RAW_HASHES={
    "2019May09-rover/atlans/ground_truth.log":"4189205159faf4d8e2e7ff476d8596acac581d31f0c4b7b9dde91884d079acbb",
    "2019May09-rover/lord/lord_imu.log":"e57b7d40283fc6460136fc0b53e33f7e952f32aa858a312ee536cbc6aa9fd470",
    "2019May09-rover/ublox/ublox.ubx":"7936cfcebdc1a89749fce936e9dded1a532011ed17d13dbca39f2ef83bb83c7c",
    "2019May12-rover/atlans/ground_truth.log":"6f0f86bce4f41177ad0bf46361f1679aff5c36100aeefe4068abc7dd20f0ea20",
    "2019May12-rover/lord/lord_imu.log":"50c0fd408667858eb2937750a1e735777a056c519c693e6c14a0ec8fbe31a82f",
    "2019May12-rover/ublox/ublox.ubx":"7a6677ae0ffea26ff738308e4f74c6bdd20136ea965b972de78b27544c45350d"}
NS=1000000000
OMEGA=7.292115e-5
APPROVAL={"scope":"Part1 standard observations, flags, gaps, transformations and time indexing",
          "decision":"APPROVED_FOR_PART2_PREPARATION_ONLY","reviewed_run":APPROVED_RUN,
          "review_zip_sha256":"a6f70231fc5b62d8e0df718ba67c585395592f42dd5f878dffcf95a028137ce0",
          "reviewed_files":52,"reviewed_CSV_files":28,"reviewed_CSV_data_rows":186657,
          "audit_checks_passed":106,"not_a_statistical_97_percent_guarantee":True,
          "boundary_finding":"Six May12 incomplete intervals precede complete IMU logging; no fabricated samples",
          "large_arrays":"User bitwise save/load checks passed; omitted from review archive by explicit policy"}
CFG={"version":VERSION,"scope":"PART2_SENSOR_QUALIFICATION_AND_FEATURE_PREPARATION",
     "startup_seconds":60.,"startup_min_IMU_samples":5700,"startup_min_GNSS_epochs":20,
     "startup_GNSS_speed_median_max_mps":.3,"startup_GNSS_speed_p95_max_mps":.5,
     "startup_min_full_1second_blocks":45,"startup_max_block_mean_force_sd_mps2":.05,
     "startup_max_raw_gyro_axis_sd_radps":.01,
     "window_seconds":[1.,5.,10.],"feature_anchor_spacing_seconds":5.,"maximum_IMU_endpoint_age_seconds":.02,
     "window_boundary":"Actual native IMU endpoint <= GNSS timestamp; start is first native sample >= endpoint minus requested duration",
     "gyro_variant":"raw and startup-mean-centered; centered mean includes Earth rate and is NOT an identified pure gyro bias",
     "force_variant":"Original specific force, with gravity contribution retained",
     "Earth_rate_centering_limit":"Unknown Earth-rate projection changes can contribute up to 2*Earth_rate*duration radians to centered rotation",
     "stationary_history_seconds":5.,"stationary_min_GNSS_epochs":4,
     "stationary_speed_max_mps":.3,"stationary_position_radius_m":3.,
     "stationary_mean_force_change_mps2":.08,"stationary_centered_gyro_mean_max_radps":.002,
     "stationary_role":"Compatibility flag only; never a stop truth label, zero-velocity measurement or bias update",
     "native_vehicle_FRD_from_LORD":[[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]],
     "geometry_status":"Nominal CAD axes, not precision boresight calibration",
     "reference_max_bracket_seconds":1.5,
     "reference_only_after_features_saved":True,"reference_based_feature_selection":False,
     "full_accelerometer_bias_identified":False,"full_gyro_bias_identified":False,
     "motion_trajectory_estimated":False,"formal_95pct_uncertainty_claim":False,
     "methodology_selected":False,"part3_started":False,
     "sources":["https://arxiv.org/abs/1711.02508","https://arxiv.org/abs/1512.02363",
                "https://radionavlab.ae.utexas.edu/images/stories/files/papers/texcup.pdf"]}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def qmul(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])


def qexp(v):
    angle=math.sqrt(float(v@v));scale=.5 if angle<1e-12 else math.sin(angle*.5)/angle
    return np.r_[math.cos(angle*.5),v*scale]


def qnorm(q):return q/math.sqrt(float(q@q))


def qinverse(q):return np.r_[q[0],-q[1:]]


def qrot(q,v):
    w,x,y,z=q;a,b,c=v;tx,ty,tz=2*(y*c-z*b),2*(z*a-x*c),2*(x*b-y*a)
    return np.array([a+w*tx+y*tz-z*ty,b+w*ty+z*tx-x*tz,c+w*tz+x*ty-y*tx])


def qmatrix(q):
    w,x,y,z=qnorm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def matrixq(r):
    K=np.array([[r[0,0]-r[1,1]-r[2,2],r[0,1]+r[1,0],r[0,2]+r[2,0],r[2,1]-r[1,2]],
                [r[0,1]+r[1,0],r[1,1]-r[0,0]-r[2,2],r[1,2]+r[2,1],r[0,2]-r[2,0]],
                [r[0,2]+r[2,0],r[1,2]+r[2,1],r[2,2]-r[0,0]-r[1,1],r[1,0]-r[0,1]],
                [r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1],r.trace()]])/3
    _,v=np.linalg.eigh(K);xyzw=v[:,-1];return qnorm(np.r_[xyzw[3],xyzw[:3]])


def slerp(a,b,w):
    dot=float(a@b)
    if dot<0:b=-b;dot=-dot
    if dot>.9995:return qnorm((1-w)*a+w*b)
    angle=math.acos(float(np.clip(dot,-1,1)))
    return qnorm((math.sin((1-w)*angle)*a+math.sin(w*angle)*b)/math.sin(angle))


def enu_ecef(lat,lon):
    p,l=math.radians(lat),math.radians(lon);s,c=math.sin(p),math.cos(p);sl,cl=math.sin(l),math.cos(l)
    return np.array([[-sl,-s*cl,c*cl],[cl,-s*sl,c*sl],[0.,c,s]])


def ref_vehicle_ned(heading,roll,pitch):
    # iXblue export convention used in the earlier physical-frame audit:
    # roll port-up, pitch bow-down. Vehicle FRD uses opposite pitch sign.
    h,r,p=map(math.radians,[heading,roll,-pitch]);ch,sh,cr,sr,cp,sp=math.cos(h),math.sin(h),math.cos(r),math.sin(r),math.cos(p),math.sin(p)
    return np.array([[ch*cp,ch*sp*sr-sh*cr,ch*sp*cr+sh*sr],[sh*cp,sh*sp*sr+ch*cr,sh*sp*cr-ch*sr],[-sp,cp*sr,cp*cr]])


def gravity_norm(lat,height):
    s=math.sin(math.radians(lat));g=9.7803253359*(1+.00193185265241*s*s)/math.sqrt(1-6.6943799901413165e-3*s*s)
    return g*(1-2*height/6378137.+3*(height/6378137.)**2)


def verify_part1(run):
    s=json.loads((run/"summary.json").read_text(encoding="utf-8-sig"))
    if s.get("run_status")!="PART1_COMPLETED_REQUIRES_REVIEW":raise ValueError("A completed Part1 run is required")
    if P.file_hash(run/"provenance/texcup_prepare_part1.py")!=P1_HASH:raise ValueError("Part1 executed source differs from the reviewed version")
    source_hashes={x["file"]:x["sha256"] for x in s["input_identity"]["files"]}
    if any(source_hashes.get(rel)!=h for rel,h in APPROVED_RAW_HASHES.items()):raise ValueError("Part1 raw input identities differ from the reviewed two-day data")
    hashes={}
    for row in read_csv(run/"artifact_manifest.csv"):
        path=run/row["file"]
        if run.resolve() not in path.resolve().parents:raise ValueError("Part1 manifest path escapes its folder")
        if not path.is_file() or P.file_hash(path)!=row["sha256"]:raise ValueError("Part1 artifact missing or changed: "+row["file"])
        hashes[row["file"]]=row["sha256"]
    hashes["artifact_manifest.csv"]=P.file_hash(run/"artifact_manifest.csv")
    return s,hashes


def load_imu(path):
    with np.load(str(path),allow_pickle=False) as z:imu={k:z[k] for k in z.files}
    required={"raw_numeric_fields","source_line","time_utc_ns","row_flags"}
    if set(imu)!=required:raise ValueError("Unexpected Part1 IMU NPZ schema")
    n=len(imu["time_utc_ns"])
    if imu["raw_numeric_fields"].shape!=(n,9) or len(imu["source_line"])!=n:raise ValueError("Part1 IMU dimensions differ")
    if np.any(np.diff(imu["time_utc_ns"])<=0) or np.any(imu["time_utc_ns"]<0):raise ValueError("This feature builder requires ordered native times; retain unresolved anomalies for review")
    return imu


def calibration(imu,gnss):
    t=imu["time_utc_ns"];x=imu["raw_numeric_fields"][:,3:];end=int(t[0]+CFG["startup_seconds"]*NS)
    mask=(t<=end)&np.isfinite(x).all(axis=1)&((imu["row_flags"]&31)==0)
    if not np.any(mask):raise ValueError("No finite startup IMU support")
    available=int(t[mask][-1]);rows=[r for r in gnss if int(t[0])<=int(r["time_utc_ns"])<=available and r["speed_usable"]=="1"]
    speeds=np.array([float(r["speed_mps"]) for r in rows]);means=x[mask].mean(axis=0);sd=x[mask].std(axis=0)
    bins=(t[mask]-t[0])//NS;sec,inv,count=np.unique(bins,return_inverse=True,return_counts=True)
    block_means=np.stack([np.bincount(inv,weights=x[mask,k])/count for k in range(6)],axis=1)
    full=count>=80;block_sd=block_means[full].std(axis=0) if np.any(full) else np.full(6,np.nan)
    gates=dict(enough_IMU=int(mask.sum())>=CFG["startup_min_IMU_samples"],enough_GNSS=len(rows)>=CFG["startup_min_GNSS_epochs"],
               enough_1second_blocks=int(full.sum())>=CFG["startup_min_full_1second_blocks"],
               low_GNSS_speed=bool(len(speeds) and np.median(speeds)<=CFG["startup_GNSS_speed_median_max_mps"] and np.percentile(speeds,95)<=CFG["startup_GNSS_speed_p95_max_mps"]),
               stable_force_means=bool(np.isfinite(block_sd[:3]).all() and max(block_sd[:3])<=CFG["startup_max_block_mean_force_sd_mps2"]),
               stable_gyro=bool(max(sd[3:])<=CFG["startup_max_raw_gyro_axis_sd_radps"]))
    if not all(gates.values()):raise ValueError("Startup cannot support the declared limited calibration assumptions: "+str(gates))
    lat=float(np.median([float(r["latitude_deg"]) for r in rows]));height=[P.number(r["ellipsoid_height_m"]) for r in rows]
    height=[v for v in height if math.isfinite(v)];has_height=bool(height);height=float(np.median(height)) if height else 0.
    g=gravity_norm(lat,height);force_norm=float(np.linalg.norm(means[:3]))
    return dict(start_time_ns=int(t[0]),available_time_ns=available,maximum_calibration_IMU_time_ns=available,
                maximum_calibration_GNSS_time_ns=max(int(r["time_utc_ns"]) for r in rows),gates=gates,
                trusted_normal_startup_assumption=True,native_IMU_samples=int(mask.sum()),GNSS_epochs=len(rows),
                mean_specific_force_native_mps2=means[:3],effective_gyro_zero_native_radps=means[3:],
                raw_axis_sd=sd,one_second_mean_axis_sd=block_sd,full_1second_blocks=int(full.sum()),
                axis_order_units=["force_x_mps2","force_y_mps2","force_z_mps2","gyro_x_radps","gyro_y_radps","gyro_z_radps"],
                local_normal_gravity_mps2=g,gravity_latitude_deg=lat,gravity_height_m=height,gravity_height_assumed_zero=not has_height,startup_force_norm_mps2=force_norm,
                force_norm_minus_gravity_mps2=force_norm-g,
                accelerometer_adjustment_applied=False,
                calibration_limit="One pose does not separate full acceleration bias, mounting and scale. Force values remain unchanged.",
                gyro_limit="Startup gyro mean includes bias and projected Earth rate. Centering is a documented variant, not pure bias identification.",
                noise_limit="Observed startup/block variability only; no white-noise independence assumption or formal 95% motion bound",
                reference_inputs=False)


def preintegrated_prefix(imu,cal,log=None):
    t=imu["time_utc_ns"];x=imu["raw_numeric_fields"][:,3:];n=len(t);start=int(np.searchsorted(t,cal["available_time_ns"]))
    good=np.isfinite(x).all(axis=1)&((imu["row_flags"]&31)==0)
    prefix=np.full((n,2,10),np.nan);segment=np.full(n,-1,dtype=np.int32)
    zero=np.asarray(cal["effective_gyro_zero_native_radps"]);limit=int(np.median(np.diff(t))*1.5)
    current=-1
    for i in range(start,n):
        if not good[i]:continue
        reset=i==start or not good[i-1] or t[i]-t[i-1]>limit
        if reset:
            current+=1;prefix[i,:,:]=0.;prefix[i,:,0]=1.;segment[i]=current;continue
        h=float(t[i]-t[i-1])/NS;f=.5*(x[i-1,:3]+x[i,:3]);w=.5*(x[i-1,3:]+x[i,3:]);segment[i]=current
        for variant,offset in [(0,np.zeros(3)),(1,zero)]:
            previous=prefix[i-1,variant];rotation=qexp((w-offset)*h)
            mid=qmul(previous[:4],qexp((w-offset)*h*.5));acc=qrot(mid,f)
            prefix[i,variant,:4]=qnorm(qmul(previous[:4],rotation))
            prefix[i,variant,4:7]=previous[4:7]+acc*h
            prefix[i,variant,7:10]=previous[7:10]+previous[4:7]*h+.5*acc*h*h
        if log and i%100000==0:log("  Native preintegration {} / {} samples".format(i,n))
    return prefix,segment


def prefix_difference(prefix,times,start,end,variant):
    a=prefix[start,variant];b=prefix[end,variant];h=float(times[end]-times[start])/NS
    inverse=qinverse(a[:4]);q=qnorm(qmul(inverse,b[:4]))
    dv=qrot(inverse,b[4:7]-a[4:7]);dp=qrot(inverse,b[7:10]-a[7:10]-a[4:7]*h)
    return q,dv,dp


def build_windows(imu,gnss,cal,prefix,segment):
    t=imu["time_utc_ns"];rows=[];last=-10**30
    for r in gnss:
        stamp=int(r["time_utc_ns"])
        if r["checksum_ok"]!="1" or r["parse_ok"]!="1" or stamp-last<CFG["feature_anchor_spacing_seconds"]*NS:continue
        end=int(np.searchsorted(t,stamp,side="right")-1)
        if end<0 or segment[end]<0:continue
        if stamp-int(t[end])>CFG["maximum_IMU_endpoint_age_seconds"]*NS:continue
        last=stamp
        for duration in CFG["window_seconds"]:
            target=int(t[end]-duration*NS);start=int(np.searchsorted(t,target,side="left"))
            if start>=end or segment[start]<0 or segment[start]!=segment[end]:continue
            if t[start]<cal["available_time_ns"]:raise AssertionError("Centered feature used future startup calibration")
            x=imu["raw_numeric_fields"][start:end+1,3:]
            for variant,name in [(0,"raw_gyro"),(1,"startup_centered_gyro")]:
                q,dv,dp=prefix_difference(prefix,t,start,end,variant)
                row=dict(GNSS_epoch_ns=stamp,maximum_IMU_input_ns=int(t[end]),window_start_ns=int(t[start]),window_end_ns=int(t[end]),
                         requested_duration_s=duration,actual_duration_s=float(t[end]-t[start])/NS,variant=name,
                         first_IMU_array_row=start,last_IMU_array_row=end,native_sample_count=end-start+1,
                         IMU_endpoint_age_at_GNSS_epoch_s=float(stamp-t[end])/NS,
                         calibration_available_ns=cal["available_time_ns"],calibration_age_s=float(t[end]-cal["available_time_ns"])/NS,
                         GNSS_position_usable=int(r["position_usable"]),GNSS_reported_speed_mps=P.number(r["speed_mps"]),
                         GNSS_reported_course_deg=P.number(r["course_deg"]),GNSS_hdop=P.number(r["hdop"]),
                         delta_rotation_angle_deg=math.degrees(2*math.acos(float(np.clip(abs(q[0]),0,1)))),
                         force_norm_mean_mps2=float(np.linalg.norm(x[:,:3],axis=1).mean()),
                         force_norm_sd_mps2=float(np.linalg.norm(x[:,:3],axis=1).std()),
                         centered_Earth_projection_bound_deg=math.degrees(2*OMEGA*float(t[end]-t[start])/NS) if variant else None)
                for key,value in [("delta_q_Bstart_from_Bend",q),("specific_force_impulse_Bstart_mps",dv),("specific_force_double_integral_Bstart_m",dp)]:
                    row.update({key+"_"+str(k):float(v) for k,v in enumerate(value)})
                rows.append(row)
    return rows


def compatible_stationary_candidates(imu,gnss,cal):
    t=imu["time_utc_ns"];x=imu["raw_numeric_fields"][:,3:];zero=np.asarray(cal["effective_gyro_zero_native_radps"])
    valid=[r for r in gnss if int(r["time_utc_ns"])>=0 and r["checksum_ok"]=="1" and r["parse_ok"]=="1"]
    stamps=np.array([int(r["time_utc_ns"]) for r in valid],dtype=np.int64);rows=[];gap_limit=1.5*np.median(np.diff(t))
    for i,r in enumerate(valid):
        stamp=int(r["time_utc_ns"])
        if stamp<cal["available_time_ns"]:continue
        end=int(np.searchsorted(t,stamp,side="right")-1)
        if end<0:continue
        first=int(np.searchsorted(stamps,stamp-int(CFG["stationary_history_seconds"]*NS)));history=valid[first:i+1]
        reason=[]
        if len(history)<CFG["stationary_min_GNSS_epochs"] or any(v["speed_usable"]!="1" for v in history):reason.append("INSUFFICIENT_VALID_GNSS")
        elif max(float(v["speed_mps"]) for v in history)>CFG["stationary_speed_max_mps"]:reason.append("REPORTED_SPEED")
        if len(history)>1 and np.any(np.diff(stamps[first:i+1])>1.5*NS):reason.append("GNSS_GAP")
        good=[v for v in history if v["position_usable"]=="1"]
        if len(good)==len(history) and good:
            xyz=np.array([P.ecef(float(v["latitude_deg"]),float(v["longitude_deg"]),0.) for v in good])
            if max(np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1))>CFG["stationary_position_radius_m"]:reason.append("POSITION_SPREAD")
        else:reason.append("MISSING_POSITION")
        lo=int(np.searchsorted(t,stamp-2*NS));mid=int(np.searchsorted(t,stamp-NS))
        if mid<=lo or end<=mid:reason.append("INSUFFICIENT_IMU")
        else:
            a=x[lo:mid].mean(axis=0);b=x[mid:end+1].mean(axis=0)
            if np.any(imu["row_flags"][lo:end+1]) or np.any(np.diff(t[lo:end+1])>gap_limit):reason.append("IMU_QUALITY_OR_GAP")
            if not np.isfinite(np.r_[a,b]).all():reason.append("NONFINITE_IMU")
            elif max(abs(a[:3]-b[:3]))>CFG["stationary_mean_force_change_mps2"]:reason.append("FORCE_MEAN_CHANGE")
            if np.linalg.norm(b[3:]-zero)>CFG["stationary_centered_gyro_mean_max_radps"]:reason.append("GYRO_MEAN")
        rows.append(dict(time_ns=stamp,maximum_IMU_input_ns=int(t[end]),compatible_stationary_assumption=int(not reason),reasons="|".join(reason),
                         used_for_bias_update=0,used_for_zero_velocity=0,is_stop_ground_truth=0))
    return rows


def save_features(folder,imu,gnss,cal,windows,candidates):
    folder.mkdir(parents=True,exist_ok=True);t=imu["time_utc_ns"];x=imu["raw_numeric_fields"][:,3:]
    available=t>=cal["available_time_ns"];centered=np.full((len(t),3),np.nan);centered[available]=x[available,3:]-cal["effective_gyro_zero_native_radps"]
    norms=np.linalg.norm(x[:,:3],axis=1);norm_minus_g=np.where(available,norms-cal["local_normal_gravity_mps2"],np.nan)
    native=dict(time_utc_ns=t,source_line=imu["source_line"],source_IMU_row_flags=imu["row_flags"],calibration_available_mask=available,
                specific_force_norm_mps2=norms,specific_force_norm_minus_g0_mps2=norm_minus_g,
                startup_centered_gyro_native_radps=centered,
                nominal_vehicle_FRD_specific_force_mps2=x[:,:3]@np.asarray(CFG["native_vehicle_FRD_from_LORD"]).T)
    file=folder/"native_derived_features.npz"
    with file.open("wb") as f:np.savez_compressed(f,**native)
    with np.load(str(file),allow_pickle=False) as z:
        exact={k:bool(np.array_equal(v.view(np.uint8),z[k].view(np.uint8))) for k,v in native.items()}
    if not all(exact.values()):raise AssertionError("Native feature save/load changed bytes")
    P.write_json(folder/"limited_calibration.json",cal)
    P.write_csv(folder/"trailing_sensor_window_features.csv",list(windows[0]) if windows else ["GNSS_epoch_ns"],windows)
    P.write_csv(folder/"stationary_compatibility_flags.csv",list(candidates[0]) if candidates else ["time_ns"],candidates)
    ids=np.unique(np.r_[np.linspace(0,len(t)-1,100,dtype=int),np.searchsorted(t,cal["available_time_ns"])+np.arange(-2,3)])
    ids=ids[(ids>=0)&(ids<len(t))]
    P.write_csv(folder/"native_feature_preview.csv",["array_row","time_ns","calibration_available","force_norm_mps2","force_norm_minus_g0_mps2","centered_gyro_x","centered_gyro_y","centered_gyro_z"],
                ([int(i),int(t[i]),int(available[i]),float(norms[i]),float(norm_minus_g[i]),*centered[i]] for i in ids))
    P.write_json(folder/"feature_storage_checks.json",dict(roundtrip_bitwise=exact,native_rows=len(t),NPZ_sha256=P.file_hash(file),
                                                           no_centered_values_before_calibration=bool(np.isnan(centered[~available]).all()),
                                                           all_calibration_inputs_no_later_than_feature_window_start=all(w["calibration_available_ns"]<=w["window_start_ns"] for w in windows),
                                                           all_IMU_inputs_no_later_than_GNSS_epoch=all(w["maximum_IMU_input_ns"]<=w["GNSS_epoch_ns"] for w in windows)))
    return {p.name:P.file_hash(p) for p in folder.iterdir() if p.is_file()}


def load_reference(folder):
    rows=read_csv(folder/"reference_native_all_OFFLINE_ONLY.csv");rows=[r for r in rows if r["parse_ok"]=="1" and r["position_usable"]=="1"]
    t=np.array([int(r["time_utc_ns"]) for r in rows],dtype=np.int64);q=[];pos=[];ant=[];vel=[]
    B=np.asarray(CFG["native_vehicle_FRD_from_LORD"]);swap=np.array([[0,1,0],[1,0,0],[0,0,-1]])
    ell=np.array([14.44,20.3504,-3.6624])*.0254
    for row in rows:
        r={key[9:]:P.number(v) for key,v in row.items() if key.startswith("original_") and key not in ("original_date","original_time","original_userLabel")}
        E=enu_ecef(r["latitude"],r["longitude"]);R=E@swap@ref_vehicle_ned(r["heading"],r["roll"],r["pitch"])
        q.append(matrixq(R@B));p=np.asarray(P.ecef(r["latitude"],r["longitude"],r["ellipsoidHeight"]));pos.append(p);ant.append(p+R@ell)
        vel.append(E@np.array([r["speedEast"],r["speedNorth"],r["speedVertical"]]))
    pos=np.asarray(pos);ant=np.asarray(ant);vel=np.asarray(vel)
    vel+=np.gradient(ant-pos,(t-t[0])/NS,axis=0)
    return dict(time=t,q=np.asarray(q),position=np.asarray(pos),primary_position=ant,primary_velocity=vel,rows=rows)


def ref_at(ref,stamp):
    t=ref["time"];j=int(np.searchsorted(t,stamp));exact=j<len(t) and int(t[j])==int(stamp)
    if exact:return dict(q=ref["q"][j],p=ref["primary_position"][j],v=ref["primary_velocity"][j])
    if j==0 or j>=len(t) or t[j]-t[j-1]>CFG["reference_max_bracket_seconds"]*NS:return None
    w=float(stamp-t[j-1])/float(t[j]-t[j-1])
    return dict(q=slerp(ref["q"][j-1],ref["q"][j],w),p=(1-w)*ref["primary_position"][j-1]+w*ref["primary_position"][j],v=(1-w)*ref["primary_velocity"][j-1]+w*ref["primary_velocity"][j])


def lat_lon(r):
    x,y,z=r;p=math.hypot(x,y);a=6378137.;e2=6.6943799901413165e-3;b=a*math.sqrt(1-e2)
    theta=math.atan2(z*a,p*b);lat=math.atan2(z+e2/(1-e2)*b*math.sin(theta)**3,p-e2*a*math.cos(theta)**3)
    return math.degrees(lat),math.degrees(math.atan2(y,x))


def evaluate_only(folder,ref,gnss,cal,windows,candidates):
    folder.mkdir(parents=True,exist_ok=True);rotation=[]
    for w in windows:
        a=ref_at(ref,w["window_start_ns"]);b=ref_at(ref,w["window_end_ns"])
        if a is None or b is None:continue
        truth=qnorm(qmul(qinverse(a["q"]),b["q"]));q=np.array([w["delta_q_Bstart_from_Bend_"+str(k)] for k in range(4)])
        error=math.degrees(2*math.acos(float(np.clip(abs(q@truth),0,1))))
        rotation.append(dict(window_end_ns=w["window_end_ns"],requested_duration_s=w["requested_duration_s"],variant=w["variant"],rotation_error_deg=error))
    P.write_csv(folder/"rotation_increment_errors_OFFLINE_ONLY.csv",list(rotation[0]) if rotation else ["window_end_ns"],rotation)
    groups=[]
    for horizon in CFG["window_seconds"]:
        for variant in ["raw_gyro","startup_centered_gyro"]:
            data=[r["rotation_error_deg"] for r in rotation if r["requested_duration_s"]==horizon and r["variant"]==variant]
            groups.append(dict(duration_s=horizon,variant=variant,**P.stats(data)))
    P.write_csv(folder/"rotation_error_summary.csv",["duration_s","variant","n","median","p95","max"],groups)
    gps=[]
    for r in gnss:
        if r["position_usable"]!="1":continue
        stamp=int(r["time_utc_ns"]);truth=ref_at(ref,stamp)
        if truth is None:continue
        lat,lon=lat_lon(truth["p"]);E=enu_ecef(lat,lon)
        error=E.T@(np.asarray(P.ecef(float(r["latitude_deg"]),float(r["longitude_deg"]),0.))-np.asarray(P.ecef(lat,lon,0.)))
        velocity=E.T@truth["v"];speed=math.hypot(velocity[0],velocity[1]);course=math.degrees(math.atan2(velocity[0],velocity[1]))%360
        gps.append(dict(time_ns=stamp,horizontal_position_error_m=float(math.hypot(error[0],error[1])),
                        reported_speed_mps=P.number(r["speed_mps"]),reference_primary_speed_mps=speed,
                        reported_speed_error_mps=P.number(r["speed_mps"])-speed,
                        course_error_deg=(P.number(r["course_deg"])-course+180)%360-180 if speed>=2 and r["course_usable"]=="1" else None,
                        hdop=P.number(r["hdop"])))
    P.write_csv(folder/"normal_GNSS_errors_OFFLINE_ONLY.csv",list(gps[0]) if gps else ["time_ns"],gps)
    stops=[]
    for c in candidates:
        if not c["compatible_stationary_assumption"]:continue
        value=ref_at(ref,c["time_ns"])
        if value is None:continue
        lat,lon=lat_lon(value["p"]);v=enu_ecef(lat,lon).T@value["v"];speed=math.hypot(v[0],v[1])
        stops.append(dict(time_ns=c["time_ns"],reference_primary_speed_mps=speed,reference_speed_above_0p5_mps=int(speed>.5)))
    P.write_csv(folder/"stationary_compatibility_audit_OFFLINE_ONLY.csv",["time_ns","reference_primary_speed_mps","reference_speed_above_0p5_mps"],stops)
    startup=[];angles=[]
    for i,t in enumerate(ref["time"]):
        if cal["start_time_ns"]<=t<=cal["available_time_ns"]:
            row=ref["rows"][i];startup.append(math.hypot(P.number(row["original_speedNorth"]),P.number(row["original_speedEast"])))
            lat=P.number(row["original_latitude"]);lon=P.number(row["original_longitude"])
            predicted=qrot(qinverse(ref["q"][i]),enu_ecef(lat,lon)[:,2]*cal["local_normal_gravity_mps2"])
            observed=np.asarray(cal["mean_specific_force_native_mps2"])
            angles.append(math.degrees(math.acos(float(np.clip(predicted@observed/(np.linalg.norm(predicted)*np.linalg.norm(observed)),-1,1)))))
    result=dict(rotation_errors=groups,GNSS_horizontal_error_m=P.stats([r["horizontal_position_error_m"] for r in gps]),
                GNSS_speed_error_mps=P.stats([r["reported_speed_error_mps"] for r in gps]),
                stationary_compatible_matched=len(stops),stationary_candidates_moving_above_0p5_mps=sum(r["reference_speed_above_0p5_mps"] for r in stops),
                startup_reference_horizontal_speed_mps=P.stats(startup),startup_gravity_nominal_frame_angle_deg=P.stats(angles),
                observations_or_features_corrected_by_reference=False,reference_used_to_select_variant=False,
                reference_limit="Offline postprocessed GNSS/INS, 1Hz interpolation and nominal CAD; not an independently certified accuracy bound",
                days_already_seen_in_development=True)
    P.write_json(folder/"evaluation_summary.json",result)
    return result


def tests():
    checks={"Part1_helper_internal_checks":all(P.self_checks().values())}
    q=qexp(np.array([0.,0.,math.pi/2]));checks["active_quaternion_90deg"]=bool(np.allclose(qrot(q,np.array([1.,0.,0.])),[0,1,0],atol=1e-12))
    checks["matrix_quaternion_roundtrip"]=bool(np.allclose(qmatrix(matrixq(qmatrix(q))),qmatrix(q),atol=1e-12))
    checks["slerp_handles_quaternion_sign"]=bool(np.allclose(qmatrix(slerp(q,-q,.5)),qmatrix(q),atol=1e-12))
    B=np.asarray(CFG["native_vehicle_FRD_from_LORD"]);checks["nominal_axes_right_handed"]=bool(np.allclose(B@B.T,np.eye(3)) and abs(np.linalg.det(B)-1)<1e-12)
    n=1001;t=np.arange(n,dtype=np.int64)*10000000+1557420000000000000;x=np.zeros((n,9));x[:,3]=1.
    imu=dict(time_utc_ns=t,raw_numeric_fields=x,source_line=np.arange(n),row_flags=np.zeros(n,dtype=np.uint16))
    cal=dict(available_time_ns=int(t[0]),effective_gyro_zero_native_radps=np.zeros(3))
    pre,seg=preintegrated_prefix(imu,cal);qq,dv,dp=prefix_difference(pre,t,0,n-1,0)
    checks["constant_force_impulse_analytic"]=bool(np.allclose(dv,[10,0,0],atol=1e-9))
    checks["constant_force_double_integral_analytic"]=bool(np.allclose(dp,[50,0,0],atol=1e-9))
    qq,dv,dp=prefix_difference(pre,t,300,700,0)
    checks["prefix_difference_exact_relative_window"]=bool(np.allclose(dv,[4,0,0],atol=1e-9) and np.allclose(dp,[8,0,0],atol=1e-8))
    altered={k:v.copy() for k,v in imu.items()};altered["raw_numeric_fields"][800:,3:]+=2
    other,_=preintegrated_prefix(altered,cal)
    checks["future_IMU_does_not_change_past_prefix"]=bool(np.array_equal(pre[:800],other[:800],equal_nan=True))
    broken={k:v.copy() for k,v in imu.items()};broken["row_flags"][500]=2
    _,segments=preintegrated_prefix(broken,cal)
    checks["invalid_record_breaks_preintegration_segment"]=bool(segments[499]!=segments[501] and segments[500]==-1)
    rotating={k:v.copy() for k,v in imu.items()};rotating["raw_numeric_fields"][:,3:6]=0;rotating["raw_numeric_fields"][:,8]=math.pi/20
    prefix,_=preintegrated_prefix(rotating,cal);qr,_,_=prefix_difference(prefix,t,0,n-1,0)
    checks["constant_angular_rate_analytic"]=bool(np.allclose(qmatrix(qr),qmatrix(q),atol=1e-10))
    future_cal=dict(cal,available_time_ns=int(t[300]));pref,_=preintegrated_prefix(imu,future_cal)
    checks["calibration_not_applied_to_earlier_data"]=bool(np.isnan(pref[:300]).all())
    return {k:bool(v) for k,v in checks.items()}


def schema(out):
    P.write_json(out/"FEATURE_DICTIONARY.json",{
        "native_derived_features.npz":"Row-aligned with Part1 native IMU. Raw sensor values remain in Part1; all source lines/time identities preserved.",
        "startup_centered_gyro":"Subtracts the past 60s startup gyro mean. Mean contains Earth rate, therefore this is not an identified pure gyro-bias correction.",
        "specific_force_norm_minus_g0":"Scalar magnitude departure from normal gravity; NOT 3D translational acceleration. Undefined before calibration availability.",
        "nominal_vehicle_FRD_specific_force":"Nominal fixed-axis permutation only. Gravity and sensor errors remain; no reference-derived boresight fitting.",
        "trailing_sensor_window_features.csv":{"windows":"1,5,10s diagnostic trailing scales; not final methodology window choices",
                                                "delta_q_Bstart_from_Bend":"Active Hamilton quaternion [w,x,y,z], maps end body axes to start body axes",
                                                "specific_force_impulse":"Integral of rotated ORIGINAL specific force in start body frame; gravity contribution retained. Not actual velocity change.",
                                                "specific_force_double_integral":"Double integral of specific force; not vehicle displacement or GNSS-independent position truth.",
                                                "variant":"Both raw gyro and startup-centered gyro retained; no reference-based winner selection",
                                                "GNSS_fields":"Original GNSS-derived data, not independent wheel/motion measurements"},
        "stationary_compatibility_flags.csv":"Input-only compatibility, not certain stop labels. Never used for hard zero-velocity/bias updates in Part2.",
        "evaluation_ONLY":"Reference-assisted errors/diagnostics only. Never input features, quality-selection masks, corrected readings or training columns.",
        "uncertainty":"Startup and block variability are reported; no unvalidated 95% navigation covariance is produced",
        "scope_limits":["Full accelerometer bias/scale and absolute heading are not identified from one static pose",
                        "Time-varying gyro bias is not declared solved by subtracting a startup mean",
                        "Reference-dependent quantities are excluded from feature artifacts",
                        "Trusted normal startup and nominal CAD remain explicit assumptions"]})


def report(out,s):
    lines=["# TEX-CUP preparation Part2","","Status: "+s["run_status"],"",
           "Part1 approved for its stated preprocessing scope: standardized observations, flags, gaps, exact accounting and time indices. This is not a statistical 97% guarantee.","",
           "Part2 prepares limited sensor calibration variants and interpretable sensor-level features. It does not estimate a full navigation trajectory or select the research methodology.","",
           "A startup gyro mean is an effective zero including Earth rate, not an identified pure gyro bias. Accelerometer readings are unchanged. Specific-force integrals retain gravity and are NOT vehicle velocity/displacement.","",
           "Stationary compatibility flags never cause hard zero-velocity or bias updates. False compatibility cases are retained and audited offline.","",
           "| Day | Duration s | Variant | n | Rotation error median deg | p95 deg |","|---|---:|---|---:|---:|---:|"]
    for day,data in s.get("days",{}).items():
        for r in data.get("evaluation",{}).get("rotation_errors",[]):
            if r.get("n"):lines.append("| {} | {} | {} | {} | {:.5g} | {:.5g} |".format(day,r["duration_s"],r["variant"],r["n"],r["median"],r["p95"]))
    lines += ["","## Scope and unresolved physical limits","",
              "- Native samples and all original GNSS observations remain intact in Part1. This run adds separate artifacts only.",
              "- Every centered window starts after all startup calibration inputs are available; feature IMU endpoints never exceed their GNSS timestamp.",
              "- Reference measurements are parsed after features are saved/hash-locked. Reference errors do not choose which observations/windows are retained.",
              "- No full accelerometer bias, gyro time-varying bias, exact mounting calibration, absolute heading or calibrated probabilistic motion bound is claimed.",
              "- Both days have been seen in development. This is not untouched external validation.",
              "- Part3 is not started. Review all remaining limitations and the resulting features before deciding final dataset packaging."]
    for day,x in s.get("days",{}).items():
        ev=x.get("evaluation",{})
        if ev:lines.append("- {}: {} matched stationary-compatible candidates; {} have reference speed >0.5m/s. They caused zero hard state updates.".format(day,ev["stationary_compatible_matched"],ev["stationary_candidates_moving_above_0p5_mps"]))
        if x.get("error"):lines.append("- "+day+" error: "+x["error"])
    if s.get("error"):lines.append("Error: "+s["error"])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    urdu=["TEX-CUP: dataset کی تیاری کا حصہ 2","","حیثیت: "+s["run_status"],"",
          "حصہ 1 اپنے مقررہ معیار پر منظور ہے: observations، معیار کے نشان، وقفے، درست تبدیلی اور مکمل حساب۔","",
          "اس حصے میں ابتدائی ساکن حالت کے واضح مفروضے کے تحت محدود calibration، native features، مختصر وقفوں کی rotation اور specific-force integrals بنائے گئے ہیں۔",
          "gyro کی ابتدائی mean میں sensor bias کے ساتھ زمین کی گردش کا حصہ بھی ہوتا ہے؛ اسے خالص bias نہیں کہا گیا۔",
          "accelerometer کی اصل vector readings تبدیل نہیں کی گئیں۔ force norm سے gravity magnitude کا فرق صرف scalar feature ہے۔",
          "specific-force integral کو گاڑی کی اصل رفتار یا مسافت نہ سمجھیں؛ اس میں gravity کا اثر برقرار ہے۔",
          "stationary-compatible کا مطلب یقینی stop label نہیں؛ اس بنیاد پر کسی رفتار کو زبردستی صفر نہیں کیا گیا۔","",
          "features/ میں input-only معلومات ہیں۔ evaluation_ONLY/ میں مرجعی جانچ الگ ہے؛ اس سے features یا اصل observations درست نہیں کیے گئے۔",
          "مکمل native feature NPZ results folder میں محفوظ ہے؛ چھوٹی REVIEW.zip میں رپورٹس، window features، previews اور hashes ہیں۔",
          "محدود calibration کی بنیاد، باقی sensor errors اور offline نتائج جائزے کے بعد ہی حصہ 3 کا فیصلہ ہوگا۔ حصہ 3 خود شروع نہیں ہوتا۔"]
    (out/"START_HERE_URDU.txt").write_text("\n".join(urdu)+"\n",encoding="utf-8-sig")
    (out/"REPORT.html").write_text("<!doctype html><html><meta charset='utf-8'><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>"+html.escape("\n".join(urdu))+"</pre><hr><pre>"+html.escape("\n".join(lines))+"</pre></html>",encoding="utf-8")


def finalize_zip(out,target,full):
    omitted=[dict(file=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=P.file_hash(p)) for p in sorted(out.rglob("*.npz")) if not full]
    P.write_json(out/"REVIEW_ZIP_CONTENTS.json",dict(full_native_feature_arrays_included=bool(full),omitted_large_feature_arrays=omitted,
                                                  note="All smaller feature tables and reference-only audits are included; full native features stay in the result folder"))
    rows=[dict(file=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=P.file_hash(p),included_in_review=int(full or p.suffix!=".npz")) for p in sorted(out.rglob("*")) if p.is_file() and p.name!="artifact_manifest.csv"]
    P.write_csv(out/"artifact_manifest.csv",["file","bytes","sha256","included_in_review"],rows)
    with zipfile.ZipFile(str(target),"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and (full or p.suffix!=".npz"):z.write(str(p),(Path(out.name)/p.relative_to(out)).as_posix())
    with zipfile.ZipFile(str(target)) as z:
        if z.testzip():raise IOError("Review ZIP CRC failed")
    return target.stat().st_size


def main():
    global np,P
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part1-run",default=None);parser.add_argument("--self-test-only",action="store_true");parser.add_argument("--full-review-zip",action="store_true")
    args=parser.parse_args();script=Path(__file__).resolve();test=script.parent
    run_id="TEXCUP_PREP_PART2_"+dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out=test/"outputs"/run_id;out.mkdir(parents=True,exist_ok=False);target=test/(run_id+"_REVIEW.zip")
    s=dict(run_id=run_id,version=VERSION,run_status="STARTED",config=CFG,days={},part3_started=False,methodology_selected=False);logs=[];code=0;started=time.perf_counter()
    def log(v):logs.append(v);print(v,flush=True)
    def fallback_json(path,x):path.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda z:z.tolist() if hasattr(z,"tolist") else str(z)),encoding="utf-8")
    try:
        import numpy as numpy_module
        np=numpy_module
        helper=test/"texcup_prepare_part1.py"
        if not helper.is_file() or hashlib.sha256(helper.read_bytes()).hexdigest()!=P1_HASH:raise ValueError("Keep the reviewed ORIGINAL texcup_prepare_part1.py beside this file")
        spec=importlib.util.spec_from_file_location("texcup_part1_helpers",str(helper));P=importlib.util.module_from_spec(spec);spec.loader.exec_module(P);P.np=np
        check=tests();P.write_json(out/"internal_checks.json",check)
        if not all(check.values()):raise AssertionError("Known-value check failed: "+str([k for k,v in check.items() if not v]))
        schema(out);P.write_json(out/"PART1_REVIEW_DECISION.json",APPROVAL);P.write_json(out/"frozen_part2_config.json",CFG)
        log("TEX-CUP preparation PART 2: limited calibration and sensor features")
        if args.self_test_only:s["run_status"]="SELF_CHECKS_COMPLETED_NO_DATA_PROCESSING";return 0
        source=Path(args.part1_run).expanduser().resolve() if args.part1_run else test/"outputs"/APPROVED_RUN
        if not source.is_dir():raise FileNotFoundError("Keep approved Part1 output including native NPZ arrays under test/outputs, or use --part1-run PATH")
        original,locked=verify_part1(source);s["part1_run"]=source.name
        for day in P.DAYS:
            log("Processing "+day+" ...");item={"status":"STARTED"};s["days"][day]=item
            try:
                imu=load_imu(source/"processed"/day/"IMU_native.npz");gnss=read_csv(source/"processed"/day/"gnss_RMC_all.csv")
                cal=calibration(imu,gnss);log("  Startup limited-calibration gates passed; no full bias/heading claim")
                prefix,segments=preintegrated_prefix(imu,cal,log)
                windows=build_windows(imu,gnss,cal,prefix,segments);del prefix,segments
                candidates=compatible_stationary_candidates(imu,gnss,cal)
                folder=out/day;hashes=save_features(folder/"features",imu,gnss,cal,windows,candidates)
                item.update(limited_calibration=cal,native_rows=len(imu["time_utc_ns"]),window_feature_rows=len(windows),stationary_compatibility_rows=len(candidates),feature_hashes_before_reference_parse=hashes)
                ref=load_reference(source/"reference_only"/day)
                item["evaluation"]=evaluate_only(folder/"evaluation_ONLY",ref,gnss,cal,windows,candidates)
                item["features_unchanged_after_reference"]=all(P.file_hash(folder/"features"/name)==value for name,value in hashes.items())
                if not item["features_unchanged_after_reference"]:raise AssertionError("Reference evaluation changed a feature artifact")
                item["status"]="PART2_PREPARED_REQUIRES_REVIEW";P.write_json(folder/"day_summary.json",item)
                log("  Completed: {} native rows, {} sensor-window rows".format(item["native_rows"],len(windows)))
                del imu,gnss,ref,windows,candidates
            except Exception as e:
                code=1;item.update(status="BLOCKED_REQUIRES_REVIEW",error=str(e));folder=out/day;folder.mkdir(exist_ok=True)
                (folder/"error_traceback.txt").write_text(traceback.format_exc(),encoding="utf-8");P.write_json(folder/"day_summary.json",item);log("  Blocked: "+str(e))
        s["all_Part1_artifacts_unchanged"]=all(P.file_hash(source/rel)==value for rel,value in locked.items())
        if not s["all_Part1_artifacts_unchanged"]:raise AssertionError("A Part1 artifact changed during Part2")
        s["run_status"]="PART2_PREPARED_REQUIRES_REVIEW" if code==0 else "PART2_PARTIAL_BLOCKED_REQUIRES_REVIEW"
    except Exception as e:
        code=2;s.update(run_status="PART2_BLOCKED_REQUIRES_REVIEW",error=str(e));log("Blocked: "+str(e));(out/"error_traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        s["elapsed_seconds"]=time.perf_counter()-started;prov=out/"provenance";prov.mkdir(exist_ok=True)
        for path in [script,test/"texcup_prepare_part1.py"]:
            if path.is_file():shutil.copyfile(str(path),str(prov/path.name))
        runtime=dict(python=sys.version,numpy=getattr(np,"__version__",None),platform=platform.platform(),script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),network_requests=False)
        if P:P.write_json(out/"summary.json",s);P.write_json(prov/"runtime.json",runtime)
        else:fallback_json(out/"summary.json",s);fallback_json(prov/"runtime.json",runtime)
        report(out,s);log("Run status: "+s["run_status"]);log("Results folder: "+str(out));log("ZIP to upload: "+str(target))
        (out/"run_log.txt").write_text("\n".join(logs)+"\n",encoding="utf-8")
        if P:size=finalize_zip(out,target,args.full_review_zip)
        else:
            with zipfile.ZipFile(str(target),"w",zipfile.ZIP_DEFLATED) as z:
                for path in out.rglob("*"):
                    if path.is_file():z.write(str(path),(Path(out.name)/path.relative_to(out)).as_posix())
            size=target.stat().st_size
        print("ZIP saved: {:.2f} MB. Send this REVIEW ZIP; PART 3 NOT STARTED.".format(size/1e6),flush=True)
    return code


if __name__=="__main__":sys.exit(main())
