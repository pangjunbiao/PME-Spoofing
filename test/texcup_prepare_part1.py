#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TEX-CUP preparation PART 1 ONLY: standard observations and time indexing.

Save THIS ONE file in <project>/test/ and Run in PyCharm (Python >=3.8).
Input defaults to <project>/data/TEX_CUP_GNSS_IMU_2Days (nested folders allowed).
Required: numpy. No other scripts, internet, model or training are needed.

Raw inputs are read only. Every IMU data record and every RMC/GGA sentence is
retained, including invalid records. No smoothing, bias fitting, gravity
removal, motion estimation, gap filling, synthetic observations or labels.

Full standardized IMU .npz files stay in test/outputs/<run>/processed/.
The default REVIEW ZIP contains all small tables/reports and verification of
the IMU conversion, but omits the large IMU .npz arrays. --full-review-zip
includes those arrays too. Each run has its own folder and ZIP under test/.
The script never starts PART 2. Send the REVIEW ZIP for inspection first.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import json
import math
import platform
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

np=None
VERSION="1.0.0"
NS=1000000000
DAY_NS=86400*NS
UTC=dt.timezone.utc
GPS_EPOCH_SECONDS=int(dt.datetime(1980,1,6,tzinfo=UTC).timestamp())
DAYS=["2019May09-rover","2019May12-rover"]
LEAPS=[("1981-07-01",1),("1982-07-01",2),("1983-07-01",3),
       ("1985-07-01",4),("1988-01-01",5),("1990-01-01",6),
       ("1991-01-01",7),("1992-07-01",8),("1993-07-01",9),
       ("1994-07-01",10),("1996-01-01",11),("1997-07-01",12),
       ("1999-01-01",13),("2006-01-01",14),("2009-01-01",15),
       ("2012-07-01",16),("2015-07-01",17),("2017-01-01",18)]
CFG={"version":VERSION,"scope":"PART1_STANDARD_OBSERVATIONS_AND_TIME_INDEX_ONLY",
     "days":DAYS,"GNSS_nominal_interval_seconds":1.0,"GNSS_gap_seconds":1.5,
     "IMU_gap_factor_of_median_positive_dt":1.5,"IMU_min_interval_sample_fraction":.95,
     "reference_max_bracket_seconds":1.5,
     "supported_recording_year":2019,"timestamps":"UTC integer nanoseconds; -1 means missing/invalid",
     "GNSS_companion_join":"Exact same measurement timestamp, unique checksum-valid GGA only",
     "IMU_interval":"Strict sample indices for (previous GNSS timestamp, current GNSS timestamp]; predecessor listed separately",
     "chronology":"Measurement timestamps; physical packet arrival latency is not supplied",
     "empty_numeric_csv":"Empty means unavailable; never an invented numeric zero",
     "raw_changes":False,"resampling":False,"gap_filling":False,"calibration":False,
     "motion_estimation":False,"attack_generation":False,"methodology_selected":False,
     "part2_automatically_started":False,
     "IMU_frame":"Original LORD accelerometer/gyro axes, not silently rotated",
     "IMU_acceleration":"Original specific-force measurements, not gravity-removed vehicle acceleration",
     "reference_role":"Separate offline reference only; never used for observation values or quality masks"}
IMU_FLAGS={"INVALID_TIME":1,"NONFINITE_SENSOR_CHANNEL":2,"MALFORMED_RECORD":4,
           "DUPLICATE_PREVIOUS_TIME":8,"BACKWARD_PREVIOUS_TIME":16,"GAP_AFTER_PREVIOUS_TIME":32}
REF_NUMERIC=["latitude","longitude","ellipsoidHeight","orthometricHeight","northingSd","eastingSd","heightSd",
             "northingEastingCv","heading","roll","pitch","headingSd","rollSd","pitchSd","speedNorth",
             "speedEast","speedVertical","speedNorthSd","speedEastSd","speedVerticalSd"]


def plain(x):
    if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,Path):return x.as_posix()
    if np is not None and isinstance(x,np.ndarray):return plain(x.tolist())
    if np is not None and isinstance(x,np.generic):return plain(x.item())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x


def write_json(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(plain(x),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def write_csv(path,columns,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.writer(f);writer.writerow(columns)
        for row in rows:
            row=[row.get(k) for k in columns] if isinstance(row,dict) else row
            writer.writerow(["" if plain(v) is None else plain(v) for v in row])


def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1048576),b""):h.update(block)
    return h.hexdigest()


def number(s):
    try:return float(s)
    except (ValueError,TypeError):return float("nan")


def text_line(raw):
    try:return raw.decode("utf-8").rstrip("\r\n"),"UTF8"
    except UnicodeDecodeError:return raw.decode("latin-1").rstrip("\r\n"),"LATIN1_FALLBACK_LOSSLESS"


def frac_ns(s):
    if not s or not s.isdigit() or len(s)>9:raise ValueError("Unsupported fractional-second precision")
    return int(s.ljust(9,"0"))


def tod_ns(s):
    whole,_,frac=s.partition(".")
    if len(whole)!=6 or not whole.isdigit():raise ValueError("Invalid UTC time of day")
    h,m,sec=int(whole[:2]),int(whole[2:4]),int(whole[4:])
    if not(0<=h<24 and 0<=m<60 and 0<=sec<60):raise ValueError("Invalid/leap-second time not supported")
    return (h*3600+m*60+sec)*NS+(frac_ns(frac) if frac else 0)


def date_midnight_ns(year,month,day):
    return int(dt.datetime(year,month,day,tzinfo=UTC).timestamp())*NS


def rmc_stamp(date,tod):
    if len(date)!=6 or not date.isdigit():raise ValueError("Invalid RMC date")
    year=int(date[4:]);year=1900+year if year>=80 else 2000+year
    return date_midnight_ns(year,int(date[2:4]),int(date[:2]))+tod_ns(tod)


def reference_stamp(date,tod):
    year,month,day=(int(v) for v in date.split("/"))
    return date_midnight_ns(year,month,day)+tod_ns(tod.replace(":",""))


def utc_iso(ns):
    if ns is None or int(ns)<0:return ""
    seconds,frac=divmod(int(ns),NS)
    return dt.datetime.fromtimestamp(seconds,UTC).strftime("%Y-%m-%dT%H:%M:%S")+".{:09d}Z".format(frac)


def coordinates(value,hemisphere):
    x=number(value)
    if not math.isfinite(x) or x<0 or hemisphere not in ("N","S","E","W"):return float("nan")
    degrees=math.floor(x/100);minutes=x-100*degrees
    if minutes<0 or minutes>=60:return float("nan")
    result=degrees+minutes/60
    if hemisphere in ("S","W"):result=-result
    limit=90 if hemisphere in ("N","S") else 180
    return result if abs(result)<=limit else float("nan")


def checksum(s):
    if not s.startswith("$") or "*" not in s:return False
    body,tail=s[1:].rsplit("*",1)
    if len(tail)!=2:return False
    try:expected=int(tail,16)
    except ValueError:return False
    value=0
    for c in body:value^=ord(c)
    return value==expected


def make_sentence(body):
    value=0
    for c in body:value^=ord(c)
    return "$"+body+"*{:02X}".format(value)


def ecef(lat,lon,height):
    p,l=math.radians(lat),math.radians(lon)
    a=6378137.;e2=6.6943799901413165e-3;n=a/math.sqrt(1-e2*math.sin(p)**2)
    return [(n+height)*math.cos(p)*math.cos(l),(n+height)*math.cos(p)*math.sin(l),(n*(1-e2)+height)*math.sin(p)]


def stats(x):
    a=np.asarray(x,dtype=float);a=a[np.isfinite(a)]
    if not len(a):return {"n":0}
    return dict(n=len(a),min=float(a.min()),median=float(np.median(a)),p95=float(np.percentile(a,95)),max=float(a.max()))


def discover_root(requested):
    requested=requested.expanduser().resolve()
    if not requested.is_dir():raise FileNotFoundError("Dataset folder not found: "+str(requested))
    found=set()
    if all((requested/d).is_dir() for d in DAYS):found.add(requested)
    for p in requested.rglob(DAYS[0]):
        if p.is_dir() and all((p.parent/d).is_dir() for d in DAYS):found.add(p.parent.resolve())
    if len(found)!=1:raise ValueError("Expected one complete two-day root; use --data-root to select it. Found "+str(len(found)))
    return next(iter(found))


def inventory(root,out):
    manifest=root/"SOURCE_MANIFEST.json";declared={};parse_error=None
    if manifest.is_file():
        try:declared={x["file"]:x for x in json.loads(manifest.read_text(encoding="utf-8-sig"))["files"]}
        except Exception as e:parse_error=str(e)
    required={d+"/"+s for d in DAYS for s in ["ublox/ublox.ubx","lord/lord_imu.log","atlans/ground_truth.log"]}
    rels=required|set(declared)|{n for n in ["SOURCE_MANIFEST.json","OFFICIAL_README.txt","readme.txt","extrinsics/extrinsic_calibration.pdf"] if (root/n).is_file()}
    rows=[]
    for rel in sorted(rels):
        path=root/rel
        if root not in path.resolve().parents:
            raise ValueError("Manifest path escapes input root")
        if path.is_symlink():raise ValueError("Symlink input not supported: "+rel)
        exists=path.is_file();item=declared.get(rel);digest=file_hash(path) if exists else None
        status="MISSING" if not exists else "UNDECLARED" if item is None else "MATCH" if digest==item.get("sha256") and path.stat().st_size==item.get("bytes") else "MISMATCH"
        rows.append(dict(file=rel,required=int(rel in required),bytes=path.stat().st_size if exists else None,sha256=digest,manifest_status=status))
    write_csv(out/"input_inventory.csv",list(rows[0]),rows)
    provenance=out/"provenance";provenance.mkdir(exist_ok=True)
    for rel in ["SOURCE_MANIFEST.json","OFFICIAL_README.txt","readme.txt","extrinsics/extrinsic_calibration.pdf"]:
        if (root/rel).is_file():shutil.copyfile(str(root/rel),str(provenance/Path(rel).name))
    result=dict(manifest_present=manifest.is_file(),manifest_parse_error=parse_error,files=rows,
                failures=[x["file"] for x in rows if x["manifest_status"] in ("MISSING","MISMATCH")])
    if parse_error:raise ValueError("Source manifest cannot be parsed: "+parse_error)
    if result["failures"]:raise ValueError("Input identity failure: "+str(result["failures"]))
    return result


def parse_gnss(path):
    rmc=[];gga=[];other=[];issues=[];counts=collections.Counter();lines=0;blank=0;checksum_counts=collections.Counter()
    preceding_rmc=-1
    with path.open("rb") as f:
        for line_no,raw in enumerate(f,1):
            lines=line_no;s,enc=text_line(raw)
            if not s.strip():blank+=1;continue
            if not s.startswith("$"):
                issues.append(dict(source_line=line_no,kind="NON_NMEA",detail=s));counts["NON_NMEA"]+=1;continue
            fields=s.split("*",1)[0].split(",");typ=fields[0][-3:];counts[typ]+=1;ok=checksum(s)
            checksum_counts["valid" if ok else "invalid"]+=1
            if not ok:issues.append(dict(source_line=line_no,kind="CHECKSUM_INVALID",detail=s))
            if typ=="RMC":
                r=dict(source_line=line_no,time_utc_ns=-1,utc="",checksum_ok=int(ok),parse_ok=1,status="",mode="",
                       latitude_deg=float("nan"),longitude_deg=float("nan"),speed_knots_raw=float("nan"),speed_mps=float("nan"),
                       course_deg=float("nan"),raw_sentence=s)
                try:
                    r["time_utc_ns"]=rmc_stamp(fields[9],fields[1]);r["utc"]=utc_iso(r["time_utc_ns"])
                    r["status"]=fields[2];r["mode"]=fields[12] if len(fields)>12 else ""
                    r["latitude_deg"]=coordinates(fields[3],fields[4]);r["longitude_deg"]=coordinates(fields[5],fields[6])
                    r["speed_knots_raw"]=number(fields[7]);r["speed_mps"]=r["speed_knots_raw"]*(1852./3600.)
                    r["course_deg"]=number(fields[8])
                except (ValueError,IndexError,OverflowError) as e:
                    r["parse_ok"]=0;issues.append(dict(source_line=line_no,kind="RMC_PARSE",detail=str(e)))
                r["position_usable"]=int(bool(r["checksum_ok"] and r["parse_ok"] and r["status"]=="A" and r["mode"] not in ("E","N") and
                                              r["time_utc_ns"]>=0 and math.isfinite(r["latitude_deg"]) and math.isfinite(r["longitude_deg"])))
                r["speed_usable"]=int(bool(r["position_usable"] and math.isfinite(r["speed_mps"]) and r["speed_mps"]>=0))
                r["course_usable"]=int(bool(r["position_usable"] and math.isfinite(r["course_deg"]) and 0<=r["course_deg"]<360))
                rmc.append(r)
                if r["time_utc_ns"]>=0 and r["checksum_ok"] and r["parse_ok"]:preceding_rmc=r["time_utc_ns"]
            elif typ=="GGA":
                r=dict(source_line=line_no,tod_ns=-1,time_utc_ns=-1,utc="",checksum_ok=int(ok),parse_ok=1,
                       latitude_deg=float("nan"),longitude_deg=float("nan"),fix_quality=float("nan"),satellites=float("nan"),hdop=float("nan"),
                       altitude_msl_m=float("nan"),geoid_separation_m=float("nan"),ellipsoid_height_m=float("nan"),raw_sentence=s)
                try:
                    r["tod_ns"]=tod_ns(fields[1]);r["latitude_deg"]=coordinates(fields[2],fields[3]);r["longitude_deg"]=coordinates(fields[4],fields[5])
                    r["fix_quality"]=number(fields[6]);r["satellites"]=number(fields[7]);r["hdop"]=number(fields[8])
                    r["altitude_msl_m"]=number(fields[9]) if fields[10]=="M" else float("nan")
                    r["geoid_separation_m"]=number(fields[11]) if fields[12]=="M" else float("nan")
                    r["ellipsoid_height_m"]=r["altitude_msl_m"]+r["geoid_separation_m"]
                except (ValueError,IndexError,OverflowError) as e:
                    r["parse_ok"]=0;issues.append(dict(source_line=line_no,kind="GGA_PARSE",detail=str(e)))
                gga.append(r)
            else:
                other.append(dict(source_line=line_no,sentence_type=typ,checksum_ok=int(ok),
                                  preceding_RMC_time_context_ns=preceding_rmc,raw_sentence=s))
    if not rmc:raise ValueError("No RMC records found; this script expects the documented NMEA export")
    # Date assignment is provenance/time metadata, not measurement interpolation.
    # Each GGA associates with the closest source-line RMC having its EXACT TOD.
    by_tod=collections.defaultdict(list)
    for r in rmc:
        if r["time_utc_ns"]>=0:by_tod[r["time_utc_ns"]%DAY_NS].append(r)
    for r in gga:
        candidates=by_tod.get(r["tod_ns"],[])
        if candidates:
            near=min(candidates,key=lambda x:abs(x["source_line"]-r["source_line"]))
            r["time_utc_ns"]=near["time_utc_ns"];r["utc"]=utc_iso(r["time_utc_ns"])
    valid_gga=collections.defaultdict(list)
    for g in gga:
        if g["time_utc_ns"]>=0 and g["checksum_ok"] and g["parse_ok"]:valid_gga[g["time_utc_ns"]].append(g)
    for r in rmc:
        matches=valid_gga.get(r["time_utc_ns"],[])
        r["GGA_exact_candidate_count"]=len(matches);r["GGA_source_line"]=-1;r["GGA_metadata_associated"]=0
        for k in ["fix_quality","satellites","hdop","altitude_msl_m","geoid_separation_m","ellipsoid_height_m"]:r[k]=float("nan")
        r["GGA_same_coordinate"]=0;r["GGA_coordinate_comparison_available"]=0
        if len(matches)==1:
            g=matches[0];r["GGA_source_line"]=g["source_line"];r["GGA_metadata_associated"]=1
            for k in ["fix_quality","satellites","hdop","altitude_msl_m","geoid_separation_m","ellipsoid_height_m"]:r[k]=g[k]
            r["GGA_coordinate_comparison_available"]=int(all(math.isfinite(x) for x in [g["latitude_deg"],g["longitude_deg"],r["latitude_deg"],r["longitude_deg"]]))
            r["GGA_same_coordinate"]=int(r["GGA_coordinate_comparison_available"] and
                                           abs(g["latitude_deg"]-r["latitude_deg"])<1e-10 and abs(g["longitude_deg"]-r["longitude_deg"])<1e-10)
        r["ecef_available"]=int(bool(r["position_usable"] and r["GGA_same_coordinate"] and r["fix_quality"]>0 and math.isfinite(r["ellipsoid_height_m"])))
        xyz=ecef(r["latitude_deg"],r["longitude_deg"],r["ellipsoid_height_m"]) if r["ecef_available"] else [float("nan")]*3
        r.update(ECEF_x_m=xyz[0],ECEF_y_m=xyz[1],ECEF_z_m=xyz[2])
    chronological=[r for r in rmc if r["checksum_ok"] and r["parse_ok"] and r["time_utc_ns"]>=0]
    times=np.array([r["time_utc_ns"] for r in chronological],dtype=np.int64)
    groups=collections.defaultdict(list)
    for r in chronological:groups[r["time_utc_ns"]].append(r)
    timeline=[]
    for stamp in sorted(groups):
        rows=groups[stamp];r=rows[0]
        timeline.append(dict(time_utc_ns=stamp,utc=utc_iso(stamp),RMC_source_line=r["source_line"],RMC_candidate_count=len(rows),
                             position_usable=int(bool(len(rows)==1 and r["position_usable"])),
                             receiver_status=r["status"],RMC_ambiguous=int(len(rows)>1)))
    years={dt.datetime.fromtimestamp(int(t)//NS,UTC).year for t in times}
    report=dict(source_lines=lines,blank_lines=blank,sentence_counts=dict(counts),checksum_counts=dict(checksum_counts),
                source_line_accounting_ok=lines==blank+sum(counts.values()),other_NMEA_packets_retained=len(other),
                RMC_records=len(rmc),GGA_records=len(gga),RMC_position_usable_records=sum(r["position_usable"] for r in rmc),
                RMC_unique_usable_position_epochs=sum(r["position_usable"] for r in timeline),
                RMC_status_counts=dict(collections.Counter(r["status"] for r in rmc)),
                RMC_backward_timestamp_steps=int(np.sum(np.diff(times)<0)),RMC_duplicate_epochs=sum(len(v)>1 for v in groups.values()),
                exact_GGA_joins=sum(r["GGA_metadata_associated"] for r in rmc),GGA_ambiguous_RMC_joins=sum(r["GGA_exact_candidate_count"]>1 for r in rmc),
                no_GGA_for_RMC=sum(r["GGA_exact_candidate_count"]==0 for r in rmc),
                RMC_GGA_coordinate_disagreements=sum(r["GGA_coordinate_comparison_available"] and not r["GGA_same_coordinate"] for r in rmc),
                RMC_GGA_coordinate_comparison_unavailable=sum(not r["GGA_coordinate_comparison_available"] for r in rmc),
                recording_years=sorted(years),issue_count=len(issues),all_RMC_GGA_retained=True,
                companion_fields_arrival_note="GGA can occur after RMC in the file; measurement-epoch collation is not a claim of immediate online availability")
    if years!={CFG["supported_recording_year"]}:raise ValueError("This version supports the selected 2019 TEX-CUP recordings only")
    return rmc,gga,timeline,issues,report,other


def gps_times_ns(raw):
    good=(np.isfinite(raw[:,:3]).all(axis=1)&(raw[:,0]==np.floor(raw[:,0]))&(raw[:,1]==np.floor(raw[:,1]))&
          (raw[:,0]>0)&(raw[:,0]<6000)&(raw[:,1]>=0)&(raw[:,1]<604800)&(raw[:,2]>=0)&(raw[:,2]<1))
    result=np.full(len(raw),-1,dtype=np.int64)
    if np.any(good):
        x=raw[good];gps=(GPS_EPOCH_SECONDS+x[:,0].astype(np.int64)*604800+x[:,1].astype(np.int64))*NS+np.rint(x[:,2]*NS).astype(np.int64)
        offset=np.zeros(len(gps),dtype=np.int64)
        for date,leap in LEAPS:
            midnight=int(dt.datetime.fromisoformat(date).replace(tzinfo=UTC).timestamp())
            offset=np.where(gps>=(midnight+leap)*NS,leap,offset)
        result[good]=gps-offset*NS
        lo=date_midnight_ns(2019,1,1);hi=date_midnight_ns(2020,1,1)
        if np.any((result[good]<lo)|(result[good]>=hi)):raise ValueError("IMU time conversion outside supported 2019 recording year")
    return result,good


def parse_imu(path):
    chunks=[];line_chunks=[];bad_chunks=[];chunk=[];source=[];malformed=[];issues=[];headers=[]
    total=blank=comments=0;fallback=0
    with path.open("rb") as f:
        for line_no,raw in enumerate(f,1):
            total=line_no;s,encoding=text_line(raw);fallback+=int(encoding!="UTF8")
            if not s.strip():blank+=1;continue
            if s.startswith("#"):comments+=1;headers.append(s);continue
            fields=s.split(",");bad=False
            if len(fields)==9:
                values=[number(v) for v in fields]
                try:[float(v) for v in fields]
                except ValueError:bad=True
            else:values=[float("nan")]*9;bad=True
            if bad:issues.append(dict(source_line=line_no,kind="IMU_MALFORMED_RECORD",detail=s))
            chunk.append(values);source.append(line_no);malformed.append(bad)
            if len(chunk)>=50000:
                chunks.append(np.asarray(chunk,dtype=np.float64));line_chunks.append(np.asarray(source,dtype=np.int64));bad_chunks.append(np.asarray(malformed,dtype=bool))
                chunk=[];source=[];malformed=[]
    if chunk:
        chunks.append(np.asarray(chunk,dtype=np.float64));line_chunks.append(np.asarray(source,dtype=np.int64));bad_chunks.append(np.asarray(malformed,dtype=bool))
    if not chunks:raise ValueError("No IMU data records")
    raw=np.concatenate(chunks);source=np.concatenate(line_chunks);bad=np.concatenate(bad_chunks)
    times,valid_time=gps_times_ns(raw);flags=np.zeros(len(raw),dtype=np.uint16)
    flags[~valid_time]|=IMU_FLAGS["INVALID_TIME"];flags[~np.isfinite(raw[:,3:]).all(axis=1)]|=IMU_FLAGS["NONFINITE_SENSOR_CHANNEL"]
    flags[bad]|=IMU_FLAGS["MALFORMED_RECORD"]
    ti=np.flatnonzero(valid_time);delta=np.diff(times[ti]);positive=delta[delta>0]
    median=int(np.median(positive)) if len(positive) else 0
    gap_limit=int(round(median*CFG["IMU_gap_factor_of_median_positive_dt"]))
    flags[ti[1:][delta==0]]|=IMU_FLAGS["DUPLICATE_PREVIOUS_TIME"]
    flags[ti[1:][delta<0]]|=IMU_FLAGS["BACKWARD_PREVIOUS_TIME"]
    flags[ti[1:][delta>gap_limit]]|=IMU_FLAGS["GAP_AFTER_PREVIOUS_TIME"]
    arrays=dict(raw_numeric_fields=raw,source_line=source,time_utc_ns=times,row_flags=flags)
    report=dict(source_lines=total,comment_lines=comments,blank_lines=blank,data_records=len(raw),encoding_fallback_lines=fallback,
                source_line_accounting_ok=total==comments+blank+len(raw),rows_retained=len(raw),
                flags={name:int(np.sum((flags&value)!=0)) for name,value in IMU_FLAGS.items()},
                median_positive_dt_ns=median,gap_limit_ns=gap_limit,observed_median_rate_hz=NS/median if median else None,
                sensor_channels_unchanged=True,time_conversion="GPS week + whole second + fraction -> UTC; documented 2019 offset 18 s",
                time_precision="Integer ns arithmetic; fractional seconds rounded to nearest ns after float64 parsing; source numeric fields retained",
                saturation_assessment="Not inferred without verified sensor full-scale configuration")
    return arrays,headers,issues,report


def interval_index(timeline,imu,imu_report):
    stamps=imu["time_utc_ns"];valid=np.flatnonzero(stamps>=0);t=stamps[valid]
    if not len(t) or np.any(np.diff(t)<0):raise ValueError("IMU acquisition order cannot support an unambiguous time index; inspect original timestamp reversals")
    nominal=imu_report["median_positive_dt_ns"];limit=imu_report["gap_limit_ns"]
    if nominal<=0:raise ValueError("Insufficient IMU timing support")
    bad=(imu["row_flags"]&(IMU_FLAGS["INVALID_TIME"]|IMU_FLAGS["NONFINITE_SENSOR_CHANNEL"]|IMU_FLAGS["MALFORMED_RECORD"]|IMU_FLAGS["DUPLICATE_PREVIOUS_TIME"]|IMU_FLAGS["BACKWARD_PREVIOUS_TIME"]))!=0
    bad_prefix=np.r_[0,np.cumsum(bad.astype(np.int64))]
    result=[]
    for i in range(1,len(timeline)):
        start,end=timeline[i-1]["time_utc_ns"],timeline[i]["time_utc_ns"]
        left=int(np.searchsorted(t,start,side="right"));right=int(np.searchsorted(t,end,side="right"));n=right-left
        support=left-1;have_left=support>=0;have_right=right>left
        support_row=int(valid[support]) if have_left else -1
        first_row=int(valid[left]) if n else -1;last_row=int(valid[right-1]) if n else -1
        start_age=start-int(t[support]) if have_left else None;end_age=end-int(t[right-1]) if have_right else None
        max_dt=int(np.diff(t[max(0,support):right]).max()) if right-max(0,support)>1 else None
        bad_count=int(bad_prefix[last_row+1]-bad_prefix[support_row]) if have_left and n else None
        expected=(end-start)/nominal
        complete=bool(have_left and have_right and start_age<=limit and end_age<=limit and max_dt is not None and max_dt<=limit and bad_count==0 and n>=CFG["IMU_min_interval_sample_fraction"]*expected)
        reasons=[]
        if not have_left:reasons.append("NO_LEFT_BOUNDARY_SUPPORT")
        if not have_right:reasons.append("NO_IMU_SAMPLES")
        if start_age is not None and start_age>limit:reasons.append("LEFT_BOUNDARY_TOO_FAR")
        if end_age is not None and end_age>limit:reasons.append("RIGHT_BOUNDARY_NOT_COVERED")
        if max_dt is not None and max_dt>limit:reasons.append("IMU_GAP")
        if bad_count:reasons.append("INVALID_IMU_RECORD")
        if n<CFG["IMU_min_interval_sample_fraction"]*expected:reasons.append("INSUFFICIENT_SAMPLE_COUNT")
        result.append(dict(interval_id=i-1,start_utc_ns=start,end_utc_ns=end,start_RMC_source_line=timeline[i-1]["RMC_source_line"],end_RMC_source_line=timeline[i]["RMC_source_line"],
                           duration_seconds=(end-start)/NS,GNSS_nominal_cadence=int(end-start<=CFG["GNSS_gap_seconds"]*NS),
                           GNSS_position_available_at_start=timeline[i-1]["position_usable"],GNSS_position_available_at_end=timeline[i]["position_usable"],
                           IMU_first_array_row=first_row,IMU_last_array_row_inclusive=last_row,IMU_sample_count=n,IMU_left_support_array_row=support_row,
                           IMU_first_source_line=int(imu["source_line"][first_row]) if n else -1,IMU_last_source_line=int(imu["source_line"][last_row]) if n else -1,
                           IMU_left_support_age_seconds=start_age/NS if start_age is not None else None,
                           IMU_end_age_seconds=end_age/NS if end_age is not None else None,IMU_max_dt_seconds=max_dt/NS if max_dt is not None else None,
                           IMU_bad_records_including_support=bad_count,IMU_coverage_complete=int(complete),IMU_coverage_reasons="|".join(reasons)))
    return result


def gnss_gaps(timeline):
    valid=[r for r in timeline if r["position_usable"]];rows=[];segment=0
    for i,r in enumerate(valid):
        if i:
            previous=valid[i-1];elapsed=r["time_utc_ns"]-previous["time_utc_ns"]
            if elapsed>CFG["GNSS_gap_seconds"]*NS:
                segment+=1;rows.append(dict(start_utc=previous["utc"],end_utc=r["utc"],elapsed_seconds=elapsed/NS,
                                            estimated_absent_1Hz_position_epochs=max(0,int(round(elapsed/NS))-1),
                                            start_RMC_source_line=previous["RMC_source_line"],end_RMC_source_line=r["RMC_source_line"]))
        r["position_continuity_segment_id"]=segment
    return rows


def imu_second_audit(imu):
    good=(imu["time_utc_ns"]>=0)&np.isfinite(imu["raw_numeric_fields"][:,3:]).all(axis=1)
    ids=np.flatnonzero(good);bins=imu["time_utc_ns"][ids]//NS
    sec,inv,count=np.unique(bins,return_inverse=True,return_counts=True);values=imu["raw_numeric_fields"][ids,3:]
    means=np.stack([np.bincount(inv,weights=values[:,k])/count for k in range(6)],axis=1)
    sd=np.stack([np.sqrt(np.maximum(0,np.bincount(inv,weights=values[:,k]**2)/count-means[:,k]**2)) for k in range(6)],axis=1)
    rows=[]
    for i in range(len(sec)):rows.append([int(sec[i])*NS,int(count[i])]+means[i].tolist()+sd[i].tolist())
    return rows


def save_observations(folder,rmc,gga,timeline,gnss_issues,gnss_report,imu,headers,imu_issues,imu_report,intervals,other):
    folder.mkdir(parents=True,exist_ok=True)
    write_csv(folder/"gnss_RMC_all.csv",list(rmc[0]),rmc)
    write_csv(folder/"gnss_GGA_all.csv",list(gga[0]) if gga else ["source_line"],gga)
    write_csv(folder/"gnss_other_NMEA_all.csv",["source_line","sentence_type","checksum_ok","preceding_RMC_time_context_ns","raw_sentence"],other)
    gaps=gnss_gaps(timeline)
    # Segment ids only apply to usable position epochs; missing means no valid position.
    for r in timeline:r.setdefault("position_continuity_segment_id",None)
    write_csv(folder/"gnss_epoch_index.csv",list(timeline[0]),timeline)
    write_csv(folder/"gnss_position_gaps.csv",["start_utc","end_utc","elapsed_seconds","estimated_absent_1Hz_position_epochs","start_RMC_source_line","end_RMC_source_line"],gaps)
    cols=list(intervals[0]) if intervals else ["interval_id"]
    write_csv(folder/"GNSS_IMU_interval_index.csv",cols,intervals)
    all_issues=[dict(source_stream="GNSS_NMEA",**x) for x in gnss_issues]+[dict(source_stream="LORD_IMU",**x) for x in imu_issues]
    write_csv(folder/"source_issues.csv",["source_stream","source_line","kind","detail"],all_issues)
    (folder/"IMU_original_header.txt").write_text("\n".join(headers)+"\n",encoding="utf-8")
    channels=["specific_force_x_mps2","specific_force_y_mps2","specific_force_z_mps2","gyro_x_radps","gyro_y_radps","gyro_z_radps"]
    write_csv(folder/"IMU_1second_DIAGNOSTIC_ONLY.csv",["second_start_utc_ns","finite_sample_count"]+["mean_"+k for k in channels]+["sd_"+k for k in channels],imu_second_audit(imu))
    times=imu["time_utc_ns"];ix=np.flatnonzero(times>=0);d=np.diff(times[ix]);anomaly=np.flatnonzero((d<=0)|(d>imu_report["gap_limit_ns"]))
    write_csv(folder/"IMU_timing_anomalies.csv",["previous_array_row","current_array_row","previous_source_line","current_source_line","dt_seconds"],
              ([int(ix[j]),int(ix[j+1]),int(imu["source_line"][ix[j]]),int(imu["source_line"][ix[j+1]]),float(d[j])/NS] for j in anomaly))
    preview=np.unique(np.r_[np.arange(min(20,len(times))),np.arange(max(0,len(times)-20),len(times)),np.linspace(0,len(times)-1,min(100,len(times)),dtype=int)])
    write_csv(folder/"IMU_native_preview.csv",["array_row","source_line","time_utc_ns","row_flags","GPS_week","GPS_whole_second","GPS_fraction"]+channels,
              ([int(i),int(imu["source_line"][i]),int(times[i]),int(imu["row_flags"][i])]+imu["raw_numeric_fields"][i].tolist() for i in preview))
    npz=folder/"IMU_native.npz"
    with npz.open("wb") as f:np.savez_compressed(f,**imu)
    with np.load(str(npz),allow_pickle=False) as back:
        roundtrip={k:bool(v.dtype==back[k].dtype and v.shape==back[k].shape and np.array_equal(v.view(np.uint8),back[k].view(np.uint8))) for k,v in imu.items()}
    if not all(roundtrip.values()):raise AssertionError("Standardized IMU roundtrip changed numeric data")
    report=dict(GNSS=gnss_report,IMU=imu_report,IMU_npz_roundtrip=roundtrip,
                IMU_npz_bytes=npz.stat().st_size,IMU_npz_sha256=file_hash(npz),
                GNSS_position_gap_count=len(gaps),maximum_GNSS_position_gap_seconds=max([x["elapsed_seconds"] for x in gaps] or [0]),
                interval_count=len(intervals),IMU_complete_intervals=sum(r["IMU_coverage_complete"] for r in intervals),
                GNSS_long_intervals=sum(not r["GNSS_nominal_cadence"] for r in intervals),
                incomplete_interval_reasons=dict(collections.Counter(reason for r in intervals for reason in r["IMU_coverage_reasons"].split("|") if reason)),
                IMU_native_rows_stored=len(times),resampled_or_filled_records=0,
                time_index_has_no_future_IMU=all(r["IMU_last_array_row_inclusive"]<0 or int(times[r["IMU_last_array_row_inclusive"]])<=r["end_utc_ns"] for r in intervals))
    write_json(folder/"observation_processing_summary.json",report)
    return report,{p.name:file_hash(p) for p in folder.iterdir() if p.is_file()}


def reference_header(names,width):
    if len(names)==width and len(set(names))==len(names):return names,False
    clean=[v for v in names if v.strip()]
    if len(clean)==width and len(set(clean))==len(clean):return clean,True
    raise ValueError("Reference header/data width cannot be reconciled without guessing")


def prepare_reference(path,folder,timeline):
    folder.mkdir(parents=True,exist_ok=True);comments=[];header=None;names=None;rows=[];issues=[];removed=False;fallback=0
    with path.open("rb") as f:
        for line_no,raw in enumerate(f,1):
            s,encoding=text_line(raw);fallback+=int(encoding!="UTF8")
            if not s.strip():continue
            if s.startswith("#"):
                comments.append(s)
                if s.startswith("#date\t"):header=s[1:].split("\t")
                continue
            if header is None:raise ValueError("Reference header missing")
            values=s.split("\t")
            if names is None:names,removed=reference_header(header,len(values))
            r=dict(source_line=line_no,time_utc_ns=-1,utc="",parse_ok=0,position_usable=0)
            for name in names:r["original_"+name]=""
            try:
                if len(values)!=len(names):raise ValueError("Reference data width mismatch")
                data=dict(zip(names,values));r.update({"original_"+k:v for k,v in data.items()})
                stamp=reference_stamp(data["date"],data["time"])
                r.update(time_utc_ns=stamp,utc=utc_iso(stamp),parse_ok=1)
                lat,lon=number(data.get("latitude")),number(data.get("longitude"))
                r["position_usable"]=int(math.isfinite(lat) and math.isfinite(lon) and abs(lat)<=90 and abs(lon)<=180)
            except (ValueError,KeyError,OverflowError) as e:issues.append(dict(source_line=line_no,kind="REFERENCE_PARSE",detail=str(e)+" | "+s))
            rows.append(r)
    if not rows:raise ValueError("No reference data rows")
    write_csv(folder/"reference_native_all_OFFLINE_ONLY.csv",list(rows[0]),rows)
    write_csv(folder/"reference_issues.csv",["source_line","kind","detail"],issues)
    (folder/"reference_original_comments.txt").write_text("\n".join(comments)+"\n",encoding="utf-8")
    valid=[r for r in rows if r["parse_ok"] and r["position_usable"]];times=np.array([r["time_utc_ns"] for r in valid],dtype=np.int64)
    if np.any(np.diff(times)<=0):raise ValueError("Reference order/duplicate ambiguity requires review; records were retained")
    brackets=[]
    for r in timeline:
        stamp=r["time_utc_ns"];j=int(np.searchsorted(times,stamp));exact=j<len(times) and int(times[j])==stamp
        ok=bool(exact or (j>0 and j<len(times) and int(times[j]-times[j-1])<=CFG["reference_max_bracket_seconds"]*NS))
        left=j if exact else j-1;right=j
        brackets.append(dict(GNSS_time_utc_ns=stamp,reference_match_available=int(ok),
                             left_reference_source_line=valid[left]["source_line"] if ok else -1,
                             right_reference_source_line=valid[right]["source_line"] if ok else -1,
                             exact_match=int(exact),bracket_seconds=0. if exact else (int(times[right]-times[left])/NS if ok else None)))
    write_csv(folder/"reference_brackets_for_GNSS_OFFLINE_ONLY.csv",list(brackets[0]) if brackets else ["GNSS_time_utc_ns"],brackets)
    result=dict(records_retained=len(rows),parse_errors=len(issues),usable_position_records=len(valid),
                original_header=header,normalized_header=names,empty_header_placeholder_removed=removed,
                original_userLabel_field_preserved=True,encoding_fallback_lines=fallback,
                time_scale="UTC_EXPLICIT_IN_HEADER" if any("(UTC)" in c for c in comments) else "UTC_DOCUMENTATION_ASSUMPTION_EXPLICITLY_RETAINED",
                time_scale_note="May12 export omits explicit UTC label; Part1 applies no fitted time correction",
                reference_origin="ATLANS-C IMU frame origin; no antenna/LORD lever-arm projection applied",
                attitude="Original export headings/roll/pitch retained; no convention conversion or attitude estimation in Part1",
                GNSS_epochs_with_bracket=sum(r["reference_match_available"] for r in brackets),
                reference_used_for_observations=False,interpolated_reference_values_created=False)
    write_json(folder/"reference_metadata.json",result)
    return result


def schema(out):
    write_json(out/"DATA_DICTIONARY.json",{
        "IMU_native.npz":{"reader":"numpy.load(path, allow_pickle=False)","index_base":0,
                          "raw_numeric_fields":"float64 N x 9: GPS week, whole second, fraction, original acc x/y/z m/s^2, gyro x/y/z rad/s",
                          "source_line":"Original 1-based physical source-file line; all data records retained",
                          "time_utc_ns":"int64 UTC ns; -1 missing/invalid",
                          "row_flags":{"dtype":"uint16; bitwise combination; 0 means no listed structural issue","bits":IMU_FLAGS},
                          "native_axes":"Unchanged LORD sensor axes","accelerometer":"Specific force including gravity contribution; no gravity removal"},
        "gnss_RMC_all.csv":{"rows":"Every RMC packet, including invalid/checksum-failed packets; raw_sentence retained",
                            "position_usable":"Checksum+parse+status A+finite coordinates; modes E/N excluded; not a guarantee of accuracy",
                            "speed_mps":"GNSS-derived knots *1852/3600; never independent wheel speed",
                            "course_deg":"Original GNSS course, preserved; course_usable is range/availability only",
                            "GGA_fields":"Exact timestamp companion metadata; ambiguous/missing association leaves values empty",
                            "ECEF":"Only with usable RMC coordinates and valid same-coordinate GGA ellipsoid height; no invented height"},
        "gnss_epoch_index.csv":"Checksum-valid parsed RMC measurement-time index; includes status V epochs; duplicates flagged; all packets still stored",
        "gnss_other_NMEA_all.csv":"All other NMEA packets preserved as raw sentences with type/checksum/source line. Preceding RMC time is context only, not a claimed packet measurement timestamp",
        "GNSS_IMU_interval_index.csv":{"selection":"IMU timestamps in (start,end]; separate predecessor <=start",
                                        "array_row_indices":"0-based, inclusive endpoints; -1 when unavailable",
                                        "IMU_coverage_complete":"Structural coverage, finite readings and continuity; not motion accuracy or an attack label",
                                        "GNSS_nominal_cadence":"Cadence flag only; long GNSS gaps retain their IMU support"},
        "IMU_1second_DIAGNOSTIC_ONLY.csv":"Summary for review, NOT a downsampled replacement for native IMU; not an input feature for Part2 by default",
        "reference_only":"Original postprocessed reference preserved separately; no reference-based observation correction or quality selection",
        "missing_csv":"Empty numeric value means unavailable, never zero; missing ids/timestamps use -1",
        "source_issues.csv":"Source stream plus original source-file line; source file hashes in input_inventory.csv",
        "geometry":{"nominal_vehicle_FRD_from_LORD":[[0,1,0],[-1,0,0],[0,0,1]],
                    "status":"Documentation only in Part1; not applied or precisely calibrated",
                    "CAD_dimensions":"Original drawing dimensions are inches; source drawing copied to provenance when present",
                    "antenna_association":"Nominal, not newly verified by Part1"}})


def reports(out,summary):
    lines=["# TEX-CUP preprocessing: Part 1","","Status: "+summary["run_status"],"",
           "This run only standardizes observations and builds measurement-time indices. No Part2, calibration, motion model, attack generation or methodology selection.","",
           "| Day | RMC retained | Usable position epochs | IMU retained | GNSS position gaps | Complete IMU intervals / all |",
           "|---|---:|---:|---:|---:|---:|"]
    for day,x in summary.get("days",{}).items():
        p=x.get("observations")
        if p:lines.append("| {} | {} | {} | {} | {} | {} / {} |".format(day,p["GNSS"]["RMC_records"],p["GNSS"]["RMC_unique_usable_position_epochs"],p["IMU_native_rows_stored"],p["GNSS_position_gap_count"],p["IMU_complete_intervals"],p["interval_count"]))
    lines += ["","## Interpretation","",
              "- Original urban GNSS errors and invalid packets are retained and flagged. Structural usability is not accuracy.",
              "- Native IMU values are preserved in float64. No smoothing, downsampling, synthetic gap fill or gravity removal.",
              "- IMU integration bounds list measurement timestamps only, including a separate past predecessor. No future IMU endpoint is used.",
              "- GGA fields are same-epoch packet metadata; original packet line numbers remain. Unrecorded packet arrival latency is not resolved.",
              "- Reference measurements are parsed only after observation artifacts are saved/hash-locked. They do not correct observations or define their quality masks.",
              "- May12 reference UTC interpretation remains an explicit documentation assumption. Mounting/antenna calibration is not newly solved.",
              "- A long GNSS position gap is a real condition to preserve, not a gap to fill with reference positions.",
              "- Full standardized IMU NPZ arrays stay in processed/. The default review ZIP omits NPZ arrays, and includes their hashes, schema, roundtrip checks, preview and per-second audit.",
              "- Part1 technical completion does not approve later stages; upload the review ZIP and wait for inspection."]
    if summary.get("error"):lines += ["","Error: "+summary["error"]]
    for day,x in summary.get("days",{}).items():
        if x.get("error"):lines.append("- "+day+": "+x["error"])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    urdu=["TEX-CUP — dataset preprocessing کا حصہ 1","","حیثیت: "+summary["run_status"],"",
          "اس حصے میں اصل readings محفوظ کرکے وقت، اکائیاں، معیار کے نشان اور GNSS/IMU کے زمانی تعلق کو منظم کیا گیا ہے۔",
          "کوئی bias calibration، gravity removal، motion model، مصنوعی حملہ یا نیا label نہیں بنایا گیا۔ حصہ 2 خود شروع نہیں ہوگا۔","",
          "processed میں مکمل معیاری observations ہیں۔ IMU_native.npz میں تمام اصل IMU data records محفوظ ہیں۔",
          "reference_only میں مرجعی ڈیٹا الگ ہے۔ اس سے اصل GNSS یا IMU readings درست نہیں کی گئیں۔",
          "نامعتبر records اور اصل شہری GNSS کی غلطیاں محفوظ ہیں؛ usable کا مطلب ساخت کے لحاظ سے دستیاب ہے، لازماً درست پوزیشن نہیں۔","",
          "default REVIEW.zip میں بڑی NPZ فائلیں شامل نہیں ہوتیں۔ ان کے hashes، اصل قدر محفوظ ہونے کے checks، نمونے اور ہر سیکنڈ کی پڑتال شامل ہیں۔",
          "مکمل processed IMU آپ کے test/outputs کے run فولڈر میں محفوظ رہے گی۔ اسے حذف نہ کریں۔",
          "مکمل NPZ سمیت ZIP کے لیے --full-review-zip چلایا جا سکتا ہے؛ عام جائزے کے لیے چھوٹی REVIEW.zip کافی ہے۔","",
          "PART1_COMPLETED_REQUIRES_REVIEW کا مطلب ہے کہ یہ run مکمل ہوا؛ اگلا حصہ شروع کرنے سے پہلے یہی ZIP جائزے کے لیے دیں۔"]
    (out/"START_HERE_URDU.txt").write_text("\n".join(urdu)+"\n",encoding="utf-8-sig")
    page="<!doctype html><html><meta charset='utf-8'><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>"+html.escape("\n".join(urdu))+"</pre><hr><pre>"+html.escape("\n".join(lines))+"</pre></html>"
    (out/"REPORT.html").write_text(page,encoding="utf-8")


def make_zip(out,target,full):
    omitted=[]
    for p in sorted(out.rglob("*.npz")):
        if not full:omitted.append(dict(file=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=file_hash(p)))
    write_json(out/"REVIEW_ZIP_CONTENTS.json",dict(full_IMU_included=bool(full),omitted_large_arrays=omitted,
                                               note="Omitted arrays remain on your computer; every smaller report/table is included"))
    entries=[]
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name!="artifact_manifest.csv":entries.append(dict(file=p.relative_to(out).as_posix(),bytes=p.stat().st_size,sha256=file_hash(p),included_in_review=int(full or p.suffix!=".npz")))
    write_csv(out/"artifact_manifest.csv",["file","bytes","sha256","included_in_review"],entries)
    with zipfile.ZipFile(str(target),"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file() and (full or p.suffix!=".npz"):z.write(str(p),(Path(out.name)/p.relative_to(out)).as_posix())
    with zipfile.ZipFile(str(target)) as z:
        bad=z.testzip()
        if bad:raise IOError("Review ZIP CRC failure: "+bad)
    return target.stat().st_size


def self_checks():
    checks={}
    expected=date_midnight_ns(2019,5,12)+tod_ns("173255.520000000")
    sample=np.array([[2053,63193,.52,0,0,-9.8,0,0,0]],dtype=float)
    converted,good=gps_times_ns(sample)
    checks["GPS_to_UTC_exact_2019_offset_18s"]=bool(good[0] and int(converted[0])==expected)
    checks["UTC_nanosecond_roundtrip"]=utc_iso(expected)=="2019-05-12T17:32:55.520000000Z"
    checks["knots_to_mps_exact_definition"]=abs(10*(1852./3600.)-5.144444444444445)<1e-12
    checks["latitude_degree_minutes"]=abs(coordinates("3017.19494","N")-30.28658233333333)<1e-10
    checks["west_longitude_sign"]=coordinates("09743.64993","W")<0
    checks["reject_bad_minutes"]=math.isnan(coordinates("3061","N"))
    known="$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A"
    checks["known_checksum"]=checksum(known)
    checks["corrupt_checksum_rejected"]=not checksum(known.replace("022.4","022.5"))
    checks["ECEF_equator_analytic"]=bool(np.allclose(ecef(0,0,0),[6378137,0,0],atol=1e-8))
    names,fixed=reference_header(["date","time","userLabel","","latitude"],4)
    checks["reference_empty_header_only"]=fixed and names==["date","time","userLabel","latitude"]
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);p=root/"nmea.txt"
        r1=make_sentence("GNRMC,235959.00,A,3017.000,N,09743.000,W,2.0,90.0,090519,,,A")
        g1=make_sentence("GNGGA,235959.00,3017.000,N,09743.000,W,1,12,1.0,170.0,M,-24.0,M,,")
        r2=make_sentence("GNRMC,000000.00,V,3017.000,N,09743.000,W,2.0,90.0,100519,,,N")
        p.write_text(r1+"\n"+g1+"\n"+r2+"\n",encoding="ascii")
        rr,gg,timeline,_,rep,_=parse_gnss(p)
        checks["invalid_GNSS_packet_retained"]=len(rr)==2 and rr[1]["position_usable"]==0
        checks["midnight_epoch_continuity"]=rr[1]["time_utc_ns"]-rr[0]["time_utc_ns"]==NS
        checks["GGA_ellipsoid_height_sum"]=rr[0]["ellipsoid_height_m"]==146.0
        checks["no_GGA_height_is_not_zero"]=not rr[1]["ecef_available"] and math.isnan(rr[1]["ellipsoid_height_m"])
        checks["same_epoch_GGA_line_traceable"]=rr[0]["GGA_source_line"]==2
        p.write_text(r1+"\n"+g1+"\n"+g1+"\n",encoding="ascii")
        duplicate,_,_,_,_,_=parse_gnss(p)
        checks["ambiguous_GGA_not_silently_chosen"]=duplicate[0]["GGA_exact_candidate_count"]==2 and math.isnan(duplicate[0]["ellipsoid_height_m"])
        # Five seconds of native data spanning a long GNSS gap; retain support.
        n=601;raw=np.tile(sample,(n,1));raw[:,1]=63193+np.arange(n)//100;raw[:,2]=(np.arange(n)%100)/100.
        stamps,_=gps_times_ns(raw);imu=dict(raw_numeric_fields=raw,source_line=np.arange(1,n+1,dtype=np.int64),time_utc_ns=stamps,row_flags=np.zeros(n,dtype=np.uint16))
        timeline=[dict(time_utc_ns=int(stamps[50]),RMC_source_line=1,position_usable=1),dict(time_utc_ns=int(stamps[550]),RMC_source_line=2,position_usable=1)]
        report=dict(median_positive_dt_ns=10000000,gap_limit_ns=15000000)
        intervals=interval_index(timeline,imu,report);x=intervals[0]
        checks["long_GNSS_gap_keeps_complete_IMU_support"]=x["GNSS_nominal_cadence"]==0 and x["IMU_coverage_complete"]==1
        checks["IMU_interval_strict_left_inclusive_right"]=x["IMU_first_array_row"]==51 and x["IMU_last_array_row_inclusive"]==550 and x["IMU_left_support_array_row"]==50
        checks["no_future_IMU_endpoints"]=int(stamps[x["IMU_last_array_row_inclusive"]])<=x["end_utc_ns"]
        broken={k:v.copy() for k,v in imu.items()};broken["row_flags"][100]|=IMU_FLAGS["NONFINITE_SENSOR_CHANNEL"]
        checks["bad_IMU_record_blocks_complete_interval"]=interval_index(timeline,broken,report)[0]["IMU_coverage_complete"]==0
        before={k:v.copy() for k,v in imu.items()};altered={k:v.copy() for k,v in imu.items()};altered["raw_numeric_fields"][580:,3:]+=100
        checks["future_sensor_values_cannot_change_past_index"]=interval_index(timeline,altered,report)==intervals
        checks["indexing_does_not_change_IMU_values"]=all(np.array_equal(imu[k],before[k]) for k in imu)
        path=root/"imu.log";path.write_text("# header\n2053,63193,0.52,1,2,3,4,5,6\nbad,row\n",encoding="ascii")
        parsed,_,_,rp=parse_imu(path)
        checks["malformed_IMU_record_retained"]=len(parsed["source_line"])==2 and int(parsed["row_flags"][1])&IMU_FLAGS["MALFORMED_RECORD"]!=0
        checks["IMU_line_accounting"]=rp["source_line_accounting_ok"] and parsed["source_line"].tolist()==[2,3]
        # Changing reference cannot affect Part1 observation parsing/indexing.
        ref=root/"ref.log";head="# time: Time of validity (UTC)\n#date\ttime\tuserLabel\t\tlatitude\tlongitude\n"
        ref.write_text(head+"2019/05/09\t23:59:59.0000\t\t30\t-97\n",encoding="ascii")
        first=prepare_reference(ref,root/"reference_a",[])
        ref.write_text(head+"2019/05/09\t23:59:59.0000\t\t80\t20\n",encoding="ascii")
        prepare_reference(ref,root/"reference_b",[])
        again,_,_,_,_,_=parse_gnss(p)
        checks["reference_values_do_not_enter_GNSS_processing"]=plain(again)==plain(duplicate)
        checks["empty_userLabel_data_retained"]=first["original_userLabel_field_preserved"] and first["empty_header_placeholder_removed"]
    return {k:bool(v) for k,v in checks.items()}


def main():
    global np
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root",default=None);parser.add_argument("--self-test-only",action="store_true")
    parser.add_argument("--full-review-zip",action="store_true");args=parser.parse_args()
    script=Path(__file__).resolve();test=script.parent
    run_id="TEXCUP_PREP_PART1_"+dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    out=test/"outputs"/run_id;out.mkdir(parents=True,exist_ok=False)
    target=test/(run_id+"_REVIEW.zip");logs=[];started=time.perf_counter();code=0
    summary=dict(run_id=run_id,version=VERSION,run_status="STARTED",scope=CFG,days={},part2_started=False,methodology_selected=False)
    def log(s):logs.append(s);print(s,flush=True)
    try:
        import numpy as numpy_module
        np=numpy_module
        checks=self_checks();write_json(out/"internal_checks.json",checks)
        if not all(checks.values()):raise AssertionError("Internal check failed: "+str([k for k,v in checks.items() if not v]))
        log("TEX-CUP preparation PART 1 ONLY: observations and time index")
        log("Internal checks passed: "+str(len(checks)))
        schema(out);write_json(out/"PREPARATION_SCOPE.json",CFG)
        if args.self_test_only:
            summary["run_status"]="SELF_CHECKS_COMPLETED_NO_DATA_PROCESSING";return 0
        root=discover_root(Path(args.data_root) if args.data_root else test.parent/"data")
        if root==out.resolve() or root in out.resolve().parents:raise ValueError("Output folder must stay outside raw data root")
        log("Dataset root: "+str(root));summary["input_identity"]=inventory(root,out)
        identity={x["file"]:x["sha256"] for x in summary["input_identity"]["files"] if x["sha256"]}
        for day in DAYS:
            log("Processing "+day+" ...");item={"status":"STARTED"};summary["days"][day]=item
            try:
                rmc,gga,timeline,gnss_issues,gnss_report,other=parse_gnss(root/day/"ublox/ublox.ubx")
                if gnss_report["RMC_backward_timestamp_steps"]:raise ValueError("Original RMC timestamp reversal needs review; no silent chronological repair")
                imu,headers,imu_issues,imu_report=parse_imu(root/day/"lord/lord_imu.log")
                log("  Preserved {} IMU data records and {} RMC packets".format(imu_report["rows_retained"],len(rmc)))
                intervals=interval_index(timeline,imu,imu_report)
                folder=out/"processed"/day
                item["observations"],locked=save_observations(folder,rmc,gga,timeline,gnss_issues,gnss_report,imu,headers,imu_issues,imu_report,intervals,other)
                item["observation_hashes_before_reference_read"]=locked
                # Deliberate boundary: reference data have not been read by any
                # observation parser, quality mask or index-building function.
                item["reference"]=prepare_reference(root/day/"atlans/ground_truth.log",out/"reference_only"/day,timeline)
                item["observations_unchanged_after_reference_processing"]=all(file_hash(folder/name)==h for name,h in locked.items())
                if not item["observations_unchanged_after_reference_processing"]:raise AssertionError("Reference preparation changed observations")
                item["status"]="PART1_PROCESSED_REQUIRES_REVIEW"
                write_json(out/"day_reports"/(day+".json"),item)
                log("  Completed: {} GNSS epochs, {} / {} intervals with complete IMU support".format(len(timeline),item["observations"]["IMU_complete_intervals"],len(intervals)))
                del rmc,gga,timeline,imu,intervals,gnss_issues,imu_issues,other
            except Exception as e:
                code=1;item.update(status="BLOCKED_REQUIRES_REVIEW",error=str(e))
                (out/(day+"_error.txt")).write_text(traceback.format_exc(),encoding="utf-8")
                write_json(out/"day_reports"/(day+".json"),item);log("  Blocked: "+str(e))
        after={rel:file_hash(root/rel) for rel in identity}
        summary["raw_input_hashes_unchanged"]=after==identity
        if after!=identity:raise AssertionError("A raw input hash changed during processing")
        summary["run_status"]="PART1_COMPLETED_REQUIRES_REVIEW" if code==0 else "PART1_PARTIAL_BLOCKED_REQUIRES_REVIEW"
    except Exception as e:
        code=2;summary.update(run_status="PART1_BLOCKED_REQUIRES_REVIEW",error=str(e));log("Blocked: "+str(e))
        (out/"error_traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        summary["elapsed_seconds"]=time.perf_counter()-started
        provenance=out/"provenance";provenance.mkdir(exist_ok=True);shutil.copyfile(str(script),str(provenance/script.name))
        write_json(out/"summary.json",summary)
        write_json(provenance/"runtime.json",dict(python=sys.version,numpy=getattr(np,"__version__",None),platform=platform.platform(),script_sha256=file_hash(script),network_requests=False))
        reports(out,summary)
        log("Run status: "+summary["run_status"]);log("Results folder: "+str(out));log("ZIP to upload: "+str(target))
        (out/"run_log.txt").write_text("\n".join(logs)+"\n",encoding="utf-8")
        size=make_zip(out,target,args.full_review_zip)
        print("ZIP verified: {:.2f} MB. Send this REVIEW ZIP for Part1 inspection.".format(size/1e6),flush=True)
        print("PART 2 NOT STARTED. Full native IMU stays in the results folder.",flush=True)
    return code


if __name__=="__main__":sys.exit(main())
