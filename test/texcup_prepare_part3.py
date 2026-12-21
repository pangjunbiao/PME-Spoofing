#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TEX-CUP preparation PART 3: versioned NORMAL-DATA foundation package.

Keep in <project>/test/ beside the ORIGINAL Part1 and Part2 Python files.
Run in PyCharm or PowerShell with the same NumPy environment.
Keep both original complete output folders, including their NPZ arrays.

Default inputs are the reviewed Part1 and Part2 runs listed below. Explicit
--part1-run / --part2-run select equivalent verified local runs for replay.

Creates a NEW package under <project>/data/processed/; does not overwrite raw
data, Part1, Part2 or an existing package. Review reports and a small ZIP stay
under test/. The default review ZIP includes ALL package files except large
NPZ arrays. --full-review-zip includes those arrays too.

No new calibration, reference-corrected inputs, attack generation, attack
labels, methodology implementation or automatic model training. The package
remains REQUIRES_REVIEW until its output ZIP has been inspected.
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
import shutil
import sys
import tempfile
import time
import traceback
import zipfile
from pathlib import Path

np=None
P=None
M=None
VERSION="1.0.0"
NS=1000000000
P1_RUN="TEXCUP_PREP_PART1_20261125T141653_365668Z"
P2_RUN="TEXCUP_PREP_PART2_20261125T195420_111764Z"
EXPECTED={"texcup_prepare_part1.py":"d741b612ec7ef8c7f87c00936bea384be8736455e51126cd05458c2013d166ee",
          "texcup_prepare_part2.py":"79eb027fa1d1f00a18a7f4ead8c6974c474c407a9edc5e1360deb93f7a222a71"}
DAY_MAP={"2019May09-rover":"day_2019_05_09","2019May12-rover":"day_2019_05_12"}
PART2_REVIEW={"decision":"APPROVE_PART2_STATED_LIMITED_PREPARATION_SCOPE",
              "reviewed_run":P2_RUN,"reviewed_ZIP_sha256":"e225bbe09826890edba413145bf7e94a1ee1c28209c5b864a2520318d77b5205",
              "files_read":36,"CSV_files":15,"CSV_data_rows":46545,"comparative_checks_passed":64,
              "native_rows":[500044,524709],"sensor_window_rows":[5920,6214],
              "review_limits":"Large native arrays omitted by declared review policy; save/load checks and independently reproduced numerical features support approval",
              "stationary_false_compatibility_cases":{"2019May09-rover":0,"2019May12-rover":2},
              "stationary_hard_updates":0,"not_a_97percent_statistical_guarantee":True}
POLICY={"version":VERSION,"purpose":"Versioned normal-data foundation for later research design",
        "May09_development_fit_fraction_numerator":7,"May09_development_fit_fraction_denominator":10,
        "default_boundary_guard_seconds":60.,"minimum_guard_for_current_features_seconds":10.,
        "roles":["DEVELOPMENT_FIT","DEVELOPMENT_VALIDATION","INSPECTED_CROSS_DAY_CHECK","BOUNDARY_GUARD"],
        "role_assignment":"One role per anchor using the union of ALL its horizons and both gyro variants",
        "guard_policy":"Time-only development view; all observations/features remain in package including guard windows",
        "shared_calibration":"Each recording's past trusted startup calibration is operational context, not a supervised training label",
        "split_status":"Provisional auditable development organization; neither day is an untouched blind test",
        "feature_context":"Current prepared horizons are 1/5/10 seconds. Longer future context/state requires revalidating temporal separation",
        "reference_use":"Separate evaluation_only directory; never used for role assignment, quality selection or input correction",
        "attack_annotations":"NOT PROVIDED; no is_attack=0 or synthetic attack labels are invented",
        "new_calibration":False,"methodology_selected":False,"model_training_started":False,
        "normal_data_package_approval":"REQUIRES_REVIEW"}


def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))


def verify_part2(run,part1):
    summary=json.loads((run/"summary.json").read_text(encoding="utf-8-sig"))
    if summary.get("run_status")!="PART2_PREPARED_REQUIRES_REVIEW":raise ValueError("A complete Part2 run is required")
    if summary.get("part1_run")!=part1.name:raise ValueError("Selected Part1 is not the source run named by Part2")
    if P.file_hash(run/"provenance/texcup_prepare_part2.py")!=EXPECTED["texcup_prepare_part2.py"]:raise ValueError("Part2 executed source differs from the reviewed source")
    locked={}
    for row in read_csv(run/"artifact_manifest.csv"):
        path=run/row["file"]
        if run.resolve() not in path.resolve().parents:raise ValueError("Part2 manifest path escapes its root")
        if not path.is_file() or P.file_hash(path)!=row["sha256"]:raise ValueError("Part2 artifact missing/changed: "+row["file"])
        locked[row["file"]]=row["sha256"]
    locked["artifact_manifest.csv"]=P.file_hash(run/"artifact_manifest.csv")
    if not summary.get("all_Part1_artifacts_unchanged"):raise ValueError("Part2 did not confirm immutable Part1 artifacts")
    return summary,locked


def copied_file(source,target):
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError("Refusing to overwrite a package file: "+str(target))
    shutil.copyfile(str(source),str(target));a=P.file_hash(source);b=P.file_hash(target)
    if a!=b:raise AssertionError("Byte-preserving copy failed: "+str(source))
    return dict(bytes=target.stat().st_size,sha256=b)


def copy_tree_files(source,target,registry,source_label):
    if not source.is_dir():raise FileNotFoundError("Required input folder missing: "+str(source))
    for path in sorted(source.rglob("*")):
        if path.is_file():
            if path.is_symlink():raise ValueError("Symlink artifact not supported")
            destination=target/path.relative_to(source)
            item=copied_file(path,destination);item.update(source_run=source_label,source_file=path.relative_to(source).as_posix())
            registry[destination]=item


def role_for_group(day,first,last,cut,guard_ns):
    if day=="2019May12-rover":return "INSPECTED_CROSS_DAY_CHECK"
    if last<cut-guard_ns:return "DEVELOPMENT_FIT"
    if first>=cut+guard_ns:return "DEVELOPMENT_VALIDATION"
    return "BOUNDARY_GUARD"


def development_index(day,rows,start_ns,end_ns,guard_seconds):
    guard_ns=int(round(guard_seconds*NS));span=int(end_ns)-int(start_ns)
    cut=int(start_ns)+span*POLICY["May09_development_fit_fraction_numerator"]//POLICY["May09_development_fit_fraction_denominator"]
    groups=collections.defaultdict(list)
    for i,row in enumerate(rows):groups[int(row["GNSS_epoch_ns"])].append((i,row))
    assigned={};envelopes=[]
    for epoch,items in sorted(groups.items()):
        first=min(int(r["window_start_ns"]) for _,r in items);last=max(int(r["window_end_ns"]) for _,r in items)
        if first<int(start_ns) or last>int(end_ns):raise ValueError("A feature window exceeds its declared native/calibration support")
        role=role_for_group(day,first,last,cut,guard_ns);assigned[epoch]=role
        envelopes.append(dict(day=DAY_MAP[day],source_day=day,anchor_group_id=DAY_MAP[day]+"_"+str(epoch),GNSS_epoch_ns=epoch,
                              minimum_window_start_ns=first,maximum_window_end_ns=last,role=role,feature_rows=len(items),
                              distinct_variants=len(set(r["variant"] for _,r in items)),
                              requested_durations_s="|".join(str(v) for v in sorted(set(float(r["requested_duration_s"]) for _,r in items)))))
    index=[]
    for i,row in enumerate(rows):
        epoch=int(row["GNSS_epoch_ns"])
        index.append(dict(day=DAY_MAP[day],source_day=day,source_feature_data_row=i,anchor_group_id=DAY_MAP[day]+"_"+str(epoch),
                          GNSS_epoch_ns=epoch,window_start_ns=int(row["window_start_ns"]),window_end_ns=int(row["window_end_ns"]),
                          requested_duration_s=float(row["requested_duration_s"]),variant=row["variant"],role=assigned[epoch],
                          GNSS_position_usable=int(row["GNSS_position_usable"]),shared_past_calibration_context=1))
    fit=[g for g in envelopes if g["role"]=="DEVELOPMENT_FIT"];val=[g for g in envelopes if g["role"]=="DEVELOPMENT_VALIDATION"]
    separation=True
    if fit and val:separation=max(g["maximum_window_end_ns"] for g in fit)<min(g["minimum_window_start_ns"] for g in val)
    if not separation:raise AssertionError("Development roles share temporal feature support")
    if day=="2019May09-rover" and (len(fit)<10 or len(val)<10):raise ValueError("Insufficient temporal development groups")
    meta=dict(day=DAY_MAP[day],native_end_ns=int(end_ns),calibration_available_ns=int(start_ns),
              provisional_cut_ns=cut if day=="2019May09-rover" else None,guard_seconds=guard_seconds,
              groups_by_role=dict(collections.Counter(g["role"] for g in envelopes)),
              feature_rows_by_role=dict(collections.Counter(r["role"] for r in index)),
              one_role_per_anchor=True,fit_validation_feature_support_disjoint=separation,
              use_of_reference_for_assignment=False,blind_test_claim=False)
    return index,envelopes,meta


def velocity_error(speed,course,east,north):
    if not math.isfinite(speed) or speed<0:return None
    if speed==0:ve=vn=0.
    elif math.isfinite(course) and 0<=course<360:
        angle=math.radians(course);ve=speed*math.sin(angle);vn=speed*math.cos(angle)
    else:return None
    de,dn=ve-east,vn-north
    return dict(GNSS_velocity_east_mps=ve,GNSS_velocity_north_mps=vn,
                initial_velocity_error_east_mps=de,initial_velocity_error_north_mps=dn,
                initial_horizontal_velocity_error_mps=math.hypot(de,dn))


def additional_offline_audit(part1,package,day):
    # This diagnostic reads reference ONLY after immutable input copies and
    # time-only development roles have been produced. It cannot select them.
    gnss=read_csv(part1/"processed"/day/"gnss_RMC_all.csv");ref=M.load_reference(part1/"reference_only"/day)
    folder=package/"evaluation_only"/DAY_MAP[day]/"additional_diagnostics";folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in gnss:
        stamp=int(r["time_utc_ns"]);truth=M.ref_at(ref,stamp) if stamp>=0 else None
        out=dict(source_RMC_line=int(r["source_line"]),time_ns=stamp,GNSS_position_usable=int(r["position_usable"]),
                 reference_match=int(truth is not None),velocity_comparison_available=0,
                 GNSS_reported_speed_mps=P.number(r["speed_mps"]),GNSS_reported_course_deg=P.number(r["course_deg"]),
                 reference_primary_speed_mps=None,reference_motion_group="UNKNOWN",absolute_scalar_speed_error_mps=None,
                 GNSS_velocity_east_mps=None,GNSS_velocity_north_mps=None,
                 initial_velocity_error_east_mps=None,initial_velocity_error_north_mps=None,initial_horizontal_velocity_error_mps=None,
                 initialization_only_1s_error_m=None,initialization_only_5s_error_m=None,initialization_only_10s_error_m=None)
        if truth is not None:
            lat,lon=M.lat_lon(truth["p"]);v=M.enu_ecef(lat,lon).T@truth["v"];speed=math.hypot(v[0],v[1])
            out["reference_primary_speed_mps"]=speed
            out["reference_motion_group"]="stationary" if speed<.5 else "slow" if speed<5 else "moving_5plus"
            if r["speed_usable"]=="1":out["absolute_scalar_speed_error_mps"]=abs(P.number(r["speed_mps"])-speed)
            if r["speed_usable"]=="1":
                result=velocity_error(P.number(r["speed_mps"]),P.number(r["course_deg"]),float(v[0]),float(v[1]))
                if result is not None:
                    out.update(result);out["velocity_comparison_available"]=1
                    for h in [1,5,10]:out["initialization_only_"+str(h)+"s_error_m"]=h*result["initial_horizontal_velocity_error_mps"]
        rows.append(out)
    P.write_csv(folder/"initial_velocity_effects_OFFLINE_ONLY.csv",list(rows[0]),rows)
    summary=[]
    for group in ["all","stationary","slow","moving_5plus"]:
        selected=[r for r in rows if group=="all" or r["reference_motion_group"]==group]
        for metric in ["absolute_scalar_speed_error_mps","initial_horizontal_velocity_error_mps","initialization_only_5s_error_m"]:
            values=[r[metric] for r in selected if r[metric] is not None]
            summary.append(dict(group=group,metric=metric,**P.stats(values)))
    P.write_csv(folder/"initial_velocity_summary_OFFLINE_ONLY.csv",["group","metric","n","median","p95","max"],summary)
    metadata=dict(source_RMC_rows=len(rows),velocity_comparisons=sum(r["velocity_comparison_available"] for r in rows),
                  reference_origin="Nominal primary GNSS antenna, with offline CAD/lever-arm velocity projection from Part2",
                  initialization_effect="Algebraic |initial horizontal velocity error| * duration. Not a full motion prediction, corrected feature or experimental attack outcome.",
                  scalar_vs_vector="Signed speed errors can cancel. Absolute speed error and East/North velocity-vector error are reported separately.",
                  reference_motion_groups="Offline diagnostic groups only; never split membership, input quality masks or observation-selection rules",
                  data_altered=False,formal_confidence_bound=False)
    P.write_json(folder/"diagnostic_scope.json",metadata)
    return dict(metadata=metadata,summary=summary)


def data_card(package,source1,source2,splits,diagnostics,guard):
    card=dict(dataset_name="TEXCUP_NORMAL_FOUNDATION",package_version=VERSION,status="PREPARED_REQUIRES_REVIEW",
              source_days=list(DAY_MAP),day_directory_mapping=DAY_MAP,part1_run=source1.name,part2_run=source2.name,
              contents="All reviewed standardized observations and all prepared feature variants, byte-preserved; separate reference/audits and temporal development views",
              observation_changes_in_Part3=0,feature_value_changes_in_Part3=0,reference_based_input_corrections=0,
              attack_labels="NOT_PROVIDED",normal_recording_assumption="Based on TEX-CUP collection context; no adversarial event truth is supplied",
              record_discarding="None. Boundary-guard roles affect a development view, never delete observations/features",
              development_role_policy=POLICY,guard_seconds=guard,split_details=splits,
              trust_prefix="Past per-recording startup calibration, explicitly shared operational context; no future reference calibration",
              input_directories=["observations","derived_features"],reference_directory="evaluation_only",
              remaining_limits=["Pure gyro bias, time-varying bias, full accelerometer bias/scale and absolute heading are not identified",
                                "Nominal CAD axes/antenna association and reference interpolation remain approximate",
                                "Specific-force integrals retain gravity; they are not vehicle velocity/displacement",
                                "Stationary-compatible flags are uncertain and must not be treated as stop truth",
                                "May12 reference omits an explicit UTC label; the documented interpretation is retained without fitted time shift",
                                "Both days have been inspected during development; no untouched external test is claimed",
                                "Only about 2.85 hours of normal recordings; extremely rare false-alarm claims need more independent evidence",
                                "No supplied real spoofing labels, independent wheel velocity or camera inputs in this selected subset",
                                "No formal 95% physical-motion bound or later-method superiority is established by preprocessing"],
              methodology_selected=False,training_or_experiments_run=False,approved_for_methodology_training=False)
    P.write_json(package/"DATASET_CARD.json",card)
    P.write_json(package/"INPUT_ACCESS_POLICY.json",dict(default_inputs=["observations/*","derived_features/*"],
                 interpretation_metadata=["metadata/part1_DATA_DICTIONARY.json","metadata/part1_PREPARATION_SCOPE.json",
                                          "metadata/part1_input_inventory.csv","metadata/part2_FEATURE_DICTIONARY.json",
                                          "metadata/part2_frozen_part2_config.json","metadata/development_policy.json","indices/*"],
                 metadata_is_not_automatically_a_training_column=True,offline_only=["evaluation_only/*"],
                 forbidden_automatic_input_glob="Do not recursively concatenate the entire package as model inputs",
                 source_of_truth="Part1 observations are the measured inputs. Part2 features are documented derivatives, not extra independent sensors",
                 stop_label_policy="stationary-compatible is a feature assumption, never stop ground truth",
                 split_context_limit="Changing feature history/state beyond the prepared temporal support requires rechecking development-role separation",
                 attack_annotation_status="No attack label column is created"))
    lines=["TEX-CUP: normal-data package — حصہ 3","",
           "یہ observations اور جانچے ہوئے features کا منظم normal-data پیکج ہے۔ اس کی حیثیت ابھی PREPARED_REQUIRES_REVIEW ہے۔","",
           "observations میں حصہ 1 کی readings اور معیار کے نشان بعینہٖ محفوظ ہیں۔ derived_features میں حصہ 2 کے دونوں متبادل بعینہٖ محفوظ ہیں۔",
           "evaluation_only میں مرجعی معلومات اور ان سے نکالے گئے errors الگ ہیں۔ انہیں خاموشی سے model input میں شامل نہ کریں۔","",
           "9 مئی کے وقت کو ابتدائی 70% development fit اور آخری 30% development validation کی عارضی ترتیب دی گئی ہے۔",
           "سرحد کے دونوں طرف {} seconds کا guard ہے۔ ایک anchor کے تمام دورانیے اور دونوں متبادل ایک ہی گروہ میں ہیں۔".format(guard),
           "12 مئی کا نام INSPECTED_CROSS_DAY_CHECK ہے؛ اسے untouched یا blind test نہیں کہا گیا۔",
           "Guard میں آنے والی readings یا features حذف نہیں ہوئے؛ صرف development view میں ان کی حیثیت الگ ہے۔",
           "موجودہ تیار features 1، 5 اور 10 seconds کے ہیں۔ نئی methodology کی history/state مختلف ہو تو زمانی تقسیم دوبارہ جانچنی ہوگی۔","",
           "gyro mean گھٹانے سے تمام sensor bias ختم نہیں ہوتے۔ force کے integrals میں gravity موجود ہے؛ انہیں گاڑی کی یقینی رفتار یا مسافت نہ سمجھیں۔",
           "stationary-compatible کو یقینی stop label نہ بنائیں۔ پیکج میں اصل شہری GNSS غلطیاں موجود ہیں؛ مرجع سے ان کی صفائی نہیں کی گئی۔","",
           "initial_velocity_effects_OFFLINE_ONLY.csv میں سمت سمیت ابتدائی GNSS velocity-vector کی غلطی الگ دکھائی گئی ہے۔",
           "اس غلطی کو وقت سے ضرب دینا صرف تشخیصی حساب ہے؛ یہ مکمل navigation، اصل حملہ یا بہتر detection result نہیں۔","",
           "حقیقی spoofing labels ان recordings میں فراہم نہیں کیے گئے۔ اس run میں کوئی حملہ، مصنوعی label، نئی methodology یا training نہیں چلائی گئی۔",
           "پہلے حصہ 3 کی REVIEW.zip کا جائزہ مکمل ہوگا، پھر اگلے تحقیقی فیصلے ہوں گے۔"]
    (package/"START_HERE_URDU.txt").write_text("\n".join(lines)+"\n",encoding="utf-8-sig")
    return card


def package_manifest(package,registry):
    rows=[]
    for p in sorted(package.rglob("*")):
        if not p.is_file() or p.name=="PACKAGE_MANIFEST.csv":continue
        rel=p.relative_to(package).as_posix();source=registry.get(p,{})
        category="OFFLINE_ONLY" if rel.startswith("evaluation_only/") else "OBSERVATION" if rel.startswith("observations/") else "DERIVED_INPUT" if rel.startswith("derived_features/") else "METADATA_OR_PROVENANCE"
        rows.append(dict(file=rel,bytes=p.stat().st_size,sha256=P.file_hash(p),category=category,
                         copied_from_run=source.get("source_run",""),source_file=source.get("source_file",""),
                         byte_preserving_copy=int(bool(source)),large_NPZ=int(p.suffix==".npz")))
    P.write_csv(package/"PACKAGE_MANIFEST.csv",list(rows[0]),rows)
    return rows


def validate_package(package,source1,source2,registry,all_index,groups):
    checks={"all_copied_inputs_bitwise_preserved":all(P.file_hash(p)==r["sha256"] for p,r in registry.items()),
            "no_reference_directory_inside_input_roots":not any("reference_only" in p.parts or "evaluation_only" in p.parts for folder in [package/"observations",package/"derived_features"] for p in folder.rglob("*")),
            "all_variants_of_anchor_share_role":True,"window_calibration_and_endpoint_chronology":True,
            "chronological_fit_validation_support_disjoint":True,"feature_rows_not_discarded":True,
            "no_reference_used_for_split_assignment":True}
    for day,newday in DAY_MAP.items():
        a=read_csv(source2/day/"features/trailing_sensor_window_features.csv");b=read_csv(package/"derived_features"/newday/"trailing_sensor_window_features.csv")
        checks[newday+"_all_feature_rows_retained"]=a==b
        index=[r for r in all_index if r["source_day"]==day]
        checks["feature_rows_not_discarded"] &= len(index)==len(a) and sorted(r["source_feature_data_row"] for r in index)==list(range(len(a)))
        assignments=collections.defaultdict(set)
        for r in index:assignments[r["anchor_group_id"]].add(r["role"])
        checks["all_variants_of_anchor_share_role"] &= all(len(v)==1 for v in assignments.values())
        checks["window_calibration_and_endpoint_chronology"] &= all(int(r["calibration_available_ns"])<=int(r["window_start_ns"]) and int(r["window_end_ns"])<=int(r["GNSS_epoch_ns"]) for r in a)
        fit=[g for g in groups if g["source_day"]==day and g["role"]=="DEVELOPMENT_FIT"]
        val=[g for g in groups if g["source_day"]==day and g["role"]=="DEVELOPMENT_VALIDATION"]
        if fit and val:checks["chronological_fit_validation_support_disjoint"] &= max(g["maximum_window_end_ns"] for g in fit)<min(g["minimum_window_start_ns"] for g in val)
        with np.load(str(package/"observations"/newday/"IMU_native.npz"),allow_pickle=False) as z:
            native_count=len(z["time_utc_ns"]);native_source=z["source_line"].copy();native_times=z["time_utc_ns"].copy()
        with np.load(str(package/"derived_features"/newday/"native_derived_features.npz"),allow_pickle=False) as z:
            checks[newday+"_native_rows_and_source_ids_match"]=len(z["time_utc_ns"])==native_count and np.array_equal(z["time_utc_ns"],native_times) and np.array_equal(z["source_line"],native_source)
        checks[newday+"_RMC_records_preserved"]=(source1/"processed"/day/"gnss_RMC_all.csv").read_bytes()==(package/"observations"/newday/"gnss_RMC_all.csv").read_bytes()
    for path in package.rglob("*.csv"):
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader=csv.reader(f);header=next(reader);checks["CSV_shape_"+path.relative_to(package).as_posix()]=all(len(row)==len(header) for row in reader)
    return {k:bool(v) for k,v in checks.items()}


def internal_checks():
    checks={"reviewed_Part2_known_value_checks":all(M.tests().values())}
    rows=[]
    for end in list(range(200,351,5))+[720,730,740]+list(range(800,901,5)):
        for h in [1,5,10]:
            for variant in ["raw_gyro","startup_centered_gyro"]:
                rows.append(dict(GNSS_epoch_ns=str(end*NS),window_start_ns=str((end-h)*NS),window_end_ns=str(end*NS),requested_duration_s=str(h),variant=variant,GNSS_position_usable="1"))
    # Synthetic roles, independent of any outcome values or reference data.
    index,groups,meta=development_index("2019May09-rover",rows,100*NS,1000*NS,10.)
    assignments=collections.defaultdict(set)
    for r in index:assignments[r["anchor_group_id"]].add(r["role"])
    checks["anchor_variants_and_horizons_group_together"]=all(len(v)==1 for v in assignments.values())
    checks["all_index_rows_retained"]=len(index)==len(rows)
    checks["support_disjoint_between_roles"]=meta["fit_validation_feature_support_disjoint"]
    changed=[dict(r,GNSS_position_usable="0") for r in rows]
    other,_,_=development_index("2019May09-rover",changed,100*NS,1000*NS,10.)
    checks["GNSS_quality_does_not_change_time_split"]=[r["role"] for r in index]==[r["role"] for r in other]
    checks["cross_day_is_explicitly_inspected_not_blind"]=role_for_group("2019May12-rover",1,2,0,0)=="INSPECTED_CROSS_DAY_CHECK"
    q=velocity_error(10.,90.,10.,0.)
    checks["east_velocity_analytic"]=q is not None and q["initial_horizontal_velocity_error_mps"]<1e-12
    q=velocity_error(10.,0.,10.,0.)
    checks["same_speed_wrong_course_is_detected_offline"]=abs(q["initial_horizontal_velocity_error_mps"]-math.sqrt(200))<1e-12
    checks["missing_nonzero_course_never_filled_with_zero"]=velocity_error(1.,float("nan"),0.,0.) is None
    checks["exact_zero_speed_does_not_require_course"]=velocity_error(0.,float("nan"),0.,0.)["initial_horizontal_velocity_error_mps"]==0
    return {k:bool(v) for k,v in checks.items()}


def report(out,s,card=None):
    lines=["# TEX-CUP preparation Part3","","Status: "+s["run_status"],"",
           "Parts1/2 passed their stated data-preparation scopes. Part3 byte-preserves observations/features and organizes a versioned normal-data foundation. It creates no attack labels or scientific method.","",
           "Dataset folder: "+str(s.get("dataset_folder","not finalized")),"",
           "## Temporal development organization","",
           "May09 uses a provisional time-only 70/30 development fit/validation view with an explicit boundary guard. May12 is INSPECTED_CROSS_DAY_CHECK. Both days have already been examined; neither is a blind external test.",
           "All windows sharing an anchor use the same role, using the union of their temporal support. Guard windows remain in the package. Startup calibration is shared past operational context, explicitly documented.","",
           "## Initial velocity diagnostic","",
           "Absolute scalar speed error and full horizontal velocity-vector error are reported separately. The latter includes GNSS course errors. Multiplying initial velocity error by 1/5/10 seconds is only an algebraic diagnostic, not a complete trajectory or attack result.","",
           "## Limits retained","",
           "Unknown complete sensor biases/scale, nominal mounting/antenna association, gravity-bearing specific-force integrals, ambiguous stationary flags and reference uncertainty remain explicit. No reference-based cleaning or result-driven case removal is performed.",
           "No real spoofing labels are supplied. No future methodology or baseline superiority is established by dataset packaging."]
    for day,meta in s.get("splits",{}).items():lines.append("- {} anchor groups: {}".format(day,meta["groups_by_role"]))
    if s.get("error"):lines += ["","Error: "+s["error"]]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    urdu=["TEX-CUP: dataset کی تیاری کا حصہ 3","","حیثیت: "+s["run_status"],"",
          "حصہ 1 اور حصہ 2 اپنے مقررہ preprocessing دائرے میں منظور ہیں۔",
          "اس run میں observations اور features بعینہٖ نقل، مرجعی معلومات الگ اور زمانی development index بنایا گیا ہے۔",
          "ڈیٹا کا فولڈر: "+str(s.get("dataset_folder","ابھی مکمل نہیں ہوا")),"",
          "9 مئی کے fit/validation گروہوں کے درمیان guard ہے۔ 12 مئی پہلے سے دیکھا ہوا cross-day check ہے؛ blind test نہیں۔",
          "اصل شہری GNSS غلطیاں یا مشکل cases حذف نہیں کیے گئے۔ کسی مرجعی قدر سے عملی inputs درست نہیں کیے گئے۔",
          "مکمل native NPZ فائلیں data/processed کے نئے فولڈر میں محفوظ ہیں؛ چھوٹی review ZIP میں تمام دوسری فائلیں، فہرستیں، جانچیں اور hashes شامل ہیں۔",
          "اس run میں نئی methodology، training، attack generation یا حملوں کے labels نہیں بنائے گئے۔",
          "حصہ 3 کی ZIP کا جائزہ مکمل ہونے کے بعد آئندہ تحقیق کے فیصلے ہوں گے۔"]
    (out/"START_HERE_URDU.txt").write_text("\n".join(urdu)+"\n",encoding="utf-8-sig")
    (out/"REPORT.html").write_text("<!doctype html><html><meta charset='utf-8'><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>"+html.escape("\n".join(urdu))+"</pre><hr><pre>"+html.escape("\n".join(lines))+"</pre></html>",encoding="utf-8")


def review_zip(out,package,target,full):
    entries=[];omitted=[]
    sources=[(p,Path(out.name)/p.relative_to(out)) for p in sorted(out.rglob("*")) if p.is_file() and "build_staging" not in p.parts]
    if package is not None and package.is_dir():sources += [(p,Path(out.name)/"dataset_preview"/p.relative_to(package)) for p in sorted(package.rglob("*")) if p.is_file()]
    for p,name in sources:
        if p.suffix==".npz" and not full:omitted.append(dict(file=name.as_posix(),bytes=p.stat().st_size,sha256=P.file_hash(p)))
    P.write_json(out/"REVIEW_ZIP_CONTENTS.json",dict(full_native_arrays_included=bool(full),omitted_large_arrays=omitted,
                 note="All non-NPZ dataset files are included under dataset_preview. Full arrays remain in the dataset folder on your computer."))
    sources=[(p,n) for p,n in sources if p.name not in ("review_manifest.csv","REVIEW_ZIP_CONTENTS.json")]
    sources.append((out/"REVIEW_ZIP_CONTENTS.json",Path(out.name)/"REVIEW_ZIP_CONTENTS.json"))
    for p,name in sources:entries.append(dict(file=name.as_posix(),bytes=p.stat().st_size,sha256=P.file_hash(p),included_in_review=int(full or p.suffix!=".npz")))
    P.write_csv(out/"review_manifest.csv",["file","bytes","sha256","included_in_review"],entries)
    sources.append((out/"review_manifest.csv",Path(out.name)/"review_manifest.csv"))
    with zipfile.ZipFile(str(target),"w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p,name in sources:
            if full or p.suffix!=".npz":z.write(str(p),name.as_posix())
    with zipfile.ZipFile(str(target)) as z:
        if z.testzip():raise IOError("Part3 review ZIP CRC failed")
    return target.stat().st_size


def main():
    global np,P,M
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part1-run",default=None);parser.add_argument("--part2-run",default=None)
    parser.add_argument("--guard-seconds",type=float,default=POLICY["default_boundary_guard_seconds"])
    parser.add_argument("--self-test-only",action="store_true");parser.add_argument("--full-review-zip",action="store_true");args=parser.parse_args()
    script=Path(__file__).resolve();test=script.parent;project=test.parent
    stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_id="TEXCUP_PREP_PART3_"+stamp;out=test/"outputs"/run_id;out.mkdir(parents=True,exist_ok=False)
    target=test/(run_id+"_REVIEW.zip");staging=out/"build_staging"
    destination=project/"data/processed"/("TEXCUP_NORMAL_FOUNDATION_V1_"+stamp)
    s=dict(run_id=run_id,version=VERSION,run_status="STARTED",policy=POLICY,part2_review=PART2_REVIEW,splits={},
           methodology_selected=False,model_training_started=False,dataset_finalized=False)
    started=time.perf_counter();logs=[];code=0;package=None
    def log(v):logs.append(v);print(v,flush=True)
    def fallback_json(path,x):path.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str),encoding="utf-8")
    try:
        import numpy as numpy_module
        np=numpy_module;loaded={}
        for name,digest in EXPECTED.items():
            p=test/name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError("Keep the reviewed original helper beside this file: "+name)
            spec=importlib.util.spec_from_file_location(name[:-3]+"_part3_helper",str(p));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);mod.np=np;loaded[name]=mod
        P=loaded["texcup_prepare_part1.py"];M=loaded["texcup_prepare_part2.py"];M.P=P
        # Small synthetic tests do not require real input runs.
        checks=internal_checks();P.write_json(out/"internal_checks.json",checks)
        if not all(checks.values()):raise AssertionError("Internal checks failed: "+str([k for k,v in checks.items() if not v]))
        if not math.isfinite(args.guard_seconds) or args.guard_seconds<POLICY["minimum_guard_for_current_features_seconds"]:raise ValueError("Guard must be finite and >=10 seconds for current prepared horizons")
        if args.self_test_only:s["run_status"]="SELF_CHECKS_COMPLETED_NO_PACKAGING";return 0
        source1=Path(args.part1_run).expanduser().resolve() if args.part1_run else test/"outputs"/P1_RUN
        source2=Path(args.part2_run).expanduser().resolve() if args.part2_run else test/"outputs"/P2_RUN
        log("TEX-CUP preparation PART 3: normal-data packaging and checks")
        summary1,lock1=M.verify_part1(source1);summary2,lock2=verify_part2(source2,source1)
        s.update(part1_run=source1.name,part2_run=source2.name,guard_seconds=args.guard_seconds)
        if destination.exists():raise FileExistsError("Refusing to overwrite an existing dataset package")
        staging.mkdir(exist_ok=False);package=staging;registry={};all_index=[];all_groups=[];diagnostics={}
        P.write_json(staging/"evaluation_only/reviews/PART2_REVIEW_DECISION.json",PART2_REVIEW)
        P.write_json(staging/"metadata/development_policy.json",dict(policy=POLICY,selected_guard_seconds=args.guard_seconds))
        for day,newday in DAY_MAP.items():
            log("Copying verified inputs for "+day+" ...")
            copy_tree_files(source1/"processed"/day,staging/"observations"/newday,registry,source1.name)
            copy_tree_files(source2/day/"features",staging/"derived_features"/newday,registry,source2.name)
            copy_tree_files(source1/"reference_only"/day,staging/"evaluation_only"/newday/"reference",registry,source1.name)
            copy_tree_files(source2/day/"evaluation_ONLY",staging/"evaluation_only"/newday/"part2_diagnostics",registry,source2.name)
            rows=read_csv(source2/day/"features/trailing_sensor_window_features.csv")
            cal=json.loads((source2/day/"features/limited_calibration.json").read_text(encoding="utf-8-sig"))
            with np.load(str(source1/"processed"/day/"IMU_native.npz"),allow_pickle=False) as z:end_ns=int(z["time_utc_ns"][-1])
            index,groups,meta=development_index(day,rows,int(cal["available_time_ns"]),end_ns,args.guard_seconds)
            all_index.extend(index);all_groups.extend(groups);s["splits"][day]=meta
        P.write_csv(staging/"indices/window_development_roles.csv",list(all_index[0]),all_index)
        P.write_csv(staging/"indices/anchor_groups.csv",list(all_groups[0]),all_groups)
        P.write_json(staging/"indices/development_role_metadata.json",s["splits"])
        input_locks={p:P.file_hash(p) for folder in [staging/"observations",staging/"derived_features",staging/"indices"] for p in folder.rglob("*") if p.is_file()}
        for day in DAY_MAP:
            log("Offline-only velocity/uncertainty profile for "+day+" ...")
            diagnostics[day]=additional_offline_audit(source1,staging,day)
        s["inputs_and_role_assignments_unchanged_after_reference_diagnostics"]=all(P.file_hash(p)==h for p,h in input_locks.items())
        if not s["inputs_and_role_assignments_unchanged_after_reference_diagnostics"]:raise AssertionError("Offline reference diagnostics changed input files or roles")
        for source,names in [(source1,["summary.json","DATA_DICTIONARY.json","PREPARATION_SCOPE.json","input_inventory.csv"]),
                             (source2,["summary.json","FEATURE_DICTIONARY.json","frozen_part2_config.json"])]:
            for name in names:
                if (source/name).is_file():
                    target_folder=staging/"evaluation_only/source_summaries" if name=="summary.json" else staging/"metadata"
                    copied_file(source/name,target_folder/(("part1_" if source==source1 else "part2_")+name))
        for path in [script]+[test/name for name in EXPECTED]:copied_file(path,staging/"provenance"/path.name)
        card=data_card(staging,source1,source2,s["splits"],diagnostics,args.guard_seconds)
        validations=validate_package(staging,source1,source2,registry,all_index,all_groups)
        P.write_json(staging/"metadata/PACKAGE_CHECKS.json",validations);s["package_checks"]=validations
        if not all(validations.values()):raise AssertionError("Package verification failed: "+str([k for k,v in validations.items() if not v]))
        s["all_Part1_inputs_unchanged"]=all(P.file_hash(source1/r)==h for r,h in lock1.items())
        s["all_Part2_inputs_unchanged"]=all(P.file_hash(source2/r)==h for r,h in lock2.items())
        if not s["all_Part1_inputs_unchanged"] or not s["all_Part2_inputs_unchanged"]:raise AssertionError("A reviewed source artifact changed")
        manifest=package_manifest(staging,registry)
        s.update(package_files=len(manifest)+1,package_bytes=sum(r["bytes"] for r in manifest)+(staging/"PACKAGE_MANIFEST.csv").stat().st_size,
                 feature_rows_retained=len(all_index),anchor_groups=len(all_groups),diagnostic_profiles=diagnostics)
        destination.parent.mkdir(parents=True,exist_ok=True);staging.rename(destination);package=destination
        s.update(dataset_folder=str(destination),dataset_finalized=True,run_status="PART3_PACKAGED_REQUIRES_REVIEW")
        P.write_json(out/"DATASET_LOCATION.json",dict(dataset_folder=str(destination),dataset_card=str(destination/"DATASET_CARD.json"),requires_review=True))
        log("Dataset folder: "+str(destination))
    except Exception as e:
        code=2;s.update(run_status="PART3_BLOCKED_REQUIRES_REVIEW",error=str(e));log("Blocked: "+str(e));(out/"error_traceback.txt").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        s["elapsed_seconds"]=time.perf_counter()-started;prov=out/"provenance";prov.mkdir(exist_ok=True)
        for path in [script]+[test/n for n in EXPECTED]:
            if path.is_file():shutil.copyfile(str(path),str(prov/path.name))
        if P:P.write_json(out/"summary.json",s)
        else:fallback_json(out/"summary.json",s)
        report(out,s);log("Run status: "+s["run_status"]);log("Results folder: "+str(out));log("ZIP to upload: "+str(target))
        (out/"run_log.txt").write_text("\n".join(logs)+"\n",encoding="utf-8")
        if P:size=review_zip(out,package,target,args.full_review_zip)
        else:
            with zipfile.ZipFile(str(target),"w",zipfile.ZIP_DEFLATED) as z:
                for path in out.rglob("*"):
                    if path.is_file():z.write(str(path),(Path(out.name)/path.relative_to(out)).as_posix())
            size=target.stat().st_size
        print("ZIP saved: {:.2f} MB. Send this REVIEW ZIP. No methodology or training was started.".format(size/1e6),flush=True)
    return code


if __name__=="__main__":sys.exit(main())
