
import csv
import hashlib
import json
import logging
import math
import sys
import traceback
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import matplotlib
matplotlib.use("Agg")
from src.config import read_config
from src.independent.io import Reviewed
from src.training.calibrate import load_frozen
from src.experiments import gsd_joint_reference as ref
from src.experiments import sensitivity_r2_figure as fig
from src.experiments import gsd_joint_search as joint

root, original, base = map(lambda x: Path(x).resolve(), sys.argv[1:4])
logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("Phase4F")
status = dict(sensitivity_passed=False,pme_passed=False,errors=[])

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def same(a,b,message):
    need(np.array_equal(a,b),message)

def compare_values(a,b,where):
    # Only roundoff is tolerated in regenerated fitted numerical constants.
    if isinstance(a,dict) and isinstance(b,dict):
        need(set(a)==set(b),"Calibration fields differ: "+where)
        for k in a:
            compare_values(a[k],b[k],where+"/"+k)
    elif isinstance(a,list) and isinstance(b,list):
        need(len(a)==len(b),"Calibration list differs: "+where)
        for i,(x,y) in enumerate(zip(a,b)):
            compare_values(x,y,where+"/"+str(i))
    elif isinstance(a,(int,float)) and isinstance(b,(int,float)) and not isinstance(a,bool) and not isinstance(b,bool):
        need(math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-10),"Numeric constant differs: "+where)
    else:
        need(a==b,"Value differs: "+where)

def sensitivity():
    out=base/"s"
    out.mkdir()
    conf=fig.read_json(root/"configs/experiments/sensitivity_r2_figure.json")
    config=fig.read_json(root/"configs/experiments/gsd_joint_search.json")
    grid=fig.AcceptedSource(original/"outputs"/conf["grid_parent"]["run_id"],conf["grid_parent"],"GSD_JOINT_SEARCH_COMPLETED_REQUIRES_REVIEW")
    B=fig.AcceptedSource(root/"outputs"/conf["accepted_ablation"]["run_id"],conf["accepted_ablation"],"COMPLETED_REQUIRES_REVIEW")
    try:
        binding=grid.json("protocol/EXECUTION_BINDING.json")["signature"]
        need(binding["smoke"] is False and binding["config"]["grid_size"]==625 and binding["config"]["protocol"]==conf["protocol"],"Incomplete grid binding")
        settings=joint.grid(config)
        need(settings==binding["settings"],"Declared grid identity differs")
        design=fig.point_design(settings,conf["defaults"],conf["grids"])
        unique={p["setting"]:p["values"] for p in design}
        ids={s["id"]:s for s in settings}
        need(len(unique)==17,"Unexpected OAT setting count")
        identity=read_config(root/"configs/method/frozen_reference.yaml")
        original_model,_=load_frozen(root,identity["payload_manifest_sha256"])
        compare_values(original_model,grid.json("protocol/ORIGINAL_MODEL.json"),"original calibration")
        learning=Reviewed(root,config["learning_parent"],log.info)
        backbone=Reviewed(root,config["backbone_parent"],log.info)
        ledger=learning.json("calibration/FROZEN_BEFORE_ROLE_EVALUATION.json")
        need(ledger["held_results_used"] is False,"Held data entered calibration")
        previous=ledger["normal_transforms"]["PROTECTED"]
        roles={r["role"]:r for r in config["roles"]}
        normal=ref.prepare(learning,backbone,roles["DEVELOPMENT_FIT"],previous,original_model,normal_only=True)
        model_by={}
        B_model=B.json("calibration/FROZEN_BEFORE_EVALUATION.json")
        need(B_model["parameters"]==fig.DEFAULTS and B_model["normal_FIT_only"],"Final B model differs")
        for sid,values in sorted(unique.items()):
            model,audit=ref.calibrate(normal,original_model,values,config["support_quantile"])
            need(audit["FIT_only"] and not audit["attack_or_evaluation_outcomes_used"],"Calibration protocol differs")
            prior=grid.json("calibration/"+sid+".json")
            need(prior["setting"]==ids[sid],"Accepted grid setting differs")
            compare_values(model,prior["model"],sid)
            if values==fig.DEFAULTS:
                compare_values(model,B_model["models"]["PROTECTED"],"B default")
            model_by[sid]=model
            fig.write_json(out/"calibration"/(sid+".json"),dict(setting=ids[sid],model=model,audit=audit))
        del normal
        # All settings frozen before both evaluation recordings are replayed.
        fig.write_json(out/"audit"/"CALIBRATION_FROZEN.json",dict(settings=sorted(model_by),FIT_only=True))
        all_metrics={}; verification=[]; default_checks=[]
        recipe=read_config(root/"configs/attacks/existing_v1.yaml")["protocol"]
        for role in fig.ROLES:
            prepared=ref.prepare(learning,backbone,roles[role],previous,original_model)
            for i,(sid,values) in enumerate(sorted(unique.items()),1):
                trace=ref.replay(prepared,model_by[sid],values["persistence_rows"])
                p=out/"decisions"/role/(sid+".npz")
                ref.write_decision(p,trace,prepared["ids"])
                # The saved numerical reference is compared only after fresh replay.
                old=fig.unpack(grid.arrays("decisions/"+role+"/"+sid+".npz"))
                same(prepared["ids"],old["stream_ids"],"Stream IDs differ")
                for field in ("time_ns","alarm","available"):
                    same(trace[field],old[field],role+"/"+sid+"/"+field+" differs")
                if values==fig.DEFAULTS:
                    expected=fig.unpack(B.arrays("decisions/"+role+"/PME_GSD_FULL.npz"))
                    same(prepared["ids"],expected["stream_ids"],"B IDs differ")
                    for field in ("time_ns","alarm","available"):
                        same(trace[field],expected[field],"B default "+field+" differs")
                    default_checks.append(dict(role=role,setting=sid,histories=385,passed=True))
                log.info("%s %d/17 %s: exact complete-history match",role,i,sid)
            del prepared
        # No attack labels are accessed until every new decision has been saved.
        catalogs=ref.case_catalog(backbone,[roles[r] for r in fig.ROLES],recipe)
        for role in fig.ROLES:
            cases,deadlines=catalogs[role]
            for sid,values in sorted(unique.items()):
                with np.load(out/"decisions"/role/(sid+".npz"),allow_pickle=False) as data:
                    current_trace=fig.unpack({k:data[k] for k in data.files})
                case_rows,metrics=ref.evaluate_decisions(current_trace,current_trace["stream_ids"],cases,deadlines,role,sid)
                rows=[dict(r,setting=sid,**values) for r in case_rows]
                case_path=out/"case_metrics"/role/(sid+".csv")
                fig.write_csv(case_path,rows)
                summary=next(dict(r,setting=sid,**values) for r in metrics if r["cohort"]=="ALL")
                fig.write_json(out/"summaries"/role/(sid+".json"),[dict(r,setting=sid,**values) for r in metrics])
                # Independent calculation from the fresh decisions and fresh case rows.
                with case_path.open(encoding="utf-8-sig",newline="") as f:
                    fresh_case_rows=list(csv.DictReader(f))
                check=fig.verify_point(current_trace,fresh_case_rows,summary,sid,role)
                old_summary=next(r for r in grid.json("summaries/"+role+"/"+sid+".json") if r["cohort"]=="ALL")
                fig.verify_point(current_trace,grid.csv("case_metrics/"+role+"/"+sid+".csv"),old_summary,sid,role)
                verification.append(dict(check,full_history_exact_match=True))
                all_metrics[sid,role]=summary
        need(len(verification)==34 and len(default_checks)==2,"Sensitivity coverage incomplete")
        metric_keys=("before5m","before10m","detected_180s","normal_alarms","FA_per_hour","capped_mean_delay_180s","normal_hours")
        rows=[]
        for p in design:
            for role in fig.ROLES:
                s=all_metrics[p["setting"],role]
                rows.append(dict(parameter=p["parameter"],parameter_value=p["parameter_value"],setting=p["setting"],role=role,is_default=p["is_default"],cases=384,
                    **p["values"],**{k:s[k] for k in metric_keys}))
        need(len(rows)==40,"Incorrect number of plot points")
        fig.write_csv(out/"data"/"SENSITIVITY_R2_POINTS.csv",rows)
        fig.write_csv(out/"data"/"UNIQUE_SETTINGS_R2.csv",[dict(setting=k,**v) for k,v in sorted(unique.items())])
        annotations=fig.draw(out,rows)
        fig.write_json(out/"audit"/"POINT_METRIC_RECOMPUTATION.json",verification)
        fig.write_json(out/"audit"/"DEFAULT_B_FULL_STREAM_REGRESSION.json",default_checks)
        fig.write_json(out/"audit"/"SOURCE_BINDING.json",dict(grid=grid.record(),accepted_B=B.record(),learning=learning.record,backbone=backbone.record))
        return dict(unique_settings=17,role_settings=34,attack_case_records=34*384,plot_rows=40,
                    full_history_regressions=34,default_regressions=2,normal_alarm_labels=len(annotations))
    finally:
        grid.close()
        B.close()

def pme():
    from src.experiments.supplementary_r2 import pme_validation
    from src.experiments import computational_cost as audit
    out=base/"p"
    out.mkdir()
    for name in ("results","figures","tables","audit","protocol","calibration"):
        (out/name).mkdir()
    # Force native sensor lookup to the verified PRIVATE copy rather than the
    # historical absolute Windows path recorded in its provenance metadata.
    def staged_raw_file(project, foundation, relative):
        rel=Path(relative)
        need(not rel.is_absolute() and ".." not in rel.parts,"Unsafe native asset")
        name=PureWindowsPath(foundation.json("audit/source_locations.json")["benchmark"]).name
        path=Path(project)/"data"/"benchmarks"/name/rel
        record=next(r for r in foundation.csv("audit/benchmark_source_files.csv") if r["file"]==relative)
        need(path.is_file() and path.stat().st_size==int(record["bytes"]) and audit.sha(path)==record["sha256"],
             "Staged raw input mismatch: "+str(path))
        return path,dict(path=str(path),sha256=record["sha256"],bytes=int(record["bytes"]))
    saved=audit.raw_file
    audit.raw_file=staged_raw_file
    job=SimpleNamespace(root=root,out=out,log=log,checks={})
    try:
        pme_validation.actual(job)
    finally:
        audit.raw_file=saved
    checks=job.checks
    need(checks["fixed_design_interventions"]==504 and checks["full_r2_downstream_causal_checks_retested"] and checks["full_r2_normal_history_regression_passed"],"PME checks incomplete")
    with (out/"results"/"F5_DECLARED_SPAN_INTERVENTIONS.csv").open(encoding="utf-8-sig",newline="") as f:
        scale=list(csv.DictReader(f))
    with (out/"results"/"CAUSAL_PREFIX_CHECKS.csv").open(encoding="utf-8-sig",newline="") as f:
        causal=list(csv.DictReader(f))
    need(len(scale)==504 and len(causal)==checks["total_causal_field_comparisons"] and len(causal)>0,"Incomplete PME rows")
    need(all(r["passed"].lower()=="true" for r in scale+causal),"PME verification failed")
    fig.write_json(out/"audit"/"CHECKS.json",checks)
    return dict(fixed_design_interventions=len(scale),causal_field_comparisons=len(causal),all_passed=True,
                new_native_IMU_and_GNSS_prefix_checks=True)

# Keep separate statuses. A failure is not silently turned into a pass.
for name,func in (("sensitivity",sensitivity),("pme",pme)):
    try:
        print("START:",name,flush=True)
        status[name]=func()
        status[name+"_passed"]=True
        print("PASSED:",name,status[name],flush=True)
    except Exception:
        status["errors"].append(dict(phase=name,traceback=traceback.format_exc()))
        traceback.print_exc()
    fig.write_json(base/"RUN_STATUS.json",status)
sys.exit(0 if status["sensitivity_passed"] and status["pme_passed"] else 1)
