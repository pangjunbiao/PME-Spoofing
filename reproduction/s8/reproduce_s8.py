"""Section S8 final B CPU replay (detached, frozen, no fitting)."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import traceback
import zipfile
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def checked(p, digest, size=None):
    need(p.is_file() and not p.is_symlink()
         and (size is None or p.stat().st_size == size) and sha(p) == digest,
         "Missing or changed pinned file: " + str(p))

def safe(root, rel):
    p = PurePosixPath(rel)
    need(not p.is_absolute() and p.as_posix() == rel and ".." not in p.parts
         and "\\" not in rel and ":" not in rel, "Unsafe relative path: " + rel)
    f = root.joinpath(*p.parts)
    need(root in f.resolve().parents and not f.is_symlink() and f.resolve() == f,
         "Escaped or linked input: " + str(f))
    return f

def copy(src, dest, digest, size=None, replace=False):
    checked(src, digest, size)
    need(replace or not dest.exists(), "Output collision: " + str(dest))
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    checked(dest, digest, size)

def write(p, obj):
    p.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")

def run(cmd, cwd, env, log):
    with log.open("w", encoding="utf-8") as f:
        with subprocess.Popen(list(map(str, cmd)), cwd=str(cwd), env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            return proc.wait()

def validate_report(out, hist):
    info = read(out / "run_manifest.json")
    need(info["status"] == "COMPLETED_REQUIRES_REVIEW"
         and info["exit_code"] == 0 and info["regression_passed"]
         and info["workers"] == info["new_workers"] == 14
         and info["reused_workers"] == 0 and info["repeats"] == 3,
         "Fresh benchmark run did not pass all 14 workers")
    with (out / "results/ROLE_COMPUTATIONAL_COST.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (out / "results/ALL_REPLAY_TIMES.csv").open(encoding="utf-8-sig", newline="") as f:
        timings = list(csv.DictReader(f))
    need(len(rows) == 14 and len(timings) == 42, "Incomplete fresh timing records")
    index = {(r["method"],r["role"]):r for r in rows}
    comparisons = []
    for h in hist:
        key = h["method"], h["role"]
        r = index[key]
        fields = ["GNSS_epochs", "neural_parameters", "deployed_payload_stored_bytes", "normal_alarms"]
        if key[0] == "PME_GSD":
            fields = ["GNSS_epochs", "neural_parameters"]
        mismatch = [k for k in fields if int(r[k]) != h[k]]
        worker = read(out / "audit/workers" / (key[0]+"__"+key[1]+".json"))
        if key[0] == "PME_GSD":
            need(int(r["normal_alarms"]) == 0 and worker["final_B"]["parameters"] == m_parameters(),
                 "Final B normal alarms or parameters differ")
            need({x["field"] for x in worker["regression"]} >= {"time_ns","alarm","available"},
                 "Missing accepted B decision regressions")
        reps = [t for t in timings if (t["method"],t["role"]) == key]
        need(len(reps) == 3 and len({t["decision_trace_sha256"] for t in reps}) == 1,
             "Repeated traces disagree: " + str(key))
        need(worker["summary"]["regression_passed"]
             and all(x["passed"] for x in worker["regression"])
             and not worker["expected_arrays_used_in_inference"] and not worker["fitting_run"],
             "Worker regression failed: " + str(key))
        comparisons.append(dict(method=key[0], role=key[1], invariant_mismatches=mismatch,
                                historical_ms=float(h["median_amortized_ms_per_epoch"]),
                                fresh_ms=float(r["median_amortized_ms_per_epoch"]),
                                historical_peak_MiB=float(h["process_peak_MiB"]),
                                historical_payload_bytes=h["deployed_payload_stored_bytes"],
                                fresh_payload_bytes=int(r["deployed_payload_stored_bytes"]),
                                fresh_peak_MiB=float(r["process_peak_MiB"])))
    need(len(index)==14 and all(not x["invariant_mismatches"] for x in comparisons),
         "Parameter, deployed bytes, normal alarms or epoch counts changed: " + str(comparisons))
    archive = out / "review" / (out.name + "_REVIEW.zip")
    with zipfile.ZipFile(archive) as z:
        need(z.testzip() is None, "Review archive CRC failure")
        for row in json.loads(z.read("review/package_manifest.json"))["files"]:
            b = z.read(row["path"])
            need(len(b)==row["size_bytes"] and hashlib.sha256(b).hexdigest()==row["sha256"],
                 "Review archive member changed: "+row["path"])
    return comparisons, archive

def m_parameters():
    return read(HERE / "s8_manifest.json")["final_B"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True, type=Path)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--verification", required=True, type=Path)
    p.add_argument("--s8-verification", required=True, type=Path)
    p.add_argument("--work-root", required=True, type=Path)
    p.add_argument("--deny-root", action="append", default=[], type=Path)
    a = p.parse_args()
    repo, assets, verification, extra, root = [x.resolve() for x in
         (a.repo,a.assets,a.verification,a.s8_verification,a.work_root)]
    m = read(HERE / "s8_manifest.json")
    pins = m["pins"]
    protected = [repo,assets,verification,extra,HERE]+[x.resolve() for x in a.deny_root]
    need(not root.exists() and root.parent.is_dir() and
         all(root != x and x not in root.parents and root not in x.parents for x in protected),
         "Work root must be a new separate directory")
    for rel in ("materialize_runtime.py","runtime_manifest.json","verification_manifest.json"):
        checked(safe(repo,rel),pins[rel])
    base = read(repo / "runtime_manifest.json")
    ver = read(repo / "verification_manifest.json")
    known = {x["path"].casefold() for x in base["files"]}
    need(len(known)==len(base["files"]) and len(ver["files"])==ver["file_count"]
         and sum(r["bytes"] for r in ver["files"])==ver["total_bytes"],"Manifest counts differ")
    total=base["total_bytes"]+ver["total_bytes"]
    for row in ver["files"]:
        key=row["path"].casefold()
        need(key not in known,"Verification collision: "+row["path"])
        known.add(key)
        checked(safe(verification,row["path"]),row["sha256"],row["bytes"])
    for row in m["extra_verification"]:
        key=row["path"].casefold()
        need(key not in known,"S8 verification collision: "+row["path"])
        known.add(key)
        f=safe(extra,row["path"])
        checked(f,row["sha256"])
        total+=f.stat().st_size
    need(shutil.disk_usage(str(root.parent)).free>=total+1024**3,
         "Insufficient space (materialization plus 1 GiB reserve)")
    root.mkdir()
    w=root/"w"
    summary={"status":"FAILED","fresh_benchmark":False,"uploaded":False}
    try:
        env=os.environ.copy()
        env.pop("PYTHONPATH",None)
        env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8")
        # Verify and copy the existing pinned 7-experiment release first.
        rc=run([sys.executable,"-u",repo/"materialize_runtime.py","--assets",assets,
                "--destination",w],repo,env,root/"MATERIALIZE.log")
        need(rc==0,"Base materialization failed")
        for row in ver["files"]:
            copy(safe(verification,row["path"]),safe(w,row["path"]),row["sha256"],row["bytes"])
        for row in m["extra_verification"]:
            copy(safe(extra,row["path"]),safe(w,row["path"]),row["sha256"])
        # New candidate engine is added only in the detached runtime.
        engine = safe(w,"src/experiments/computational_cost_r2_candidate.py")
        copy(safe(HERE,"computational_cost_r2_candidate.py"),engine,m["candidate_engine_sha256"])
        for rel,digest in pins.items():
            if rel.startswith(("src/","tests/","configs/")) or rel=="main.py":
                checked(safe(w,rel),digest)
        for row in m["required_bindings"]:
            checked(safe(w,row["path"]),row["sha256"])
        print("S8 current source, accepted final B and all 51 known bindings verified.",flush=True)
        binding=read(w/"outputs/VERIFIED_DATA_AND_CAUSAL_IMU_FOUNDATION_20261201T054612544538Z_40c8ac/audit/source_locations.json")
        deny=list(protected)
        # Guard directory must remain readable; it contains only the sitecustomize module.
        deny=[x for x in deny if x!=HERE]
        if os.path.isabs(binding["benchmark"]):
            deny.append(Path(binding["benchmark"]).resolve())
        env.update(PYTHONPATH=os.pathsep.join((str(HERE/"s8_guard"),str(w))),
                   PMEGSD_S8_DENY_ROOTS=json.dumps([str(x) for x in deny]),
                   OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1",CUDA_VISIBLE_DEVICES="")
        env.pop("PMEGSD_S8_GUARD_ACTIVE",None)
        guard=subprocess.run([sys.executable,"-c","import os; assert os.environ.get('PMEGSD_S8_GUARD_ACTIVE')=='1'"],
                             cwd=str(w),env=env)
        need(guard.returncode==0,"S8 Python read guard not active")
        summary["fresh_benchmark"]=True
        rc=run([sys.executable,"-u","-m","src.experiments.computational_cost_r2_candidate","--no-resume","--repeats","3"],
               w,env,root/"S8_REPLAY.log")
        hits=list((w/"outputs").glob("TEX-CUP_FINAL_B_CPU_COST_*"))
        need(len(hits)==1,"Expected a single new S8 run")
        out=hits[0]
        summary["result_folder"]=str(out)
        summary["review_zip"]=str(out/"review"/(out.name+"_REVIEW.zip"))
        need(rc==0,"S8 engine reported failure; inspect its review ZIP")
        comparisons,archive=validate_report(out,m["historical_rows"])
        # Verify materialized inputs unchanged, accounting for the two explicit overlays.
        for row in base["files"]+ver["files"]:
            rel=row["path"]
            checked(safe(w,rel),pins.get(rel,row["sha256"]) if rel in m["overlays"] else row["sha256"],
                    None if rel in m["overlays"] else row["bytes"])
        for row in m["extra_verification"]:
            checked(safe(w,row["path"]),row["sha256"])
        summary.update(status="S8_FINAL_B_REPLAY_PASSED",workers=14,fresh_timings=42,
                       historical_version_core=False,final_B_parameters=m["final_B"],required_invariants_matched=14,
                       comparisons=comparisons,review_zip=str(archive))
    except Exception:
        summary["error"]=traceback.format_exc()
        traceback.print_exc()
    finally:
        write(root/"S8_PORTABLE_SUMMARY.json",summary)
        print(summary["status"])
        print("Summary:",root/"S8_PORTABLE_SUMMARY.json")
        print("Review ZIP:",summary.get("review_zip","not generated"))
    return 0 if summary["status"]=="S8_FINAL_B_REPLAY_PASSED" else 1

if __name__=="__main__":
    raise SystemExit(main())
