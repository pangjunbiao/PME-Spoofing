#!/usr/bin/env python
"""PME-GSD private frozen-reproduction command line (Phase 5C candidate)."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from materialize_runtime import safe, sha, checked, require, materialize, validate_entries

REPO = Path(__file__).resolve().parent
TASKS = {
    "factorial": "TEX-CUP readout/scaling/decision factorial, 48 cohort rows",
    "cost-mechanism": "fresh selected costs, PME/floor control, paired scales and intervals",
    "published": "TEX-CUP six adapted published comparator configurations",
    "sensitivity-pme": "17 selected settings, fixed-design and causal-prefix checks",
    "baselines": "TEX-CUP standard and matched neural baseline fresh inference",
    "urbannav": "11 UrbanNav comparisons including two broader controls",
    "stereo": "four stereo-camera/IMU/VO comparison rows",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def validate_verification(verification):
    path = REPO / "verification_manifest.json"
    require(sha(path) == (REPO / "verification_manifest.sha256").read_text().strip(),
            "Verification manifest checksum changed")
    manifest = read(path)
    base = read(REPO / "runtime_manifest.json")
    known = {r["path"].casefold() for r in base["files"]}
    entries = manifest["files"]
    seen = set()
    for i, row in enumerate(entries, 1):
        key = row["path"].casefold()
        require(key not in known and key not in seen, "Verification path collision: " + row["path"])
        seen.add(key)
        checked(safe(verification, row["path"]), row)
        if i % 100 == 0 or i == len(entries):
            print("Verification assets:", i, "/", len(entries), flush=True)
    require(len(entries) == manifest["file_count"] and sum(r["bytes"] for r in entries) == manifest["total_bytes"],
            "Verification manifest totals differ")
    return entries


def run_child(workspace, command, log, env):
    print("Running:", " ".join(map(str, command[:2])), flush=True)
    with log.open("w", encoding="utf-8") as f:
        with subprocess.Popen([sys.executable, "-u"] + list(map(str, command)),
                              cwd=str(workspace), env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                f.write(line)
                f.flush()
            code = proc.wait()
    require(code == 0, "Experiment exited %d: %s" % (code, log))


def one_directory(parent, pattern):
    hits = [p for p in parent.glob(pattern) if p.is_dir()]
    require(len(hits) == 1, "Expected one output directory: " + str(parent / pattern))
    return hits[0]


def factorial(w, b, env, device):
    from reproduction import factorial_checks as fc
    entry = ("from pathlib import Path; from src.experiments.backbone_r2 import main; "
             "import sys; sys.exit(main(Path.cwd(), [], output_parent=Path(sys.argv[1])))")
    run_child(w, ["-c", entry, b / "r"], b / "REPLAY.log", env)
    out = one_directory(b / "r", "TEX-CUP_READOUT_ARCHITECTURES_R2_*")
    audit = read(out / "audit/SUMMARY.json")
    regressions = read(out / "audit/COMPLETE_STREAM_REGRESSIONS.json")
    require(audit["passed"] and audit["attack_records"] == 6144
            and audit["complete_stream_regressions"] == 30
            and len(regressions) == 30 and all(r["passed"] and r["histories"] == 385
                    and r["alarm_mismatches"] == 0 and r["availability_mismatches"] == 0
                    for r in regressions), "Factorial decision-history regression failed")
    matches = fc.compare_metrics(out / "results/ROLE_COHORT_METRICS.csv")
    dump(b / "COMPARISON.json", matches)
    require(len(matches) == 48 and all(r["match"] for r in matches), "Factorial metrics differ")
    return dict(passed=True, matched_cohort_rows=48, full_history_regressions=30, attack_records=6144)


def cost_mechanism(w, b, env, device):
    from reproduction import cost_checks as c
    # Earlier verified helpers route only output roots. They inherit this
    # process's dedicated child environment; no algorithm or source edits.
    previous = os.environ.copy()
    os.environ.clear()
    os.environ.update(env)
    try:
        parent = b / "r"
        rc, cost = c.fresh_run(w, parent, "src.experiments.gsd_comparable_cost",
                                "TEX-CUP_GSD_COMPARABLE_COST_R2_", [], b / "cost.log")
        c.check_completed(cost, rc)
        checks = read(cost / "audit/REFERENCE_REGRESSIONS.json")
        require(checks["status"] == "PASSED" and checks["full_histories_checked"] == 2310,
                "Cost reference regression incomplete")
        results = {"cost": c.compare_group("cost", cost)}
        c.figure_check(cost, "GSD_COST_BUDGET_MATRIX_V2.pdf")
        rc, supp = c.supplement(w, "cost", ["--saved-analysis", "--source", str(cost)], b / "cost_recount.log")
        c.check_completed(supp, rc)
        cc = read(supp / "audit/CHECKS.json")
        require(cc["selected_rows"] == 32 and cc["development_selection_recomputed"]
                and cc["no_cross_day_retuning"], "Cost recount failed")
        rc, mech = c.fresh_run(w, parent, "src.experiments.mechanism_validation_v2",
                               "TEX-CUP_MECHANISM_VALIDATION_R2_", ["--batch-size", "24"], b / "mechanism.log")
        c.check_completed(mech, rc)
        checks = read(mech / "audit/SUPPORTING_STATISTICS_VALIDATION.json")
        require(checks["status"] == "PASSED" and checks["paired_evaluated_attacks"] == 768
                and checks["merged_case_rows"] == 4608, "Mechanism statistics incomplete")
        results["mechanism"] = c.compare_group("mechanism", mech)
        c.figure_check(mech, "MECHANISM_VALIDATION_R2_V2-1.pdf")
        rc, paired = c.supplement(w, "paired", ["--saved-analysis", "--source", str(mech)], b / "paired.log")
        c.check_completed(paired, rc)
        require(read(paired / "audit/CHECKS.json")["all_768_attacks_retained"], "Paired cases missing")
        rc, intervals = c.supplement(w, "intervals", ["--source", str(mech), "--cost-source", str(cost)], b / "intervals.log")
        c.check_completed(intervals, rc)
        checks = read(intervals / "audit/CHECKS.json")
        require(checks["paired_contrasts"] == 28 and checks["bootstrap_draws"] == 10000, "Interval analysis incomplete")
        c.figure_check(intervals, "S3_PAIRED_COMPONENT_INTERVALS_R2.pdf")
        results["intervals"] = c.compare_group("intervals", intervals)
        dump(b / "COMPARISON.json", results)
        require(all(not r["differences"] for g in results.values() for r in g.values()), "Cost/mechanism/interval values differ")
        return dict(passed=True, histories=2310, selected_rows=32, paired_attacks=768, paired_contrasts=28)
    finally:
        os.environ.clear()
        os.environ.update(previous)


def published(w, b, env, device):
    from reproduction import published_checks as c
    out = b / "r"
    out.mkdir()
    run_child(w, [REPO / "reproduction/published_child.py", w, out], b / "REPLAY.log", env)
    status = read(out / "run_manifest.json")
    require(status["passed"] and status["exit_code"] == 0 and status["case_records"] == 4608
            and status["historical_result_sets_reproduced"] == 8
            and status["full_prefix_regressions"] > 0, "Published comparison incomplete")
    rows = c.compare(out)
    dump(b / "COMPARISON.json", rows)
    require(len(rows) == 12 and all(r["match"] for r in rows), "Published comparator metrics differ")
    return dict(passed=True, rows=12, case_records=4608)


def sensitivity_pme(w, b, env, device):
    run_child(w, [REPO / "reproduction/sensitivity_pme_child.py", w, w, b], b / "REPLAY.log", env)
    status = read(b / "RUN_STATUS.json")
    require(status["sensitivity_passed"] and status["pme_passed"] and
            status["sensitivity"]["full_history_regressions"] == 34 and
            status["pme"]["fixed_design_interventions"] == 504, "Sensitivity or PME incomplete")
    return dict(passed=True, **status)


def baselines(w, b, env, device):
    run_child(w, [REPO / "reproduction/baselines_child.py", w, w, b, device], b / "REPLAY.log", env)
    status = read(b / "CHILD_SUMMARY.json")
    require(status["rows"] == status["paper_matches"] == status["historical_matches"]
            == status["full_trace_matches"] == 16 and status["case_records"] == 6144,
            "Baseline replays incomplete")
    return dict(passed=True, **status)


def urbannav(w, b, env, device):
    from reproduction import external_checks as ex
    # Preserve the tested Windows numerical launcher settings.
    env = dict(env, MKL_THREADING_LAYER="SEQUENTIAL", KMP_DUPLICATE_LIB_OK="FALSE",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    return ex.urban(w, w, b, env)


def stereo(w, b, env, device):
    from reproduction import external_checks as ex
    env = dict(env, MKL_THREADING_LAYER="SEQUENTIAL", KMP_DUPLICATE_LIB_OK="FALSE",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1")
    return ex.stereo(w, w, b, env)


RUNNERS = dict(zip(TASKS, (factorial, cost_mechanism, published, sensitivity_pme, baselines, urbannav, stereo)))


def environment_record():
    from importlib import metadata
    names = ("numpy", "pandas", "scipy", "torch", "torchvision", "scikit-learn",
             "ncps", "matplotlib", "h5py", "opencv-python-headless", "PyYAML",
             "pyproj", "rosbags", "filterpy", "pytest")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return dict(python=sys.version, platform=sys.platform, versions=versions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="verify both layers; do not infer")
    parser.add_argument("--assets", type=Path, help="private Phase 5B assets directory")
    parser.add_argument("--verification", type=Path, help="private verification reference directory")
    parser.add_argument("--work-root", type=Path, help="NEW separate short directory for each run")
    parser.add_argument("--experiment", choices=["all"] + list(TASKS), default="all")
    parser.add_argument("--device", default="auto", help="baseline inference device: auto, cpu, cuda:0")
    parser.add_argument("--deny-root", type=Path, action="append", default=[],
                        help="optional Python-level read guard against old project roots")
    args = parser.parse_args()
    if args.list:
        for key, desc in TASKS.items():
            print(key + ": " + desc)
        return 0
    if args.assets is None or args.verification is None:
        parser.error("--assets and --verification are required")
    assets, verification = args.assets.resolve(), args.verification.resolve()
    entries = validate_verification(verification)
    if args.check_only:
        materialize(REPO, assets, REPO.parent / "unused", True)
        print("ALL_PRIVATE_RELEASE_LAYERS_VERIFIED")
        return 0
    if args.work_root is None:
        parser.error("--work-root is required for experiment runs")
    root = args.work_root.resolve()
    protected = [REPO, assets, verification] + [p.resolve() for p in args.deny_root]
    require(not root.exists() and root.parent.is_dir()
            and all(root != p and p not in root.parents and root not in p.parents for p in protected),
            "Work root must be a new separate directory, outside all source roots")
    require(len(str(root)) < 100 or os.name != "nt", "Use a shorter Windows work root")
    size = read(REPO / "runtime_manifest.json")["total_bytes"] + sum(r["bytes"] for r in entries)
    require(shutil.disk_usage(str(root.parent)).free >= size + 1024**3,
            "Not enough disk space (runtime inputs plus 1 GiB output reserve)")
    root.mkdir(exist_ok=False)
    workspace = root / "w"
    output = root / "r"
    output.mkdir()
    report = dict(status="FAILED", experiment=args.experiment, experiments={}, errors=[],
                  scope="Frozen/selected replay and the registered floor-only refit, not complete raw-data training.",
                  environment=environment_record())
    try:
        materialize(REPO, assets, workspace)
        for i, row in enumerate(entries, 1):
            dst = safe(workspace, row["path"])
            require(not dst.exists(), "Verification collision")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe(verification, row["path"]), dst)
            checked(dst, row)
            if i % 100 == 0 or i == len(entries):
                print("Verification assets materialized:", i, "/", len(entries), flush=True)
        env = os.environ.copy()
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   MPLBACKEND="Agg", PYTHONPATH=os.pathsep.join((str(REPO / "reproduction/guard"), str(workspace))),
                   PMEGSD_DENY_ROOTS=json.dumps([str(p.resolve()) for p in args.deny_root]))
        plan = list(TASKS) if args.experiment == "all" else [args.experiment]
        short = dict(zip(TASKS, ("c", "d", "e", "f", "g", "u", "v")))
        for name in plan:
            b = output / short[name]
            b.mkdir()
            print("\n=== " + name + " ===", flush=True)
            report["experiments"][name] = RUNNERS[name](workspace, b, env, args.device)
            require(report["experiments"][name]["passed"], "Experiment did not pass: " + name)
            dump(root / "REPRODUCTION_SUMMARY.json", report)
        # Verify that no pinned runtime input was changed by the experiments.
        original_entries = read(REPO / "runtime_manifest.json")["files"]
        for i, row in enumerate(original_entries + entries, 1):
            checked(safe(workspace, row["path"]), row)
            if i % 250 == 0 or i == len(original_entries + entries):
                print("Runtime inputs unchanged:", i, "/", len(original_entries + entries), flush=True)
        report["status"] = "PORTABLE_REPLAY_PASSED"
    except Exception:
        report["errors"].append(traceback.format_exc())
        traceback.print_exc()
    finally:
        dump(root / "REPRODUCTION_SUMMARY.json", report)
        print(report["status"], flush=True)
        print("Summary:", root / "REPRODUCTION_SUMMARY.json", flush=True)
    return 0 if report["status"] == "PORTABLE_REPLAY_PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
