import csv, hashlib, json, shutil, subprocess, sys
from pathlib import Path

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def safe(base, relative):
    rel = Path(relative)
    require(not rel.is_absolute() and not rel.drive and ".." not in rel.parts,
            "Unsafe relative path: " + str(relative))
    dest = base / rel
    require(base.resolve() in dest.resolve().parents and not dest.is_symlink(),
            "Unsafe destination: " + str(dest))
    return dest

def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))

URBAN_TRACE_PINS = {'CUSUM': '5f0105c9b0a679b61536ed91682e1d5de671958cdfb0377496c1c0c9b7a8dbcd', 'EWMA': '73e41b0699599d19a9c2f461cf38cde242479f37f05f6fe8fbb4843da414b7ec', 'SR': 'd1a85b3592bbcf976e75a98d0ebc03b06c80ae39afd5c9fa0f16372f64726824', 'DIRECT': 'c6ae5e13b6e9c74f31282f329f02bd42f25d91975dcb9f5fd56990c88f7d49b4', 'MLP': '1ead824ae9fb0d007d33410afe369a7dd062627dd9fd987954ee7c2e4ff8a062', 'CFC': '9fcc04ae5fcd1441b0a82c3c8c038a92649e07e57f481ebaa7033628b98cdfd2', 'MA': '79741a4d12b4677035ec55c48ece9235a48866a481d1c0fc0833a21d36806fbe', 'PADS': '825bffd2e7803697b3bab2b367266daa3951654552b7a17fb5a385e3a7f37f6b', 'PROPOSED': '3dae3f921b5246f9a0a7c7220a5b973b621da19557bca174984abf7d02154023'}

URBAN_EXPECTED = {'CUSUM': [50, 91, 212, 2, '4.68', '118.67'], 'EWMA': [28, 33, 114, 1, '2.34', '149.20'], 'SR': [24, 35, 169, 1, '2.34', '132.57'], 'DIRECT': [120, 146, 246, 3, '7.02', '93.83'], 'MLP': [121, 181, 316, 6, '14.04', '76.70'], 'CFC': [226, 303, 381, 13, '30.43', '39.92'], 'MA': [0, 0, 2, 0, '0.00', '179.71'], 'PADS': [196, 276, 384, 22, '51.50', '44.12'], 'PROPOSED': [253, 326, 384, 17, '39.79', '28.58'], 'MLP_BROADER': [25, 55, 216, 3, '7.02', '129.87'], 'CFC_BROADER': [183, 286, 355, 8, '18.73', '51.94']}

STEREO_EXPECTED = {'IMU': [235, 308, 382, 0, '0.00', '38.17'], 'CUSUM': [177, 236, 302, 3, '22.50', '63.92'], 'PTC': [236, 296, 372, 5, '37.50', '38.72'], 'STEREO': [221, 299, 384, 4, '30.00', '43.26']}

URBAN_OLD = Path("outputs/U12W_20261217T224632862283Z/r/U12C_20261217T224636397992Z/r/U12F_20261217T224638864844Z")

STEREO_OLD = Path("outputs/TEX_VO_20261220T035719552614Z_95f790")

CASE_PIN = "a68b81763c6733f7c0cfc999f2500c77d067ea144f13163eb6c4241af4e6b383"

def emit(*a):
    print(*a,flush=True)

def dump(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")

def table(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def row_key(row):
    return [int(row[k]) for k in ("before5m","before10m","within180s","normal_alarms")]+[
        format(float(row[k]),".2f") for k in ("FA_per_hour","capped_delay_s")]

def one_folder(parent,pattern):
    hits=[p for p in parent.glob(pattern) if p.is_dir()]
    require(len(hits)==1,"Expected one new run in "+str(parent)+": "+str(hits))
    return hits[0]

def child(command,workspace,log,env):
    require(Path(command[0]).is_file(),"Missing private replay script: "+str(command[0]))
    emit("Running:",Path(command[0]).name)
    with log.open("w",encoding="utf-8") as f:
        with subprocess.Popen([sys.executable,"-u"]+list(map(str,command)),
                 cwd=str(workspace),env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                 encoding="utf-8",errors="replace") as p:
            for line in p.stdout:
                print(line,end="",flush=True)
                f.write(line); f.flush()
            code=p.wait()
    require(code==0,"Child replay failed; see "+log.name+" (exit "+str(code)+")")

def resolve_step_packages(original,workspace,base):
    # Select precisely by the reviewed manifest hash, never by most recent date.
    binding=read_json(workspace/"tools/urbannav_step12/locked/BUNDLE_MANIFEST.json")
    answer={}
    info={}
    for k in range(1,5):
        pin=binding["source_inputs"][str(k)]["manifest_sha256"]
        matches=[]
        for p in (original/"outputs").glob("URBANNAV_STEP%02d_*"%k):
            m=p/"review/package_manifest.json"
            if m.is_file() and not p.is_symlink() and sha(m)==pin:
                matches.append(p)
        require(len(matches)==1,"Exact reviewed Step %02d package missing or ambiguous: %s"%(k,matches))
        p=matches[0]; answer[k]=p
        manifest=read_json(p/"review/package_manifest.json")
        entries=[r for r in manifest["files"] if k!=1 or Path(r["path"]).name=="imu_native.npz"]
        require(len(entries)==binding["source_inputs"][str(k)]["verified_files"],"Input manifest count differs: Step "+str(k))
        require(len({r["path"] for r in entries})==len(entries),"Duplicate input path")
        # The existing original replay validates every selected byte again.
        # Verify path safety and identities now, so source directories are read-only.
        for r in entries:
            f=safe(p,r["path"])
            require(f.is_file() and f.stat().st_size==r["size_bytes"] and sha(f)==r["sha256"],
                    "Changed input asset: "+str(f))
        info[str(k)]={"folder":p.relative_to(original).as_posix(),"manifest_sha256":pin,
                      "verified_files":len(entries),"files":entries}
        emit("UrbanNav Step %02d: exact input package verified, %d files"%(k,len(entries)))
    cases=answer[3]/"offline_only/case_manifest.csv"
    require(sha(cases)==CASE_PIN,"UrbanNav case manifest differs from Phase 3B")
    require(len(table(cases))==384,"UrbanNav case population differs")
    dump(base/"URBANNAV_INPUT_BINDINGS.json",info)
    return answer

def compare_npz(new,old,keys,old_pin=None):
    # Compare the complete operational decision and support arrays, not just rounded totals.
    import numpy as np
    require(new.is_file() and old.is_file(),"Missing generated or historical trace")
    old_hash=sha(old)
    if old_pin is not None:
        require(old_hash==old_pin,"Previously reviewed trace changed: "+str(old))
    with np.load(new,allow_pickle=False) as a, np.load(old,allow_pickle=False) as b:
        details={key:bool(key in a.files and key in b.files and np.array_equal(a[key],b[key])) for key in keys}
    return dict(fields=details,exact=all(details.values()),old_sha256=old_hash,new_sha256=sha(new),
                historical_pin_verified=old_pin is not None)

def copy_report(src,base,name):
    require(src.is_file(),"Missing review evidence: "+str(src))
    shutil.copyfile(src,base/name)

URBAN_TRACE_PINS = {'CUSUM': '5f0105c9b0a679b61536ed91682e1d5de671958cdfb0377496c1c0c9b7a8dbcd', 'EWMA': '73e41b0699599d19a9c2f461cf38cde242479f37f05f6fe8fbb4843da414b7ec', 'SR': 'd1a85b3592bbcf976e75a98d0ebc03b06c80ae39afd5c9fa0f16372f64726824', 'DIRECT': 'c6ae5e13b6e9c74f31282f329f02bd42f25d91975dcb9f5fd56990c88f7d49b4', 'MLP': '1ead824ae9fb0d007d33410afe369a7dd062627dd9fd987954ee7c2e4ff8a062', 'MLP_BROADER': 'a50e25658d2a12b80de45063314a6071ff3930369595eb5a6f16170dbab61968', 'CFC': '9fcc04ae5fcd1441b0a82c3c8c038a92649e07e57f481ebaa7033628b98cdfd2', 'CFC_BROADER': '33d71d3028931aad166760204df75663ea9810550a7dfc4ff46cf9678106fcf1', 'MA': '79741a4d12b4677035ec55c48ece9235a48866a481d1c0fc0833a21d36806fbe', 'PADS': '825bffd2e7803697b3bab2b367266daa3951654552b7a17fb5a385e3a7f37f6b', 'PROPOSED': '3dae3f921b5246f9a0a7c7220a5b973b621da19557bca174984abf7d02154023'}
STEREO_TRACE_PINS = {'IMU': 'fe7e6dfd6f1774d16ba5402c7ff5c84e4e1b7c56100a8a8f2820a4ec0d659f13', 'CUSUM': 'dfea11346f3e8fa65159e9488d612cb5cc571c52cbdeda3a81a32fc14d2f189c', 'PTC': 'e1c5f7fb52553875f04ef61b95fff78fedaff04b6611b632b5b2bdcdcc5d4198', 'STEREO': 'efb4a6f3a06c16337872f271a2ad1c999ce28234fb14110808459d6cdb495e46'}

def urban(original,workspace,base,env):
    tool=workspace/"tools/urbannav_step12"
    step=resolve_step_packages(original,workspace,base)
    # Use the original Windows numerical preflight, then the exact three commands
    # invoked by run_comparison.py. Short output paths avoid nested ZIP copies.
    child([tool/"windows_probe.py","--output",base/"p"],workspace,base/"URBAN_PREFLIGHT.log",env)
    require(read_json(base/"p/PROBE_RESULT.json")["passed"],"Windows numerical preflight failed")
    copy_report(base/"p/PROBE_RESULT.json",base,"URBAN_PROBE_RESULT.json")
    copy_report(base/"p/ENVIRONMENT_BEFORE_IMPORT.json",base,"URBAN_ENVIRONMENT.json")
    command=[tool/"replay_locked.py","--project-root",workspace,"--output-root",base/"u"]
    for k,p in step.items():
        command.extend(["--step%02d-dir"%k,p])
    child(command,workspace,base/"URBAN_REPLAY.log",env)
    run=one_folder(base/"u","U12F_*")
    require(read_json(run/"run_manifest.json")["status"]=="COMPLETED_REQUIRES_REVIEW","Frozen UrbanNav replay incomplete")
    require(read_json(run/"review/FROZEN_REPRODUCTION_CHECK.json")["passed"],"Locked nine-row check failed")
    child([tool/"original_controls.py",run],workspace,base/"URBAN_CONTROLS.log",env)
    child([tool/"audit_results.py",run],workspace,base/"URBAN_RECOUNT.log",env)
    audit=read_json(run/"review/INDEPENDENT_AUDIT.json")
    require(audit["passed"] and audit["methods"]==11 and audit["attack_case_recounts"]==4224,"UrbanNav independent recount incomplete")
    require(read_json(run/"review/ORIGINAL_NEURAL_CONTROLS.json")["passed"],"Original strong controls not retained")
    combined=run/"comparison_with_original_controls/URBANNAV_COMPARISON.csv"
    rows=table(combined)
    require(len(rows)==11 and {r["method"] for r in rows}==set(URBAN_EXPECTED),"Unexpected UrbanNav comparison population")
    checks=[]
    for row in rows:
        m=row["method"]
        if m in ("MLP","CFC"):
            rel="original_control_decisions/"+m+".npz"
        else:
            rel="decisions/"+m.replace("_BROADER","")+".npz"
        details=compare_npz(run/rel,original/URBAN_OLD/rel,
                 ("time_ns","stream_ids","shape","alarm_bits","available_bits"),URBAN_TRACE_PINS.get(m))
        actual=row_key(row)
        rec=dict(method=m,actual=actual,reference=URBAN_EXPECTED[m],
                 metric_match=actual==URBAN_EXPECTED[m],trace=details,cases=int(row["cases"]))
        checks.append(rec)
        emit("UrbanNav",m,actual,"METRICS",rec["metric_match"],"TRACE",details["exact"])
    dump(base/"URBANNAV_CHECKS.json",checks)
    for p,n in [(combined,"URBANNAV_COMPARISON.csv"),(combined.with_suffix(".tex"),"URBANNAV_COMPARISON.tex"),
                (run/"review/INDEPENDENT_RECOUNT.csv","URBANNAV_INDEPENDENT_RECOUNT.csv"),
                (run/"review/INDEPENDENT_AUDIT.json","URBANNAV_INDEPENDENT_AUDIT.json"),
                (run/"review/FROZEN_REPRODUCTION_CHECK.json","URBANNAV_FROZEN_CHECK.json"),
                (run/"review/ORIGINAL_NEURAL_CONTROLS.json","URBANNAV_CONTROLS_CHECK.json"),
                (run/"run_manifest.json","URBANNAV_RUN_MANIFEST.json"),
                (run/"results/CASE_METRICS.csv","URBANNAV_CASE_METRICS.csv")]:
        copy_report(p,base,n)
    require(all(r["metric_match"] and r["trace"]["exact"] and r["cases"]==384 for r in checks),"UrbanNav metric/trace mismatch")
    return dict(passed=True,comparison_rows=11,paper_rows=9,matched_rows=11,pinned_historical_traces=11,
                full_trace_matches=11,independent_case_recounts=4224,
                proposed_observed_metrics=next(r["actual"] for r in checks if r["method"]=="PROPOSED"),
                scope="Fresh locked inference from exact prepared Step 01-04 packages, no training or raw ROS decoding.")

def stereo(original,workspace,base,env):
    tool=workspace/"tools/texcup_visual_baselines"
    # Source runner validates both nested package manifests, frozen models and camera factors,
    # runs algorithm unit tests and independently recounts every generated trace.
    child([tool/"run_comparison.py","--output-root",base/"v"],workspace,base/"STEREO_REPLAY.log",env)
    run=one_folder(base/"v","TEX_VO_*")
    manifest=read_json(run/"RUN_MANIFEST.json")
    require(manifest["status"]=="COMPLETED_REQUIRES_REVIEW" and manifest["original_rows_reproduced"],"Stereo replay incomplete")
    require(not manifest["refit_baselines"] and not manifest["native_images_recomputed"],"Unexpected stereo experiment mode")
    require(manifest["unit_checks"]>0,"Stereo algorithm tests missing")
    audit=read_json(run/"results/BASELINE_AND_COMPARISON_VALIDATION.json")
    require(audit["passed"] and audit["methods_recounted"]==4 and audit["attack_case_recounts"]==1536,"Stereo independent recount incomplete")
    # Stereo trace ordering is bound by the 384-case manifest plus one normal history.
    c=read_json(run/"results/ATTACK_CASES.json")
    old_cases=read_json(original/STEREO_OLD/"results/ATTACK_CASES.json")
    require(len(c)==384 and c==old_cases,"Stereo case identities differ from historical run")
    combined=run/"results/VISUAL_BASELINE_COMPARISON.csv"
    rows=table(combined)
    require(len(rows)==4 and {r["method"] for r in rows}==set(STEREO_EXPECTED),"Unexpected stereo comparison population")
    checks=[]
    for row in rows:
        m=row["method"]; n=m+"_DECISIONS.npz"
        details=compare_npz(run/"results"/n,original/STEREO_OLD/"results"/n,("time_ns","alarm","available"),STEREO_TRACE_PINS[m])
        actual=row_key(row)
        rec=dict(method=m,actual=actual,reference=STEREO_EXPECTED[m],
                 metric_match=actual==STEREO_EXPECTED[m],trace=details,cases=int(row["cases"]))
        checks.append(rec)
        emit("Stereo",m,actual,"PAPER",rec["metric_match"],"TRACE",details["exact"])
        copy_report(run/"results"/(m+"_INDEPENDENT_CASE_METRICS.json"),base,"STEREO_"+m+"_CASE_METRICS.json")
    dump(base/"STEREO_CHECKS.json",checks)
    for p,n in [(combined,"STEREO_COMPARISON.csv"),(run/"RUN_MANIFEST.json","STEREO_RUN_MANIFEST.json"),
                (run/"results/BASELINE_AND_COMPARISON_VALIDATION.json","STEREO_VALIDATION.json"),
                (run/"results/ORIGINAL_DETECTORS_VALIDATION.json","STEREO_ORIGINAL_VALIDATION.json"),
                (run/"results/PAIRED_CLEAN_REPLAY_CHECKS.csv","STEREO_PAIRED_REPLAY.csv"),(run/"UNIT_CHECKS.log","STEREO_UNIT_CHECKS.log")]:
        copy_report(p,base,n)
    require(all(r["metric_match"] and r["trace"]["exact"] and r["cases"]==384 for r in checks),"Stereo metric/trace mismatch")
    return dict(passed=True,comparison_rows=4,matched_rows=4,full_trace_matches=4,
                independent_case_recounts=1536,unit_checks=manifest["unit_checks"],
                scope="Fresh detector inference from frozen image-derived stereo factors and GNSS/IMU assets, no image reprocessing or training.")
