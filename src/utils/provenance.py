"""Bounded source/path inventories and self-checking diagnostic packages."""
from __future__ import annotations

import hashlib
import json
import os
import errno
import shutil
import subprocess
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SETUP_FILES = (
    ".gitignore", "pyproject.toml", "requirements.lock", "main.py",
    "configs/paths.yaml", "configs/project.yaml", "configs/experiments/paper_suite.yaml",
    "src/__init__.py", "src/utils/__init__.py", "src/config.py", "src/contracts.py",
    "src/utils/reproducibility.py", "src/utils/provenance.py",
    "src/utils/run_logging.py", "src/pipeline.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_with_retry(source: Path, destination: Path, attempts=20) -> None:
    """Wait briefly for sharing/access locks, preserving the previous target."""
    for attempt in range(attempts):
        try:
            os.replace(str(source), str(destination))
            return
        except OSError as error:
            retryable = (isinstance(error, PermissionError)
                or getattr(error, 'winerror', None) in (5, 32, 33)
                or error.errno in (errno.EACCES, errno.EPERM, errno.EBUSY))
            if not retryable or attempt == attempts - 1:
                raise
            time.sleep(min(.02 * (2 ** min(attempt, 4)), .25))


def write_json(path: Path, value) -> None:
    path = Path(path)
    payload = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                         allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.json-', suffix='.tmp', dir=str(path.parent))
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8', newline='\n') as stream:
            stream.write(payload)
        _replace_with_retry(temporary, path)
    finally:
        try:
            temporary.unlink()
        except OSError:
            pass


def protected_snapshot(path: Path, limit=200) -> dict:
    """Metadata only: never open dataset/archive file contents or recurse."""
    result = {"path": str(path), "exists": path.exists(),
              "scope": "top-level metadata only; no file-content hashes"}
    if not path.is_dir():
        result.update(is_directory=False, entries=[], truncated=False)
        return result
    entries = []
    truncated = False
    with os.scandir(str(path)) as scan:
        for entry in scan:
            if len(entries) >= limit:
                truncated = True
                break
            try:
                st = entry.stat(follow_symlinks=False)
                entries.append({"name": entry.name, "is_dir": entry.is_dir(follow_symlinks=False),
                                "is_symlink": entry.is_symlink(), "size_bytes": st.st_size,
                                "mtime_ns": st.st_mtime_ns})
            except OSError as error:
                entries.append({"name": entry.name, "error": str(error)})
    entries.sort(key=lambda x: x["name"])
    result.update(is_directory=True, entries=entries, truncated=truncated)
    result["snapshot_sha256"] = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return result


def source_inventory(root: Path, expected_files, max_files=2000, max_bytes=5242880) -> dict:
    names = set(SETUP_FILES)
    truncated = False
    for dirname in ("src", "configs", "tests"):
        start = root / dirname
        if not start.is_dir() or start.is_symlink():
            continue
        for directory, subdirs, filenames in os.walk(str(start), followlinks=False):
            subdirs[:] = sorted(d for d in subdirs if not d.startswith(".")
                                and d != "__pycache__" and not (Path(directory) / d).is_symlink())
            for filename in sorted(filenames):
                path = Path(directory) / filename
                if path.suffix not in (".py", ".yaml", ".yml", ".toml", ".lock", ".md", ".json"):
                    continue
                if len(names) >= max_files:
                    truncated = True
                    break
                names.add(path.relative_to(root).as_posix())
            if truncated:
                break
        if truncated:
            break
    rows = []
    for name in sorted(names):
        path = root / name
        row = {"path": name, "exists": path.is_file(), "is_symlink": path.is_symlink()}
        if path.is_file() and not path.is_symlink():
            row["size_bytes"] = path.stat().st_size
            if row["size_bytes"] <= max_bytes:
                row["sha256"] = sha256_file(path)
            else:
                row["hash_skipped"] = "size_limit"
        rows.append(row)
    identity = [{k: r[k] for k in ("path", "sha256", "size_bytes", "exists") if k in r} for r in rows]
    expected = [{"path": name, "exists": (root / name).is_file(),
                 "size_bytes": (root / name).stat().st_size if (root / name).is_file() else None}
                for name in expected_files]
    return {"files": rows, "inventory_truncated": truncated,
            "source_identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            "expected_scaffold_files": expected,
            "missing_expected_files": [x["path"] for x in expected if not x["exists"]],
            "scope": "project code/configuration/tests only; no data/test/model recursion"}


def git_identity(root: Path) -> dict:
    if shutil.which("git") is None:
        return {"available": False, "reason": "git_not_on_PATH"}

    def call(*args):
        return subprocess.run(["git", "-C", str(root)] + list(args), capture_output=True,
                              text=True, encoding="utf-8", errors="replace", timeout=8)
    try:
        top = call("rev-parse", "--show-toplevel")
        if top.returncode:
            return {"available": True, "is_repository": False}
        if Path(top.stdout.strip()).resolve() != root.resolve():
            return {"available": True, "is_repository": False,
                    "reason": "parent_repository_ignored"}
        commit = call("rev-parse", "HEAD")
        state = call("status", "--porcelain", "--untracked-files=no")
        return {"available": True, "is_repository": True,
                "commit": commit.stdout.strip() if commit.returncode == 0 else None,
                "tracked_dirty": bool(state.stdout.strip()) if state.returncode == 0 else None,
                "untracked_files_not_listed": True}
    except (OSError, subprocess.SubprocessError) as error:
        return {"available": True, "audit_error": str(error)}



def snapshot_source(root, run_dir):
    names = set(SETUP_FILES)
    for directory in ('src', 'configs', 'tests'):
        for path in (root / directory).rglob('*'):
            if path.is_file() and not path.is_symlink() and path.suffix in ('.py', '.yaml', '.toml') and '__pycache__' not in path.parts:
                names.add(path.relative_to(root).as_posix())
    for path in (root/'models/frozen_reference').rglob('*'):
        if path.is_file() and not path.is_symlink():names.add(path.relative_to(root).as_posix())
    rows = []
    for name in sorted(names):
        source = root / name
        if source.is_file() and not source.is_symlink() and source.stat().st_size:
            target = run_dir / 'code_snapshot' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(source), str(target))
            rows.append(dict(path=name,sha256=sha256_file(target),size_bytes=target.stat().st_size))
    write_json(run_dir / 'audit' / 'source_snapshot.json', rows)
    return rows


def make_review_zip(run_dir, run_id):
    review=run_dir/'review';review.mkdir(exist_ok=True)
    archive=review/(run_id+'_REVIEW.zip'); package_manifest=review/'package_manifest.json';receipt_path=review/'archive_receipt.json'
    files=[];omitted=[]
    for path in sorted(run_dir.rglob('*')):
        if not path.is_file() or path.is_symlink() or path in (archive,package_manifest,receipt_path):continue
        name=path.relative_to(run_dir).as_posix()
        if name.startswith(('foundation/operational/RTK/cases/','inference/full/','representations/full/')) or (name.startswith('external/prepared/') and '/full/' in name):
            omitted.append(dict(path=name,sha256=sha256_file(path),size_bytes=path.stat().st_size))
        else:files.append(path)
    scope=review/'archive_scope.json'
    write_json(scope,dict(all_case_metrics_events_and_audit_reports_included=True,
                         normalized_readout_cache_complete=len(list((run_dir/'predictions').glob('*/*.npz')))==9,
                         policy_input_cache_complete=len(list((run_dir/'policy_inputs').glob('*.npz')))==3,
                         omitted_operational_case_files=[r for r in omitted if r['path'].startswith('foundation/')],
                         omitted_inference_array_files=[r for r in omitted if r['path'].startswith('inference/')],
                         omitted_representation_files=[r for r in omitted if r['path'].startswith('representations/')],
                         omitted_external_input_arrays=[r for r in omitted if r['path'].startswith('external/')],
                         note='All events, case metrics, audit reports, predictions/ and policy_inputs/ caches are included when produced. Full operational/inference arrays remain in the run directory and are bound by hashes. Cache completeness flags are false for incomplete runs.'))
    if scope not in files:files.append(scope)
    entries=[dict(path=p.relative_to(run_dir).as_posix(),size_bytes=p.stat().st_size,sha256=sha256_file(p)) for p in files]
    write_json(package_manifest,dict(run_id=run_id,files=entries,manifest_excludes_itself_and_archive=True))
    with zipfile.ZipFile(str(archive),'w',zipfile.ZIP_DEFLATED) as z:
        for path in files+[package_manifest]:z.write(str(path),path.relative_to(run_dir).as_posix())
    with zipfile.ZipFile(str(archive)) as z:
        if z.testzip() is not None:raise RuntimeError('Review archive CRC failure')
        for row in entries:
            data=z.read(row['path'])
            if len(data)!=row['size_bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise RuntimeError('Review archive content mismatch: '+row['path'])
    receipt=dict(path=str(archive),size_bytes=archive.stat().st_size,sha256=sha256_file(archive),verified=True)
    write_json(receipt_path,receipt)
    return receipt
