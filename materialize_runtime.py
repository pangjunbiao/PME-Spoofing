"""Private PME-GSD runtime materializer; no experiments, network or Git."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe(root, value):
    require(isinstance(value, str) and value and "\\" not in value and ":" not in value,
            "Unsafe relative pathname: " + str(value))
    p = PurePosixPath(value)
    require(not p.is_absolute() and p.as_posix() == value and ".." not in p.parts
            and all(x.casefold() != ".git" for x in p.parts),
            "Unsafe relative pathname: " + value)
    root = root.resolve()
    f = root.joinpath(*p.parts)
    require(root in f.resolve().parents and f.resolve() == f and not f.is_symlink(),
            "Linked or escaped path: " + value)
    return f


def checked(path, item):
    require(path.is_file() and path.stat().st_size == item["bytes"]
            and sha(path) == item["sha256"],
            "Missing or changed file: " + str(path))


def validate_entries(rows):
    seen = set()
    for row in rows:
        path = row["path"]
        require(path.casefold() not in seen, "Duplicate or case-colliding path: " + path)
        seen.add(path.casefold())
        require(row["layer"] in ("repo", "assets"), "Unknown layer")
        require(isinstance(row["bytes"], int) and row["bytes"] >= 0,
                "Bad size: " + path)
        require(len(row["sha256"]) == 64 and all(x in "0123456789abcdef" for x in row["sha256"]),
                "Bad hash: " + path)
    return sum(row["bytes"] for row in rows)


def materialize(repo, assets, destination, check_only=False):
    repo, assets, destination = (Path(p).resolve() for p in (repo, assets, destination))
    require(repo.is_dir() and assets.is_dir() and repo != assets,
            "Repository or private asset directory missing")
    require(repo not in assets.parents and assets not in repo.parents, "Keep layers separate")
    manifest = repo / "runtime_manifest.json"
    pin = (repo / "runtime_manifest.sha256").read_text(encoding="utf-8").strip()
    require(sha(manifest) == pin, "Runtime manifest checksum differs")
    obj = json.loads(manifest.read_text(encoding="utf-8"))
    require(obj["schema"] == 1, "Unknown manifest schema")
    rows = obj["files"]
    total = validate_entries(rows)
    require(len(rows) == obj["file_count"] and total == obj["total_bytes"],
            "Manifest totals differ")
    roots = {"repo": repo, "assets": assets}
    for i, row in enumerate(rows, 1):
        checked(safe(roots[row["layer"]], row["path"]), row)
        if i % 250 == 0 or i == len(rows):
            print("Verified layer files:", i, "/", len(rows), flush=True)
    if check_only:
        print("LAYER_CHECK_PASSED")
        return
    require(not destination.exists() and destination.parent.is_dir(),
            "Destination must be a NEW directory with an existing parent")
    require(all(destination != root and root not in destination.parents
                and destination not in root.parents for root in roots.values()),
            "Destination must be separate from both layers")
    require(shutil.disk_usage(str(destination.parent)).free >= total + 64 * 1024**2,
            "Not enough free disk space for a runtime copy")
    destination.mkdir(exist_ok=False)
    for i, row in enumerate(rows, 1):
        target = safe(destination, row["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        require(not target.exists(), "Destination collision")
        shutil.copyfile(safe(roots[row["layer"]], row["path"]), target)
        checked(target, row)
        if i % 250 == 0 or i == len(rows):
            print("Materialized and verified:", i, "/", len(rows), flush=True)
    print("RUNTIME_MATERIALIZED_NOT_EXPERIMENT_TESTED")
    print("Runtime:", destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if not args.check_only and args.destination is None:
        parser.error("--destination is required except with --check-only")
    repo = Path(__file__).resolve().parent
    materialize(repo, args.assets, args.destination or repo.parent / "unused", args.check_only)


if __name__ == "__main__":
    main()
