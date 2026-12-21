"""Atomic Windows-compatible output and verified inspection archives."""
import contextlib, csv, hashlib, json, os, tempfile, time, zipfile
from pathlib import Path

def require(ok, message):
    if not ok:
        raise ValueError(message)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                    separators=(',', ':')).encode()).hexdigest()

def replace_retry(source, target):
    for attempt in range(20):
        try:
            os.replace(str(source), str(target))
            return
        except OSError as e:
            if (e.errno not in (1, 13, 16) and getattr(e, 'winerror', None) not in (5, 32, 33)) or attempt == 19:
                raise
            time.sleep(min(.025 * 2 ** min(attempt, 4), .4))

@contextlib.contextmanager
def atomic_file(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.joint-', suffix='.tmp', dir=str(path.parent))
    try:
        kwargs = {} if binary else dict(encoding='utf-8', newline='')
        with os.fdopen(fd, 'wb' if binary else 'w', **kwargs) as f:
            yield f
            f.flush()
        replace_retry(tmp, path)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

def write_json(path, obj):
    with atomic_file(path) as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with atomic_file(path) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def review_zip(out):
    out = Path(out)
    paths = [p for p in out.rglob('*') if p.is_file() and not p.is_symlink()
             and p.relative_to(out).parts[0] not in ('_cache', 'review')
             and not any(x.startswith('.') for x in p.relative_to(out).parts)
             and p.name != 'REVIEW_CONTENTS.json']
    ledger = [dict(path=p.relative_to(out).as_posix(), sha256=digest(p), size_bytes=p.stat().st_size) for p in sorted(paths)]
    audit = out / 'audit/REVIEW_CONTENTS.json'
    write_json(audit, dict(files=ledger, omitted='Large mmap input caches; original parent inputs remain hash-bound',
                          full_decisions_and_case_metrics_included=True))
    archive = out / 'review' / (out.name + '_REVIEW.zip')
    with atomic_file(archive, binary=True) as f:
        with zipfile.ZipFile(f, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in paths + [audit]:
                z.write(str(p), p.relative_to(out).as_posix())
    with zipfile.ZipFile(str(archive)) as z:
        require(z.testzip() is None, 'REVIEW ZIP CRC failure')
        for r in ledger:
            data = z.read(r['path'])
            require(len(data) == r['size_bytes'] and hashlib.sha256(data).hexdigest() == r['sha256'],
                    'REVIEW ZIP content mismatch: ' + r['path'])
    write_json(archive.parent / 'REVIEW_RECEIPT.json', dict(path=str(archive), sha256=digest(archive), verified=True))
    return archive
