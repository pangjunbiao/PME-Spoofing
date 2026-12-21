"""Local utilities; writes are restricted to the new result directory."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def canonical_hash(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                      default=json_default, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True,
                               default=json_default, allow_nan=False) + '\n',
                    encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def bool_value(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if str(value).lower() not in ('true', 'false', '1', '0'):
        raise ValueError('Unrecognized boolean: ' + str(value))
    return str(value).lower() in ('true', '1')
