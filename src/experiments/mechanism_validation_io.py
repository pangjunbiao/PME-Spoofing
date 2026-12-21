"""Read-only provenance, storage and offline summaries; no detector implementation."""

import argparse

import csv

import hashlib

import importlib.util

import json

import logging

import os

import platform

import sys

import tempfile

import time

import traceback

import uuid

import zipfile

from datetime import datetime, timezone

from pathlib import Path

import numpy as np

ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')

PINS = {
    'foundation': ('VERIFIED_DATA_AND_CAUSAL_IMU_FOUNDATION_20261201T054612544538Z_40c8ac',
        '89c686e061d3955be2485b5d146e1041a184be738a3e87de7f509bb4d18e5c87',
        'review/package_manifest.json', 'e7292e27a77e30ada8b604416f0e85e13fce586a8e34983d0f3867b27714bf71'),
    'learning': ('LEARNING_BASELINES_AND_MATCHED_CONTROLS_20261201T153746567402Z_43bf36',
        'fbc94272fda3b4696bc750b09419f5aeb9c0916647997cbd07a0f64116498f8e',
        'review/package_manifest.json', 'b88fa47e2bff74b984f65abfd44daf5a1dd6378c22ac7208dc6a4348c894385f'),
    'backbone': ('TEX-CUP_EFFECT_ACROSS_BACKBONES_20261203T231349656421Z_22c74a',
        'dfd234bdc9da4b597c5ff6767af7198cb3a5051322a0921f77ac6aa93144a93e',
        'review/package_manifest.json', '682918017de01243e398d9801f13411a4149dba2a70f68c95ea1bcba8d23ac8c'),
    'B': ('TEX-CUP_COMPONENT_ABLATIONS_R2_20261207T031116931147Z_caebbb',
        '1b2e2f26d0eb5837ddb8bf11260db628745c9506412e26217c10bf86dd5e1620',
        'audit/REVIEW_CONTENTS.json', 'c50ed066199182a0fcb8638141a00fa5c15aeb44f4934cfd78600ef7a9008b5e')}

def require(ok, message):
    if not bool(ok):
        raise ValueError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def replace_retry(source, target):
    for attempt in range(10):
        try:
            os.replace(str(source), str(target))
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05 * (attempt + 1))

def atomic_bytes(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.scale-alarm-', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(content)
        replace_retry(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

def write_json(path, value):
    atomic_bytes(path, (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8'))

def write_csv(path, rows, fields=None):
    import io
    require(bool(rows) or bool(fields), 'Empty result table needs explicit headers: ' + str(path))
    fields = list(fields) if fields is not None else list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode('utf-8-sig'))

def arrays(path):
    with np.load(str(path), allow_pickle=False) as a:
        return {k: a[k] for k in a.files}

def save_npz(path, data):
    import io
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **data)
    atomic_bytes(path, buffer.getvalue())

class Parent:
    """Read-only access to content-hashed, explicitly accepted runs."""
    def __init__(self, root, pin, log):
        run, run_sha, index, index_sha = pin
        self.folder = Path(root) / 'outputs' / run
        self.used = {}
        for name, wanted in (('run_manifest.json', run_sha), (index, index_sha)):
            path = self.folder / name
            require(path.is_file() and not path.is_symlink() and sha(path) == wanted,
                    'Accepted parent missing or changed: ' + str(path))
        status = json.loads((self.folder / 'run_manifest.json').read_text(encoding='utf-8'))
        require(status['exit_code'] == 0, 'Parent was not completed: ' + run)
        rows = json.loads((self.folder / index).read_text(encoding='utf-8'))['files']
        self.entries = {r['path']: r for r in rows}
        require(len(rows) == len(self.entries), 'Duplicate artifact names in ' + run)
        self.identity = dict(run_id=run, manifest_sha256=run_sha, index=index, index_sha256=index_sha)
        log.info('Accepted parent identity verified: %s', run)

    def file(self, name, purpose='FROZEN_INPUT'):
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts and '\\' not in name, 'Unsafe input path')
        row = self.entries.get(name)
        path = self.folder / rel
        require(row is not None and path.is_file() and not path.is_symlink(), 'Required input absent: ' + str(path))
        require(path.stat().st_size == row['size_bytes'] and sha(path) == row['sha256'], 'Input content changed: ' + str(path))
        self.used[name] = dict(path=name, sha256=row['sha256'], purpose=purpose)
        return path

    def json(self, name):
        return json.loads(self.file(name).read_text(encoding='utf-8'))

    def csv(self, name):
        with self.file(name).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))

    def arrays(self, name):
        return arrays(self.file(name))

    def record(self):
        return dict(self.identity, used_artifacts=list(self.used.values()))

def distance(age, case, recipe):
    age = np.asarray(age, float)
    def smooth(a, rise):
        x = np.clip(a / rise, 0., 1.)
        return np.where(a <= 0., 0., np.where(a >= rise, a - rise / 2., rise * (x**3 - .5 * x**4)))
    family = case['family']
    if family == 'LINEAR_RAMP_CONTROL':
        value = np.maximum(age, 0.)
    else:
        require(family in ('SMOOTH_RAMP', 'SMOOTH_RATE_CHANGE'), 'Unknown attack profile')
        value = smooth(age, recipe['ramp_up_s'])
        if family == 'SMOOTH_RATE_CHANGE':
            value += (recipe['rate_change_multiplier'] - 1.) * smooth(
                age - recipe['rate_change_start_s'], recipe['rate_change_transition_s'])
    return float(case['nominal_plateau_rate_mps']) * value

def crossing(case, recipe, metres=5.):
    lo, hi = 0., 2. * metres / float(case['nominal_plateau_rate_mps']) + recipe['ramp_up_s'] + 1.
    require(float(distance(hi, case, recipe)) >= metres, 'Attack deadline is not bracketed')
    for unused in range(80):
        mid = (lo + hi) / 2.
        if float(distance(mid, case, recipe)) < metres:
            lo = mid
        else:
            hi = mid
    return int(case['protocol_onset_ns']) + int(round(hi * 1e9))

def inverse_score(z, bins, transform):
    b = np.clip(np.nan_to_num(bins, nan=0.).astype(int), 0, 2)
    return np.expm1(z * np.asarray(transform['scales'])[b] + np.asarray(transform['centers'])[b])

def finite_median(values):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(np.median(values)) if len(values) else None

def describe(values):
    v = np.asarray([x for x in values if x is not None], float)
    return dict(n=len(v), q25=float(np.quantile(v, .25)) if len(v) else None,
                median=float(np.median(v)) if len(v) else None,
                q75=float(np.quantile(v, .75)) if len(v) else None)

def summarize(raw, cases, recipe, role):
    lookup = {c['case_id']: c for c in cases}
    rows = []
    floor_rows = []
    for i, case_id in enumerate(raw['stream_ids'][1:], 1):
        c = lookup[str(case_id)]
        t = raw['time_ns']
        supported = raw['available'][i] & (t > int(c['protocol_onset_ns'])) & (t < crossing(c, recipe))
        joint = supported & raw['available'][0]
        finite = np.ones(t.shape, dtype=bool)
        for key in ('ordinary_raw', 'protected_raw', 'ordinary_scale', 'protected_scale', 'floor'):
            finite &= np.isfinite(raw[key][i]) & np.isfinite(raw[key][0])
        finite &= (raw['ordinary_scale'][i] > 0.) & (raw['ordinary_scale'][0] > 0.)
        finite &= (raw['protected_scale'][i] > 0.) & (raw['protected_scale'][0] > 0.) & (raw['floor'][i] > 0.)
        use = joint & finite
        n = int(use.sum())
        p, o = raw['protected_scale'][i], raw['ordinary_scale'][i]
        p0, o0 = raw['protected_scale'][0], raw['ordinary_scale'][0]
        pf, of = raw['protected_floor_active'][i], raw['ordinary_floor_active'][i]
        no_floor = use & ~pf & ~of
        nonzero = use & (raw['numerator'][i] > 1e-8)
        row = dict(role=role, case_id=str(case_id), family=c['family'], direction=c['direction'],
            nominal_plateau_rate_mps=float(c['nominal_plateau_rate_mps']), onset_group_id=c['onset_group_id'],
            supported_pre5m_windows=int(supported.sum()), valid_paired_windows=n,
            clean_unsupported_pre5m_windows=int((supported & ~raw['available'][0]).sum()),
            nonfinite_paired_windows=int((joint & ~finite).sum()),
            both_unfloored_windows=int(no_floor.sum()),
            ordinary_inflation=finite_median((o / o0)[use]), protected_inflation=finite_median((p / p0)[use]),
            # This ratio cancels the exactly common numerator. Zero-numerator rows are excluded only from this ratio.
            evidence_ratio=finite_median((o / p)[nonzero]),
            unfloored_evidence_ratio=finite_median((raw['ordinary_raw'][i] / np.maximum(raw['protected_raw'][i], 1e-30))[no_floor & nonzero]),
            ordinary_raw_change=finite_median((raw['ordinary_raw'][i] - raw['ordinary_raw'][0])[use]),
            protected_raw_change=finite_median((raw['protected_raw'][i] - raw['protected_raw'][0])[use]),
            protected_raw_paired_change=finite_median((raw['protected_raw'][i] - raw['protected_raw'][0])[use]),
            protected_raw_ratio=finite_median((raw['protected_raw'][i] / np.maximum(raw['protected_raw'][0], 1e-30))[use & (raw['protected_raw'][0] > 1e-8)]),
            protected_floor_fraction=float(pf[use].mean()) if n else None,
            ordinary_floor_fraction=float(of[use].mean()) if n else None)
        rows.append(row)
        for name, mask in (('both_floored', pf & of), ('protected_only', pf & ~of),
                           ('ordinary_only', ~pf & of), ('neither_floored', ~pf & ~of)):
            floor_rows.append(dict(role=role, case_id=str(case_id), stratum=name, windows=int((use & mask).sum())))
    groups = []
    for family in ('ALL', 'SMOOTH_RAMP', 'SMOOTH_RATE_CHANGE', 'LINEAR_RAMP_CONTROL'):
        chosen = [r for r in rows if family == 'ALL' or r['family'] == family]
        item = dict(role=role, family=family, cases=len(chosen),
            supported_cases=sum(r['supported_pre5m_windows'] > 0 for r in chosen),
            supported_windows=sum(r['supported_pre5m_windows'] for r in chosen),
            both_unfloored_cases=sum(r['unfloored_evidence_ratio'] is not None for r in chosen))
        for key in ('ordinary_inflation', 'protected_inflation', 'evidence_ratio', 'unfloored_evidence_ratio',
                    'ordinary_raw_change', 'protected_raw_change', 'protected_floor_fraction', 'ordinary_floor_fraction'):
            for stat, value in describe([r[key] for r in chosen]).items():
                item[key + '_' + stat] = value
        # Window-weighted floor rates are explicitly distinguished from case medians.
        total = sum(r['valid_paired_windows'] for r in chosen)
        for key in ('protected', 'ordinary'):
            count = sum(round(r[key + '_floor_fraction'] * r['valid_paired_windows'])
                        for r in chosen if r[key + '_floor_fraction'] is not None)
            item[key + '_floor_windows'] = count
            item[key + '_floor_window_fraction'] = count / total if total else None
        groups.append(item)
    normal_ok = raw['available'][0]
    normal = dict(role=role, unique_supported_normal_windows=int(normal_ok.sum()),
        protected_floor_windows=int((normal_ok & raw['protected_floor_active'][0]).sum()),
        ordinary_floor_windows=int((normal_ok & raw['ordinary_floor_active'][0]).sum()))
    return rows, groups, floor_rows, normal

def make_review(out):
    folder = out / 'review'
    folder.mkdir(exist_ok=True)
    files = [p for p in sorted(out.rglob('*')) if p.is_file() and 'review' not in p.relative_to(out).parts
             and p.relative_to(out).as_posix() != 'audit/REVIEW_CONTENTS.json']
    rows = [dict(path=p.relative_to(out).as_posix(), size_bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    write_json(out / 'audit/REVIEW_CONTENTS.json', dict(files=rows, all_case_mechanism_records_included=True))
    target = folder / (out.name + '_REVIEW.zip')
    temporary = folder / ('.archive-' + uuid.uuid4().hex + '.zip')
    with zipfile.ZipFile(str(temporary), 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(str(p), p.relative_to(out).as_posix())
        z.write(str(out / 'audit/REVIEW_CONTENTS.json'), 'audit/REVIEW_CONTENTS.json')
    replace_retry(temporary, target)
    with zipfile.ZipFile(str(target)) as z:
        require(z.testzip() is None, 'Review archive CRC failed')
        for row in rows:
            require(hashlib.sha256(z.read(row['path'])).hexdigest() == row['sha256'], 'Review archive content differs')
    return target
