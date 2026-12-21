#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build a reviewed-normal TEX-CUP SYNTHETIC PVT benchmark, never a detector.

Python >=3.8; NumPy >=1.20. Put this file in <project>/test/ and run it.
The matching JSON beside this file is optional: identical defaults are embedded.
Raw data / the normal foundation are opened read-only. Every run uses NEW paths.
Large dataset: <project>/data/benchmarks/. Small review ZIP: <project>/test/.

Important: PVT manipulation is not RF spoofing. The original normal dataset is
an assumed-normal recording, not independently authenticated attack-free truth.
No labels, reference, case IDs or intact normal duplicates are runtime features.
"""
from __future__ import print_function

import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import platform
import shutil
import sys
import time
import traceback
import uuid
import zipfile
from pathlib import Path

try:
    import numpy as np
except ImportError:
    raise SystemExit('NumPy is required. Run with the existing pytorch Python environment.')

VERSION = '1.0.0'
NS = 1000000000
A = 6378137.0
F = 1.0 / 298.257223563
E2 = F * (2.0 - F)
REVIEWED_FOUNDATION = 'TEXCUP_NORMAL_FOUNDATION_V1_20261125T202617_381973Z'
REVIEWED_MANIFEST = '5d09d8d92c742c347e44718173fe314bb0493d53c35ac1fbeb8989eb5e514214'
SOURCE_CODE = {
    'texcup_prepare_part1.py': 'd741b612ec7ef8c7f87c00936bea384be8736455e51126cd05458c2013d166ee',
    'texcup_prepare_part2.py': '79eb027fa1d1f00a18a7f4ead8c6974c474c407a9edc5e1360deb93f7a222a71',
    'texcup_prepare_part3.py': '6e48d669f6023ca8b422dfab627a8f226c78bc9073ed7e5225245a93afc5ea5c',
}
DAYS = {'2019May09-rover': 'day_2019_05_09', '2019May12-rover': 'day_2019_05_12'}
EXPECTED_COUNTS = {'day_2019_05_09': (4986, 500044), 'day_2019_05_12': (5247, 524709)}
DEFAULT_CONFIG = {
    'protocol_version': VERSION,
    'seed': 20261126,
    'onsets_per_role': 8,
    'minimum_pre_onset_history_s': 120.0,
    'scoring_horizons_s': [60.0, 120.0, 180.0],
    'plateau_rates_mps': [0.05, 0.1, 0.2, 0.5],
    'directions_EN': {'EAST': [1.0, 0.0], 'WEST': [-1.0, 0.0],
                      'NORTH': [0.0, 1.0], 'SOUTH': [0.0, -1.0]},
    'families': ['SMOOTH_RAMP', 'LINEAR_RAMP_CONTROL', 'SMOOTH_RATE_CHANGE'],
    'ramp_up_s': 10.0,
    'rate_change_start_s': 60.0,
    'rate_change_transition_s': 20.0,
    'rate_change_multiplier': 2.0,
    'review_cases_per_role': 6,
    'supplementary_review_sample_count': 3,
    'maximum_input_IMU_endpoint_age_s': 0.02,
}


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while True:
            chunk = f.read(2 ** 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(rows[0]) if rows else ['note']
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)


def numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def iso(ns):
    if ns is None or int(ns) < 0:
        return ''
    whole, sub = divmod(int(ns), NS)
    return dt.datetime.fromtimestamp(whole, dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + '.%09dZ' % sub


def eq(a, b):
    if a.dtype.kind in 'fc':
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


def load_npz(path):
    with np.load(str(path), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_checked_npz(path, arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), 'Refusing to overwrite: ' + str(path))
    require(all(v.dtype.kind != 'O' for v in arrays.values()), 'Object arrays are prohibited')
    np.savez_compressed(str(path), **arrays)
    loaded = load_npz(path)
    require(set(loaded) == set(arrays), 'Saved NPZ keys changed')
    require(all(eq(arrays[k], loaded[k]) for k in arrays), 'NPZ numeric save/load mismatch')
    return loaded


def copy_checked(src, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(not dest.exists(), 'Refusing to overwrite: ' + str(dest))
    shutil.copyfile(str(src), str(dest))
    require(sha(src) == sha(dest), 'Copied file hash mismatch: ' + str(dest))


def slice_arrays(arrays, mask):
    return {k: v[mask].copy() for k, v in arrays.items()}


def stats(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {'n': 0, 'min': None, 'median': None, 'p95': None, 'max': None}
    return {'n': len(x), 'min': float(x.min()), 'median': float(np.median(x)),
            'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def validate_config(cfg):
    require(set(cfg) == set(DEFAULT_CONFIG), 'Config keys differ from the supported schema')
    require(cfg['protocol_version'] == VERSION, 'Unsupported protocol version')
    for k in ['seed', 'onsets_per_role', 'review_cases_per_role', 'supplementary_review_sample_count']:
        require(type(cfg[k]) is int, k + ' must be an integer')
    require(1 <= cfg['onsets_per_role'] <= 50, 'onsets_per_role must be between 1 and 50')
    require(1 <= cfg['review_cases_per_role'] <= 30, 'Invalid review_cases_per_role')
    require(0 <= cfg['supplementary_review_sample_count'] <= 50, 'Invalid supplementary sample count')
    require(isinstance(cfg['families'], list) and cfg['families'], 'No attack families')
    require(len(set(cfg['families'])) == len(cfg['families']), 'Duplicate families')
    require(set(cfg['families']) <= set(DEFAULT_CONFIG['families']), 'Unknown attack family')
    for k in ['plateau_rates_mps', 'scoring_horizons_s']:
        x = np.asarray(cfg[k], dtype=float)
        require(x.ndim == 1 and len(x) and np.all(np.isfinite(x)) and np.all(x > 0), 'Invalid ' + k)
        require(len(set(map(float, x))) == len(x), 'Duplicates in ' + k)
    require(isinstance(cfg['directions_EN'], dict) and cfg['directions_EN'], 'No directions')
    for name, d in cfg['directions_EN'].items():
        a = np.asarray(d, dtype=float)
        require(name.isascii() and name.replace('_', '').isalpha(), 'Use ASCII direction names')
        require(a.shape == (2,) and np.isfinite(a).all() and abs(np.linalg.norm(a)-1) < 1e-12,
                'Directions must be 2D unit vectors')
    for k in ['minimum_pre_onset_history_s', 'ramp_up_s', 'rate_change_start_s',
              'rate_change_transition_s', 'maximum_input_IMU_endpoint_age_s']:
        require(math.isfinite(float(cfg[k])) and cfg[k] > 0, 'Invalid ' + k)
    require(cfg['minimum_pre_onset_history_s'] >= 60, 'At least 60 s pre-onset context required')
    require(cfg['rate_change_start_s'] >= cfg['ramp_up_s'], 'Rate change overlaps startup ramp')
    require(math.isfinite(float(cfg['rate_change_multiplier'])) and cfg['rate_change_multiplier'] > 1,
            'rate_change_multiplier must exceed 1')


def ecef(lat_deg, lon_deg, h_m):
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    h = np.asarray(h_m, dtype=float)
    n = A / np.sqrt(1-E2*np.sin(lat)**2)
    return np.stack([(n+h)*np.cos(lat)*np.cos(lon), (n+h)*np.cos(lat)*np.sin(lon),
                     (n*(1-E2)+h)*np.sin(lat)], axis=-1)


def enu_rows(lat_deg, lon_deg):
    lat, lon = np.deg2rad(float(lat_deg)), np.deg2rad(float(lon_deg))
    return np.array([[-np.sin(lon), np.cos(lon), 0.],
                     [-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)],
                     [np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)]])


def horizontal_map(lat, lon, origin):
    # Defined coordinate chart: tangent projection of WGS84 h=0 surface.
    # This is 2D, not a claimed true 3D position. Measured height stays separate.
    return (ecef(lat, lon, np.zeros_like(np.asarray(lat))) - origin['surface_ecef_m']) @ origin['R'][:2].T


def velocity_matrix(lat_deg, lon_deg, origin):
    lat = np.deg2rad(np.asarray(lat_deg))
    lon = np.deg2rad(np.asarray(lon_deg))
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack([-np.sin(lat)*np.cos(lon), -np.sin(lat)*np.sin(lon), np.cos(lat)], axis=-1)
    return np.stack([east @ origin['R'][:2].T, north @ origin['R'][:2].T], axis=-1)


def inverse_horizontal(target_en, initial_lat, initial_lon, origin):
    # Newton inverse of the explicit surface coordinate chart. No height fill.
    lat = np.asarray(initial_lat, dtype=float).copy()
    lon = np.asarray(initial_lon, dtype=float).copy()
    for _ in range(7):
        error = np.asarray(target_en)-horizontal_map(lat, lon, origin)
        if not len(error) or np.max(np.abs(error)) < 2e-8:
            break
        lr = np.deg2rad(lat)
        n = A/np.sqrt(1-E2*np.sin(lr)**2)
        meridian = A*(1-E2)/(1-E2*np.sin(lr)**2)**1.5
        matrix = velocity_matrix(lat, lon, origin)
        # Columns below are derivative w.r.t. latitude and longitude in radians.
        jac = np.stack([matrix[:, :, 1]*meridian[:, None],
                        matrix[:, :, 0]*(n*np.cos(lr))[:, None]], axis=-1)
        step = np.linalg.solve(jac, error[..., None])[..., 0]
        lat += np.rad2deg(step[:, 0])
        lon += np.rad2deg(step[:, 1])
    err = np.linalg.norm(horizontal_map(lat, lon, origin)-target_en, axis=1)
    require(not len(err) or err.max() < 2e-5, 'Horizontal coordinate inverse failed')
    return lat, lon


def smooth_integral_and_rate(u, transition_s):
    u = np.asarray(u, dtype=float)
    x = np.clip(u / transition_s, 0., 1.)
    rate = 3*x*x-2*x*x*x
    integral = transition_s*(x**3-.5*x**4)
    integral = np.where(u >= transition_s, u-.5*transition_s, integral)
    integral = np.where(u <= 0, 0., integral)
    rate = np.where(u <= 0, 0., rate)
    return integral, rate


def profile(u, family, rate, direction, cfg):
    u = np.asarray(u, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if family == 'LINEAR_RAMP_CONTROL':
        distance = np.maximum(u, 0.)
        derivative = (u >= 0).astype(float)  # Deliberate velocity step control.
    else:
        distance, derivative = smooth_integral_and_rate(u, cfg['ramp_up_s'])
        if family == 'SMOOTH_RATE_CHANGE':
            extra, extra_rate = smooth_integral_and_rate(u-cfg['rate_change_start_s'],
                                                         cfg['rate_change_transition_s'])
            distance += (cfg['rate_change_multiplier']-1)*extra
            derivative += (cfg['rate_change_multiplier']-1)*extra_rate
        else:
            require(family == 'SMOOTH_RAMP', 'Unknown profile')
    return rate*distance[:, None]*direction, rate*derivative[:, None]*direction


def self_tests(cfg):
    tests = []
    def check(name, condition):
        require(condition, 'Internal test failed: ' + name)
        tests.append({'check': name, 'passed': True})
    origin = {'R': enu_rows(30.2866, -97.7274),
              'surface_ecef_m': ecef(30.2866, -97.7274, 0.)}
    lat = np.array([30.2866, 30.30, 30.25])
    lon = np.array([-97.7274, -97.75, -97.70])
    target = horizontal_map(lat, lon, origin)+np.array([[300., -20.], [0., 0.], [-200., 50.]])
    la, lo = inverse_horizontal(target, lat, lon, origin)
    check('surface_coordinate_inverse', np.max(np.abs(horizontal_map(la, lo, origin)-target)) < 2e-5)
    check('equator_ECEF', np.max(np.abs(ecef(0., 0., 0.)-np.array([A, 0., 0.]))) < 1e-8)
    for family in cfg['families']:
        u = np.array([-5., -0.01, 0., 1., 4., 9., 10., 15., 59., 65., 85., 180.])
        b, v = profile(u, family, .2, [1., 0.], cfg)
        check(family+'_past_zero', np.all(b[u < 0] == 0) and np.all(v[u < 0] == 0))
        check(family+'_finite', np.isfinite(b).all() and np.isfinite(v).all())
        h = 1e-4
        q = np.array([1., 4., 9., 15., 59., 65., 85., 180.])
        left, _ = profile(q-h, family, .2, [1., 0.], cfg)
        right, _ = profile(q+h, family, .2, [1., 0.], cfg)
        _, exact = profile(q, family, .2, [1., 0.], cfg)
        check(family+'_analytic_derivative', np.max(np.abs((right-left)/(2*h)-exact)) < 1e-7)
        zero_b, zero_v = profile(u, family, 0., [1., 0.], cfg)
        check(family+'_zero_injection', np.all(zero_b == 0) and np.all(zero_v == 0))
    b, v = profile(np.array([0., cfg['ramp_up_s']]), 'SMOOTH_RAMP', .2, [1., 0.], cfg)
    check('smooth_onset_zero_position_and_rate', b[0, 0] == 0 and v[0, 0] == 0)
    check('smooth_ramp_join', abs(b[1, 0]-.1*cfg['ramp_up_s']) < 1e-12 and abs(v[1, 0]-.2) < 1e-12)
    check('NMEA_north_clockwise', abs(math.atan2(1., 0.)*180/math.pi-90) < 1e-12)
    support_s = int(cfg['minimum_pre_onset_history_s']+max(cfg['scoring_horizons_s'])+1000)
    test_t = np.arange(support_s, dtype=np.int64)*NS+np.int64(1557000000000000000)
    planned = select_onsets('SELFTEST_ROLE', test_t, cfg)
    check('onset_schedule_reproducible', planned == select_onsets('SELFTEST_ROLE', test_t, cfg))
    check('onset_support_and_uniqueness', len(set(planned)) == cfg['onsets_per_role']
          and planned[0]-int(test_t[0]) >= cfg['minimum_pre_onset_history_s']*NS
          and int(test_t[-1])-planned[-1] >= max(cfg['scoring_horizons_s'])*NS)
    return tests


def verify_foundation(root, allow_equivalent=False):
    root = Path(root).resolve()
    manifest = root/'PACKAGE_MANIFEST.csv'
    require(manifest.is_file(), 'Missing complete normal-foundation PACKAGE_MANIFEST.csv')
    fingerprint = sha(manifest)
    exact = fingerprint == REVIEWED_MANIFEST
    require(exact or allow_equivalent,
            'This is not the exact reviewed foundation. Select '+REVIEWED_FOUNDATION+
            '. For an explicitly intended reproduced package only, --allow-equivalent-foundation records that limitation.')
    entries = read_csv(manifest)
    require(entries and len({r['file'] for r in entries}) == len(entries), 'Empty/duplicate source manifest')
    checks = []
    for entry in entries:
        rel = Path(entry['file'])
        require(not rel.is_absolute() and '..' not in rel.parts, 'Unsafe manifest path')
        path = root/rel
        require(path.is_file() and not path.is_symlink(), 'Missing source file: '+str(path))
        require(root in path.resolve().parents, 'Source manifest escapes root')
        digest = sha(path)
        require(digest == entry['sha256'] and path.stat().st_size == int(entry['bytes']),
                'Source file changed: '+entry['file'])
        checks.append({'file': entry['file'], 'sha256': digest, 'bytes': path.stat().st_size, 'verified': 1})
    for name, expected in SOURCE_CODE.items():
        require(sha(root/'provenance'/name) == expected, 'Unreviewed preparation source: '+name)
    card = read_json(root/'DATASET_CARD.json')
    require(card['dataset_name'] == 'TEXCUP_NORMAL_FOUNDATION', 'Wrong dataset type')
    require(card['day_directory_mapping'] == DAYS, 'Unexpected source days')
    require(card['attack_labels'] == 'NOT_PROVIDED', 'Expected an unmodified normal foundation')
    return card, checks, fingerprint, exact


def read_day(root, day, card, cfg):
    rows = read_csv(root/'observations'/day/'gnss_RMC_all.csv')
    nt_expected, ni_expected = EXPECTED_COUNTS[day]
    require(len(rows) == nt_expected, 'Unexpected GNSS row count for '+day)
    native_path = root/'observations'/day/'IMU_native.npz'
    imu = load_npz(native_path)
    require(set(imu) == {'raw_numeric_fields', 'source_line', 'time_utc_ns', 'row_flags'}, 'Unexpected IMU schema')
    t_imu = imu['time_utc_ns']
    require(len(t_imu) == ni_expected and np.all(np.diff(t_imu) > 0), 'Unexpected IMU count/order')
    require(imu['raw_numeric_fields'].shape == (ni_expected, 9), 'Unexpected native IMU field layout')
    require(np.isfinite(imu['raw_numeric_fields']).all(), 'Nonfinite native IMU records')
    require(np.all(t_imu > 0), 'Invalid IMU time')
    t = np.array([int(r['time_utc_ns']) for r in rows], dtype=np.int64)
    require(np.all(t > 0) and np.all(np.diff(t) > 0), 'Ambiguous/unsorted GNSS timestamps')
    cal = read_json(root/'derived_features'/day/'limited_calibration.json')
    require(cal['trusted_normal_startup_assumption'] is True, 'Startup assumption not declared')
    require(cal['reference_inputs'] is False, 'Reference-assisted calibration is prohibited')
    cal_end = int(cal['available_time_ns'])
    pos_ok = np.array([r['position_usable'] == '1' for r in rows])
    s_ok = np.array([r['speed_usable'] == '1' for r in rows])
    c_ok = np.array([r['course_usable'] == '1' for r in rows])
    lat = np.array([numeric(r['latitude_deg']) for r in rows])
    lon = np.array([numeric(r['longitude_deg']) for r in rows])
    speed = np.array([numeric(r['speed_mps']) for r in rows])
    course = np.array([numeric(r['course_deg']) for r in rows])
    h = np.array([numeric(r['ellipsoid_height_m']) for r in rows])
    require(np.isfinite(lat[pos_ok]).all() and np.isfinite(lon[pos_ok]).all(), 'Invalid usable position')
    first = np.flatnonzero(pos_ok & (t <= cal_end))
    require(len(first) > 0, 'No past GNSS available for coordinate origin')
    i0 = int(first[0])
    origin = {'latitude_deg': float(lat[i0]), 'longitude_deg': float(lon[i0]),
              'available_time_ns': int(t[i0]), 'R': enu_rows(lat[i0], lon[i0]),
              'surface_ecef_m': ecef(lat[i0], lon[i0], 0.)}
    require(int(t[i0]) <= cal_end, 'Future coordinate origin')
    en = np.full((len(t), 2), np.nan)
    en[pos_ok] = horizontal_map(lat[pos_ok], lon[pos_ok], origin)
    height_ok = pos_ok & np.isfinite(h)
    xyz = np.full((len(t), 3), np.nan)
    xyz[height_ok] = ecef(lat[height_ok], lon[height_ok], h[height_ok])
    # Missing course with a strictly positive scalar speed cannot define a vector.
    # Do NOT assume a heading / borrow GT / reuse an intact scalar after injection.
    vel_ok = pos_ok & s_ok & np.isfinite(speed) & (speed >= 0) & (c_ok | (speed == 0))
    local_v = np.full((len(t), 2), np.nan)
    vector_course = np.where(c_ok, course, 0.)
    local_v[vel_ok, 0] = speed[vel_ok]*np.sin(np.deg2rad(vector_course[vel_ok]))
    local_v[vel_ok, 1] = speed[vel_ok]*np.cos(np.deg2rad(vector_course[vel_ok]))
    common_v = np.full_like(local_v, np.nan)
    common_v[vel_ok] = np.einsum('nij,nj->ni', velocity_matrix(lat[vel_ok], lon[vel_ok], origin), local_v[vel_ok])
    canonical_speed = np.where(vel_ok, speed, np.nan)
    canonical_course = np.where(vel_ok & c_ok & (speed > 1e-12), course, np.nan)
    past_imu = np.searchsorted(t_imu, t, side='right')-1
    age = np.full(len(t), np.nan)
    has_past = past_imu >= 0
    age[has_past] = (t[has_past]-t_imu[past_imu[has_past]]).astype(float)/NS
    source_quality = {}
    for field in ['checksum_ok', 'parse_ok', 'position_usable', 'speed_usable', 'course_usable']:
        source_quality['source_'+field] = np.array([int(r[field]) for r in rows], dtype=np.uint8)
    source_quality['source_status'] = np.array([r['status'] for r in rows], dtype='U2')
    source_quality['source_mode'] = np.array([r['mode'] for r in rows], dtype='U2')
    data = dict(time_utc_ns=t, latitude_deg=np.where(pos_ok, lat, np.nan),
                longitude_deg=np.where(pos_ok, lon, np.nan),
                ellipsoid_height_m=np.where(height_ok, h, np.nan),
                position_surface_EN_m=en, ECEF_xyz_m=xyz,
                velocity_surface_EN_mps=common_v, speed_mps=canonical_speed,
                course_deg=canonical_course, position_usable=pos_ok.astype(np.uint8),
                height_usable=height_ok.astype(np.uint8), velocity_usable=vel_ok.astype(np.uint8),
                course_usable=np.isfinite(canonical_course).astype(np.uint8),
                past_IMU_available=has_past.astype(np.uint8),
                past_IMU_age_s=age,
                IMU_endpoint_supported=(has_past & (age <= cfg['maximum_input_IMU_endpoint_age_s'])).astype(np.uint8))
    data.update(source_quality)
    for field in ['fix_quality', 'satellites', 'hdop', 'altitude_msl_m', 'geoid_separation_m']:
        data[field] = np.array([numeric(r[field]) for r in rows])
    # Operational speed_usable differs from the retained source_speed_usable:
    # scalar-only speed is withheld identically from normal and attacked views.
    data['speed_usable'] = vel_ok.astype(np.uint8)
    gaps = np.diff(t_imu).astype(float)/NS
    summary = {'GNSS_rows': len(t), 'native_IMU_rows': len(t_imu),
               'position_unusable_rows_retained': int((~pos_ok).sum()),
               'source_scalar_speed_usable_rows': int(s_ok.sum()),
               'canonical_velocity_usable_rows': int(vel_ok.sum()),
               'scalar_speed_without_vector_rows_withheld': int((s_ok & ~vel_ok).sum()),
               'position_valid_but_height_missing_rows': int((pos_ok & ~height_ok).sum()),
               'GNSS_epochs_without_supported_IMU_endpoint': int((data['IMU_endpoint_supported'] == 0).sum()),
               'native_IMU_dt_s': stats(gaps), 'time_start_ns': int(t[0]), 'time_end_ns': int(t[-1]),
               'calibration_available_ns': cal_end, 'coordinate_origin_available_ns': int(t[i0]),
               'reference_numeric_reads_for_generation': 0, 'RMC_source_rows_dropped': 0}
    # Native values are not modified. The caller copies their original NPZ bytes.
    return data, origin, cal, summary, t_imu


def role_specs(day, data, t_imu, card, cal):
    source_day = next(k for k, v in DAYS.items() if v == day)
    detail = card['split_details'][source_day]
    start = max(int(data['time_utc_ns'][0]), int(cal['available_time_ns'])+1)
    end = min(int(data['time_utc_ns'][-1]), int(t_imu[-1]))
    guard = int(round(float(detail['guard_seconds'])*NS))
    if source_day == '2019May09-rover':
        cut = int(detail['provisional_cut_ns'])
        return [('DEVELOPMENT_FIT', start, min(end, cut-guard-1)),
                ('DEVELOPMENT_VALIDATION', max(start, cut+guard), end)]
    return [('INSPECTED_CROSS_DAY_CHECK', start, end)]


def select_onsets(role_id, t, cfg):
    lower = int(t[0])+int(round(cfg['minimum_pre_onset_history_s']*NS))
    upper = int(t[-1])-int(round(max(cfg['scoring_horizons_s'])*NS))
    require(upper > lower, 'Not enough support for attack horizons in '+role_id)
    # Independent of GNSS values, quality, reference, attacks and detector output.
    seed_bytes = hashlib.sha256((str(cfg['seed'])+'|'+role_id).encode('ascii')).digest()
    rng = np.random.RandomState(int.from_bytes(seed_bytes[:4], 'little'))
    n = cfg['onsets_per_role']
    span = upper-lower
    onsets = []
    for i in range(n):
        left = lower+span*i//n
        right = lower+span*(i+1)//n
        frac = float(rng.uniform(.05, .95))
        onset = left+int(frac*(right-left))
        onsets.append(onset)
    require(onsets == sorted(set(onsets)), 'Onsets must be ordered and unique')
    return onsets


def apply_case(base, origin, onset_ns, family, rate, direction, cfg):
    out = {k: v.copy() for k, v in base.items()}
    t = base['time_utc_ns']
    u = (t-np.int64(onset_ns)).astype(float)/NS
    bias, derivative = profile(u, family, rate, direction, cfg)
    moved = np.linalg.norm(bias, axis=1) > 0
    pos = base['position_usable'].astype(bool)
    velocity = base['velocity_usable'].astype(bool)
    q = pos & moved
    if q.any():
        target = base['position_surface_EN_m'][q]+bias[q]
        lat, lon = inverse_horizontal(target, base['latitude_deg'][q], base['longitude_deg'][q], origin)
        out['latitude_deg'][q] = lat
        out['longitude_deg'][q] = lon
        # Export the position obtained from the geodetic view, not an independent cache.
        out['position_surface_EN_m'][q] = horizontal_map(lat, lon, origin)
        hq = q & base['height_usable'].astype(bool)
        out['ECEF_xyz_m'][hq] = ecef(out['latitude_deg'][hq], out['longitude_deg'][hq],
                                    out['ellipsoid_height_m'][hq])
    changed = velocity & (moved | (np.linalg.norm(derivative, axis=1) > 0))
    if changed.any():
        v = base['velocity_surface_EN_mps'][changed]+derivative[changed]
        matrix = velocity_matrix(out['latitude_deg'][changed], out['longitude_deg'][changed], origin)
        local = np.linalg.solve(matrix, v[..., None])[..., 0]
        speed = np.linalg.norm(local, axis=1)
        angle = np.mod(np.rad2deg(np.arctan2(local[:, 0], local[:, 1])), 360.)
        angle = np.where(angle >= 360., 0., angle)  # Roundoff at North.
        out['velocity_surface_EN_mps'][changed] = v
        out['speed_mps'][changed] = speed
        c_ok = base['source_course_usable'][changed].astype(bool) & (speed > 1e-12)
        out['course_deg'][changed] = np.where(c_ok, angle, np.nan)
        out['course_usable'][changed] = c_ok.astype(np.uint8)
    labels = dict(time_utc_ns=t.copy(),
                  attack_active=(u >= 0).astype(np.uint8),
                  position_modified=(pos & moved).astype(np.uint8),
                  velocity_modified=(velocity & (np.linalg.norm(derivative, axis=1) > 0)).astype(np.uint8),
                  injected_bias_EN_m=bias, injected_bias_norm_m=np.linalg.norm(bias, axis=1),
                  injected_velocity_bias_EN_mps=derivative,
                  injected_rate_mps=np.linalg.norm(derivative, axis=1),
                  position_measurement_available=base['position_usable'].copy(),
                  velocity_measurement_available=base['velocity_usable'].copy())
    return out, labels


def validate_case(base, out, labels, origin, onset, family, rate, direction, cfg):
    require(set(base) == set(out), 'Runtime schema changed in a case')
    require(set(out).isdisjoint({'attack_active', 'case_id', 'label', 'is_attack', 'reference_position'}),
            'Labels/identities leaked into runtime NPZ')
    t = base['time_utc_ns']
    before = t < onset
    require(before.any(), 'Case has no pre-onset history')
    require(all(eq(base[k][before], out[k][before]) for k in base), 'Pre-onset inputs changed')
    protected = ['time_utc_ns', 'position_usable', 'height_usable', 'velocity_usable', 'speed_usable',
                 'past_IMU_available', 'past_IMU_age_s', 'IMU_endpoint_supported',
                 'ellipsoid_height_m', 'fix_quality', 'satellites', 'hdop', 'altitude_msl_m', 'geoid_separation_m']
    protected += [k for k in base if k.startswith('source_')]
    require(all(eq(base[k], out[k]) for k in protected), 'Original availability/quality altered')
    p = base['position_usable'].astype(bool)
    v = base['velocity_usable'].astype(bool)
    h = base['height_usable'].astype(bool)
    bp, dv = profile((t-np.int64(onset)).astype(float)/NS, family, rate, direction, cfg)
    require(eq(bp, labels['injected_bias_EN_m']) and eq(dv, labels['injected_velocity_bias_EN_mps']),
            'Saved label trajectory does not match the frozen protocol')
    require(eq(labels['attack_active'], (t >= onset).astype(np.uint8)), 'Label onset mismatch')
    require(eq(labels['position_measurement_available'], base['position_usable']), 'Label availability mismatch')
    require(eq(labels['velocity_measurement_available'], base['velocity_usable']), 'Label velocity availability mismatch')
    require(eq(labels['position_modified'], (p & (np.linalg.norm(bp, axis=1) > 0)).astype(np.uint8)),
            'Position-modified annotation mismatch')
    require(eq(labels['velocity_modified'], (v & (np.linalg.norm(dv, axis=1) > 0)).astype(np.uint8)),
            'Velocity-modified annotation mismatch')
    pe = np.linalg.norm(out['position_surface_EN_m'][p]-base['position_surface_EN_m'][p]-bp[p], axis=1)
    ve = np.linalg.norm(out['velocity_surface_EN_mps'][v]-base['velocity_surface_EN_mps'][v]-dv[v], axis=1)
    geo = np.linalg.norm(horizontal_map(out['latitude_deg'][p], out['longitude_deg'][p], origin)
                         - out['position_surface_EN_m'][p], axis=1)
    xyz = np.linalg.norm(ecef(out['latitude_deg'][h], out['longitude_deg'][h], out['ellipsoid_height_m'][h])
                         - out['ECEF_xyz_m'][h], axis=1)
    require(not len(pe) or pe.max() < 2e-5, 'Position/bias mismatch')
    require(not len(ve) or ve.max() < 1e-10, 'Velocity/bias mismatch')
    require(not len(geo) or geo.max() < 2e-5, 'Geodetic/canonical position mismatch')
    require(not len(xyz) or xyz.max() < 2e-5, 'ECEF/geodetic mismatch')
    valid_c = out['course_usable'].astype(bool)
    require(np.all((out['course_deg'][valid_c] >= 0) & (out['course_deg'][valid_c] < 360)),
            'Updated course is outside [0,360)')
    require(np.isfinite(out['speed_mps'][v]).all() and np.all(out['speed_mps'][v] >= 0), 'Invalid updated speed')
    local = np.linalg.solve(velocity_matrix(out['latitude_deg'][v], out['longitude_deg'][v], origin),
                            out['velocity_surface_EN_mps'][v][..., None])[..., 0]
    sp_err = np.abs(np.linalg.norm(local, axis=1)-out['speed_mps'][v])
    require(not len(sp_err) or sp_err.max() < 1e-10, 'Speed/vector inconsistency')
    cv = out['speed_mps'][valid_c, None]*np.stack([np.sin(np.deg2rad(out['course_deg'][valid_c])),
                                                  np.cos(np.deg2rad(out['course_deg'][valid_c]))], axis=-1)
    represented = np.einsum('nij,nj->ni', velocity_matrix(out['latitude_deg'][valid_c],
                                                        out['longitude_deg'][valid_c], origin), cv)
    ce = np.linalg.norm(represented-out['velocity_surface_EN_mps'][valid_c], axis=1)
    require(not len(ce) or ce.max() < 1e-9, 'Course/vector inconsistency')
    require(np.isnan(out['latitude_deg'][~p]).all() and np.isnan(out['longitude_deg'][~p]).all(),
            'Missing position was fabricated')
    require(np.isnan(out['velocity_surface_EN_mps'][~v]).all() and np.isnan(out['speed_mps'][~v]).all(),
            'Missing vector was fabricated or intact scalar speed leaked')
    require(np.isnan(out['ECEF_xyz_m'][~h]).all(), 'Missing height silently filled')
    active = labels['attack_active'].astype(bool)
    modified = labels['position_modified'].astype(bool) | labels['velocity_modified'].astype(bool)
    changed_times = t[modified]
    first = int(changed_times[0]) if len(changed_times) else None
    return dict(passed=1, pre_onset_rows=int(before.sum()), active_rows=int(active.sum()),
                active_rows_without_position=int((active & ~p).sum()),
                active_rows_without_velocity_vector=int((active & ~v).sum()),
                first_modified_valid_measurement_ns=first,
                first_observation_after_protocol_onset_s=(first-onset)/NS if first is not None else None,
                position_bias_consistency_max_m=float(pe.max()) if len(pe) else 0.,
                velocity_bias_consistency_max_mps=float(ve.max()) if len(ve) else 0.,
                geodetic_consistency_max_m=float(geo.max()) if len(geo) else 0.,
                ECEF_consistency_max_m=float(xyz.max()) if len(xyz) else 0.,
                course_vector_consistency_max_mps=float(ce.max()) if len(ce) else 0.,
                original_masks_and_quality_preserved=1, labels_excluded_from_inputs=1,
                save_load_verified=1, GNSS_dependent_feature_caches_reused=0,
                maximum_injected_bias_in_stream_m=float(labels['injected_bias_norm_m'].max()),
                maximum_injected_rate_in_stream_mps=float(labels['injected_rate_mps'].max()))


def check_zero_injection(base, origin, cfg):
    onset = int(base['time_utc_ns'][len(base['time_utc_ns'])//2])
    for family in cfg['families']:
        out, labels = apply_case(base, origin, onset, family, 0., [1., 0.], cfg)
        require(all(eq(base[k], out[k]) for k in base), 'Zero injection changed normal inputs')
        require(np.all(labels['injected_bias_norm_m'] == 0), 'Zero injection bias nonzero')
        require(not labels['position_modified'].any() and not labels['velocity_modified'].any(),
                'Zero-injection modified labels are incorrect')
    return {'zero_injection_identity_all_supported_families': True}


def runtime_contract(example):
    return {
        'version': VERSION,
        'default_runtime_case_file': 'inputs/<case_id>.npz (explicit manifest-selected path only)',
        'normal_controls': 'normal_inputs/<role_id>.npz; never concatenate as features with an attacked case',
        'runtime_arrays': {k: {'dtype': str(v.dtype), 'trailing_shape': list(v.shape[1:])} for k, v in example.items()},
        'physical_fields': ['latitude_deg', 'longitude_deg', 'position_surface_EN_m', 'velocity_surface_EN_mps',
                            'speed_mps', 'course_deg', 'ECEF_xyz_m', 'ellipsoid_height_m'],
        'coordinate_chart': '2D ENU tangent projection of WGS84 h=0 surface; height is a separate optional measurement. This avoids filling missing heights. Not true 3D local vehicle position.',
        'velocity_convention': 'Horizontal speed/course in local East/North are mapped into the common surface chart. Added velocity bias is the analytic derivative of the injected surface-coordinate offset.',
        'course_convention': 'NMEA course clockwise from North; local vE=s*sin(course), vN=s*cos(course).',
        'source_quality': 'source_* arrays retain original packet flags/status/mode. Their validity is not an independent assertion of healthy GNSS.',
        'scalar_speed_policy': 'A strictly positive scalar speed without usable course cannot define a vector. Its value is withheld (NaN) from BOTH normal and attacked runtime streams; source_speed_usable remains original, speed_usable/velocity_usable report canonical availability. Exact zero speed defines a zero vector without heading.',
        'course_availability': 'Original missing course is never filled. A resulting zero vector has no defined course; source_course_usable is retained while runtime course_usable can become false.',
        'quality_fields': 'Quality/status/outages preserved; threat assumes nominal reported quality even during synthetic PVT manipulation.',
        'IMU_input': 'common/IMU/<day>.npz; force columns raw_numeric_fields[:,3:6], gyro[:,6:9], time_utc_ns, row_flags; other raw numeric columns/source_line are provenance/alignment, not default learned features.',
        'calibration_context': 'common/startup/<day>/ limited_calibration.json plus past canonical GNSS prefix. Shared, declared trusted startup across later roles. Not an independent test recording.',
        'causality': 'At decision t, read only sensor measurement timestamps <=t. Full preloaded arrays are storage, never permission to inspect future samples.',
        'mask_policy': 'Do not zero fill NaN or reference-fill unavailable channels. past_IMU_age_s uses past samples only. IMU_endpoint_supported is availability, not a complete motion-error guarantee.',
        'alignment_not_learned_features': 'time_utc_ns, absolute calendar/day, file identity and time-since-trial-start are alignment/evaluation context, not default learned features. Measured inter-sample dt and causal measurement age may be used. Include time/context-only controls if later learning could exploit the synthetic onset schedule.',
        'not_runtime_inputs': ['labels/**', 'normal_labels/**', 'evaluation_only/**', 'metadata/case_manifest.csv',
                               'metadata/onset_schedule.csv', 'provenance/**', 'common/normal_recordings/**',
                               'metadata/role_support.csv', 'indices from the normal foundation',
                               'old normal GNSS-dependent feature caches', 'raw NMEA duplicates'],
        'label_metadata_only': 'Protocol onset, case/family/rate/direction IDs, attack labels and injected bias are ground truth for simulation/evaluation, never features or hidden state resets.',
        'replay': 'Start each full-role trial at its role start and keep pre-onset state. No start/reset at the hidden attack onset. Roles are declared time-only trial boundaries. Never carry fit state into validation.',
        'feature_cadence': 'Prepared old feature anchors were ~5 s. Rebuild required causal features from native IMU and CURRENT case GNSS at the declared decision cadence; do not interpolate old features as 1 Hz evidence.',
        'measurement_causality_only': 'Packet arrival latency not recorded; no measured wall-clock sensor availability claim.',
        'full_history_split_limit': 'This package separates runtime role supports and retains shared startup context. Any extra outside-role history/state requires a new leakage audit.',
        'trusted_startup_threat_limit': 'Primary attacks start after calibration and >=configured pre-onset history. Startup compromise, RF capture, closed-loop vehicle response and malicious IMU compromise are not simulated.',
        'recording_normality': 'Base assumed-normal collection context, not proof of absence of all real-world attacks.',
    }


def example_csv(path, base, out, labels, onset, step=5):
    t = out['time_utc_ns']
    elapsed = (t-np.int64(onset)).astype(float)/NS
    # Preserve EVERY observation around onset, plus a deterministic sparse view.
    idx = set(np.flatnonzero((elapsed >= -15) & (elapsed <= 20)).tolist())
    idx.update(range(0, len(t), step))
    rows = []
    for i in sorted(idx):
        if not (-120 <= elapsed[i] <= 185):
            continue
        rows.append(dict(time_utc_ns=int(t[i]), seconds_from_onset=float(elapsed[i]),
                         position_usable=int(out['position_usable'][i]), velocity_usable=int(out['velocity_usable'][i]),
                         base_E_m=float(base['position_surface_EN_m'][i, 0]), base_N_m=float(base['position_surface_EN_m'][i, 1]),
                         case_E_m=float(out['position_surface_EN_m'][i, 0]), case_N_m=float(out['position_surface_EN_m'][i, 1]),
                         base_speed_mps=float(base['speed_mps'][i]), case_speed_mps=float(out['speed_mps'][i]),
                         case_course_deg=float(out['course_deg'][i]),
                         attack_active=int(labels['attack_active'][i]),
                         position_modified=int(labels['position_modified'][i]), velocity_modified=int(labels['velocity_modified'][i]),
                         injected_bias_m=float(labels['injected_bias_norm_m'][i]),
                         injected_rate_mps=float(labels['injected_rate_mps'][i])))
    write_csv(path, rows)


def svg_plot(path, t, labels, title):
    # Standard-library SVG: no matplotlib installation or display backend needed.
    x = np.asarray(t, float)
    b = labels['injected_bias_norm_m']
    v = labels['injected_rate_mps']
    m = (x >= -20) & (x <= 180)
    x, b, v = x[m], b[m], v[m]
    if not len(x):
        return
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="950" height="500" viewBox="0 0 950 500">',
             '<rect width="950" height="500" fill="white"/>',
             '<text x="65" y="25" font-size="16">'+html.escape(title)+'</text>']
    for j, (y, label, color) in enumerate([(b, 'Injected bias (m)', '#166534'), (v, 'Injected rate (m/s)', '#1d4ed8')]):
        top = 55+j*210
        ymin, ymax = 0., max(float(y.max())*1.1, .01)
        parts.append('<path d="M 65 %d L 65 %d L 910 %d" fill="none" stroke="#777"/>' % (top, top+150, top+150))
        parts.append('<text x="65" y="%d" font-size="13">%s; max %.4g</text>' % (top-8, label, y.max()))
        px = 65+(x+20)/200*845
        py = top+150-(y-ymin)/(ymax-ymin)*150
        points = ' '.join('%.2f,%.2f' % a for a in zip(px, py))
        parts.append('<polyline points="'+points+'" fill="none" stroke="'+color+'" stroke-width="2"/>')
        parts.append('<text x="65" y="%d" font-size="12">-20 s</text><text x="840" y="%d" font-size="12">180 s</text>' % (top+170, top+170))
    parts.append('<text x="350" y="490" font-size="12">Time from hidden protocol onset; evaluation-only plot</text></svg>')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(parts), encoding='utf-8')


def package_manifest(root):
    rows = []
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != 'DATASET_MANIFEST.csv':
            rel = p.relative_to(root).as_posix()
            rows.append({'file': rel, 'bytes': p.stat().st_size, 'sha256': sha(p),
                         'category': rel.split('/')[0]})
    write_csv(root/'DATASET_MANIFEST.csv', rows)
    return rows


def make_review_zip(package, report, review_ids):
    # Audits/labels for EVERY case; full numeric inputs only for declared samples.
    # Original native IMU binaries and most full runtime case streams stay local.
    selected = []
    for p in sorted(package.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(package).as_posix()
        include = (rel.startswith(('metadata/', 'provenance/', 'evaluation_only/'))
                   or rel in ['DATASET_CARD.json', 'RUNTIME_INPUT_CONTRACT.json', 'DATASET_MANIFEST.csv']
                   or rel.startswith('normal_inputs/') or rel.startswith('normal_labels/') or rel.startswith('labels/')
                   or rel.startswith('common/startup/')
                   or (rel.startswith('inputs/') and p.stem in review_ids))
        if include:
            selected.append((p, Path('dataset_review')/rel))
    policy = {'full_runtime_case_inputs_in_review': sorted(review_ids),
              'labels_for_all_cases_included': True,
              'zero_injection_labels_for_normal_controls_included': True,
              'per_case_consistency_checks_for_all_cases_included': True,
              'native_IMU_arrays_included': False,
              'full_dataset_manifest_included': True,
              'reference_copies_included_for_later_offline_evaluation': True,
              'not_a_self_contained_training_dataset': True,
              'local_full_dataset': str(package),
              'selection': 'Fixed first-onset per-family rate/direction samples plus fixed-seed supplementary cases. No performance-based selection.'}
    write_json(report/'REVIEW_ZIP_CONTENTS.json', policy)
    for p in sorted(report.rglob('*')):
        if p.is_file() and p.name not in ('review_manifest.csv',):
            selected.append((p, Path('run_review')/p.relative_to(report)))
    entries = [{'file': n.as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)} for p, n in selected]
    write_csv(report/'review_manifest.csv', entries)
    selected.append((report/'review_manifest.csv', Path('run_review/review_manifest.csv')))
    zip_path = report.parent.parent/(report.name+'_REVIEW.zip')
    require(not zip_path.exists(), 'Refusing to overwrite review ZIP')
    with zipfile.ZipFile(str(zip_path), 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p, name in selected:
            z.write(str(p), name.as_posix())
    with zipfile.ZipFile(str(zip_path)) as z:
        require(z.testzip() is None, 'ZIP CRC verification failed')
        names = z.namelist()
        require(len(names) == len(set(names)), 'Duplicate ZIP members')
        for row in entries:
            h = hashlib.sha256(z.read(row['file'])).hexdigest()
            require(h == row['sha256'], 'ZIP content hash mismatch')
    return zip_path


def report_text(summary):
    checks = summary['aggregate_checks']
    return '''# TEX-CUP: مصنوعی حملوں اور labels کی تیاری

**حیثیت: SYNTHETIC_PVT_DATASET_PREPARED_REQUIRES_REVIEW**

یہ dataset preparation ہے۔ detector، motion classifier، training یا baseline comparison نہیں چلایا گیا۔

## کیا بنا؟

- عام GNSS کے ساتھ معلوم horizontal offsets اور ان کی analytic velocity تبدیلی داخل کی گئی۔
- 3 زمانی development roles؛ {cases} attack cases؛ {onsets} الگ onset schedules۔
- ہر role کی اصل normal stream بھی الگ paired control کے طور پر محفوظ ہے۔
- labels، اصل onset، injected bias اور case identities runtime inputs سے الگ ہیں۔
- اصل native IMU bytes محفوظ؛ normal foundation میں کوئی تبدیلی نہیں کی گئی۔
- تمام cases کی saved numeric files دوبارہ کھول کر پڑتال ہوئی۔

## کیا بدلا اور کیا فرض کیا گیا؟

یہ PVT-domain simulation ہے؛ حقیقی RF spoofing، receiver capture یا closed-loop vehicle response نہیں۔ بنیادی recordings assumed-normal ہیں۔

surface ENU chart، measured height سے الگ ایک متعین 2D coordinate system ہے۔ height غائب ہو تو ECEF غائب رہتا ہے؛ صفر height کو حقیقی measurement نہیں بنایا۔

جن epochs میں nonzero scalar speed موجود مگر course غائب تھا، ان سے سمت سمیت velocity بنانا ممکن نہیں۔ اس لیے scalar-only speed **normal اور attacked دونوں runtime views سے یکساں withheld** ہے؛ source flags اور اصل CSV provenance محفوظ ہیں۔ `speed_usable` اور `source_speed_usable` کا فرق input contract میں واضح ہے۔ positive speed کے لیے کوئی فرضی heading یا GT استعمال نہیں ہوئی۔

تمام timestamps، اصل position validity، source quality، missing observations اور outages برقرار ہیں۔ ایک ناقابلِ تعریف zero-resultant course کو valid direction نہیں کہا گیا۔ الگ GGA/RMC text، VTG/GLL اور پرانے cached features runtime export میں شامل نہیں؛ صرف ایک canonical GNSS view ہے۔

## مسلسل replay اور تقسیم

case پورے role پر چلتا ہے، onset پر شروع یا reset نہیں ہوتا۔ کم از کم configured pre-onset history موجود ہے۔ اصل trusted startup calibration الگ مشترک operational context ہے۔ fit state validation میں منتقل کرنے کی اجازت نہیں۔ 12 مئی inspected cross-day check ہے، blind test نہیں۔ دونوں دن پہلے دیکھے جاچکے ہیں۔

ایک onset کی مختلف rates/directions/families اور ایک role کے تمام cases dependent variants ہیں۔ انہیں الگ independent drives نہ گنیں۔ متعدد paired replays سے normal operating hours ضرب نہیں ہوتے۔

## مکمل پڑتال کا خلاصہ

- source files hash-verified: {source_files}
- saved attack input/label pairs checked: {cases}
- zero-injection identity: passed
- pre-onset equality: passed for every case
- original masks/quality preservation: passed for every case
- maximum position/bias consistency error: {pos_error:.9g} m
- maximum velocity/bias consistency error: {vel_error:.9g} m/s
- labels for all cases and full audit tables: review ZIP میں شامل
- detector performance: NOT TESTED
- baseline superiority: NOT TESTED

مکمل dataset: `{dataset}`

## اگلا فیصلہ

یہ status code کے integrity checks پاس ہونے کی خبر ہے، scientific approval یا کامیاب detector کا ثبوت نہیں۔ REVIEW ZIP کے معائنے کے بعد attack dataset قبول/درست کیا جائے گا۔ اس سے پہلے methodology training شروع نہیں ہوگی۔ عام مشکل حصے بہتر results دکھانے کے لیے حذف نہیں کیے گئے۔

مزید اہم فائلیں: `case_manifest.csv`، `case_checks.csv`، `scoring_horizons.csv`، `role_support.csv`، `day_summaries.json`، `RUNTIME_INPUT_CONTRACT.json` اور `PROTOCOL_SPECIFICATION.md`۔
'''.format(cases=summary['attack_cases'], onsets=summary['onset_schedules'],
           source_files=summary['source_files_verified'], pos_error=checks['max_position_bias_error_m'],
           vel_error=checks['max_velocity_bias_error_mps'], dataset=summary['dataset_folder'])


def protocol_text(cfg):
    return '''# Synthetic PVT protocol v{version}

This is dataset preparation. No detector or new motion methodology is selected.

## Population and threat

Two assumed-normal TEX-CUP recordings. GNSS horizontal position and observable
horizontal velocity are manipulated coherently; native IMU is unmodified.
Reported quality/status and missing measurement pattern are held nominal.
Attacks begin after a declared trusted startup and at least {history:g} seconds
of within-role pre-onset context. No startup attack or malicious IMU is claimed.
There is no RF receiver simulation and no simulated vehicle-control feedback.

## Exact trajectory definition

Let u=t-onset, T=ramp_up_s, d a fixed unit East/North vector and rho the
configured nominal plateau rate. Define the integral H_T(u) and derivative S_T(u):

- u<=0: H=0, S=0;
- 0<u<T: x=u/T, H=T*(x^3-x^4/2), S=3*x^2-2*x^3;
- u>=T: H=u-T/2, S=1.

SMOOTH_RAMP: b=rho*d*H_T(u), db=rho*d*S_T(u).
LINEAR_RAMP_CONTROL: b=rho*d*max(u,0), db=rho*d*1[u>=0]. This CONTROL
contains an onset velocity step and is NOT pooled silently with smooth onsets.
SMOOTH_RATE_CHANGE: add (multiplier-1)*rho*d*H_transition(u-change_start)
and its analytic derivative. Nominal rho and actual instantaneous rate differ.

Apply p'=p+b, v'=v+db in the defined surface ENU chart. Invert that chart to
geodetic latitude/longitude, recompute optional ECEF using measured height,
transform velocity back to the local tangent frame, derive speed and course.
This preserves the ADDED offset/velocity relationship, not an assertion that
normal receiver position derivatives and Doppler velocity were identical.

All source invalid epochs remain, with NaN physical values where unusable.
A positive scalar speed with no course is withheld from BOTH runtime views,
since its spoofed vector/speed cannot be determined without inventing a heading.
Exact zero speed defines a zero vector without supplying missing course.
No GT interpolation or clean duplicate GNSS is used in runtime construction.

## Onsets and horizons

Onsets are stratified-jittered over the time-only eligible interval in each
role, using a SHA256-derived fixed seed. No quality, GT error or detector score
selects them. All directions, rates and families use the same onset schedule.
Full case inputs retain ALL role history, including the pre-onset portion.
Attacks continue to the role end. 60/120/180 s (or configured) values are
scoring horizons, not attack-stop/reset times. No abrupt position restoration.
Case labels include attack_active even at a smooth onset with zero offset,
and through missing observations. Modified/available flags are distinct.
First modified valid observation and protocol onset are both recorded.

## Partitions and dependent variants

Use the reviewed normal card's time cut and guard, never label-derived splits.
Within-role histories stay within that role; each role is a declared time-only
trial boundary. The trusted past startup is an explicit shared calibration
context, not shared supervised training observations or an independent test.
Validation is not allowed to import fit recurrent state. Longer future outside-
role contexts require a new support audit. Both days have been inspected.

## Independent data and reporting limits

Synthetic variants are not independent physical attacks/drives. There are only
two original recordings. False alarm hours count unique normal base exposure,
not all synthetic paired replays. All attacks/misses/unavailable evidence must
stay in denominators. Known injected bias and total GNSS-to-reference error are
separate quantities. Real RF generalization and rare false alarms need additional
evidence. Threshold/architecture choices will be made later on development data.

## Labels versus inputs

Only inputs/<case>.npz is the case GNSS stream. Common IMU and declared startup
context are shared auxiliary inputs. labels/, evaluation_only/, protocol
identities and intact normal controls are NOT detector features. Auxiliary raw
NMEA and prior GNSS-dependent feature caches are not runtime streams here.
Reference files are byte-copied solely for later evaluation, never parsed to
construct scenarios, initialize motion or select cases.

## Reproducibility

The frozen JSON, its SHA256, source package manifest, code and every generated
file hash are saved. Numeric outputs are compared after NPZ save/load. No pickle
or executable object arrays. This version uses NumPy and the standard library;
SVG review plots need no extra plotting dependency.
'''.format(version=VERSION, history=cfg['minimum_pre_onset_history_s'])


def find_project(explicit):
    if explicit:
        return Path(explicit).expanduser().resolve()
    starts = [Path(__file__).resolve().parent, Path.cwd().resolve()]
    for start in starts:
        for candidate in [start]+list(start.parents):
            if (candidate/'data'/'processed').is_dir():
                return candidate
    raise ValueError('Project not found. Place this .py in <project>/test/ or pass --project-root.')


def run(args):
    started = time.time()
    script = Path(__file__).resolve()
    cfg_file = Path(args.config).resolve() if args.config else script.with_name('texcup_attack_protocol_v1.json')
    cfg = read_json(cfg_file) if cfg_file.is_file() else json.loads(json.dumps(DEFAULT_CONFIG))
    if args.config:
        require(cfg_file.is_file(), 'Explicit config file not found')
    validate_config(cfg)
    tests = self_tests(cfg)
    print('TEX-CUP synthetic PVT dataset preparation ONLY; no detector or training.', flush=True)
    print('Internal mathematical checks passed: %d' % len(tests), flush=True)
    if args.self_test_only:
        print('SELF_TESTS_PASSED; no dataset files written.', flush=True)
        return
    project = find_project(args.project_root)
    test_root = Path(args.test_root).resolve() if args.test_root else project/'test'
    source = Path(args.foundation).resolve() if args.foundation else project/'data'/'processed'/REVIEWED_FOUNDATION
    require(source.is_dir(), 'Normal foundation not found: '+str(source))
    test_root.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')+'_'+uuid.uuid4().hex[:6]
    run_name = 'TEXCUP_ATTACK_DATASET_V1_'+stamp
    report = test_root/'outputs'/run_name
    report.mkdir(parents=True, exist_ok=False)
    staging = project/'data'/'benchmarks'/('.building_'+run_name)
    package = project/'data'/'benchmarks'/('TEXCUP_PVT_ATTACK_DATASET_V1_'+stamp)
    staging.mkdir(parents=True, exist_ok=False)
    log = []
    def say(message):
        print(message, flush=True)
        log.append(message)
        (report/'run_log.txt').write_text('\n'.join(log)+'\n', encoding='utf-8')
    try:
        say('Normal foundation: '+str(source))
        say('Verifying ALL source manifest files ...')
        card, source_files, fingerprint, exact = verify_foundation(source, args.allow_equivalent_foundation)
        source_meta = {'foundation_folder': str(source), 'manifest_sha256': fingerprint,
                       'matches_exact_reviewed_manifest': exact, 'expected_reviewed_manifest_sha256': REVIEWED_MANIFEST,
                       'review_status': 'EXACT_REVIEWED_NORMAL_FOUNDATION' if exact else 'EXPLICIT_EQUIVALENT_REPRODUCTION_REQUIRES_REVIEW',
                       'source_unchanged_after_run': False, 'source_files': len(source_files)}
        write_json(staging/'metadata/source_identity.json', source_meta)
        write_json(staging/'metadata/protocol_config.json', cfg)
        write_json(staging/'metadata/internal_checks.json', tests)
        copy_checked(source/'PACKAGE_MANIFEST.csv', staging/'provenance/normal_foundation_PACKAGE_MANIFEST.csv')
        copy_checked(source/'DATASET_CARD.json', staging/'provenance/normal_foundation_DATASET_CARD.json')
        copy_checked(script, staging/'provenance'/script.name)
        for name in SOURCE_CODE:
            copy_checked(source/'provenance'/name, staging/'provenance/normal_preparation'/name)
        for name in ['part1_DATA_DICTIONARY.json', 'part1_PREPARATION_SCOPE.json',
                     'part2_FEATURE_DICTIONARY.json', 'part2_frozen_part2_config.json']:
            copy_checked(source/'metadata'/name, staging/'metadata/normal_preparation'/name)
        (staging/'metadata/PROTOCOL_SPECIFICATION.md').write_text(protocol_text(cfg), encoding='utf-8')
        write_csv(staging/'metadata/source_integrity_checks.csv', source_files)
        day_summaries = {}
        all_manifest, all_checks, horizon_rows, onset_rows, role_rows = [], [], [], [], []
        normal_manifest = []
        all_role_details = []
        review_ids = set()
        total_planned = 3*cfg['onsets_per_role']*len(cfg['families'])*len(cfg['plateau_rates_mps'])*len(cfg['directions_EN'])
        bytes_imu = sum((source/'observations'/day/'IMU_native.npz').stat().st_size for day in DAYS.values())
        # Conservative uncompressed allowance, plus reports and common arrays.
        minimum_space = bytes_imu+total_planned*EXPECTED_COUNTS['day_2019_05_12'][0]*240+150*1024**2
        require(shutil.disk_usage(str(staging)).free > minimum_space,
                'Insufficient free disk space. Need approximately %.2f GB free.' % (minimum_space/1024**3))
        say('Planned attack cases: %d; original normal foundation will stay unchanged.' % total_planned)
        for source_day, day in DAYS.items():
            say('Reading native IMU and canonical GNSS for '+source_day+' ...')
            data, origin, cal, day_summary, t_imu = read_day(source, day, card, cfg)
            day_summaries[day] = day_summary
            copy_checked(source/'observations'/day/'IMU_native.npz', staging/'common/IMU'/day/'IMU_native.npz')
            save_checked_npz(staging/'common/normal_recordings'/(day+'.npz'), data)
            prefix_mask = data['time_utc_ns'] <= int(cal['available_time_ns'])
            save_checked_npz(staging/'common/startup'/day/'GNSS_prefix.npz', slice_arrays(data, prefix_mask))
            copy_checked(source/'derived_features'/day/'limited_calibration.json', staging/'common/startup'/day/'limited_calibration.json')
            write_json(staging/'metadata/origins'/(day+'.json'), {
                'latitude_deg': origin['latitude_deg'], 'longitude_deg': origin['longitude_deg'],
                'origin_available_time_ns': origin['available_time_ns'],
                'surface_ECEF_m': origin['surface_ecef_m'].tolist(), 'ENU_rows_from_ECEF': origin['R'].tolist(),
                'reference_used': False, 'coordinate_height_definition_m': 0.,
                'height_zero_is_coordinate_chart_definition_not_measured_height_fill': True})
            # Reference bytes are copied, not used by scenario generation.
            refsrc = source/'evaluation_only'/day/'reference'
            for name in ['reference_native_all_OFFLINE_ONLY.csv', 'reference_metadata.json', 'reference_issues.csv']:
                require((refsrc/name).is_file(), 'Missing evaluation-only source: '+str(refsrc/name))
                copy_checked(refsrc/name, staging/'evaluation_only/reference'/day/name)
            copy_checked(source/'observations'/day/'gnss_RMC_all.csv',
                         staging/'evaluation_only/source_provenance'/day/'original_RMC_PROVENANCE_ONLY.csv')
            zero_checks = check_zero_injection(data, origin, cfg)
            write_json(staging/'metadata'/('zero_injection_'+day+'.json'), zero_checks)
            for role, lo, hi in role_specs(day, data, t_imu, card, cal):
                mask = (data['time_utc_ns'] >= lo) & (data['time_utc_ns'] <= hi)
                base = slice_arrays(data, mask)
                require(len(base['time_utc_ns']) > 2, 'Empty role '+role)
                role_id = day+'__'+role
                normal_file = 'normal_inputs/'+role_id+'.npz'
                save_checked_npz(staging/normal_file, base)
                nrows = len(base['time_utc_ns'])
                normal_label_file = 'normal_labels/'+role_id+'.npz'
                normal_labels = {
                    'time_utc_ns': base['time_utc_ns'].copy(),
                    'attack_active': np.zeros(nrows, dtype=np.uint8),
                    'position_modified': np.zeros(nrows, dtype=np.uint8),
                    'velocity_modified': np.zeros(nrows, dtype=np.uint8),
                    'injected_bias_EN_m': np.zeros((nrows, 2)),
                    'injected_bias_norm_m': np.zeros(nrows),
                    'injected_velocity_bias_EN_mps': np.zeros((nrows, 2)),
                    'injected_rate_mps': np.zeros(nrows),
                    'position_measurement_available': base['position_usable'].copy(),
                    'velocity_measurement_available': base['velocity_usable'].copy()}
                normal_labels = save_checked_npz(staging/normal_label_file, normal_labels)
                require(not normal_labels['attack_active'].any(), 'Normal-control labels must be no injection')
                normal_manifest.append(dict(normal_control_id=role_id, role_id=role_id, source_day=day, role=role,
                                            runtime_file=normal_file, labels_file=normal_label_file,
                                            inputs_sha256=sha(staging/normal_file), labels_sha256=sha(staging/normal_label_file),
                                            label_meaning='NO_SYNTHETIC_INJECTION_IN_ASSUMED_NORMAL_RECORDING',
                                            native_IMU_file='common/IMU/'+day+'/IMU_native.npz',
                                            startup_context='common/startup/'+day))
                onsets = select_onsets(role_id, base['time_utc_ns'], cfg)
                require(select_onsets(role_id, base['time_utc_ns'], cfg) == onsets, 'Onset schedule not reproducible')
                start, end = int(base['time_utc_ns'][0]), int(base['time_utc_ns'][-1])
                imu0 = int(np.searchsorted(t_imu, start, side='left'))
                imu1 = int(np.searchsorted(t_imu, end, side='right'))
                role_info = dict(role_id=role_id, source_day=day, role=role,
                                 requested_start_ns=lo, requested_end_ns=hi,
                                 first_GNSS_ns=start, last_GNSS_ns=end, GNSS_rows=len(base['time_utc_ns']),
                                 first_runtime_IMU_row=imu0, runtime_IMU_stop_row_exclusive=imu1,
                                 first_runtime_IMU_ns=int(t_imu[imu0]), last_runtime_IMU_ns=int(t_imu[imu1-1]),
                                 calibration_available_ns=int(cal['available_time_ns']),
                                 shared_trusted_startup_context=1, blind_test_claim=0,
                                 normal_control_file=normal_file, normal_labels_file=normal_label_file,
                                 normal_exposure_span_seconds=(end-start)/NS,
                                 actual_GNSS_coverage_not_equal_to_continuous_span=1,
                                 full_case_history_stays_within_role=1, outside_role_recurrent_state_permitted=0)
                require(int(cal['available_time_ns']) < start, 'Calibration not available before role')
                role_rows.append(role_info)
                all_role_details.append(role_info)
                write_json(staging/'metadata/role_context'/(role_id+'.json'), role_info)
                if not (staging/'RUNTIME_INPUT_CONTRACT.json').exists():
                    write_json(staging/'RUNTIME_INPUT_CONTRACT.json', runtime_contract(base))
                say('Building full-history cases for %s (%d GNSS rows) ...' % (role, len(base['time_utc_ns'])))
                role_cases = []
                for onset_i, onset in enumerate(onsets):
                    onset_id = role_id+'__ONSET_%02d' % (onset_i+1)
                    onset_rows.append(dict(onset_group_id=onset_id, role_id=role_id,
                                           protocol_onset_ns=onset, protocol_onset_UTC=iso(onset),
                                           pre_onset_context_s=(onset-start)/NS,
                                           post_onset_support_s=(end-onset)/NS,
                                           selection='TIME_ONLY_STRATIFIED_JITTER', reference_or_quality_selection=0))
                    for family in cfg['families']:
                        for rate_i, rate in enumerate(cfg['plateau_rates_mps']):
                            for direction_name, direction in cfg['directions_EN'].items():
                                case_id = '%s__%s__R%02d__%s' % (onset_id, family, rate_i+1, direction_name)
                                inp = 'inputs/'+case_id+'.npz'
                                lab = 'labels/'+case_id+'.npz'
                                out, labels = apply_case(base, origin, onset, family, rate, direction, cfg)
                                out = save_checked_npz(staging/inp, out)
                                labels = save_checked_npz(staging/lab, labels)
                                qa = validate_case(base, out, labels, origin, onset, family, rate, direction, cfg)
                                qa = dict(case_id=case_id, **qa)
                                all_checks.append(qa)
                                manifest = dict(case_id=case_id, role_id=role_id, source_day=day, role=role,
                                                base_dependency_group=role_id, onset_group_id=onset_id,
                                                family=family, nominal_plateau_rate_mps=rate, direction=direction_name,
                                                protocol_onset_ns=onset, protocol_onset_UTC=iso(onset),
                                                first_modified_valid_measurement_ns=qa['first_modified_valid_measurement_ns'],
                                                first_GNSS_ns=start, last_GNSS_ns=end, attack_stops_at_scoring_horizon=0,
                                                runtime_file=inp, labels_file=lab, paired_normal_file=normal_file,
                                                inputs_sha256=sha(staging/inp), labels_sha256=sha(staging/lab),
                                                native_IMU_file='common/IMU/'+day+'/IMU_native.npz',
                                                startup_context='common/startup/'+day,
                                                reference_evaluation_only='evaluation_only/reference/'+day,
                                                independent_physical_drive=0, reviewed_blind_test=0)
                                all_manifest.append(manifest)
                                role_cases.append(case_id)
                                for horizon in cfg['scoring_horizons_s']:
                                    hh = onset+int(round(horizon*NS))
                                    require(hh <= end, 'Scoring horizon exceeds role support')
                                    hm = (base['time_utc_ns'] >= onset) & (base['time_utc_ns'] <= hh)
                                    b_h, v_h = profile(np.array([horizon]), family, rate, direction, cfg)
                                    horizon_rows.append(dict(case_id=case_id, horizon_s=horizon,
                                                             endpoint_ns=hh, recorded_epochs=int(hm.sum()),
                                                             position_available_epochs=int(base['position_usable'][hm].sum()),
                                                             velocity_available_epochs=int(base['velocity_usable'][hm].sum()),
                                                             known_injected_bias_at_horizon_m=float(np.linalg.norm(b_h[0])),
                                                             known_injected_rate_at_horizon_mps=float(np.linalg.norm(v_h[0])),
                                                             detector_result='NOT_RUN'))
                                if len(all_manifest) % 48 == 0:
                                    say('  Verified saved attack cases %d / %d' % (len(all_manifest), total_planned))
                # Fixed, declared review sampling; no success/error-based selection.
                first_onset_cases = [c for c in role_cases if '__ONSET_01__' in c]
                picks = []
                for family in cfg['families']:
                    candidates = [c for c in first_onset_cases if '__'+family+'__' in c]
                    if candidates:
                        picks.extend([candidates[0], candidates[-1]])
                picks = list(dict.fromkeys(picks))[:cfg['review_cases_per_role']]
                for case_id in picks:
                    review_ids.add(case_id)
                    meta = next(r for r in all_manifest if r['case_id'] == case_id)
                    inp_data = load_npz(staging/meta['runtime_file'])
                    lab_data = load_npz(staging/meta['labels_file'])
                    example_csv(staging/'evaluation_only/paired_previews'/(case_id+'.csv'), base,
                                inp_data, lab_data, meta['protocol_onset_ns'])
                    elapsed = (inp_data['time_utc_ns']-np.int64(meta['protocol_onset_ns'])).astype(float)/NS
                    svg_plot(staging/'evaluation_only/plots'/(case_id+'.svg'), elapsed, lab_data,
                             role+' / '+meta['family']+' / '+str(meta['nominal_plateau_rate_mps'])+' m/s / '+meta['direction'])
            del data, t_imu
        require(len(all_manifest) == total_planned, 'Planned case count mismatch')
        # Full runtime role support must be disjoint, even though startup context
        # is explicitly shared. No old fixed-window split promise is assumed.
        day9 = [r for r in all_role_details if r['source_day'] == 'day_2019_05_09']
        require(len(day9) == 2 and day9[0]['last_GNSS_ns'] < day9[1]['first_GNSS_ns'], 'GNSS roles overlap')
        require(day9[0]['last_runtime_IMU_ns'] < day9[1]['first_runtime_IMU_ns'], 'Runtime IMU roles overlap')
        candidates = sorted(set(r['case_id'] for r in all_manifest)-review_ids)
        rng = np.random.RandomState(cfg['seed'] % (2**32))
        n = min(cfg['supplementary_review_sample_count'], len(candidates))
        if n:
            review_ids.update(candidates[int(i)] for i in rng.choice(len(candidates), n, replace=False))
        say('Rechecking unchanged normal-source hashes ...')
        _, after_files, after_hash, _ = verify_foundation(source, args.allow_equivalent_foundation)
        require(source_files == after_files and fingerprint == after_hash, 'Normal foundation changed during run')
        source_meta['source_unchanged_after_run'] = True
        write_json(staging/'metadata/source_identity.json', source_meta)
        write_csv(staging/'metadata/case_manifest.csv', all_manifest)
        write_csv(staging/'metadata/normal_control_manifest.csv', normal_manifest)
        write_csv(staging/'metadata/case_checks.csv', all_checks)
        write_csv(staging/'metadata/scoring_horizons.csv', horizon_rows)
        write_csv(staging/'metadata/onset_schedule.csv', onset_rows)
        write_csv(staging/'metadata/role_support.csv', role_rows)
        write_json(staging/'metadata/day_summaries.json', day_summaries)
        write_json(staging/'metadata/split_checks.json', {
            'runtime_GNSS_support_disjoint': True, 'runtime_IMU_support_disjoint': True,
            'all_case_histories_within_role': True, 'label_boundary_resets': 0,
            'shared_startup_context_explicit': True, 'untouched_blind_test_available': False,
            'same_base_role_variants_stay_together': True,
            'maximum_scoring_horizon_support_checked_s': max(cfg['scoring_horizons_s']),
            'further_outside_role_state_requires_new_audit': True,
            'independent_original_recordings': 2, 'synthetic_cases_are_independent_drives': False})
        config_canonical = json.dumps(cfg, sort_keys=True, separators=(',', ':')).encode('utf-8')
        dataset_card = {
            'name': 'TEXCUP_SYNTHETIC_PVT_ATTACK_DATASET', 'version': VERSION,
            'status': 'SYNTHETIC_PVT_DATASET_PREPARED_REQUIRES_REVIEW',
            'protocol_config_canonical_sha256': hashlib.sha256(config_canonical).hexdigest(),
            'source_manifest_sha256': fingerprint, 'source_exact_reviewed_version': exact,
            'attack_cases': len(all_manifest), 'paired_normal_streams': len(role_rows),
            'normal_control_label_files': len(normal_manifest),
            'onset_schedules': len(onset_rows), 'original_recordings': 2,
            'onsets_are_independent_recorded_attack_events': False,
            'dataset_has_real_spoofing_labels': False, 'synthetic_labels_generated': True,
            'GT_used_for_generation_or_selection': False, 'IMU_measurements_changed': False,
            'native_IMU_byte_copies_verified': True, 'normal_foundation_unchanged': True,
            'raw_GNSS_noise_and_outages_preserved': True,
            'scalar_only_speed_policy': 'Withheld identically from both runtime views where vector cannot be formed; original CSV/source flags retained in provenance',
            'attacks_end_at_scoring_horizon': False,
            'full_case_runtime_history_within_role': True, 'trusted_startup_shared_context': True,
            'normal_recording_truth': 'Assumed normal based on collection context; not cryptographically authenticated',
            'normal_exposure_span_hours_unique_roles': sum(r['normal_exposure_span_seconds'] for r in role_rows)/3600.,
            'normal_hours_include_outages_in_operating_span': True,
            'normal_hours_multiply_by_synthetic_case_count': False,
            'untouched_blind_test': False, 'detector_run': False, 'training_run': False,
            'methodology_modules_finalized': False, 'baseline_superiority_tested': False,
            'remaining_scope': ['RF generalization not tested', 'No closed-loop vehicle response',
                                'No startup compromise or malicious IMU compromise',
                                'Only two previously inspected recordings',
                                'Extremely rare false-alarm claims require more independent normal time',
                                'Future sensor/method changes require a matching input and temporal-support audit']}
        write_json(staging/'DATASET_CARD.json', dataset_card)
        manifest_rows = package_manifest(staging)
        require(not package.exists(), 'Output package already exists')
        staging.rename(package)
        summary = dict(run_status=dataset_card['status'], software_version=VERSION,
                       dataset_folder=str(package), source_foundation=str(source),
                       source_manifest_sha256=fingerprint, exact_reviewed_foundation=exact,
                       source_files_verified=len(source_files), source_unchanged=True,
                       attack_cases=len(all_manifest), onset_schedules=len(onset_rows),
                       paired_normal_streams=len(role_rows), all_cases_saved_and_reopened=True,
                       dataset_files=len(manifest_rows)+1, dataset_bytes=sum(r['bytes'] for r in manifest_rows),
                       dataset_manifest_sha256=sha(package/'DATASET_MANIFEST.csv'),
                       aggregate_checks=dict(all_case_checks_passed=all(r['passed'] for r in all_checks),
                                             max_position_bias_error_m=max(r['position_bias_consistency_max_m'] for r in all_checks),
                                             max_velocity_bias_error_mps=max(r['velocity_bias_consistency_max_mps'] for r in all_checks),
                                             max_ECEF_consistency_error_m=max(r['ECEF_consistency_max_m'] for r in all_checks)),
                       internal_checks_passed=len(tests), detector_run=False,
                       independent_recordings=2, untouched_blind_test=False,
                       runtime_seconds_before_review_zip=time.time()-started,
                       python=sys.version, numpy=np.__version__, platform=platform.platform(),
                       code_sha256=sha(script), configs_equal_embedded_defaults=cfg == DEFAULT_CONFIG,
                       review_status='Expert review still required; numerical integrity is not detector performance')
        write_json(report/'summary.json', summary)
        (report/'REPORT_URDU.md').write_text(report_text(summary), encoding='utf-8')
        (report/'DATASET_LOCATION.txt').write_text(str(package)+'\n', encoding='utf-8')
        say('Dataset: '+str(package))
        say('Creating REVIEW ZIP with ALL labels/checks and declared sample streams ...')
        zip_path = make_review_zip(package, report, review_ids)
        say('Run status: '+summary['run_status'])
        say('ZIP to upload: '+str(zip_path))
        say('ZIP verified: %.2f MB. Send this REVIEW ZIP for dataset inspection.' % (zip_path.stat().st_size/1024**2))
        say('No detector, methodology training or baseline experiment was started.')
    except Exception as exc:
        failed = {'run_status': 'FAILED_NOT_APPROVED', 'error_type': type(exc).__name__,
                  'error': str(exc), 'traceback': traceback.format_exc(),
                  'staging_folder': str(staging), 'final_package_if_created': str(package),
                  'normal_foundation': str(source), 'detector_run': False}
        write_json(report/'FAILURE.json', failed)
        print('FAILED: '+str(exc), flush=True)
        print('Failure details: '+str(report/'FAILURE.json'), flush=True)
        failed_zip = test_root/(run_name+'_FAILED_REVIEW.zip')
        with zipfile.ZipFile(str(failed_zip), 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(report.rglob('*')):
                if p.is_file():
                    z.write(str(p), p.relative_to(report).as_posix())
            z.write(str(script), 'executed_code/'+script.name)
        print('Failure ZIP to upload: '+str(failed_zip), flush=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--project-root', help='Project containing data/processed and test')
    parser.add_argument('--foundation', help='Explicit complete normal foundation directory')
    parser.add_argument('--test-root', help='Explicit test output root; normally <project>/test')
    parser.add_argument('--config', help='JSON protocol config; default matching file beside script, else embedded defaults')
    parser.add_argument('--self-test-only', action='store_true', help='Check mathematical conventions without any dataset writes')
    parser.add_argument('--allow-equivalent-foundation', action='store_true',
                        help='Explicitly permit a schema/code/hash-verified reproduced package, recorded as non-exact in every review')
    args = parser.parse_args()
    run(args)


if __name__ == '__main__':
    main()
