"""Read-only UrbanNav audit and base preparation. No detector or attack fitting.

Only the six native IMU channels and receiver GNSS positions enter operational
outputs. Reference navigation is saved in a separate offline_only directory.
Native integer timestamps are never passed through a float parser.
"""
from __future__ import annotations

from collections import Counter
import csv
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import pandas as pd

NS = 1_000_000_000
DAY_NS = 86_400 * NS
GPS_EPOCH_NS = 315_964_800 * NS
IMU_CHANNELS = [f'field.angular_velocity.{a}' for a in 'xyz'] + [f'field.linear_acceleration.{a}' for a in 'xyz']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_value(v):
    if isinstance(v, dict):
        return {str(k): json_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_value(x) for x in v]
    if isinstance(v, np.ndarray):
        return json_value(v.tolist())
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v, Path):
        return str(v)
    return v


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(value), indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(value).to_csv(path, index=False, encoding='utf-8', float_format='%.12g')


def quantiles(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(count=0)
    q = np.quantile(a, [0, .01, .5, .99, 1])
    return dict(count=len(a), minimum=q[0], p01=q[1], median=q[2], p99=q[3], maximum=q[4])


def iso_ns(ns):
    ns = int(ns)
    return datetime.fromtimestamp(ns // NS, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + f'.{ns % NS:09d}Z'


def exact_ns(text, seconds=False):
    """Convert an integer/decimal textual timestamp without float64 rounding."""
    v = Decimal(str(text).strip()) * (NS if seconds else 1)
    if not v.is_finite() or v != v.to_integral_value():
        raise ValueError('Timestamp is not a finite integral nanosecond value')
    n = int(v)
    if not np.iinfo(np.int64).min < n < np.iinfo(np.int64).max:
        raise ValueError('Timestamp exceeds int64')
    return n


def tod_ns(text):
    s = str(text)
    if not re.fullmatch(r'\d{6}(?:\.\d+)?', s):
        raise ValueError('Invalid NMEA UTC time')
    hh, mm, ss = int(s[:2]), int(s[2:4]), Decimal(s[4:])
    if hh >= 24 or mm >= 60 or not 0 <= ss < 60:
        raise ValueError('Unsupported/invalid NMEA UTC clock (including leap second)')
    return exact_ns(Decimal(hh * 3600 + mm * 60) + ss, seconds=True)


def rmc_date_ns(text):
    if not re.fullmatch(r'\d{6}', text):
        raise ValueError('Invalid RMC date')
    d = datetime.strptime(text, '%d%m%y').replace(tzinfo=timezone.utc)
    return int(d.timestamp()) * NS


def assign_date(tod, anchor_ns):
    """Resolve calendar day from a nearby explicit time anchor, not position fit."""
    midnight = int(anchor_ns) // DAY_NS * DAY_NS
    candidate = midnight + int(tod)
    if candidate - int(anchor_ns) > DAY_NS // 2:
        candidate -= DAY_NS
    elif candidate - int(anchor_ns) < -DAY_NS // 2:
        candidate += DAY_NS
    return candidate


def nmea_degrees(value, hemisphere, latitude):
    x = Decimal(value)
    degrees = int(x // 100)
    minutes = x - degrees * 100
    maximum = 90 if latitude else 180
    allowed = ('N', 'S') if latitude else ('E', 'W')
    if hemisphere not in allowed or not 0 <= minutes < 60 or not 0 <= degrees <= maximum:
        raise ValueError('Invalid NMEA coordinate')
    result = float(Decimal(degrees) + minutes / 60)
    if result > maximum:
        raise ValueError('NMEA coordinate beyond range')
    return -result if hemisphere in ('S', 'W') else result


def dms_degrees(degree, minute, second, maximum):
    degree, minute, second = float(degree), float(minute), float(second)
    if not all(map(math.isfinite, (degree, minute, second))) or not 0 <= minute < 60 or not 0 <= second < 60:
        raise ValueError('Invalid reference DMS coordinate')
    sign = -1. if math.copysign(1., degree) < 0 else 1.
    value = sign * (abs(degree) + minute / 60 + second / 3600)
    if abs(value) > maximum:
        raise ValueError('Reference coordinate beyond range')
    return value


def ecef(lat_deg, lon_deg, height_m):
    lat, lon, height = np.broadcast_arrays(np.deg2rad(lat_deg), np.deg2rad(lon_deg), np.asarray(height_m, float))
    a = 6_378_137.; inv_f = 298.257223563
    f = 1 / inv_f; e2 = f * (2 - f)
    radius = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.stack(((radius + height) * np.cos(lat) * np.cos(lon),
                     (radius + height) * np.cos(lat) * np.sin(lon),
                     (radius * (1 - e2) + height) * np.sin(lat)), axis=-1)


def enu(lat, lon, height, origin):
    ref = ecef(origin['latitude_deg'], origin['longitude_deg'], origin['ellipsoid_height_m'])
    p = np.deg2rad(origin['latitude_deg']); l = np.deg2rad(origin['longitude_deg'])
    rot = np.array([[-np.sin(l), np.cos(l), 0.],
                    [-np.sin(p)*np.cos(l), -np.sin(p)*np.sin(l), np.cos(p)],
                    [np.cos(p)*np.cos(l), np.cos(p)*np.sin(l), np.sin(p)]])
    return (ecef(np.asarray(lat), np.asarray(lon), np.asarray(height)) - ref) @ rot.T


def extract_nmea(path):
    """Scan bytes: actual release contains non-UTF8 inter-sentence bytes.

    A sentence is admitted only after its original byte XOR checksum verifies.
    Binary material is never decoded as a positioning observation.
    """
    raw = Path(path).read_bytes()
    if raw.lstrip().lower().startswith((b'<!doctype html', b'<html')):
        raise ValueError('NMEA path contains a downloaded HTML page')
    pattern = rb'\$([A-Z]{2}[A-Z]{3},[^\r\n$]*?)\*([0-9A-Fa-f]{2})'
    records, counts, rejected = [], Counter(), Counter()
    for m in re.finditer(pattern, raw):
        body, checksum = m.groups()
        result = 0
        for b in body:
            result ^= b
        if result != int(checksum, 16):
            rejected['checksum_mismatch'] += 1
            continue
        try:
            fields = body.decode('ascii').split(',')
        except UnicodeDecodeError:
            rejected['non_ascii_sentence_body'] += 1
            continue
        counts[fields[0]] += 1
        records.append((m.start(), fields))
    if not records:
        raise ValueError('No checksum-valid NMEA sentences')
    return records, dict(valid_sentence_types=dict(counts), rejected=dict(rejected),
                         source_bytes=len(raw), non_ascii_bytes=sum(b > 127 for b in raw),
                         total_dollar_markers=raw.count(b'$'), accepted_sentences=len(records))


def parse_nmea(path, expected_date):
    records, stats = extract_nmea(path)
    anchors, rmc_status, malformed = [], {}, []
    for offset, p in records:
        try:
            if p[0].endswith('RMC') and len(p) > 9 and p[1] and p[9]:
                t = rmc_date_ns(p[9]) + tod_ns(p[1])
                anchors.append((offset, t))
                rmc_status[t] = p[2]
            elif p[0].endswith('ZDA') and len(p) > 4:
                dt = datetime(int(p[4]), int(p[3]), int(p[2]), tzinfo=timezone.utc)
                anchors.append((offset, int(dt.timestamp()) * NS + tod_ns(p[1])))
        except (ValueError, InvalidOperation, IndexError) as exc:
            malformed.append(dict(byte_offset=offset, type=p[0], reason=str(exc)))
    if not anchors:
        # Expected date is official sequence metadata, never estimated from GT.
        day = int(datetime.fromisoformat(expected_date).replace(tzinfo=timezone.utc).timestamp()) * NS
        first = next((p[1] for _, p in records if p[0].endswith('GGA') and len(p)>1), None)
        if first is None:
            raise ValueError('No GGA position sentences')
        anchors = [(0, day + tod_ns(first))]
        stats['calendar_source'] = 'EXPLICIT_SEQUENCE_DATE_NO_RMC_OR_ZDA'
    else:
        stats['calendar_source'] = 'CHECKSUM_VALID_RMC_OR_ZDA'
    anchors.sort()
    anchor_offsets = np.array([x[0] for x in anchors])
    rows, rejected_gga = [], []
    for offset, p in records:
        if not p[0].endswith('GGA'):
            continue
        try:
            if len(p) < 13:
                raise ValueError('Incomplete GGA')
            ai = max(0, int(np.searchsorted(anchor_offsets, offset, side='right')) - 1)
            t = assign_date(tod_ns(p[1]), anchors[ai][1])
            day = iso_ns(t)[:10]
            expected = datetime.fromisoformat(expected_date).date()
            if abs((datetime.fromisoformat(day).date() - expected).days) > 1:
                raise ValueError('GNSS calendar differs from declared sequence')
            quality = int(p[6]) if p[6] else 0
            latitude = nmea_degrees(p[2], p[3], True) if p[2] else np.nan
            longitude = nmea_degrees(p[4], p[5], False) if p[4] else np.nan
            h_msl = float(p[9]) if p[9] and p[10] == 'M' else np.nan
            geoid = float(p[11]) if p[11] and p[12] == 'M' else np.nan
            rows.append(dict(time_ns=t, latitude_deg=latitude, longitude_deg=longitude,
                             orthometric_height_m=h_msl, geoid_separation_m=geoid,
                             ellipsoid_height_m=h_msl + geoid, fix_quality=quality,
                             satellites=int(p[7]) if p[7] else 0,
                             hdop=float(p[8]) if p[8] else np.nan,
                             matched_rmc_status=rmc_status.get(t, ''), source_byte_offset=offset))
        except (ValueError, InvalidOperation, IndexError) as exc:
            rejected_gga.append(dict(byte_offset=offset, reason=str(exc)))
    if not rows:
        raise ValueError('No parseable GGA observations')
    all_rows = pd.DataFrame(rows)
    original_t = all_rows['time_ns'].to_numpy(np.int64)
    stats['backward_time_steps_in_source'] = int(np.sum(np.diff(original_t) < 0))
    stats['date_anchors'] = len(anchors)
    stats['malformed_date_messages'] = len(malformed)
    stats['rejected_gga_count'] = len(rejected_gga)
    stats['rejected_gga_examples'] = rejected_gga[:20]
    stats['metric_uncertainty_available'] = False
    stats['hdop_units'] = 'DIMENSIONLESS_NOT_METRES'
    all_rows = all_rows.sort_values('time_ns', kind='stable').reset_index(drop=True)
    all_rows['duplicate_epoch'] = all_rows.duplicated('time_ns', keep=False)
    conflicts = []
    for t, group in all_rows[all_rows['duplicate_epoch']].groupby('time_ns'):
        fields = ['latitude_deg', 'longitude_deg', 'ellipsoid_height_m', 'fix_quality']
        if len(group[fields].drop_duplicates()) > 1:
            conflicts.append(int(t))
    canonical = all_rows.drop_duplicates('time_ns', keep='first').copy().reset_index(drop=True)
    canonical['duplicate_conflict'] = canonical['time_ns'].isin(conflicts)
    stats['collapsed_duplicate_rows'] = len(all_rows) - len(canonical)
    stats['conflicting_duplicate_epochs'] = len(conflicts)
    stats['checksum_valid_gga_rows'] = len(all_rows)
    return canonical, all_rows, stats


def parse_imu(path, hold_ns):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    required = ['field.header.stamp'] + IMU_CHANNELS
    missing = [x for x in required if x not in header]
    if missing:
        raise ValueError('Missing native IMU columns: ' + ', '.join(missing))
    optional = [c for c in ('%time', 'field.header.seq', 'field.header.frame_id') if c in header]
    dtype = {c: 'string' for c in ['field.header.stamp'] + optional}
    frame = pd.read_csv(path, usecols=required + optional, dtype=dtype)
    if len(frame) < 2:
        raise ValueError('At least two native IMU rows required')
    time_values, ros_values, bad_clock = [], [], []
    for k, value in enumerate(frame['field.header.stamp']):
        try:
            time_values.append(exact_ns(value))
            ros_values.append(exact_ns(frame['%time'].iloc[k]) if '%time' in frame else time_values[-1])
            bad_clock.append(False)
        except (ValueError, InvalidOperation, TypeError):
            # Clockless records cannot be placed on the replay axis; count them.
            if len(time_values) > len(ros_values):
                time_values.pop()
            time_values.append(0); ros_values.append(0); bad_clock.append(True)
    measured = np.asarray(time_values, np.int64)
    recorded = np.asarray(ros_values, np.int64)
    numeric = frame[IMU_CHANNELS].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    has_clock = ~np.asarray(bad_clock) & (measured > 0) & (recorded > 0)
    selected = np.flatnonzero(has_clock)
    if len(selected) < 2:
        raise ValueError('Insufficient timestamped native IMU observations')
    source_nonmonotone = int(np.sum(np.diff(measured[selected]) < 0))
    order = selected[np.argsort(measured[selected], kind='stable')]
    measured, recorded, numeric = measured[order], recorded[order], numeric[order]
    unique_t, first, counts = np.unique(measured, return_index=True, return_counts=True)
    valid = np.isfinite(numeric).all(axis=1)
    conflict = np.zeros(len(first), bool)
    for group in np.flatnonzero(counts > 1):
        start, length = first[group], counts[group]
        vals = numeric[start:start+length]
        conflict[group] = not np.array_equal(vals, np.broadcast_to(vals[0], vals.shape), equal_nan=True)
    # First occurrence is retained; a conflicting epoch becomes unavailable.
    t, recv, values, source_row = measured[first], recorded[first], numeric[first], order[first] + 2
    ok = valid[first] & ~conflict
    gaps = np.diff(t)
    segment = np.full(len(t), -1, np.int64)
    next_segment = -1
    for i in range(len(t)):
        if not ok[i]:
            continue
        if i == 0 or not ok[i-1] or t[i] - t[i-1] > hold_ns:
            next_segment += 1
        segment[i] = next_segment
    arrays = dict(time_ns=t, recorded_ros_time_ns=recv,
                  available_time_ns=np.maximum(t, recv), gyro_radps=values[:, :3],
                  force_mps2=values[:, 3:], valid=ok, segment_id=segment,
                  source_csv_row=source_row.astype(np.int64))
    stats = dict(raw_rows=len(frame), saved_unique_rows=len(t), clockless_rows=int((~has_clock).sum()),
                 source_backward_steps=source_nonmonotone, collapsed_duplicates=len(order)-len(t),
                 conflicting_duplicate_epochs=int(conflict.sum()), invalid_unique_rows=int((~ok).sum()),
                 valid_native_rows=int(ok.sum()), segment_count=next_segment+1,
                 dt_s=quantiles(gaps/NS), gaps_over_hold=int((gaps > hold_ns).sum()),
                 nominal_hz=NS/float(np.median(gaps)),
                 recorded_minus_measurement_ms=quantiles((recv-t)/1e6),
                 timestamp_source='field.header.stamp parsed as exact int64 nanoseconds',
                 availability_source='max(field.header.stamp, %time), no backdating',
                 gyro_units='rad/s', force_units='m/s^2, specific force retains gravity',
                 gravity_removed=False, orientation_columns_used=False, magnetometer_used=False,
                 force_norm_mps2=quantiles(np.linalg.norm(values[ok, 3:], axis=1)),
                 gyro_norm_radps=quantiles(np.linalg.norm(values[ok, :3], axis=1)))
    if 'field.header.frame_id' in frame:
        stats['frame_ids'] = sorted(str(x) for x in frame['field.header.frame_id'].dropna().unique())
    gap_rows = [dict(left_time_ns=int(t[i]), right_time_ns=int(t[i+1]), dt_s=(t[i+1]-t[i])/NS)
                for i in np.flatnonzero(gaps > hold_ns)]
    return arrays, stats, gap_rows


def parse_reference(path, gps_utc_offset_s):
    rows, rejected = [], []
    with Path(path).open('r', encoding='utf-8-sig', errors='strict') as source:
        for lineno, text in enumerate(source, 1):
            fields = text.split()
            if not fields or not re.match(r'^\d{9,}(?:\.\d+)?$', fields[0]):
                continue
            try:
                if len(fields) != 20:
                    raise ValueError(f'Expected 20 numeric reference fields, got {len(fields)}')
                t = exact_ns(fields[0], seconds=True)
                gps_utc = GPS_EPOCH_NS + int(fields[1].split('.')[0])*604800*NS + exact_ns(fields[2], seconds=True) - gps_utc_offset_s*NS
                lat = dms_degrees(*fields[3:6], maximum=90)
                lon = dms_degrees(*fields[6:9], maximum=180)
                v = [float(x) for x in fields[9:]]
                rows.append(dict(time_ns=t, latitude_deg=lat, longitude_deg=lon, ellipsoid_height_m=v[0],
                                 velocity_body_x_mps=v[1], velocity_body_y_mps=v[2], velocity_body_z_mps=v[3],
                                 acceleration_body_x_mps2=v[4], acceleration_body_y_mps2=v[5], acceleration_body_z_mps2=v[6],
                                 roll_deg=v[7], pitch_deg=v[8], heading_deg=v[9], quality_code=int(v[10]),
                                 gps_utc_consistency_ns=t-gps_utc, source_line=lineno))
            except (ValueError, InvalidOperation, IndexError) as exc:
                rejected.append(dict(source_line=lineno, reason=str(exc)))
    if len(rows) < 2:
        raise ValueError('Insufficient reference rows; verify the TXT is not HTML')
    ref = pd.DataFrame(rows).sort_values('time_ns', kind='stable').reset_index(drop=True)
    if ref['time_ns'].duplicated().any():
        raise ValueError('Duplicate reference timestamps require explicit review')
    value_cols = [c for c in ref if c not in ('source_line',)]
    ref['valid'] = np.isfinite(ref[value_cols].to_numpy(float)).all(axis=1)
    stats = dict(rows=len(ref), rejected_rows=len(rejected), rejected_examples=rejected[:10],
                 utc_vs_gps_max_error_ns=int(np.max(np.abs(ref['gps_utc_consistency_ns']))),
                 quality_codes=dict(Counter(int(x) for x in ref['quality_code'])),
                 quality_code_semantics='Inertial Explorer Q; not an NMEA fix code; no outcome-based filtering',
                 orientation_units='degrees, original navigation export convention retained',
                 velocity_frame='original reference body frame; not transferred to IMU in this stage',
                 reference_used_in_operational_inputs=False)
    return ref, stats


def parse_extrinsic(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    if '<html' in text.lower() or '<!doctype' in text.lower():
        raise ValueError('extrinsic.yaml contains a GitHub HTML page; use Download raw file')
    matrices = {}
    for m in re.finditer(r'(?ms)^([A-Za-z][A-Za-z0-9_]*):[^\n]*opencv-matrix(.*?data:\s*\[([^\]]+)\])', text):
        name, body, values = m.groups()
        rows = int(re.search(r'rows:\s*(\d+)', body).group(1))
        cols = int(re.search(r'cols:\s*(\d+)', body).group(1))
        numbers = np.fromstring(values.replace('\n', ' '), sep=',')
        if len(numbers) != rows*cols or not np.isfinite(numbers).all():
            raise ValueError('Malformed calibration matrix ' + name)
        matrix = numbers.reshape(rows, cols)
        if matrix.shape != (4, 4) or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8):
            raise ValueError('Invalid homogeneous transform ' + name)
        r = matrix[:3, :3]
        if not np.allclose(r.T@r, np.eye(3), atol=5e-4) or abs(np.linalg.det(r)-1) > 5e-4:
            raise ValueError('Invalid rotation in ' + name)
        matrices[name] = matrix.tolist()
    for key in ('ANTENNA_T_IMU', 'body_T_SPAN'):
        if key not in matrices:
            raise ValueError('Missing required calibration matrix ' + key)
    return dict(matrices=matrices, axis_note='Official file: x right, y forward, z up',
                transform_convention='Preserved as published; reference body-to-ENU and lever-arm transfer are not applied in step 01',
                raw_file_sha256=sha256(path))


def imu_interval_coverage(a, b, imu, hold_ns, arrival_aware=True):
    """Zero-order-hold support using only IMU observations available by b.

    No future measurement is used to bridge a missing interval. Invalid observed
    rows break support. A valid sample expires exactly hold_ns after its stamp.
    """
    a, b, hold_ns = int(a), int(b), int(hold_ns)
    if b <= a:
        return dict(covered_ns=0, unsupported_ns=max(0, b-a), fully_supported=False,
                    maximum_age_ns=None, latest_observed_imu_ns=None)
    t = imu['time_ns']
    lo = max(0, int(np.searchsorted(t, a-hold_ns, side='left')))
    hi = int(np.searchsorted(t, b, side='right'))
    ix = np.arange(lo, hi)
    if arrival_aware:
        ix = ix[imu['available_time_ns'][ix] <= b]
    if not len(ix):
        return dict(covered_ns=0, unsupported_ns=b-a, fully_supported=False,
                    maximum_age_ns=None, latest_observed_imu_ns=None)
    ts = t[ix]
    nxt = np.r_[ts[1:], np.int64(b)]
    starts = np.maximum(ts, a)
    ends = np.minimum(np.minimum(nxt, b), ts+hold_ns)
    lengths = np.where(imu['valid'][ix], np.maximum(0, ends-starts), 0)
    covered = int(lengths.sum())
    maximum_age = int(np.max((ends-ts)[lengths > 0])) if np.any(lengths>0) else None
    return dict(covered_ns=covered, unsupported_ns=(b-a)-covered,
                fully_supported=(covered == b-a), maximum_age_ns=maximum_age,
                latest_observed_imu_ns=int(ts[-1]))


def add_check(checks, recording, name, passed, detail, severity='ERROR'):
    checks.append(dict(recording=recording, check=name, passed=bool(passed),
                       severity=severity, detail=str(detail)))


def match_reference_times(query, ref, tolerance_ns, gap_ns):
    """Offline-only support ledger; reference never changes operational masks."""
    rt = ref['time_ns'].to_numpy(np.int64)
    result = []
    for t in query:
        i = int(np.searchsorted(rt, t))
        candidates = [x for x in (i-1, i) if 0 <= x < len(rt)]
        nearest = min(candidates, key=lambda x: abs(int(rt[x])-int(t)))
        error = int(rt[nearest])-int(t)
        exact = abs(error) <= tolerance_ns and bool(ref['valid'].iloc[nearest])
        bracket = i > 0 and i < len(rt) and rt[i]-rt[i-1] <= gap_ns and bool(ref['valid'].iloc[i-1]) and bool(ref['valid'].iloc[i])
        result.append(dict(time_ns=int(t), nearest_reference_delta_s=error/NS,
                           reference_exact_available=exact, reference_bounded_bracket_available=bool(bracket),
                           interpolation_applied=False))
    return pd.DataFrame(result)


def plot_recording(out, g, ref, imu, intervals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9})
    plots = out/'plots'; plots.mkdir(exist_ok=True)
    q0 = int(g['time_ns'].iloc[0]); age = (g['time_ns'].to_numpy(np.int64)-q0)/NS
    good = g['position_valid'].to_numpy(bool)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(g['east_m'].where(g['position_valid']), g['north_m'].where(g['position_valid']), label='Receiver GNSS antenna')
    ax.plot(ref['east_m'], ref['north_m'], lw=1, alpha=.8, label='Reference sensor (offline, no lever-arm transfer)')
    ax.set(xlabel='Local east (m)', ylabel='Local north (m)', title='Normal recording: original paths, no synthetic attacks')
    ax.axis('equal'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(plots/'normal_paths.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
    axes[0].plot(age, g['hdop'], lw=.8); axes[0].set_ylabel('HDOP\n(dimensionless)')
    stride = max(1, len(imu['time_ns'])//6000)
    it = (imu['time_ns'][::stride]-q0)/NS
    axes[1].plot(it, np.linalg.norm(imu['force_mps2'][::stride], axis=1), lw=.5)
    axes[1].set_ylabel('Specific-force\nnorm (m/s²)')
    axes[2].plot(age[1:], np.diff(g['time_ns'].to_numpy(np.int64))/NS, lw=.7)
    axes[2].axhline(2.5, c='tab:red', ls='--', lw=.7); axes[2].set_ylabel('GNSS dt (s)')
    axes[3].step((intervals['end_ns'].to_numpy(np.int64)-q0)/NS, intervals['interval_usable'].astype(int), where='post')
    axes[3].set(ylim=(-.1, 1.1), yticks=[0, 1], ylabel='Usable\ninterval', xlabel='Seconds from first GNSS epoch')
    for axis in axes: axis.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(plots/'sensor_support.png', dpi=160); plt.close(fig)


def prepare_recording(raw, out, spec, cfg, checks, log):
    name = spec['name']; log.info('%s: checking inputs', name)
    raw = raw/name; out = out/name; out.mkdir(parents=True, exist_ok=False)
    if not raw.is_dir():
        raise FileNotFoundError('Missing recording folder: ' + str(raw))
    required = [spec[k] for k in ('gnss_file', 'imu_file', 'reference_file', 'extrinsic_file')]
    for filename in required:
        if not (raw/filename).is_file():
            raise FileNotFoundError('Missing input: ' + str(raw/filename))
    inventory = [dict(recording=name, name=p.name, size_bytes=p.stat().st_size,
                      sha256=sha256(p), required=p.name in required,
                      used_for_motion=p.name in (spec['gnss_file'], spec['imu_file']))
                 for p in sorted(raw.iterdir()) if p.is_file()]
    write_csv(out/'source_inventory.csv', inventory)
    hold_ns = round(cfg['maximum_imu_hold_s']*NS)
    imu, imu_stats, imu_gaps = parse_imu(raw/spec['imu_file'], hold_ns)
    log.info('%s: native IMU rows %d; no resampling', name, len(imu['time_ns']))
    g, raw_gga, gnss_stats = parse_nmea(raw/spec['gnss_file'], spec['expected_utc_date'])
    ref, ref_stats = parse_reference(raw/spec['reference_file'], cfg['reference_gps_utc_offset_s'])
    calibration = parse_extrinsic(raw/spec['extrinsic_file'])
    g['position_valid'] = (g['fix_quality'].isin(cfg['gnss_fix_qualities']) &
                           np.isfinite(g[['latitude_deg', 'longitude_deg', 'ellipsoid_height_m']]).all(axis=1) &
                           ~g['duplicate_conflict'] & (g['matched_rmc_status'] != 'V'))
    if not g['position_valid'].any():
        raise ValueError('No valid native GNSS positions')
    anchor = g[g['position_valid']].iloc[0]
    origin = dict(latitude_deg=float(anchor['latitude_deg']), longitude_deg=float(anchor['longitude_deg']),
                  ellipsoid_height_m=float(anchor['ellipsoid_height_m']), time_ns=int(anchor['time_ns']),
                  source='FIRST_VALID_RECEIVER_GGA_NOT_REFERENCE', frame='WGS84 ECEF -> fixed local ENU')
    for frame in (g, ref):
        xyz = enu(frame['latitude_deg'], frame['longitude_deg'], frame['ellipsoid_height_m'], origin)
        frame['east_m'], frame['north_m'], frame['up_m'] = xyz.T
    t = g['time_ns'].to_numpy(np.int64)
    rtime = ref['time_ns'].to_numpy(np.int64)
    itime = imu['time_ns']
    if not (np.all(np.diff(t)>0) and np.all(np.diff(itime)>0) and np.all(np.diff(rtime)>0)):
        raise ValueError('Prepared clocks must be strictly increasing')
    common_start = max(int(t[0]), int(itime[0]), int(rtime[0]))
    common_end = min(int(t[-1]), int(itime[-1]), int(rtime[-1]))
    if common_end <= common_start:
        raise ValueError('No GNSS/IMU/reference clock overlap; no automatic shift is attempted')
    g['inside_imu_time_span'] = (t>=itime[0]) & (t<=itime[-1])
    # This is temporal scope only. No reference-dependent operational filtering.
    g['inside_reference_time_span_offline_only'] = (t>=rtime[0]) & (t<=rtime[-1])
    interval_rows = []
    valid_g = g['position_valid'].to_numpy(bool)
    position = g[['east_m','north_m']].to_numpy(float)
    for i in range(1, len(t)):
        a, b = int(t[i-1]), int(t[i]); dt = (b-a)/NS
        coverage = imu_interval_coverage(a, b, imu, hold_ns, arrival_aware=True)
        measurement_only = imu_interval_coverage(a, b, imu, hold_ns, arrival_aware=False)
        reasons = []
        if not (valid_g[i-1] and valid_g[i]): reasons.append('INVALID_GNSS_ENDPOINT')
        if dt > cfg['maximum_gnss_interval_s']: reasons.append('GNSS_INTERVAL_OVER_2_5S')
        if not coverage['fully_supported']: reasons.append('INCOMPLETE_CAUSAL_IMU_SUPPORT')
        row = dict(start_ns=a, end_ns=b, dt_s=dt, interval_usable=not reasons,
                   reason=';'.join(reasons), imu_supported=coverage['fully_supported'],
                   imu_measurement_time_supported=measurement_only['fully_supported'],
                   uncovered_imu_s=coverage['unsupported_ns']/NS,
                   latest_observed_imu_ns=coverage['latest_observed_imu_ns'],
                   east_velocity_mps=(position[i,0]-position[i-1,0])/dt if not reasons else np.nan,
                   north_velocity_mps=(position[i,1]-position[i-1,1])/dt if not reasons else np.nan)
        interval_rows.append(row)
    intervals = pd.DataFrame(interval_rows)
    # Build nullable timestamp columns from the original integer list, not a
    # float64 column containing NaN (which would already have lost precision).
    intervals['latest_observed_imu_ns'] = pd.Series(
        [r['latest_observed_imu_ns'] for r in interval_rows], dtype='Int64')
    g['incoming_interval_usable'] = np.r_[False, intervals['interval_usable'].to_numpy(bool)]
    # This offline feasibility table uses common stream coverage, not unobserved
    # tails. It does not alter runtime observations or choose actual onsets.
    temporal_candidates = ((t-common_start)/NS >= cfg['minimum_pre_onset_history_s']) & ((common_end-t)/NS >= cfg['minimum_followup_for_all_declared_profiles_s']) & valid_g
    # Feasibility ledger only; it does not select any onset or create attacks.
    feasibility = pd.DataFrame(dict(time_ns=t, temporal_history_followup_eligible=temporal_candidates,
                                   incoming_interval_usable=g['incoming_interval_usable']))
    match = match_reference_times(t, ref, round(cfg['reference_match_tolerance_s']*NS),
                                  round(cfg['maximum_reference_interpolation_gap_s']*NS))
    operational = out/'operational'; operational.mkdir()
    offline = out/'offline_only'; offline.mkdir()
    np.savez_compressed(operational/'imu_native.npz', **imu)
    # Reference mask is removed from runtime GNSS files, including CSV.
    gnss_runtime = g.drop(columns=['inside_reference_time_span_offline_only'])
    write_csv(operational/'gnss.csv', gnss_runtime)
    np.savez_compressed(operational/'gnss.npz', time_ns=t, position_EN_m=position,
                        usable=valid_g, fix_quality=g['fix_quality'].to_numpy(np.int16),
                        satellites=g['satellites'].to_numpy(np.int16), hdop=g['hdop'].to_numpy(float),
                        ellipsoid_height_m=g['ellipsoid_height_m'].to_numpy(float),
                        interval_usable=g['incoming_interval_usable'].to_numpy(bool))
    write_csv(operational/'gnss_intervals.csv', intervals)
    write_json(operational/'frame.json', origin)
    write_csv(offline/'reference_navigation.csv', ref)
    write_csv(offline/'reference_time_support.csv', match)
    write_csv(offline/'attack_timing_feasibility_only.csv', feasibility)
    write_csv(out/'parsed_gga_all.csv', raw_gga)
    write_csv(out/'imu_gaps_over_20ms.csv', imu_gaps)
    stride = max(1, len(itime)//1500)
    sample_ix = np.unique(np.r_[np.arange(min(30,len(itime))), np.arange(0,len(itime),stride),
                                np.arange(max(0,len(itime)-30),len(itime))]).astype(int)
    write_csv(out/'imu_review_sample.csv', dict(time_ns=itime[sample_ix],
              recorded_ros_time_ns=imu['recorded_ros_time_ns'][sample_ix],
              gx_radps=imu['gyro_radps'][sample_ix,0], gy_radps=imu['gyro_radps'][sample_ix,1], gz_radps=imu['gyro_radps'][sample_ix,2],
              fx_mps2=imu['force_mps2'][sample_ix,0], fy_mps2=imu['force_mps2'][sample_ix,1], fz_mps2=imu['force_mps2'][sample_ix,2],
              valid=imu['valid'][sample_ix], segment_id=imu['segment_id'][sample_ix]))
    calibration_dir = out/'calibration'; calibration_dir.mkdir()
    for p in raw.glob('*.yaml'):
        shutil.copyfile(p, calibration_dir/p.name)
    write_json(calibration_dir/'parsed_extrinsics.json', calibration)
    add_check(checks,name,'reference_UTC_GPS_agreement',ref_stats['utc_vs_gps_max_error_ns']<=1_000_000,
              f"maximum discrepancy {ref_stats['utc_vs_gps_max_error_ns']} ns")
    add_check(checks,name,'complete_temporal_overlap',common_end>common_start,f'{(common_end-common_start)/NS:.3f} s')
    add_check(checks,name,'native_IMU_gravity_retained',5<imu_stats['force_norm_mps2']['median']<15,
              f"median force norm {imu_stats['force_norm_mps2']['median']:.4f} m/s²",'WARNING')
    add_check(checks,name,'native_IMU_continuity',imu_stats['gaps_over_hold']==0,
              f"{imu_stats['gaps_over_hold']} gaps exceed 20 ms; no bridging",'WARNING')
    add_check(checks,name,'GNSS_interval_continuity',bool((intervals['dt_s']<=cfg['maximum_gnss_interval_s']).all()),
              f"{int((intervals['dt_s']>cfg['maximum_gnss_interval_s']).sum())} GNSS gaps exceed 2.5 s",'WARNING')
    add_check(checks,name,'NMEA_original_checksums',not gnss_stats['rejected'],gnss_stats['rejected'],'WARNING')
    add_check(checks,name,'GNSS_metric_uncertainty_mapping',False,
              'GGA provides dimensionless HDOP, not TEX-CUP metric position_scale_m. Mapping/calibration is deferred; no surrogate metres are invented.','NEXT_STAGE')
    add_check(checks,name,'reference_frame_transfer_applied',False,
              'Original body velocity/attitude retained offline. Body-to-Earth convention and rigid-body transfer must be resolved before force calibration.','NEXT_STAGE')
    add_check(checks,name,'eight_onsets_temporally_possible',int(temporal_candidates.sum())>=8,
              f'{int(temporal_candidates.sum())} valid-position epochs have 120 s history and 205 s follow-up inside common stream coverage; onsets not selected','WARNING')
    # Verify the information boundary and serialized precision, not only formulas.
    with np.load(operational/'imu_native.npz', allow_pickle=False) as saved:
        if not np.array_equal(saved['time_ns'], itime): raise ValueError('Saved IMU timestamps changed')
        if not np.array_equal(saved['force_mps2'], imu['force_mps2'], equal_nan=True): raise ValueError('Saved force values changed')
    with np.load(operational/'gnss.npz', allow_pickle=False) as saved:
        if not np.array_equal(saved['time_ns'], t): raise ValueError('Saved GNSS timestamps changed')
        if any('ref' in k or 'label' in k or 'attack' in k for k in saved.files): raise ValueError('Offline data entered operational GNSS arrays')
    # Check CSV did not encode timestamps in scientific notation or rounded floats.
    saved_t = pd.read_csv(operational/'gnss.csv', usecols=['time_ns'], dtype={'time_ns':'int64'})['time_ns'].to_numpy()
    if not np.array_equal(saved_t, t): raise ValueError('GNSS CSV lost nanosecond precision')
    add_check(checks,name,'saved_arrays_and_information_boundary',True,'Exact timestamp/force round trip; reference and attack information absent')
    try:
        plot_recording(out, g, ref, imu, intervals)
    except Exception as exc:
        add_check(checks,name,'diagnostic_plots',False,str(exc),'WARNING')
        log.warning('%s plots unavailable: %s',name,exc)
    reference_speed = np.linalg.norm(ref[['velocity_body_x_mps','velocity_body_y_mps','velocity_body_z_mps']].to_numpy(float),axis=1)
    first_non_low = np.flatnonzero((reference_speed >= .15) | ~ref['valid'].to_numpy(bool))
    low_count = int(first_non_low[0]) if len(first_non_low) else len(ref)
    low_prefix_s = (int(rtime[low_count-1])-int(rtime[0]))/NS if low_count else 0.
    ref_stats['initial_low_motion_prefix_diagnostic_s'] = low_prefix_s
    ref_stats['initial_low_motion_threshold_mps'] = .15
    ref_stats['prefix_diagnostic_is_offline_only_not_startup_calibration'] = True
    summary = dict(name=name, official_name=spec['official_name'], prospective_role=spec['prospective_role'],
                   start_utc=iso_ns(t[0]), end_utc=iso_ns(t[-1]), gnss_span_s=(int(t[-1])-int(t[0]))/NS,
                   gnss_epochs=len(t), valid_gnss_epochs=int(valid_g.sum()), gnss_dt_s=quantiles(np.diff(t)/NS),
                   intervals=len(intervals), usable_intervals=int(intervals['interval_usable'].sum()),
                   causal_imu_supported_intervals=int(intervals['imu_supported'].sum()),
                   common_start_ns=common_start, common_end_ns=common_end, common_span_s=(common_end-common_start)/NS,
                   gnss_epochs_outside_imu_span=int((~g['inside_imu_time_span']).sum()),
                   temporal_onset_candidates=int(temporal_candidates.sum()),
                   gnss=gnss_stats, imu=imu_stats, reference=ref_stats,
                   coordinate_origin=origin, calendar_shift_or_motion_alignment_applied=False,
                   native_frames_retained=True, preprocessing_only=True,
                   detector_ready=False, all_generated_sensor_arrays_have_no_fitted_transform=True)
    write_json(out/'audit_summary.json',summary)
    log.info('%s: %d GNSS epochs; %d/%d usable causal intervals',name,len(t),summary['usable_intervals'],len(intervals))
    return summary, [(raw/r['name'],r['sha256']) for r in inventory]


def write_report(run, summaries, checks, status):
    rows = []
    for s in summaries:
        rows.append(dict(recording=s['name'], gnss_epochs=s['gnss_epochs'], imu_native_rows=s['imu']['saved_unique_rows'],
                         reference_rows=s['reference']['rows'], usable_intervals=s['usable_intervals'],
                         all_intervals=s['intervals'], common_span_s=s['common_span_s'],
                         gnss_maximum_gap_s=s['gnss_dt_s']['maximum'],
                         imu_gaps_over_20ms=s['imu']['gaps_over_hold'], temporal_onset_candidates=s['temporal_onset_candidates']))
    write_csv(run/'review'/'RECORDING_SUMMARY.csv', rows)
    write_csv(run/'review'/'CHECKS.csv', checks)
    text = ['# UrbanNav step 01: audit and base preparation', '', f'Status: **{status}**', '',
            'This run neither fits nor evaluates a detector and creates no attack variants.',
            'Original input files are read-only. All native IMU samples with valid clocks are retained; conflicting samples are unavailable.',
            '', '| Recording | GNSS epochs | Native IMU rows | Reference rows | Usable intervals |',
            '|---|---:|---:|---:|---:|']
    for s in summaries:
        text.append(f"| {s['name']} | {s['gnss_epochs']} | {s['imu']['saved_unique_rows']} | {s['reference']['rows']} | {s['usable_intervals']}/{s['intervals']} |")
    text += ['', '## What was preserved', '',
             '- Exact integer nanosecond timestamps; no clock offset fitted to GNSS/reference trajectories.',
             '- Receiver positions and quality reports; no reference-derived replacement positions.',
             '- Native gyro (rad/s) and gravity-containing specific force (m/s²); no resampling, gravity subtraction, smoothing, or bias fit.',
             '- Missing GNSS/IMU support; intervals longer than 2.5 s are unavailable and held IMU samples expire at 0.02 s.',
             '- IMU coverage is checked using both measurement and recorded availability times; no not-yet-observed IMU sample is used.',
             '- Reference navigation and timing-feasibility tables remain in offline_only.',
             '', '## Required before detector replay', '',
             '1. Resolve receiver-quality normalization: HDOP is dimensionless, whereas the TEX-CUP adapter expects a metric position scale. No unverified conversion is included.',
             '2. Resolve reference attitude convention and rigid-body transfer before any new sensor force calibration. The original fields and published extrinsics are retained.',
             '3. Freeze the external calibration/transfer protocol and partition boundaries before attack evaluation. No external model or thresholds have been selected here.',
             '4. Generate the registered TEX-CUP profiles only after this audit is reviewed; use the same eight-onset rule when support permits.',
             '', 'The 384 variants are conditional on eight eligible onsets and are not 384 independent drives.',
             'Plots compare original receiver and reference sensor coordinates without lever-arm transfer; they are not accuracy scores.',
             '', '## Checks needing attention', '']
    for c in checks:
        if not c['passed']:
            text.append(f"- [{c['severity']}] {c['recording']}: {c['check']}: {c['detail']}")
    (run/'review'/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return rows
