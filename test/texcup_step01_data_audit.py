#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TEX-CUP Step 01: read-only data audit, not a spoofing detector.

Save this ONE file in <project>/test/ and run it in PyCharm.
Default input: <project>/data/ (nested extracted directories are supported).
Default outputs: <project>/test/outputs/<run_id>/ and <project>/test/<run_id>.zip

Required: Python >=3.8 and numpy. Optional plots: matplotlib.
Install, if needed: python -m pip install numpy matplotlib
Optional explicit input: python texcup_step01_data_audit.py --data-root "D:/project/data"

No downloads, training, attack injection, threshold optimization, or raw-data writes.
Reference positions/velocities are used ONLY for offline evaluation in this audit.
"""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import html
import importlib.util
import io
import json
import math
import platform
import re
import shutil
import sys
import time
import traceback
import zipfile
from pathlib import Path

VERSION = "1.0.0"
UTC = dt.timezone.utc
GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=UTC).timestamp()
# Effective UTC dates and GPS-minus-UTC seconds, IERS historical leap seconds.
LEAPS = [
    ("1981-07-01", 1), ("1982-07-01", 2), ("1983-07-01", 3),
    ("1985-07-01", 4), ("1988-01-01", 5), ("1990-01-01", 6),
    ("1991-01-01", 7), ("1992-07-01", 8), ("1993-07-01", 9),
    ("1994-07-01", 10), ("1996-01-01", 11), ("1997-07-01", 12),
    ("1999-01-01", 13), ("2006-01-01", 14), ("2009-01-01", 15),
    ("2012-07-01", 16), ("2015-07-01", 17), ("2017-01-01", 18),
]
LEAP_TIMES = [(dt.datetime.fromisoformat(s).replace(tzinfo=UTC).timestamp(), v)
              for s, v in LEAPS]
POLICY = {
    "version": VERSION,
    "purpose": "Observational data audit; no detector or attack experiment",
    "expected_days": ["2019May09-rover", "2019May12-rover"],
    "gnss_to_reference_max_bracket_seconds": 1.5,
    "gnss_interval_max_seconds": 1.5,
    "imu_gap_factor_of_median_dt": 1.5,
    "imu_interval_min_sample_fraction": 0.8,
    "maximum_diagnostic_time_shift_seconds": 20.0,
    "time_shift_candidates_seconds": [-20, -18, -10, -2, -1, -.5, 0, .5, 1, 2, 10, 18, 20],
    "time_shift_application": "NONE: diagnostics never change the zero-shift comparison",
    "speed_bin_edges_mps": [0, 0.5, 5, 15],
    "turn_bin_edges_degrees_per_second": [0, 3, 10],
    "course_comparison_min_reference_speed_mps": 2.0,
    "normal_difference_diagnostic_lags_seconds": [1, 2, 5, 10, 30, 60],
    "horizontal_projection": "WGS84 ECEF to ENU, equal zero ellipsoid height for both latitude/longitude tracks",
    "vertical_comparison": "NMEA GGA MSL altitude + geoid separation minus reference ellipsoid height",
    "lever_arm_correction": "NONE; cross-sensor origin differences remain in position comparisons",
    "reference_uncertainty": "Reported post-processing standard deviations, not independent accuracy certificates",
    "imu_bias_gravity_attitude_calibration": "NOT estimated or validated by this script",
    "reference_use": "Offline evaluation ONLY; never an independent detector motion input",
    "gap_policy": "No extrapolation; no interpolation across reference gaps longer than 1.5 s",
    "duplicate_policy": "Preserve raw parsed rows; compare first valid observation per timestamp",
    "maximum_inventory_hash_bytes": 268435456,
    "attack_labels": "Not supplied by the selected recordings; none are invented",
    "scientific_suitability": "UNDECIDED until physical feasibility and independent validation",
    "source_documentation": [
        "https://rnl-data.ae.utexas.edu/texcup/readme.txt",
        "https://www.cnmoc.usff.navy.mil/Our-Commands/United-States-Naval-Observatory/Precise-Time-Department/Global-Positioning-System/GPS-Timing-Data-and-Information/",
    ],
}
np = None


def plain(obj):
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if np is not None and isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if np is not None and isinstance(obj, np.generic):
        return plain(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plain(data), ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for row in rows:
            vals = [row.get(k) for k in columns] if isinstance(row, dict) else row
            w.writerow(["" if plain(v) is None else plain(v) for v in vals])


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def iso(t):
    if t is None or not math.isfinite(float(t)):
        return None
    return dt.datetime.fromtimestamp(float(t), UTC).isoformat(timespec="milliseconds")


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def stats(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if not a.size:
        return {"n": 0}
    q = np.percentile(a, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    out = dict(zip(["min", "p01", "p05", "p25", "median", "p75", "p95", "p99", "max"], q))
    out.update(n=int(a.size), mean=float(a.mean()), std_population=float(a.std()))
    return plain(out)


def gps_utc(week, whole, fraction):
    gps = GPS_EPOCH + np.asarray(week) * 604800 + np.asarray(whole) + np.asarray(fraction)
    result = np.array(gps, dtype=float, copy=True)
    # Comparing GPS timestamps to the effective UTC date + new GPS-UTC offset
    # avoids applying a future leap second early. Leap-second instants themselves
    # are irrelevant to these 2019 recordings and are not resampled here.
    offset = np.zeros_like(result)
    for utc_effective, leap in LEAP_TIMES:
        offset = np.where(gps >= utc_effective + leap, leap, offset)
    return result - offset


def nmea_coordinate(text, hemisphere):
    x = number(text)
    if not math.isfinite(x) or hemisphere not in ("N", "S", "E", "W"):
        return float("nan")
    deg = math.floor(x / 100)
    minute = x - 100 * deg
    if x < 0 or not 0 <= minute < 60:
        return float("nan")
    result = deg + minute / 60
    if hemisphere in ("S", "W"):
        result = -result
    limit = 90 if hemisphere in ("N", "S") else 180
    return result if abs(result) <= limit else float("nan")


def time_of_day(text):
    if len(text) < 6:
        raise ValueError("Missing NMEA UTC time")
    h, m, s = int(text[:2]), int(text[2:4]), float(text[4:])
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError("Invalid NMEA time or unsupported leap-second instant")
    return h * 3600 + m * 60 + s


def nmea_timestamp(date, tod):
    if len(date) != 6:
        raise ValueError("Missing RMC UTC date")
    yy = int(date[4:])
    year = 1900 + yy if yy >= 80 else 2000 + yy
    day = dt.datetime(year, int(date[2:4]), int(date[:2]), tzinfo=UTC)
    return day.timestamp() + time_of_day(tod)


def checksum(line):
    if not line.startswith("$") or "*" not in line:
        return False
    body, end = line[1:].rsplit("*", 1)
    try:
        expected = int(end[:2], 16)
    except ValueError:
        return False
    v = 0
    for c in body:
        v ^= ord(c)
    return len(end) >= 2 and v == expected


def ecef(lat_deg, lon_deg, height=0.0):
    lat, lon = np.deg2rad(lat_deg), np.deg2rad(lon_deg)
    a, e2 = 6378137.0, 6.6943799901413165e-3
    n = a / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    return np.stack(((n + height) * np.cos(lat) * np.cos(lon),
                     (n + height) * np.cos(lat) * np.sin(lon),
                     (n * (1 - e2) + height) * np.sin(lat)), axis=-1)


def enu(lat, lon, origin):
    xyz = ecef(lat, lon) - ecef(origin[0], origin[1])
    p, l = math.radians(origin[0]), math.radians(origin[1])
    rotation = np.array([[-math.sin(l), math.cos(l), 0],
                         [-math.sin(p) * math.cos(l), -math.sin(p) * math.sin(l), math.cos(p)],
                         [math.cos(p) * math.cos(l), math.cos(p) * math.sin(l), math.sin(p)]])
    return xyz @ rotation.T


def wrap_deg(a):
    return (np.asarray(a) + 180) % 360 - 180


def normalized_reference_header(raw, row_length):
    if len(raw) == row_length:
        return raw, False
    clean = [name for name in raw if name.strip()]
    if len(clean) == row_length and len(set(clean)) == len(clean):
        return clean, True
    raise ValueError("Reference header/data width mismatch: {} vs {}".format(len(raw), row_length))


def internal_checks():
    checks = {}
    checks["WGS84_equator"] = bool(np.allclose(ecef(0., 0.), [6378137., 0., 0.], atol=1e-7))
    checks["degree_minute_latitude"] = abs(nmea_coordinate("3017.19494", "N") - 30.28658233333333) < 1e-10
    checks["west_longitude_sign"] = nmea_coordinate("09743.64993", "W") < 0
    checks["reject_bad_minutes"] = math.isnan(nmea_coordinate("3061.0", "N"))
    checks["NMEA_checksum_known"] = checksum("$GPRMC,123519,A,4807.038,N,01131.000,E,022.4,084.4,230394,003.1,W*6A")
    checks["reject_changed_checksum"] = not checksum("$GPRMC,123519,A,4807.038,N,01131.000,E,022.5,084.4,230394,003.1,W*6A")
    expected = dt.datetime(2019, 5, 12, 17, 32, 55, 520000, tzinfo=UTC).timestamp()
    checks["GPS_to_UTC_2019_18_seconds"] = abs(float(gps_utc(2053, 63193, .52)) - expected) < 1e-5
    h, fixed = normalized_reference_header(["date", "time", "userLabel", "", "northingSd"], 4)
    checks["reference_header_empty_column_only"] = fixed and h[2] == "userLabel" and h[3] == "northingSd"
    checks["heading_wrap"] = float(wrap_deg(1 - 359)) == 2
    checks["ENU_positive_east"] = enu(np.array([30.]), np.array([-96.99999]), (30., -97.))[0, 0] > 0
    fake = {"time": np.array([0., 1., 5.]), "latitude": np.array([0., 1., 5.]),
            "longitude": np.zeros(3), "heading": np.array([359., 1., 5.])}
    values, mask = interpolate_reference(fake, np.array([.5, 3., -1., 5.]))
    checks["reference_gap_no_extrapolation"] = mask.tolist() == [True, False, False, True]
    checks["circular_heading_interpolation"] = abs(float(wrap_deg(values["heading"][0]))) < 1e-10
    return checks


def discover_root(requested):
    if not requested.is_dir():
        raise FileNotFoundError("Data folder not found: {}. Put the extracted dataset in <project>/data/ or use --data-root.".format(requested))
    candidates = set()
    if any(requested.glob("2019May*-rover")):
        candidates.add(requested.resolve())
    for p in requested.rglob("2019May*-rover"):
        if p.is_dir():
            candidates.add(p.parent.resolve())
    if len(candidates) != 1:
        raise ValueError("Expected ONE extracted TEX-CUP dataset root under {}. Found {}. Use --data-root to choose the correct extracted folder.".format(requested, len(candidates)))
    return next(iter(candidates))


def inventory(root, out):
    declared = {}
    manifest_error = None
    manifest_path = root / "SOURCE_MANIFEST.json"
    if manifest_path.exists():
        try:
            declared = {x["file"]: x for x in json.loads(manifest_path.read_text(encoding="utf-8-sig"))["files"]}
        except Exception as e:
            manifest_error = str(e)
    rows, seen = [], set()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.is_symlink():
            raise ValueError("Symlink inside data root is not audited: " + str(p))
        rel = p.relative_to(root).as_posix()
        size = p.stat().st_size
        digest = sha256(p) if size <= POLICY["maximum_inventory_hash_bytes"] or rel in declared else None
        entry = declared.get(rel, {})
        status = "NOT_DECLARED_IN_PACKAGE_MANIFEST"
        if entry:
            status = "MATCH" if digest == entry.get("sha256") and size == entry.get("bytes") else "MISMATCH"
        rows.append(dict(file=rel, bytes=size, sha256=digest, manifest_status=status,
                         source=entry.get("source", "")))
        seen.add(rel)
    for rel, item in declared.items():
        if rel not in seen:
            rows.append(dict(file=rel, bytes=None, sha256=None, manifest_status="MISSING", source=item.get("source", "")))
    write_csv(out / "file_inventory.csv", ["file", "bytes", "sha256", "manifest_status", "source"], rows)
    copied = out / "provenance"
    copied.mkdir(exist_ok=True)
    for name in ("SOURCE_MANIFEST.json", "OFFICIAL_README.txt", "readme.txt"):
        if (root / name).is_file():
            shutil.copyfile(root / name, copied / name)
    return {"file_count": len(seen), "total_bytes": sum(x["bytes"] or 0 for x in rows),
            "manifest_present": manifest_path.exists(), "manifest_parse_error": manifest_error,
            "manifest_matches": sum(x["manifest_status"] == "MATCH" for x in rows),
            "manifest_failures": [x["file"] for x in rows if x["manifest_status"] in ("MISMATCH", "MISSING")],
            "unparsed_additional_files": [x["file"] for x in rows if x["file"].split("/")[-1] not in
                                          ("ublox.ubx", "lord_imu.log", "ground_truth.log", "SOURCE_MANIFEST.json", "OFFICIAL_README.txt", "readme.txt", "START_HERE_URDU.txt", "extrinsic_calibration.pdf")]}


def timing(t, nominal_gap, name, out):
    t = np.asarray(t, dtype=float)
    t = t[np.isfinite(t)]
    if not t.size:
        return {"rows": 0}
    d = np.diff(t)
    positive = d[d > 0]
    med = float(np.median(positive)) if positive.size else float("nan")
    gap_limit = nominal_gap if nominal_gap is not None else POLICY["imu_gap_factor_of_median_dt"] * med
    ix = np.where(d > gap_limit)[0]
    write_csv(out / (name + "_gaps.csv"), ["start_utc", "end_utc", "gap_seconds"],
              ((iso(t[i]), iso(t[i + 1]), d[i]) for i in ix))
    return {"rows": int(t.size), "start_utc": iso(t.min()), "end_utc": iso(t.max()),
            "duration_seconds": float(t.max() - t.min()), "dt_seconds": stats(d),
            "median_rate_hz": 1 / med if med > 0 else None,
            "duplicate_adjacent_timestamps": int((d == 0).sum()),
            "backward_adjacent_timestamps": int((d < 0).sum()),
            "gap_threshold_seconds": gap_limit, "gap_count": int(ix.size),
            "gap_elapsed_seconds": float(d[ix].sum()),
            "estimated_missing_samples": int(sum(max(0, round(float(x) / med) - 1) for x in d[ix])) if med > 0 else None}


def unique_sorted(data, valid):
    indices = np.flatnonzero(valid)
    indices = indices[np.argsort(data["time"][indices], kind="stable")]
    if indices.size:
        indices = indices[np.r_[True, np.diff(data["time"][indices]) > 0]]
    return {key: val[indices] for key, val in data.items()}, indices


def read_nmea(path, out):
    records, gga, problems = [], [], []
    counts, checksum_counts = collections.Counter(), collections.Counter()
    with path.open("rb") as f:
        magic = f.read(32)
    if not magic.startswith(b"$"):
        raise ValueError("Expected NMEA text in ublox.ubx; another binary format was found. No guessed binary decoding was attempted.")
    with path.open("r", encoding="ascii", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            s = raw.strip()
            if not s:
                continue
            if not s.startswith("$"):
                counts["NON_NMEA_LINE"] += 1
                continue
            fields = s.split("*", 1)[0].split(",")
            typ = fields[0][-3:]
            counts[typ] += 1
            ok = checksum(s)
            checksum_counts["valid" if ok else "invalid_or_missing"] += 1
            if not ok and len(problems) < 100:
                problems.append({"line": line_no, "issue": "CHECKSUM_INVALID_OR_MISSING", "sentence_type": typ})
            if typ == "RMC":
                rec = dict(line=line_no, time=float("nan"), latitude=float("nan"), longitude=float("nan"),
                           speed_mps=float("nan"), course_deg=float("nan"), status="", mode="", checksum_valid=ok)
                try:
                    rec["time"] = nmea_timestamp(fields[9], fields[1])
                    rec["status"] = fields[2]
                    rec["latitude"] = nmea_coordinate(fields[3], fields[4])
                    rec["longitude"] = nmea_coordinate(fields[5], fields[6])
                    rec["speed_mps"] = number(fields[7]) * (1852 / 3600)
                    rec["course_deg"] = number(fields[8])
                    rec["mode"] = fields[12] if len(fields) > 12 else ""
                except (ValueError, IndexError) as e:
                    if len(problems) < 100:
                        problems.append({"line": line_no, "issue": "RMC_PARSE", "detail": str(e)})
                records.append(rec)
            elif typ == "GGA" and ok:
                try:
                    gga.append(dict(tod=time_of_day(fields[1]), quality=number(fields[6]),
                                    satellites=number(fields[7]), hdop=number(fields[8]),
                                    altitude_msl_m=number(fields[9]) if fields[10] == "M" else float("nan"),
                                    geoid_separation_m=number(fields[11]) if fields[12] == "M" else float("nan")))
                except (ValueError, IndexError):
                    if len(problems) < 100:
                        problems.append({"line": line_no, "issue": "GGA_PARSE"})
    if not records:
        raise ValueError("No RMC epochs in GNSS file")
    # GGA has no date. Assign it to the nearest dated RMC epoch from this same
    # recording, considering midnight, then require <=0.05 s for the join.
    rt = np.array([r["time"] for r in records])
    finite = np.sort(rt[np.isfinite(rt)])
    if not finite.size:
        raise ValueError("No parseable dated GNSS timestamps")
    date0 = math.floor(float(finite[0]) / 86400) * 86400
    gg = {}
    for rec in gga:
        candidates = []
        for day_delta in (-1, 0, 1, 2):
            tt = date0 + day_delta * 86400 + rec["tod"]
            j = int(np.searchsorted(finite, tt))
            near = finite[max(0, j - 1):min(finite.size, j + 1)]
            if near.size:
                candidates.append((float(np.min(abs(near - tt))), tt))
        distance, tt = min(candidates)
        if distance <= .05:
            gg.setdefault(round(tt, 2), rec)
    columns = ["time", "latitude", "longitude", "speed_mps", "course_deg", "quality", "satellites", "hdop", "altitude_msl_m", "geoid_separation_m", "ellipsoid_height_m", "valid"]
    rows = []
    for rec in records:
        match = gg.get(round(rec["time"], 2), {}) if math.isfinite(rec["time"]) else {}
        for key in ["quality", "satellites", "hdop", "altitude_msl_m", "geoid_separation_m"]:
            rec[key] = match.get(key, float("nan"))
        rec["ellipsoid_height_m"] = rec["altitude_msl_m"] + rec["geoid_separation_m"]
        rec["valid"] = bool(rec["checksum_valid"] and rec["status"] == "A" and
                            all(math.isfinite(rec[k]) for k in ("time", "latitude", "longitude")))
        rec["utc"] = iso(rec["time"])
        rows.append(rec)
    write_csv(out / "gnss_rmc_all_rows.csv", ["line", "utc", "time", "status", "mode", "checksum_valid"] + columns[1:], rows)
    data = {k: np.array([r[k] for r in rows], dtype=bool if k == "valid" else float) for k in columns}
    cleaned, indices = unique_sorted(data, data["valid"])
    report = {"format": "NMEA text despite .ubx extension", "sentence_counts": dict(counts),
              "checksum_counts": dict(checksum_counts), "rmc_rows": len(rows),
              "valid_rmc_rows": int(data["valid"].sum()), "unique_valid_epochs": len(indices),
              "valid_fraction": float(data["valid"].mean()),
              "dropped_duplicate_valid_epochs": int(data["valid"].sum()) - len(indices),
              "status_counts": dict(collections.Counter(r["status"] for r in rows)),
              "receiver_mode_counts": dict(collections.Counter(r["mode"] for r in rows)),
              "active_rows_with_estimated_or_invalid_mode": sum(r["status"] == "A" and r["mode"] in ("E", "N") for r in rows),
              "negative_reported_speed_rows": int((data["speed_mps"] < 0).sum()),
              "all_rmc_timing": timing(data["time"], 1.5, "gnss_all", out),
              "valid_gnss_timing": timing(cleaned["time"], 1.5, "gnss_valid", out),
              "gga_fix_quality_counts": dict(collections.Counter(str(int(x)) for x in data["quality"] if math.isfinite(x))),
              "hdop": stats(cleaned["hdop"]), "satellites": stats(cleaned["satellites"]),
              "parse_and_checksum_examples": problems,
              "source_dependence": "NMEA speed/course are GNSS-derived; NOT independent motion measurements"}
    if not len(indices):
        raise ValueError("No valid GNSS epochs after status/checksum/coordinate checks")
    return cleaned, report


def read_reference(path, out):
    comments, raw_header, names, rows, problems = [], None, None, [], []
    repaired = False
    parse_error_count = 0
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw in enumerate(f, 1):
            s = raw.rstrip("\r\n")
            if not s.strip():
                continue
            if s.startswith("#"):
                comments.append(s)
                if s.startswith("#date"):
                    raw_header = s[1:].split("\t")
                continue
            values = s.split("\t")
            try:
                if raw_header is None:
                    raise ValueError("Reference header not found")
                if names is None:
                    names, repaired = normalized_reference_header(raw_header, len(values))
                if len(values) != len(names):
                    raise ValueError("Reference row width mismatch")
                rec = dict(zip(names, values))
                stamp = dt.datetime.strptime(rec["date"] + " " + rec["time"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=UTC).timestamp()
                rows.append([stamp] + [number(rec.get(k)) for k in REFERENCE_FIELDS])
            except (ValueError, KeyError) as e:
                parse_error_count += 1
                if len(problems) < 100:
                    problems.append({"line": line_no, "issue": str(e)})
    (out / "reference_original_header.txt").write_text("\n".join(comments), encoding="utf-8")
    if not rows:
        raise ValueError("No reference rows could be parsed")
    arr = np.asarray(rows, dtype=float)
    data = {k: arr[:, i] for i, k in enumerate(["time"] + REFERENCE_FIELDS)}
    valid = (np.isfinite(data["time"]) & np.isfinite(data["latitude"]) & np.isfinite(data["longitude"]) &
             (abs(data["latitude"]) <= 90) & (abs(data["longitude"]) <= 180))
    cleaned, ix = unique_sorted(data, valid)
    write_json(out / "reference_schema.json", {"original_header": raw_header, "parsed_header": names,
                                               "removed_empty_header_placeholder": repaired,
                                               "userLabel_empty_data_field_preserved": True})
    write_csv(out / "reference_epochs.csv", ["utc"] + ["time"] + REFERENCE_FIELDS,
              ([iso(cleaned["time"][i])] + [cleaned[k][i] for k in ["time"] + REFERENCE_FIELDS] for i in range(len(ix))))
    report = {"parsed_rows": len(rows), "unique_valid_rows": len(ix),
              "invalid_position_rows": int((~valid).sum()), "parse_error_count": parse_error_count,
              "parse_examples": problems, "original_timing": timing(data["time"], 1.5, "reference_original", out),
              "timing": timing(cleaned["time"], 1.5, "reference", out),
              "schema_empty_placeholder_removed_in_parser": repaired,
              "time_scale": "UTC" if any("(UTC)" in x for x in comments) else "UTC_ASSUMPTION_REQUIRES_REVIEW",
              "time_scale_note": "May09 explicitly labels UTC; May12 export omits the label. Shift diagnostics are reported, never applied.",
              "origin": "ATLANS-C IMU frame origin; not automatically the GNSS antenna phase center",
              "reported_uncertainty_m": {k: stats(cleaned[k]) for k in ["northingSd", "eastingSd", "heightSd"]},
              "reference_speed_mps": stats(np.hypot(cleaned["speedNorth"], cleaned["speedEast"])),
              "nonfinite_fields": {k: int((~np.isfinite(v)).sum()) for k, v in data.items()},
              "interpretation": "Post-processed GNSS/INS estimate with reported uncertainty; offline evaluation reference, not independently certified truth"}
    if not len(ix):
        raise ValueError("No valid reference epochs")
    return cleaned, report


REFERENCE_FIELDS = ["latitude", "longitude", "ellipsoidHeight", "orthometricHeight", "northingSd", "eastingSd", "heightSd", "heading", "roll", "pitch", "headingSd", "rollSd", "pitchSd", "speedNorth", "speedEast", "speedVertical", "speedNorthSd", "speedEastSd", "speedVerticalSd"]


def read_imu(path, out):
    headers = []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                headers.append(line.rstrip())
            elif line.strip():
                break
    (out / "imu_original_header.txt").write_text("\n".join(headers), encoding="utf-8")
    parse_errors = []
    parse_error_count = 0
    try:
        raw = np.loadtxt(str(path), delimiter=",", comments="#", dtype=float, ndmin=2, encoding="utf-8")
    except (ValueError, TypeError):
        records = []
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip() or line.startswith("#"):
                    continue
                try:
                    values = [float(v) for v in line.split(",")]
                    if len(values) != 9:
                        raise ValueError("Expected 9 columns")
                    records.append(values)
                except ValueError as e:
                    parse_error_count += 1
                    if len(parse_errors) < 100:
                        parse_errors.append({"line": line_no, "issue": str(e)})
        raw = np.asarray(records, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != 9 or not raw.shape[0]:
        raise ValueError("IMU data must contain 9 numeric columns and at least one row")
    time_ok = (np.isfinite(raw[:, :3]).all(axis=1) & (raw[:, 0] == np.floor(raw[:, 0])) &
               (raw[:, 1] == np.floor(raw[:, 1])) & (raw[:, 0] > 0) &
               (raw[:, 1] >= 0) & (raw[:, 1] < 604800) & (raw[:, 2] >= 0) & (raw[:, 2] < 1))
    all_times = gps_utc(raw[time_ok, 0], raw[time_ok, 1], raw[time_ok, 2])
    original_timing = timing(all_times, None, "imu_original", out)
    good = time_ok & np.isfinite(raw[:, 3:]).all(axis=1)
    t = gps_utc(raw[good, 0], raw[good, 1], raw[good, 2])
    vals = raw[good, 3:]
    order = np.argsort(t, kind="stable")
    t, vals = t[order], vals[order]
    unique = np.r_[True, np.diff(t) > 0]
    duplicates = int((~unique).sum())
    t, vals = t[unique], vals[unique]
    if t.size < 2:
        raise ValueError("Fewer than two unique finite IMU samples")
    d = np.diff(t)
    gap = POLICY["imu_gap_factor_of_median_dt"] * np.median(d)
    identical = np.all(np.diff(vals, axis=0) == 0, axis=1)
    longest, current = 1, 1
    for same in identical:
        current = current + 1 if same else 1
        longest = max(longest, current)
    bins = np.floor(t).astype(np.int64)
    seconds, inverse, n = np.unique(bins, return_inverse=True, return_counts=True)
    means = np.stack([np.bincount(inverse, weights=vals[:, k]) / n for k in range(6)], axis=1)
    stds = np.stack([np.sqrt(np.maximum(0., np.bincount(inverse, weights=vals[:, k] ** 2) / n - means[:, k] ** 2)) for k in range(6)], axis=1)
    acc_norm, gyro_norm = np.linalg.norm(vals[:, :3], axis=1), np.linalg.norm(vals[:, 3:], axis=1)
    norm_mean = np.stack([np.bincount(inverse, weights=v) / n for v in (acc_norm, gyro_norm)], axis=1)
    names = ["acc_x_mps2", "acc_y_mps2", "acc_z_mps2", "gyro_x_radps", "gyro_y_radps", "gyro_z_radps"]
    write_csv(out / "imu_1second_bins.csv", ["utc", "utc_epoch_seconds", "sample_count"] + ["mean_" + k for k in names] + ["std_" + k for k in names] + ["mean_acc_norm_mps2", "mean_gyro_norm_radps"],
              ([iso(seconds[i]), seconds[i], n[i]] + means[i].tolist() + stds[i].tolist() + norm_mean[i].tolist() for i in range(len(seconds))))
    report = {"columns": ["GPS_week", "GPS_whole_seconds", "GPS_fraction"] + names,
              "raw_rows": int(raw.shape[0]), "finite_valid_unique_rows": int(t.size),
              "rows_with_invalid_time_fields": int((~time_ok).sum()),
              "rows_with_nonfinite_channels": int((~np.isfinite(raw[:, 3:]).all(axis=1)).sum()),
              "duplicate_valid_rows_removed_for_diagnostics": duplicates,
              "nonfinite_per_original_column": [int(x) for x in (~np.isfinite(raw)).sum(axis=0)],
              "parse_error_count": parse_error_count, "parse_examples": parse_errors,
              "original_timing": original_timing, "timing": timing(t, None, "imu_valid", out),
              "channel_statistics": {name: stats(vals[:, i]) for i, name in enumerate(names)},
              "acceleration_norm_mps2": stats(acc_norm), "angular_rate_norm_radps": stats(gyro_norm),
              "consecutive_identical_vectors": int(identical.sum()), "longest_identical_vector_run_rows": longest,
              "sensor_saturation": "NOT assessed: validated full-scale settings are not provided in these files",
              "physical_interpretation": "Raw accelerometer specific-force/gravity contribution requires attitude/gravity conventions and bias calibration before motion integration",
              "time_conversion": "GPS week+seconds converted to UTC using leap-second history; 2019 offset = 18 seconds"}
    return {"time": t, "values": vals, "gap_limit": float(gap), "seconds": seconds,
            "means": means, "counts": n, "norm_means": norm_mean}, report


def interpolate_reference(ref, target):
    t, target = ref["time"], np.asarray(target, dtype=float)
    j = np.searchsorted(t, target, side="left")
    safe = np.minimum(j, len(t) - 1)
    exact = (j < len(t)) & (abs(t[safe] - target) < 1e-6)
    left = np.maximum(j - 1, 0)
    right = np.minimum(j, len(t) - 1)
    span = t[right] - t[left]
    bracket = (j > 0) & (j < len(t)) & (span > 0) & (span <= POLICY["gnss_to_reference_max_bracket_seconds"])
    valid = exact | bracket
    ratio = np.divide(target - t[left], span, out=np.zeros_like(target), where=span > 0)
    result = {}
    for key, values in ref.items():
        if key == "time":
            continue
        delta = wrap_deg(values[right] - values[left]) if key == "heading" else values[right] - values[left]
        v = values[left] + ratio * delta
        v[exact] = values[safe[exact]]
        v[~valid] = np.nan
        if key == "heading":
            v = v % 360
        result[key] = v
    return result, valid


def stratified_rows(labels, error):
    rows = []
    for label in sorted(set(labels)):
        s = stats(error[np.asarray(labels) == label])
        rows.append({"group": label, **s})
    return rows


def compare_streams(gnss, ref, imu, out):
    t = gnss["time"]
    at, valid = interpolate_reference(ref, t)
    origin = (float(ref["latitude"][0]), float(ref["longitude"][0]))
    gp = enu(gnss["latitude"], gnss["longitude"], origin)
    rp = enu(at["latitude"], at["longitude"], origin)
    err = gp[:, :2] - rp[:, :2]
    horizontal = np.linalg.norm(err, axis=1)
    vertical = gnss["ellipsoid_height_m"] - at["ellipsoidHeight"]
    speed = np.hypot(at["speedNorth"], at["speedEast"])
    course = np.rad2deg(np.arctan2(at["speedEast"], at["speedNorth"])) % 360
    course_error = wrap_deg(gnss["course_deg"] - course)
    course_error[speed < POLICY["course_comparison_min_reference_speed_mps"]] = np.nan
    speed_error = gnss["speed_mps"] - speed
    previous_ok = np.r_[False, (np.diff(t) > 0) & (np.diff(t) <= 1.5) & valid[:-1] & valid[1:]]
    turn_rate = np.full(t.size, np.nan)
    where = np.flatnonzero(previous_ok)
    turn_rate[where] = wrap_deg(at["heading"][where] - at["heading"][where - 1]) / (t[where] - t[where - 1])
    imu_inside = (t >= imu["time"][0]) & (t <= imu["time"][-1])
    rows = ([iso(t[i]), t[i], gnss["latitude"][i], gnss["longitude"][i], bool(valid[i]),
             bool(imu_inside[i]), gp[i, 0], gp[i, 1], rp[i, 0], rp[i, 1], err[i, 0], err[i, 1],
             horizontal[i], vertical[i], gnss["speed_mps"][i], speed[i], speed_error[i],
             course_error[i], turn_rate[i], at["northingSd"][i], at["eastingSd"][i]] for i in range(t.size))
    write_csv(out / "gnss_reference_comparison.csv", ["utc", "utc_epoch_seconds", "gnss_latitude_deg", "gnss_longitude_deg", "reference_time_match", "inside_imu_time_extent", "gnss_east_m", "gnss_north_m", "reference_east_m", "reference_north_m", "east_difference_m", "north_difference_m", "horizontal_difference_m", "ellipsoid_height_difference_m", "GNSS_derived_speed_mps", "OFFLINE_reference_speed_mps", "speed_difference_mps", "course_minus_reference_velocity_course_deg", "reference_heading_rate_degps", "reference_reported_north_sd_m", "reference_reported_east_sd_m"], rows)
    interval_rows = []
    imu_t = imu["time"]
    idt = np.diff(imu_t)
    median_imu_dt = float(np.median(idt))
    gap_start, gap_end = imu_t[:-1][idt > imu["gap_limit"]], imu_t[1:][idt > imu["gap_limit"]]
    for i in range(1, t.size):
        interval = t[i] - t[i - 1]
        loc = np.searchsorted(imu_t, [t[i - 1], t[i]])
        count = int(loc[1] - loc[0])
        expected = interval / median_imu_dt
        # Any gap intersecting [start,end] prevents an eligible interval.
        gap_count = int(np.searchsorted(gap_start, t[i], side="left") - np.searchsorted(gap_end, t[i - 1], side="right"))
        extent = t[i - 1] >= imu_t[0] and t[i] <= imu_t[-1]
        contiguous = interval <= 1.5 and valid[i - 1] and valid[i]
        eligible = bool(contiguous and extent and gap_count == 0 and count >= expected * .8)
        delta = err[i] - err[i - 1] if contiguous else [float("nan")] * 2
        interval_rows.append([iso(t[i - 1]), iso(t[i]), interval, count, expected, max(0, gap_count), eligible,
                              delta[0], delta[1], math.hypot(*delta),
                              float(np.linalg.norm(gp[i, :2] - gp[i - 1, :2])) / interval])
    write_csv(out / "consecutive_interval_audit.csv", ["start_utc", "end_utc", "dt_seconds", "imu_samples_in_half_open_interval", "expected_imu_samples", "intersecting_imu_gaps", "eligible_FOR_FUTURE_calibrated_motion_check", "GNSS_displacement_minus_OFFLINE_reference_displacement_east_m", "GNSS_displacement_minus_OFFLINE_reference_displacement_north_m", "displacement_difference_norm_m", "GNSS_position_difference_speed_mps"], interval_rows)
    labels = np.full(t.size, "unmatched_or_missing_speed", dtype=object)
    for lo, hi, name in [(0, .5, "stationary_below_0.5_mps"), (.5, 5, "slow_0.5_to_5_mps"),
                          (5, 15, "moving_5_to_15_mps"), (15, float("inf"), "moving_at_least_15_mps")]:
        labels[(speed >= lo) & (speed < hi) & valid] = name
    grouped = stratified_rows(labels, horizontal)
    write_csv(out / "position_difference_by_reference_speed.csv", ["group", "n", "mean", "median", "p95", "p99", "max"], grouped)
    turns = np.full(t.size, "unavailable", dtype=object)
    for lo, hi, name in [(0, 3, "below_3_degps"), (3, 10, "3_to_10_degps"), (10, float("inf"), "at_least_10_degps")]:
        turns[(abs(turn_rate) >= lo) & (abs(turn_rate) < hi)] = name
    turn_groups = stratified_rows(turns, horizontal)
    write_csv(out / "position_difference_by_reference_turn_rate.csv", ["group", "n", "mean", "median", "p95", "p99", "max"], turn_groups)
    # Normal disagreement changes over multiple horizons; these are not attack
    # thresholds and are not statistics from a calibrated IMU motion detector.
    bad_interval = (np.diff(t) > 1.5) | ~valid[:-1] | ~valid[1:]
    bad_prefix = np.r_[0, np.cumsum(bad_interval)]
    lag_rows = []
    for lag in POLICY["normal_difference_diagnostic_lags_seconds"]:
        j = np.searchsorted(t, t + lag - .05)
        safe = np.minimum(j, t.size - 1)
        mask = (j < t.size) & (abs(t[safe] - t - lag) <= .05) & valid & valid[safe]
        mask &= (bad_prefix[safe] - bad_prefix) == 0
        delta = err[safe[mask]] - err[mask]
        row = {"lag_seconds": lag, **stats(np.linalg.norm(delta, axis=1))}
        for k, axis in enumerate(("east", "north")):
            a, b = err[mask, k], err[safe[mask], k]
            row[axis + "_difference_autocorrelation"] = float(np.corrcoef(a, b)[0, 1]) if len(a) >= 3 and np.std(a) > 0 and np.std(b) > 0 else None
        lag_rows.append(row)
    write_csv(out / "normal_difference_change_by_lag.csv", ["lag_seconds", "n", "mean", "median", "p95", "p99", "max", "east_difference_autocorrelation", "north_difference_autocorrelation"], lag_rows)
    shifts = []
    for shift in POLICY["time_shift_candidates_seconds"]:
        shifted, ok = interpolate_reference(ref, t + shift)
        pp = enu(shifted["latitude"], shifted["longitude"], origin)
        error = np.linalg.norm(gp[:, :2] - pp[:, :2], axis=1)
        shifts.append({"reference_query_shift_seconds": shift, **stats(error[ok])})
    write_csv(out / "time_shift_DIAGNOSTIC_NOT_APPLIED.csv", ["reference_query_shift_seconds", "n", "mean", "median", "p95", "max"], shifts)
    best = min((x for x in shifts if x.get("n", 0)), key=lambda x: x["median"], default=None)
    common_start = max(t[0], ref["time"][0], imu_t[0])
    common_end = min(t[-1], ref["time"][-1], imu_t[-1])
    course_finite = course_error[np.isfinite(course_error)]
    report = {
        "origin_latitude_longitude_deg": origin,
        "common_time_extent_seconds_NOT_continuous_coverage": max(0, float(common_end - common_start)),
        "common_start_utc": iso(common_start), "common_end_utc": iso(common_end),
        "valid_gnss_epochs": int(t.size), "reference_matched_epochs": int(valid.sum()),
        "epochs_inside_imu_time_extent": int(imu_inside.sum()),
        "epochs_with_reference_and_inside_imu_extent": int((valid & imu_inside).sum()),
        "eligible_consecutive_intervals_for_future_motion_check": sum(r[6] for r in interval_rows),
        "candidate_consecutive_interval_count": len(interval_rows),
        "horizontal_difference_m_UNCOMPENSATED_sensor_origins": stats(horizontal),
        "vertical_difference_m_UNCOMPENSATED_sensor_origins": stats(vertical),
        "GNSS_speed_minus_OFFLINE_reference_speed_mps": stats(speed_error),
        "GNSS_course_minus_OFFLINE_velocity_course_deg": stats(course_finite),
        "consecutive_displacement_difference_m_OFFLINE_reference": stats([r[9] for r in interval_rows]),
        "reference_heading_rate_degps": stats(turn_rate),
        "speed_groups": grouped,
        "normal_difference_change_by_lag_DIAGNOSTIC_ONLY": lag_rows,
        "time_shift_diagnostic_best_candidate_NOT_APPLIED": best,
        "zero_shift_comparison_used": True,
        "important": "GNSS-reference differences include GNSS errors, reference errors, timing uncertainty and lever arm. They are NOT pure spoofing signals or detector performance.",
    }
    return report, {"time": t, "gnss_position": gp, "reference_position": rp, "horizontal": horizontal,
                    "speed": speed, "gnss_speed": gnss["speed_mps"], "turn_rate": turn_rate,
                    "shifts": shifts, "valid": valid, "imu_inside": imu_inside}


def make_plots(out, day, gnss, ref, imu, comparison):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return {"status": "SKIPPED_MATPLOTLIB_NOT_INSTALLED", "audit_tables_still_complete": True}
    plots = out / "plots"
    plots.mkdir(exist_ok=True)
    c = comparison
    minutes = (c["time"] - c["time"][0]) / 60
    def save(fig, name):
        fig.suptitle(day + " | observational audit, no detector")
        fig.tight_layout()
        fig.savefig(str(plots / name), dpi=130)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(c["reference_position"][:, 0], c["reference_position"][:, 1], label="ATLANS reference", lw=1)
    axes[0, 0].scatter(c["gnss_position"][:, 0], c["gnss_position"][:, 1], label="valid GNSS", s=2, alpha=.6)
    axes[0, 0].set(xlabel="East (m)", ylabel="North (m)", title="Surface ENU trajectory")
    axes[0, 0].axis("equal")
    axes[0, 0].legend()
    axes[0, 1].plot(minutes, c["horizontal"], lw=.7)
    axes[0, 1].set(xlabel="Minutes from first valid GNSS", ylabel="Horizontal difference (m)", title="No lever-arm correction")
    e = np.sort(c["horizontal"][np.isfinite(c["horizontal"])])
    if e.size:
        axes[1, 0].plot(e, np.arange(1, e.size + 1) / e.size)
    axes[1, 0].set(xlabel="Horizontal difference (m)", ylabel="Empirical cumulative fraction", ylim=(0, 1))
    axes[1, 1].plot(minutes, c["speed"], label="OFFLINE reference", lw=.8)
    axes[1, 1].plot(minutes, c["gnss_speed"], label="GNSS-derived", alpha=.7, lw=.6)
    axes[1, 1].set(xlabel="Minutes", ylabel="Speed (m/s)")
    axes[1, 1].legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
    save(fig, "position_and_speed.png")
    fig, axes = plt.subplots(3, 1, figsize=(12, 9))
    im = (imu["seconds"] - c["time"][0]) / 60
    axes[0].plot(im, imu["counts"], lw=.6)
    axes[0].set(ylabel="IMU samples / UTC second", title="Partial first/last seconds are retained")
    axes[1].plot(im, imu["norm_means"][:, 0], lw=.6)
    axes[1].set(ylabel="Mean acceleration norm (m/s^2)")
    for k, label in enumerate(("x", "y", "z")):
        axes[2].plot(im, np.rad2deg(imu["means"][:, k + 3]), lw=.6, label="raw gyro " + label)
    axes[2].set(ylabel="Mean angular rate (deg/s)", xlabel="Minutes from first valid GNSS")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    save(fig, "imu_sampling_and_physical_ranges.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot([x["reference_query_shift_seconds"] for x in c["shifts"]], [x.get("median", float("nan")) for x in c["shifts"]], "o-")
    axes[0].set(xlabel="Reference query shift (s)", ylabel="Median position difference (m)", title="Diagnostic only: no shift applied")
    axes[1].hist(np.diff(imu["time"]), bins=80)
    axes[1].set(xlabel="Consecutive IMU dt (s)", ylabel="Count", title="All dt, including gaps")
    save(fig, "timing_diagnostics.png")
    return {"status": "CREATED", "matplotlib_version": matplotlib.__version__, "files": [p.name for p in sorted(plots.glob("*.png"))]}


def additional_modalities(root):
    definitions = [
        ("Selected GNSS NMEA", "ublox/ublox.ubx", "Required for this audit; GNSS-derived speed/course are not independent"),
        ("Selected LORD IMU", "lord/lord_imu.log", "Required; raw inertial measurements, calibration still needed"),
        ("ATLANS reference", "atlans/ground_truth.log", "Required for OFFLINE evaluation, not detector input"),
        ("Bosch second IMU", "bosch/bosch_imu.log", "Possible later sensor-grade comparison; same drives, not new independent days"),
        ("ATLANS raw IMU", "atlans/imu.log", "Optional; using the reference system's sensors creates shared-source dependence"),
        ("GNSS receiver binary", "asterx4/asterx4.sbf", "For receiver observables / GNSS processing if future method requires them"),
        ("GNSS RTK solution", "asterx4/asterx4_rtk.log", "Possible receiver-quality comparison; review shared GNSS/reference dependencies first"),
        ("Stereo images", "camera/images.h5", "Only needed if visual information becomes part of the chosen method"),
        ("RadioLynx raw IF", "radiolynx/radiolynx.bin", "Only needed for a justified signal-level processing/replay study"),
        ("NTLAB raw IF", "ntlab/ntlab.bin", "Only needed for a justified signal-level study"),
    ]
    result = []
    for day in POLICY["expected_days"]:
        for name, relative, role in definitions:
            result.append({"day": day, "modality": name, "relative_file": relative,
                           "present": (root / day / relative).is_file(), "role": role,
                           "official_directory": "https://rnl-data.ae.utexas.edu/texcup/" + day + "/" + relative.rsplit("/", 1)[0] + "/"})
    return result


def write_reports(out, result):
    lines = ["# TEX-CUP Step 01: data audit", "", "**This is an audit, not a detector, attack experiment, or acceptance guarantee.**", "",
             "Run status: " + result["run_status"], "Version: " + VERSION, "",
             "Scientific suitability: **UNDECIDED**. The data can be assessed before committing to a methodology.", "",
             "## Fixed interpretation rules", "",
             "- GNSS NMEA speed/course are derived from GNSS and are not independent motion references.",
             "- ATLANS-C positions/velocities are used for offline evaluation only. They are not detector inputs.",
             "- No lever-arm correction, IMU calibration, attitude estimation, or detector is implemented.",
             "- GPS IMU timestamps use the historical GPS-UTC offset (18 s in 2019).",
             "- May12 reference header omits UTC; its UTC interpretation remains an explicitly reported assumption.",
             "- Time-shift candidates are diagnostics. The script never selects and applies a fitted time shift.",
             "- Reference interpolation is offline, within <=1.5 s brackets; no extrapolation or long-gap filling.",
             "- Sampling/coverage eligibility is not proof that weak spoofing is detectable.",
             "- A reference standard deviation is reported uncertainty, not proof of absolute accuracy.",
             "- No spoofing labels are invented. Natural disagreement is not labelled as an attack.", ""]
    html_parts = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>TEX-CUP audit</title>",
                  "<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 20px;color:#182434}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{border:1px solid #ccd6df;padding:9px;text-align:left}th{background:#edf3f8}img{max-width:100%}.note{background:#fff2d6;padding:16px}code{overflow-wrap:anywhere}</style>",
                  "<h1>TEX-CUP Step 01 data audit</h1><p class='note'><b>Observational audit only.</b> No detector, attack injection, method validation, or fitted time correction. Scientific suitability remains undecided.</p>"]
    for day, data in result.get("days", {}).items():
        lines += ["## " + day, "", "Status: " + data["status"], ""]
        html_parts += ["<h2>" + html.escape(day) + "</h2><p>Status: " + html.escape(data["status"]) + "</p>"]
        if data["status"] != "AUDIT_COMPLETED":
            lines += ["Error: " + data.get("error", "Unknown"), ""]
            html_parts += ["<pre>" + html.escape(data.get("error", "Unknown")) + "</pre>"]
            continue
        c, g, m, r = data["comparison"], data["gnss"], data["imu"], data["reference"]
        table = [
            ("Valid unique GNSS epochs", g["unique_valid_epochs"]),
            ("GNSS RMC valid fraction", g["valid_fraction"]),
            ("Finite unique IMU samples", m["finite_valid_unique_rows"]),
            ("IMU median sampling rate, Hz", m["timing"]["median_rate_hz"]),
            ("Valid GNSS gaps >1.5 s", g["valid_gnss_timing"]["gap_count"]),
            ("Reference matched GNSS epochs", c["reference_matched_epochs"]),
            ("Common time extent, minutes (not continuous coverage)", c["common_time_extent_seconds_NOT_continuous_coverage"] / 60),
            ("Eligible intervals for a future calibrated motion check", c["eligible_consecutive_intervals_for_future_motion_check"]),
            ("Uncompensated horizontal difference median, m", c["horizontal_difference_m_UNCOMPENSATED_sensor_origins"].get("median")),
            ("Uncompensated horizontal difference p95, m", c["horizontal_difference_m_UNCOMPENSATED_sensor_origins"].get("p95")),
            ("Reference time scale", r["time_scale"]),
            ("Empty header placeholder corrected in parser", r["schema_empty_placeholder_removed_in_parser"]),
            ("Plot status", data["plots"]["status"]),
        ]
        lines += ["| Measurement | Result |", "|---|---|"]
        html_parts += ["<table><tr><th>Measurement</th><th>Result</th></tr>"]
        for key, val in table:
            value = "{:.6g}".format(val) if isinstance(val, float) else str(val)
            lines.append("| {} | {} |".format(key, value))
            html_parts.append("<tr><td>{}</td><td>{}</td></tr>".format(html.escape(key), html.escape(value)))
        lines += ["", "Audit flags:", ""] + ["- " + flag for flag in data["flags"]] + [""]
        html_parts += ["</table><ul>"] + ["<li>" + html.escape(x) + "</li>" for x in data["flags"]] + ["</ul>"]
        for p in sorted((out / day / "plots").glob("*.png")):
            rel = p.relative_to(out).as_posix()
            html_parts.append("<img src='{}' alt='{}'>".format(html.escape(rel), html.escape(p.stem)))
    lines += ["## Additional downloads", "", "The official release lists two driving dates. Other modalities add sensors for these dates; they do not add independent driving days.", "",
              "The current recordings are sufficient to perform this file/timing/reference audit. Whether more sensors are needed is a subsequent scientific decision.", "",
              "Bosch IMU may support a later sensor-grade comparison. Cameras and IF recordings should be downloaded only when the proposed experiment needs them.", "",
              "## Next decision", "", "Review sampling gaps, reference uncertainty, frame/lever-arm assumptions and normal disagreement first. Establish an independent causal motion estimate and a fixed evaluation protocol before proposing or evaluating a spoofing detector.", "",
              "## Output guide", "", "- audit_summary.json: complete numerical audit.", "- REPORT.html: viewable report and plots.", "- file_inventory.csv: source hashes and package integrity.", "- additional_modalities.csv: present/missing modalities and their potential roles.", "- Per-day CSV files: parsed epochs, gaps, reference comparisons, consecutive intervals and diagnostic time shifts.", "- internal_checks.json: known-value coordinate, timing, header and interpolation checks.", "- provenance/: exact script, input source manifest, official readme, runtime and policy.", "",
              "Audit limits: unselected modalities are inventoried but not decoded. A two-day dataset alone cannot establish broad deployment generalization. No independence between the ATLANS reference and all GNSS error sources is asserted."]
    html_parts += ["<h2>Interpretation and next decision</h2><p>Read REPORT.md for the full policy and limitations. Cross-sensor differences include timing and sensor-origin effects. Missing modalities are listed in additional_modalities.csv. A suitable calibrated independent motion estimate and a fixed evaluation protocol are still required.</p></html>"]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "REPORT.html").write_text("\n".join(html_parts), encoding="utf-8")


def build_zip(out, zip_path):
    with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(str(p), arcname=(Path(out.name) / p.relative_to(out)).as_posix())
    with zipfile.ZipFile(str(zip_path)) as z:
        bad = z.testzip()
        if bad:
            raise IOError("Output ZIP CRC failure: " + bad)


def run(args):
    global np
    script = Path(__file__).resolve()
    test_dir = script.parent
    stamp = dt.datetime.now(UTC).strftime("%Y%m%dT%H%M%S_%fZ")
    run_id = "TEXCUP_STEP01_AUDIT_" + stamp
    out = test_dir / "outputs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    zip_path = test_dir / (run_id + ".zip")
    messages = []
    def log(s):
        messages.append(s)
        print(s, flush=True)
    result = {"version": VERSION, "run_id": run_id, "run_status": "STARTED", "days": {}, "policy": POLICY}
    started = time.perf_counter()
    exit_code = 0
    log("TEX-CUP Step 01: read-only audit. No methodology or detector is run.")
    try:
        try:
            import numpy as numpy_module
            np = numpy_module
        except ImportError as e:
            raise RuntimeError("numpy is not installed in this Python interpreter. In PyCharm Terminal run: python -m pip install numpy matplotlib ; then rerun this file. A diagnostic ZIP is still created.") from e
        requested = Path(args.data_root).expanduser().resolve() if args.data_root else test_dir.parent / "data"
        root = discover_root(requested)
        log("Dataset root found: " + str(root))
        before = {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
                  for p in root.rglob("*") if p.is_file()}
        checks = internal_checks()
        write_json(out / "internal_checks.json", checks)
        if not all(checks.values()):
            raise AssertionError("Internal known-value checks failed: " + str([k for k, v in checks.items() if not v]))
        result["input_inventory"] = inventory(root, out)
        write_json(out / "audit_policy.json", POLICY)
        modalities = additional_modalities(root)
        write_csv(out / "additional_modalities.csv", ["day", "modality", "relative_file", "present", "role", "official_directory"], modalities)
        for day in POLICY["expected_days"]:
            log("Auditing " + day + " ...")
            folder = out / day
            folder.mkdir(exist_ok=True)
            data = {"status": "STARTED"}
            result["days"][day] = data
            try:
                gnss, data["gnss"] = read_nmea(root / day / "ublox/ublox.ubx", folder)
                reference, data["reference"] = read_reference(root / day / "atlans/ground_truth.log", folder)
                imu, data["imu"] = read_imu(root / day / "lord/lord_imu.log", folder)
                data["comparison"], comp_arrays = compare_streams(gnss, reference, imu, folder)
                try:
                    data["plots"] = make_plots(folder, day, gnss, reference, imu, comp_arrays)
                except Exception as e:
                    data["plots"] = {"status": "PLOT_ERROR_TABLES_RETAINED", "error": str(e)}
                    (folder / "plot_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                flags = ["Sensor-origin lever arms are uncorrected; independent motion integration is not yet calibrated.",
                         "Raw GNSS recordings contain natural positioning errors; no attack labels are supplied."]
                if data["reference"]["schema_empty_placeholder_removed_in_parser"]:
                    flags.append("Original reference header has an extra empty column name. Parser removes only that placeholder and preserves the empty userLabel data field.")
                if data["reference"]["time_scale"] != "UTC":
                    flags.append("Reference UTC interpretation is an assumption because this export omits the time-scale label.")
                if data["gnss"]["valid_gnss_timing"]["gap_count"]:
                    flags.append("Valid GNSS has gaps; contiguous windows must respect the exported gap list.")
                if data["imu"]["timing"]["gap_count"]:
                    flags.append("IMU gaps exist; inspect their interval coverage before integrating motion.")
                if data["gnss"]["active_rows_with_estimated_or_invalid_mode"]:
                    flags.append("Some active RMC rows report estimated/invalid receiver modes; inspect the exported mode column before treating them as ordinary GNSS fixes.")
                if data["reference"]["parse_error_count"] or data["imu"]["parse_error_count"]:
                    flags.append("Malformed input rows were retained as parse-error counts/examples; scientific use requires reviewing the omissions.")
                for label in ["gnss", "reference", "imu"]:
                    obj = data[label]
                    tim = obj.get("original_timing", obj.get("all_rmc_timing", {}))
                    if tim.get("backward_adjacent_timestamps", 0):
                        flags.append(label + " has backward timestamps in original order; sorted diagnostic copies do not establish valid acquisition order.")
                best = data["comparison"].get("time_shift_diagnostic_best_candidate_NOT_APPLIED")
                if best and abs(best["reference_query_shift_seconds"]) >= 2:
                    flags.append("A nonzero >=2 s diagnostic reference shift gives the smallest median difference. Investigate timing; no shift has been applied.")
                data["flags"] = flags
                data["status"] = "AUDIT_COMPLETED"
                write_json(folder / "day_summary.json", data)
                log("Completed " + day + ": {} valid GNSS epochs, {} finite unique IMU samples.".format(data["gnss"]["unique_valid_epochs"], data["imu"]["finite_valid_unique_rows"]))
                del gnss, reference, imu, comp_arrays
            except Exception as e:
                data.update(status="AUDIT_FAILED", error=str(e))
                (folder / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
                write_json(folder / "day_summary.json", data)
                log("Failed " + day + ": " + str(e))
                exit_code = 1
        after = {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns)
                 for p in root.rglob("*") if p.is_file()}
        result["raw_input_size_and_mtime_unchanged"] = before == after
        if before != after:
            exit_code = 1
        result["raw_input_integrity_matches_provided_manifest"] = (not bool(result["input_inventory"]["manifest_failures"] or result["input_inventory"]["manifest_parse_error"])) if result["input_inventory"]["manifest_present"] else None
        if result["input_inventory"]["manifest_failures"] or result["input_inventory"]["manifest_parse_error"]:
            exit_code = 1
        result["run_status"] = "AUDIT_COMPLETED" if exit_code == 0 else "AUDIT_PARTIAL_OR_INTEGRITY_FAILURE"
    except Exception as e:
        exit_code = 2
        result.update(run_status="AUDIT_BLOCKED", error=str(e))
        (out / "error_traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
        log("Audit blocked: " + str(e))
    finally:
        result["elapsed_seconds"] = time.perf_counter() - started
        result["scientific_suitability"] = "UNDECIDED: no detector or attack feasibility claim is made"
        provenance = out / "provenance"
        provenance.mkdir(exist_ok=True)
        shutil.copyfile(str(script), str(provenance / script.name))
        write_json(provenance / "runtime.json", {"python_version": sys.version, "platform": platform.platform(),
                                                  "numpy_version": getattr(np, "__version__", None),
                                                  "script_sha256": sha256(script), "script_version": VERSION,
                                                  "run_started_utc": stamp, "network_access_by_script": False})
        write_json(out / "audit_summary.json", result)
        try:
            write_reports(out, result)
        except Exception:
            (out / "report_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        (out / "README_SEND_THIS_ZIP.txt").write_text("یہ ابتدائی ڈیٹا جانچ کی رپورٹ ہے۔ اسی run کی ZIP فائل ChatGPT کو دیں۔\nاس ZIP میں اصل GNSS/IMU لاگز شامل نہیں کیے گئے۔\nREPORT.html کو نتائج کے فولڈر سے کھول سکتے ہیں۔\nAUDIT_COMPLETED صرف کوڈ کی جانچ مکمل ہونے کا مطلب ہے، detector کی کامیابی نہیں۔\n", encoding="utf-8-sig")
        log("Run status: " + result["run_status"])
        log("Results folder: " + str(out))
        log("ZIP to upload: " + str(zip_path))
        (out / "run_log.txt").write_text("\n".join(messages) + "\n", encoding="utf-8")
        build_zip(out, zip_path)
        print("ZIP verified: {:.2f} MB. Upload this ZIP for review.".format(zip_path.stat().st_size / 1e6), flush=True)
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default=None, help="Extracted TEX-CUP root or parent data directory; default: ../data relative to this script's folder")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
