"""Read-only raw-sensor diagnostics. File presence never certifies an RTK solution."""
import csv
import math
import re
from datetime import datetime
from pathlib import Path
from src.utils.provenance import sha256_file


def rinex_diagnostics(path, max_lines=2000000):
    result = dict(format='RINEX', valid_header=False, numerical_coverage_audited=False,
                  operational_PVT_verified=False, time_system=None)
    epochs, gaps, previous, records = 0, [], None, 0
    with Path(path).open(encoding='ascii', errors='replace') as stream:
        first = stream.readline()
        if 'RINEX VERSION / TYPE' not in first:
            return dict(result, error='Not a RINEX header; HTML/error downloads are rejected')
        try:
            version = float(first[:9])
        except ValueError:
            return dict(result, error='Invalid RINEX version')
        result.update(version=version, file_type=first[20:21])
        header_end = False
        for i, line in enumerate(stream):
            if 'TIME OF FIRST OBS' in line:
                result['time_system'] = line[48:51].strip() or 'UNSPECIFIED'
            if 'END OF HEADER' in line:
                header_end = True
                break
            if i >= 10000:
                break
        result['valid_header'] = header_end
        if not header_end:
            return dict(result, error='RINEX header is incomplete')
        if first[20:21] != 'O':
            return dict(result, note='Navigation/header product; satellite ephemerides are not numerically validated here')
        if version < 3.:
            return dict(result, error='This input diagnostic requires RINEX 3 observation epochs')
        first_epoch = last_epoch = None
        clock_errors = 0
        truncated = False
        for i, line in enumerate(stream):
            if i >= max_lines:
                truncated = True
                break
            if line.startswith('>'):
                parts = line[1:].split()
                if len(parts) < 8:
                    return dict(result, error='Malformed RINEX epoch line')
                try:
                    year, month, day, hour, minute = map(int, parts[:5])
                    seconds = float(parts[5])
                    # Calendar coordinate in the declared system; no UTC claim or leap-second conversion.
                    current = datetime(year, month, day, hour, minute).toordinal() * 86400. + hour*3600 + minute*60 + seconds
                    if not math.isfinite(seconds) or not 0 <= seconds < 60:
                        raise ValueError('Invalid seconds')
                except (ValueError, OverflowError):
                    return dict(result, error='Invalid RINEX calendar fields')
                if previous is not None:
                    gap = current - previous
                    clock_errors += int(gap <= 0)
                    if gap > 2.5:
                        gaps.append(gap)
                first_epoch = first_epoch or line.strip()
                last_epoch = line.strip()
                previous = current
                epochs += 1
            elif re.match(r'^[GRECJSI][0-9]{2}', line):
                records += 1
        result.update(epoch_rows=epochs, satellite_record_lines=records,
                      nonincreasing_epoch_count=clock_errors,
                      gaps_over_2_5_seconds=len(gaps), maximum_gap_s=max(gaps) if gaps else None,
                      first_epoch_line=first_epoch, last_epoch_line=last_epoch,
                      scan_truncated=truncated,
                      numerical_coverage_audited=epochs >= 2 and records > 0 and clock_errors == 0 and not truncated,
                      note='Coverage diagnostics only; no position or RTK solution was computed')
    return result


def imu_csv_diagnostics(path, max_rows=2000000):
    result = dict(format='IMU_CSV', numeric_sensor_audit_completed=False,
                  units_axes_and_timebase_verified=False, reference_numeric_values_read=False)
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        result['columns'] = header
        def axis(kind, letter):
            candidates = (('field.' + kind + '.' + letter), kind + '.' + letter,
                          ('gyro_' if kind == 'angular_velocity' else 'accel_') + letter)
            return next((n for n in candidates if n in header), None)
        columns = [axis(kind, letter) for kind in ('angular_velocity', 'linear_acceleration') for letter in 'xyz']
        result['candidate_motion_columns'] = columns
        if not all(columns):
            return dict(result, status='COLUMN_MAPPING_REQUIRED', note='Original header retained; no units or field meaning guessed')
        count = bad = 0
        maximum = [0.] * 6
        truncated = False
        for i, row in enumerate(reader):
            if i >= max_rows:
                truncated = True
                break
            try:
                values = [float(row[n]) for n in columns]
                valid = all(math.isfinite(v) for v in values)
            except (ValueError, TypeError, KeyError):
                valid = False
            bad += int(not valid)
            if valid:
                maximum = [max(old, abs(v)) for old, v in zip(maximum, values)]
            count += 1
        result.update(row_count=count, nonfinite_or_invalid_motion_rows=bad,
                      maximum_absolute_raw_values=maximum, scan_truncated=truncated,
                      numeric_sensor_audit_completed=count > 0 and bad == 0 and not truncated,
                      status='RAW_NUMERIC_VALUES_AUDITED_MAPPING_NOT_CERTIFIED',
                      note='Motion values only. Timestamp units, axes, specific-force convention and extrinsics still require a verified adapter')
    return result


def inspect_sensor_file(path):
    path = Path(path)
    result = dict(size_bytes=path.stat().st_size, sha256=sha256_file(path))
    name = path.name.lower()
    if path.suffix.lower() in ('.obs', '.rnx') or re.search(r'\.[0-9]{2}o$', name):
        result['diagnostics'] = rinex_diagnostics(path)
    elif path.suffix.lower() == '.csv' and ('imu' in name or 'xsens' in name or 'xsense' in name):
        result['diagnostics'] = imu_csv_diagnostics(path)
    else:
        result['diagnostics'] = dict(status='HASHED_ONLY',
            note='Reference, extrinsics and unrecognized products are not interpreted as operational GNSS/IMU',
            reference_numeric_values_read=False)
    return result
