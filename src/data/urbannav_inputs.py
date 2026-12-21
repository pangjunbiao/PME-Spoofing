"""UrbanNav input preparation, without reference trajectories or detector fitting.

RMC records are processed in file order. GGA metadata can accompany a record
only if already observed. No sorting, interpolation, clock fitting or smoothing
is applied to an operational candidate. Input preparation is not validation of
the receiver's undocumented internal filters or of an end-to-end detector.
"""
import calendar
import csv
import math
import re
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

from src.utils.provenance import sha256_file, write_json

NS = 1000000000
DAY_NS = 86400 * NS
MOTION = ['field.' + kind + '.' + axis
          for kind in ('angular_velocity', 'linear_acceleration') for axis in 'xyz']


def integer_ns(text):
    """Parse rostopic -p nanosecond fields without a binary-float round trip."""
    value = Decimal(str(text).strip())
    if not value.is_finite() or value != value.to_integral_value():
        raise ValueError('Timestamp must contain integer nanoseconds')
    result = int(value)
    if not 1500000000 * NS <= result < 1800000000 * NS:
        raise ValueError('Timestamp is outside the declared Unix-nanosecond range; no units guessed')
    return result


def utc_text(ns):
    return datetime.fromtimestamp(int(ns) // NS, timezone.utc).strftime('%Y-%m-%dT%H:%M:%S') + '.%09dZ' % (int(ns) % NS)


def time_summary(time_ns, limit_s):
    t = np.asarray(time_ns, dtype=np.int64)
    if not len(t):
        return dict(rows=0, strictly_increasing=False, gaps=[], maximum_gap_s=None)
    dt = np.diff(t)
    gaps = np.flatnonzero(dt > int(limit_s * NS))
    return dict(rows=len(t), first_utc=utc_text(t[0]), last_utc=utc_text(t[-1]),
                first_time_ns=int(t[0]), last_time_ns=int(t[-1]),
                span_s=float((int(t[-1])-int(t[0]))/NS),
                strictly_increasing=bool(np.all(dt > 0)),
                nonincreasing=int(np.sum(dt <= 0)),
                median_gap_s=float(np.median(dt)/NS) if len(dt) else None,
                maximum_gap_s=float(np.max(dt)/NS) if len(dt) else None,
                gaps_over_limit=len(gaps), gap_limit_s=limit_s,
                gaps=[dict(after_row=int(i), start_ns=int(t[i]), end_ns=int(t[i+1]),
                           duration_s=float(dt[i]/NS)) for i in gaps[:100]],
                gaps_list_truncated=len(gaps)>100)


def read_imu(path, max_rows=2000000):
    times, receipt, values, frame_ids = [], [], [], Counter()
    bad, examples, count = 0, [], 0
    raw_first, raw_last = [], []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        missing = [x for x in MOTION + ['%time', 'field.header.stamp'] if x not in header]
        if missing:
            return dict(passed=False, error='Missing declared ROS columns', missing=missing, columns=header), None
        truncated = False
        for i, row in enumerate(reader):
            if i >= max_rows:
                truncated = True
                break
            count += 1
            sample = {k:row.get(k) for k in ['%time', 'field.header.stamp', 'field.header.frame_id'] + MOTION}
            if len(raw_first) < 3: raw_first.append(sample)
            raw_last.append(sample); raw_last = raw_last[-3:]
            try:
                t = integer_ns(row['field.header.stamp']); r = integer_ns(row['%time'])
                v = [float(row[k]) for k in MOTION]
                if not all(math.isfinite(x) for x in v): raise ValueError('Nonfinite motion value')
            except (ValueError, TypeError, InvalidOperation) as error:
                bad += 1
                if len(examples) < 5: examples.append(dict(row=i+2, error=str(error)))
                continue
            times.append(t); receipt.append(r); values.append(v)
            frame_ids[str(row.get('field.header.frame_id', ''))] += 1
    t = np.asarray(times, dtype=np.int64); r = np.asarray(receipt, dtype=np.int64)
    v = np.asarray(values, dtype=np.float64).reshape(-1, 6)
    clocks = time_summary(t, 0.05)
    passed = bool(len(t) >= 2 and not bad and not truncated and clocks['strictly_increasing'])
    delta = (r-t)/float(NS)
    result = dict(passed=passed, source_rows=count, valid_rows=len(t), invalid_rows=bad,
                  invalid_examples=examples, scan_truncated=truncated, columns=header,
                  sample_clock='field.header.stamp: UNIX_UTC_INTEGER_NS',
                  receipt_clock='%time: ROS_BAG_INTEGER_NS', timestamps=clocks,
                  receipt_minus_header_s=dict(minimum=float(delta.min()), median=float(np.median(delta)),
                      maximum=float(delta.max())) if len(delta) else None,
                  frames=dict(frame_ids), maximum_absolute_motion_values=np.max(np.abs(v),axis=0).tolist() if len(v) else [],
                  median_force_norm_mps2=float(np.median(np.linalg.norm(v[:,3:],axis=1))) if len(v) else None,
                  first_raw_rows=raw_first, last_raw_rows=raw_last,
                  units='ROS Imu convention: angular velocity rad/s; acceleration m/s^2',
                  orientation_columns_used=False, reference_numeric_values_read=False,
                  specific_force_and_mounting_convention_certified=False,
                  note='Plausibility and declared units do not certify gravity removal or sensor-axis semantics.')
    arrays = dict(time_ns=t, receipt_time_ns=r, omega_radps=v[:,:3], measured_accel_mps2=v[:,3:]) if passed else None
    return result, arrays


def tod_ns(text):
    if not re.fullmatch(r'\d{6}(?:\.\d{1,9})?', text): raise ValueError('Invalid NMEA UTC time')
    h, m = int(text[:2]), int(text[2:4]); s = Decimal(text[4:])
    if not (0 <= h < 24 and 0 <= m < 60 and 0 <= s < 60):
        raise ValueError('NMEA leap-second or invalid time needs an explicit adapter')
    return (h*3600+m*60)*NS + int(s*NS)


def rmc_time(date, time):
    if not re.fullmatch(r'\d{6}', date): raise ValueError('Missing RMC date')
    year = 2000 + int(date[4:]); day, month = int(date[:2]), int(date[2:4])
    if not 2017 <= year <= 2026: raise ValueError('RMC date outside declared dataset range')
    return calendar.timegm(datetime(year, month, day).timetuple())*NS + tod_ns(time)


def coordinate(value, hemisphere, latitude):
    number = float(value); degree = int(number//100); minute = number-100*degree
    bound = 90 if latitude else 180
    allowed = ('N','S') if latitude else ('E','W')
    if not math.isfinite(number) or hemisphere not in allowed or not 0 <= minute < 60:
        raise ValueError('Invalid NMEA coordinate')
    result = degree + minute/60.
    if not 0 <= result <= bound: raise ValueError('NMEA coordinate out of range')
    return -result if hemisphere in ('S','W') else result


def checked_sentence(text):
    body, checksum = text[1:].split('*')
    if len(checksum)!=2 or not re.fullmatch('[0-9A-Fa-f]{2}', checksum): raise ValueError('Invalid checksum format')
    actual=0
    for char in body: actual ^= ord(char)
    if actual != int(checksum,16): raise ValueError('Checksum mismatch')
    return body.split(',')


def read_nmea(path):
    rows, counts, qualities = [], Counter(), Counter()
    last_gga, examples, sample_sentences, previous = None, [], [], None
    pattern = re.compile(r'\$[^$\r\n]*?\*[0-9A-Fa-f]{2}')
    with Path(path).open(encoding='ascii', errors='replace') as stream:
        for line_number,line in enumerate(stream,1):
            matches = list(pattern.finditer(line))
            if '$' in line and not matches: counts['unframed_sentence_lines'] += 1
            for match in matches:
                sentence=match.group()
                if len(sample_sentences)<6: sample_sentences.append(sentence)
                try: fields=checked_sentence(sentence)
                except ValueError:
                    counts['bad_checksum'] += 1; continue
                kind=fields[0][-3:]; counts[kind] += 1
                try:
                    if kind=='GGA':
                        quality=int(fields[6]); time=tod_ns(fields[1])
                        qualities[str(quality)] += 1
                        last_gga=dict(tod_ns=time, quality=quality,
                                      satellites=int(fields[7]) if fields[7] else None,
                                      hdop=float(fields[8]) if fields[8] else None,
                                      line=line_number)
                        if last_gga['hdop'] is not None and (not math.isfinite(last_gga['hdop']) or last_gga['hdop']<0):
                            raise ValueError('Invalid HDOP')
                    elif kind=='RMC':
                        # Void fixes are retained in counters, never promoted to valid positions.
                        if fields[2]!='A': counts['RMC_not_active'] += 1; continue
                        t=rmc_time(fields[9],fields[1])
                        lat=coordinate(fields[3],fields[4],True); lon=coordinate(fields[5],fields[6],False)
                        mode=fields[12] if len(fields)>12 else ''
                        if mode in ('N','E','M','S'):
                            counts['RMC_invalid_or_non_gnss_mode'] += 1; continue
                        if previous is not None and t <= previous: counts['RMC_nonincreasing'] += 1
                        previous=t
                        q=None
                        if last_gga is not None:
                            age=(tod_ns(fields[1])-last_gga['tod_ns']) % DAY_NS
                            if age <= 200000000: q=last_gga
                        row=dict(time_ns=t, latitude_deg=lat, longitude_deg=lon,
                                 preceding_gga_quality=q['quality'] if q else -1,
                                 source_line=line_number,
                                 gga_source_line=q['line'] if q else -1)
                        rows.append(row)
                except (ValueError, IndexError, InvalidOperation, OverflowError) as error:
                    if kind=='GGA': last_gga=None
                    counts['invalid_'+kind] += 1
                    if len(examples)<5: examples.append(dict(line=line_number,error=str(error)))
    timestamps=time_summary([x['time_ns'] for x in rows],2.5)
    passed=bool(len(rows)>=2 and timestamps['strictly_increasing'] and
                counts['bad_checksum']==0 and counts['unframed_sentence_lines']==0 and
                counts['invalid_RMC']==0 and counts['invalid_GGA']==0)
    quality=np.asarray([x['preceding_gga_quality'] for x in rows],dtype=np.int16)
    result=dict(passed=passed, valid_position_rows=len(rows), sentence_counts=dict(counts),
                gga_quality_counts=dict(qualities), timestamps=timestamps,
                positions_with_preceding_rtk_quality=int(np.sum(np.isin(quality,[4,5]))),
                positions_without_preceding_quality=int(np.sum(quality<0)),
                error_examples=examples, raw_sentence_examples=sample_sentences,
                first_rows=rows[:3],last_rows=rows[-3:],
                position_source='ORIGINAL_RECEIVER_RMC',time_system='UTC',
                future_gga_used=False, reference_numeric_values_read=False,
                receiver_internal_filter_certified=False,
                note='File-order extraction only; RMC is not by itself proof of an RTK fix or online-filter provenance.')
    arrays={k:np.asarray([r[k] for r in rows], dtype=np.float64 if k.endswith('_deg') else np.int64)
            for k in ('time_ns','latitude_deg','longitude_deg','preceding_gga_quality','source_line','gga_source_line')} if passed else None
    return result, arrays


def read_extrinsics(path, expected_marker):
    text=Path(path).read_text(encoding='utf-8-sig')
    if len(text)>100000 or '<html' in text.lower(): raise ValueError('Not a compact extrinsic file')
    matrices={}
    for key in ('ANTENNA_T_IMU','body_T_SPAN'):
        # Parse only the two documented OpenCV matrix blocks, not arbitrary YAML tags.
        block=re.search(r'(?m)^\s*'+re.escape(key)+r'\s*:[^\n]*\n(.*?)(?=^\s*[A-Za-z][A-Za-z0-9_]*\s*:\s*!!|\Z)',text,re.S|re.M)
        if not block: raise ValueError('Missing '+key)
        rows=re.search(r'\brows:\s*(\d+)',block.group(1));cols=re.search(r'\bcols:\s*(\d+)',block.group(1))
        data=re.search(r'\bdata:\s*\[([^\]]+)\]',block.group(1),re.S)
        if not rows or not cols or not data or (int(rows[1]),int(cols[1]))!=(4,4):
            raise ValueError('Expected a 4x4 '+key)
        values=[float(x.strip()) for x in data[1].split(',') if x.strip()]
        if len(values)!=16: raise ValueError('Invalid matrix length '+key)
        a=np.asarray(values,dtype=float).reshape(4,4)
        if not np.all(np.isfinite(a)) or not np.allclose(a[3],[0,0,0,1],atol=1e-10):
            raise ValueError('Invalid homogeneous matrix '+key)
        if not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-6) or abs(np.linalg.det(a[:3,:3])-1)>1e-6:
            raise ValueError('Invalid proper rotation '+key)
        matrices[key]=a.tolist()
    return dict(passed=expected_marker in text, expected_dataset_marker=expected_marker,
                dataset_marker_found=expected_marker in text, matrices=matrices,
                raw_text=text, interpretation='Documented matrices retained as named; transformation direction and antenna identity are not inferred from filename.',
                reference_numeric_values_read=False)


def causal_support(imu_times, gnss_times, max_age_s=0.05):
    imu=np.asarray(imu_times,dtype=np.int64);gnss=np.asarray(gnss_times,dtype=np.int64)
    if len(imu)<2 or np.any(np.diff(imu)<=0): raise ValueError('IMU timestamps must strictly increase')
    index=np.searchsorted(imu,gnss,side='right')-1
    age=np.full(len(gnss),np.iinfo(np.int64).max,dtype=np.int64)
    eligible=index>=0;age[eligible]=gnss[eligible]-imu[index[eligible]]
    supported=eligible & (age>=0) & (age<=int(max_age_s*NS))
    return index,supported


def prepare_drive(directory, drive_config, protocol, destination, log):
    directory=Path(directory);destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    result=dict(name=drive_config['name'],role=drive_config['role'],issues=[],
                reference_numeric_values_read=False,detector_run=False,training_run=False)
    declared={'imu':drive_config['imu_file'],'nmea':drive_config['nmea_file'],'extrinsics':'extrinsic.yaml'}
    files={}
    for kind,basename in declared.items():
        matches=[p for p in directory.rglob(basename) if p.is_file() and not p.is_symlink()]
        if len(matches)!=1:
            result['issues'].append('Expected exactly one '+basename+'; found '+str(len(matches)))
        else:files[kind]=matches[0]
    if result['issues']:
        result['input_preparation_passed']=False;return result
    result['source_bindings']={k:dict(path=p.relative_to(directory).as_posix(),sha256=sha256_file(p),size_bytes=p.stat().st_size) for k,p in files.items()}
    for key, expected in drive_config.get('pinned_input_sha256',{}).items():
        if result['source_bindings'][key]['sha256']!=expected:
            result['issues'].append('Input changed since the reviewed inventory: '+key)
    if result['issues']:
        result['input_preparation_passed']=False;return result
    log('%s: checking IMU timestamps and motion columns...',drive_config['name'])
    imu,ia=read_imu(files['imu']);result['imu']=imu
    from src.data.receiver_stream import read_receiver_stream
    nmea,na=read_receiver_stream(files['nmea']);result['nmea']=nmea
    try:ext=read_extrinsics(files['extrinsics'],drive_config['extrinsic_marker'])
    except (ValueError,OSError) as error:ext=dict(passed=False,error=str(error))
    result['extrinsics']=ext
    for k,value in [('IMU',imu),('NMEA',nmea),('extrinsics',ext)]:
        if not value['passed']:result['issues'].append(k+' parsing or ordering needs review')
    if ia is not None and na is not None:
        indices,supported=causal_support(ia['time_ns'],na['time_ns'],protocol['maximum_imu_age_s'])
        result['alignment']=dict(gnss_rows=len(indices),past_imu_supported=int(supported.sum()),
            supported_fraction=float(np.mean(supported)),maximum_imu_age_s=protocol['maximum_imu_age_s'],
            fitted_clock_shift_s=0,nearest_future_sample_used=False,
            note='This tests endpoint age only; complete interval support is checked separately.')
        # Check the entire preceding GNSS interval, including internal IMU gaps.
        gaps=np.r_[0,np.cumsum(np.diff(ia['time_ns'])>int(protocol['maximum_imu_age_s']*NS))]
        interval=np.zeros(len(indices),dtype=bool)
        for i in range(1,len(indices)):
            left,right=int(indices[i-1]),int(indices[i])
            interval[i]=bool(supported[i-1] and supported[i] and right>left and
                0<int(na['time_ns'][i]-na['time_ns'][i-1])<=int(protocol['maximum_gnss_interval_s']*NS) and
                gaps[right]==gaps[left])
        result['alignment']['supported_intervals']=int(interval.sum())
        if not interval.any():result['issues'].append('No GNSS interval has complete past-IMU support')
        if float(np.mean(supported))<protocol['minimum_endpoint_support_fraction']:
            result['issues'].append('GNSS/IMU clock coverage is below the predeclared support threshold')
        na['past_imu_index']=indices;na['imu_endpoint_supported']=supported;na['imu_interval_supported']=interval
    # Files remain in this run, never in data/. Compact samples remain in the review.
    cache=destination/'full';cache.mkdir(exist_ok=True)
    for name,arrays in [('imu',ia),('receiver',na)]:
        if arrays is not None:
            target=cache/(name+'.npz');np.savez_compressed(target,**arrays)
            result.setdefault('prepared_arrays',{})[name]=dict(path=target.relative_to(destination).as_posix(),
                sha256=sha256_file(target),size_bytes=target.stat().st_size)
    # Include exact selected NMEA bytes for independent checksum/time replay, plus small YAML.
    evidence=destination/'source_examples';evidence.mkdir(exist_ok=True)
    for key in ('nmea','extrinsics'):
        content=files[key].read_bytes()
        if len(content)<=16000000:(evidence/files[key].name).write_bytes(content)
    result['input_preparation_passed']=not result['issues']
    result['receiver_selection']='F9P_SPLITTER_DECLARED_BEFORE_HELD_SCORING'
    result['rtk_quality_reported']=nmea.get('positions_with_preceding_rtk_quality',0)>0
    result['rtk_provenance_verified']=False
    result['approved_for_detector_scoring']=False
    result['remaining']=['Verify specific-force and mounting conventions; no automatic axis/gravity transformation was applied.',
        'Resolve receiver/antenna identity and RTK correction provenance; no non-RTK substitution is approved.',
        'Complete permitted calibration and freeze the transfer/attack protocol before held scoring.']
    return result


def run_input_preparation(root, external_config, out, log):
    protocol=external_config['input_preparation'];results=[]
    for drive in external_config['drives']:
        raw=Path(drive['directory']);directory=raw if raw.is_absolute() else Path(root)/raw
        destination=Path(out)/'external/prepared'/drive['name']
        result=prepare_drive(directory,drive,protocol,destination,log)
        results.append(result);write_json(destination/'INPUT_AUDIT.json',result)
        log('%s: input preparation %s; reference values not used.',drive['name'],
            'PASSED_REQUIRES_REVIEW' if result['input_preparation_passed'] else 'REQUIRES_CORRECTION')
        if 'alignment' in result:log('%s: %d / %d GNSS endpoints have past-IMU support; %d complete intervals.',
            drive['name'],result['alignment']['past_imu_supported'],result['alignment']['gnss_rows'],result['alignment']['supported_intervals'])
        if 'nmea' in result:log('%s: receiver RMC positions %d; GGA quality counts %s.',
            drive['name'],result['nmea']['valid_position_rows'],str(result['nmea']['gga_quality_counts']))
    summary=dict(drives=results,input_preparation_passed=all(x['input_preparation_passed'] for x in results),
                 scoring_authorized=False,detector_run=False,training_run=False,
                 reference_numeric_values_read=False,clock_offsets_fitted=False)
    write_json(Path(out)/'audit/EXTERNAL_INPUT_PREPARATION.json',summary)
    return summary
