"""Offline-only receiver/reference-point discrepancy after inference freeze.

Reference interpolation is evaluation-only. No clock or trajectory alignment is
fitted; no unverified antenna lever arm is silently estimated from the data.
"""
import csv
from decimal import Decimal
import json
from pathlib import Path,PureWindowsPath
import numpy as np
from src.data.urbannav_reference import dms,surface_ecef,enu_axes
from src.data.texcup import read_csv,write_csv
from src.utils.provenance import sha256_file,write_json
from src.experiments.release_support import require,load_npz
from src.data.attack_profiles import distance


def interpolate_reference(t,position,queries,max_gap_s=2.):
    t=np.asarray(t,np.int64);q=np.asarray(queries,np.int64);p=np.asarray(position,float)
    require(len(t)>=2 and np.all(np.diff(t)>0),'Reference clock must be ordered')
    right=np.searchsorted(t,q);rr=np.clip(right,0,len(t)-1);exact=t[rr]==q
    left=np.clip(right-1,0,len(t)-1);gap=t[rr]-t[left]
    ok=exact|((right>0)&(right<len(t))&(gap>0)&(gap<=int(max_gap_s*1e9)))
    w=np.zeros(len(q));np.divide(q-t[left],gap,out=w,where=gap>0)
    result=p[left]+w[:,None]*(p[rr]-p[left]);result[exact]=p[rr[exact]]
    ok&=np.isfinite(result).all(1);result[~ok]=np.nan
    return result,ok


def read_urbannav_evaluation_reference(path,expected_date):
    """Separate held-reference evaluation loader; never a calibration route."""
    from datetime import datetime,timezone
    raw=Path(path).read_text(encoding='utf-8-sig')
    require(all(s in raw[:1000] for s in ['UTCTime','VelBdyX','Heading']),'Held reference schema differs')
    times=[];positions=[]
    for line in raw.splitlines():
        fields=line.split()
        if not fields:continue
        try:timestamp=int(Decimal(fields[0])*1_000_000_000)
        except Exception:continue
        require(len(fields)==20,'Held reference requires 20 columns')
        values=np.asarray(fields,float);require(np.isfinite(values).all(),'Nonfinite reference row')
        gps=int((Decimal(315964800)+Decimal(fields[1])*604800+Decimal(fields[2])-18)*1_000_000_000)
        require(abs(gps-timestamp)<=1_000_000,'Held GPS/UTC convention differs')
        require(datetime.fromtimestamp(timestamp//1_000_000_000,timezone.utc).strftime('%Y%m%d')==expected_date,'Held reference date differs')
        if values[-1]<=0:continue
        times.append(timestamp);positions.append([dms(*fields[3:6],90),dms(*fields[6:9],180),values[9]])
    x=np.asarray(positions,float);return np.asarray(times,np.int64),x


def locate_exact(root,preferred,filename,expected_sha):
    first=Path(preferred)
    candidates=([first] if first.is_file() else [])+list((Path(root)/'data').rglob(filename))
    for p in candidates:
        if p.is_file() and not p.is_symlink() and sha256_file(p)==expected_sha:return p
    raise ValueError('Required offline evaluation file missing or changed: '+filename)


def texcup_reference_frames(root,foundation):
    summary=json.loads((foundation/'audit/foundation_summary.json').read_text())
    benchmark=summary['sources']['benchmark']
    # Map the recorded project-relative basename when reviewing on another OS.
    preferred=Path(benchmark)
    if not preferred.is_dir():preferred=Path(root)/'data/benchmarks'/PureWindowsPath(benchmark).name
    audit={r['file']:r for r in read_csv(foundation/'audit/benchmark_source_files.csv')}
    result={};bindings=[]
    for role in read_csv(foundation/'foundation/role_support.csv'):
        rid=role['role_id'];day=role['source_day'];g=load_npz(foundation/'foundation/operational/RTK/normal'/(rid+'.npz'))
        paths={}
        for name in ['metadata/origins/'+day+'.json','evaluation_only/reference/'+day+'/reference_native_all_OFFLINE_ONLY.csv']:
            expected=audit[name]['sha256'];candidates=[preferred/name]
            # Same-named reference files from other days cannot pass the hash.
            p=locate_exact(root,candidates[0],Path(name).name,expected);paths[name]=p
            bindings.append(dict(role_id=rid,file=str(p),sha256=expected,source='ACCEPTED_FOUNDATION_SOURCE_AUDIT'))
        origin=json.loads(paths['metadata/origins/'+day+'.json'].read_text())
        ref=read_csv(paths['evaluation_only/reference/'+day+'/reference_native_all_OFFLINE_ONLY.csv'])
        ref=[x for x in ref if str(x.get('position_usable','True')).lower() in ('true','1')]
        t=np.asarray([int(x['time_utc_ns']) for x in ref],np.int64)
        xyz=surface_ecef(np.asarray([float(x['original_latitude']) for x in ref]),np.asarray([float(x['original_longitude']) for x in ref]),np.asarray([float(x['original_ellipsoidHeight']) for x in ref]))
        pos=((xyz-np.asarray(origin['surface_ECEF_m']))@np.asarray(origin['ENU_rows_from_ECEF']).T)[:,:2]
        at,ok=interpolate_reference(t,pos,g['time_ns']);ok&=g['usable']
        result[rid]=(g,at,ok)
    return result,bindings


def error_rows(rows,frames,recipe):
    output=[]
    for r in rows:
        rid=r['role_id'];g,ref,ok=frames[rid]
        value=r.get('first_post_onset_alarm_ns');alarm=None if value in ('',None) else int(value)
        index=int(np.searchsorted(g['time_ns'],alarm)) if alarm is not None else len(g['time_ns'])
        supported=index<len(ok) and ok[index] and int(g['time_ns'][index])==alarm
        age=(alarm-int(r['protocol_onset_ns']))/1e9 if alarm is not None else None
        offset=None if age is None else distance(age,r['family'],float(r['nominal_plateau_rate_mps']),recipe)*np.asarray(recipe['directions_EN'][r['direction']])
        output.append(dict(dataset=r['dataset'],repetition=r['repetition'],method=r['method'],role=r['role'],case_id=r['case_id'],
            alarm_emitted=alarm is not None,reference_supported_at_alarm=bool(supported),
            clean_receiver_reference_point_error_m=float(np.linalg.norm(g['position_EN_m'][index]-ref[index])) if supported else None,
            attacked_receiver_reference_point_error_m=float(np.linalg.norm(g['position_EN_m'][index]+offset-ref[index])) if supported else None,
            added_displacement_at_alarm_m=None if offset is None else float(np.linalg.norm(offset)),
            interpretation='Uncompensated receiver-to-supplied-reference-point horizontal discrepancy; no fitted trajectory/clock/lever arm'))
    return output


def run_reference_evaluation(root,out,foundation,physical,external,texcup,config,log):
    # Called only after every operational inference artifact has been committed.
    frames,bindings=texcup_reference_frames(root,foundation)
    trows=texcup['rows']+texcup['selected_rows'];rows=error_rows(trows,frames,external['recipe'])
    name=config['held_reference_filename'];expected=config['held_reference_sha256']
    path=locate_exact(root,Path(root)/'data/external'/name,name,expected)
    times,lla=read_urbannav_evaluation_reference(path,config['held_reference_date'])
    frame=json.loads((physical/'external_physical/operational/UrbanNav-HK-Deep-Urban-1/ORIGIN_AND_FRAME.json').read_text())['origin']
    origin=surface_ecef(np.array([frame['latitude_deg']]),np.array([frame['longitude_deg']]))[0]
    xyz=surface_ecef(lla[:,0],lla[:,1]);en=(xyz-origin)@enu_axes(frame['latitude_deg'],frame['longitude_deg'])[:2].T
    g=external['g'];pos,ok=interpolate_reference(times,en,g['time_ns']);ok&=g['usable']
    rid='urbannav_hk_deep_urban_1__HELD_EVALUATION';rows+=error_rows(external['rows'],{rid:(g,pos,ok)},external['recipe'])
    write_csv(out/'results/REFERENCE_POINT_ERROR_AT_ALARM.csv',rows)
    bindings.append(dict(role_id=rid,file=str(path),sha256=expected,source='DECLARED_OFFICIAL_HELD_REFERENCE; EVALUATION_ONLY'))
    coverage=[dict(role_id=k,queries=len(v[2]),reference_supported=int(v[2].sum()),reference_coverage_fraction=float(v[2].mean())) for k,v in frames.items()]
    coverage.append(dict(role_id=rid,queries=len(ok),reference_supported=int(ok.sum()),reference_coverage_fraction=float(ok.mean())))
    write_csv(out/'results/REFERENCE_COVERAGE.csv',coverage)
    require(all(r['reference_supported']>0 for r in coverage),'No matched reference timestamps for a drive; inspect its clock/schema')
    write_json(out/'audit/REFERENCE_EVALUATION_BOUNDARY.json',dict(read_after_operational_inference=True,fit_used_reference=False,
        held_reference_evaluation_read=True,trajectory_or_clock_fit=False,bindings=bindings,
        antenna_lever_arm_correction='Not invented; values explicitly describe the supplied reference point.',
        primary_budget_definition_unchanged='ADDED_ATTACK_DISPLACEMENT',
        missing_reference_policy='Every attack remains reported; reference errors are unavailable where the reference does not support the alarm timestamp.'))
    log('Offline reference-point error evaluation: %d records; no predictor or fitted parameter changed.',len(rows))
    return dict(rows=len(rows),coverage=coverage,held_reference_read_for_evaluation_only=True)
