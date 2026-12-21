"""Offline condition labels. These are never detector or readout inputs."""
import numpy as np
from src.data.operational_loader import load_rtk

def motion_proxy(times,positions,usable,onset_ns):
    speed=np.full(len(times),np.nan)
    dt=(times[2:]-times[:-2])/1e9;valid=usable[2:].astype(bool)&usable[:-2].astype(bool)&(dt>0)
    values=np.linalg.norm((positions[2:]-positions[:-2])/dt[:,None],axis=1)
    speed[2:]=np.where(valid,values,np.nan)
    m=(times<=onset_ns)&(times>onset_ns-10000000000)&np.isfinite(speed)
    if not m.any():return dict(onset_motion_proxy='UNKNOWN',supported_speed_rows=0,median_past_speed_mps=None)
    value=float(np.median(speed[m]));return dict(onset_motion_proxy='MOVING_PROXY' if value>=.5 else 'LOW_SPEED_PROXY',supported_speed_rows=int(m.sum()),median_past_speed_mps=value)

def annotate(foundation,cases):
    cache={};groups={};result=[];audit=[]
    for c in cases:
        key=(c['role_id'],c['onset_group_id'])
        if key not in groups:
            rid=c['role_id']
            if rid not in cache:cache[rid]=load_rtk(foundation/'operational/RTK/normal'/(rid+'.npz'))
            g=cache[rid];groups[key]=motion_proxy(g['time_ns'],g['position_EN_m'],g['usable'],int(c['protocol_onset_ns']))
            audit.append(dict(role=c['role'],role_id=rid,onset_group_id=c['onset_group_id'],onset_ns=c['protocol_onset_ns'],**groups[key]))
        result.append(dict(c,onset_motion_proxy=groups[key]['onset_motion_proxy']))
    return result,audit

def condition_rows(rows):
    output=[]
    for factor in ('family_rate','direction','onset_motion_proxy'):
        groups={}
        for r in rows:
            value=r['family']+'@'+str(r['nominal_plateau_rate_mps']) if factor=='family_rate' else r[factor]
            groups.setdefault(value,[]).append(r)
        for value,rr in groups.items():
            output.append(dict(factor=factor,condition=value,cases=len(rr),onset_groups=len(set(r['onset_group_id'] for r in rr)),before5m=sum(r['before5m'] for r in rr),before10m=sum(r['before10m'] for r in rr),detected_180s=sum(r['detected_180s'] for r in rr),capped_mean_delay_180s=float(np.mean([r['capped_delay_180s'] for r in rr]))))
    return output
