"""Registered synthetic profiles and offline event metrics for matched clips."""
from __future__ import annotations
import numpy as np
from visual_evidence import smooth_displacement


def displacement(u, family, rate):
    if family == 'LINEAR_RAMP_CONTROL':
        return rate*np.maximum(u,0.)
    if family == 'SMOOTH_RAMP':
        return rate*smooth_displacement(u)
    if family == 'SMOOTH_RATE_CHANGE':
        q=np.clip((u-60.)/20.,0.,1.)
        extra=np.where(u<=60.,0.,np.where(u<80.,20.*(q**3-.5*q**4),u-70.))
        return rate*(smooth_displacement(u)+extra)
    raise ValueError('Unknown injected profile')


def deadline(onset, family, rate, limit):
    lo,hi=0.,1000.
    for _ in range(80):
        mid=(lo+hi)*.5
        if displacement(np.array(mid),family,rate)<limit:lo=mid
        else:hi=mid
    return int(onset)+int(round(hi*1e9))


def cases_and_positions(g, protocol):
    t=g['time_ns'];eligible=np.flatnonzero((t>=int(t[0])+120000000000)&(t<=int(t[-1])-205000000000)&g['usable'])
    if len(eligible)<8:raise RuntimeError('Insufficient fixed-window onset support')
    selected=eligible[np.rint(np.linspace(0,len(eligible)-1,8)).astype(int)]
    directions={'EAST':(1.,0.),'WEST':(-1.,0.),'NORTH':(0.,1.),'SOUTH':(0.,-1.)}
    positions=[g['position_EN_m']];cases=[]
    for group,k in enumerate(selected,1):
        onset=int(t[k]);u=(t-onset)/1e9
        for family in protocol['attack_families']:
            for rate in protocol['rates_mps']:
                for direction,vector in directions.items():
                    delta=displacement(u,family,rate)[:,None]*np.asarray(vector)
                    positions.append(g['position_EN_m']+delta)
                    cases.append(dict(case_id='SENSOR_%04d'%(len(cases)+1),onset_group=group,
                        protocol_onset_ns=onset,family=family,rate_mps=rate,direction=direction,
                        before5m_deadline_ns=deadline(onset,family,rate,5.),
                        before10m_deadline_ns=deadline(onset,family,rate,10.)))
    if len(cases)!=384:raise RuntimeError('Registered attack population changed')
    return cases,np.asarray(positions)


def metrics(trace,cases,start_ns,end_ns):
    t=np.asarray(trace['time_ns'],np.int64);alarm=np.asarray(trace['alarm'],bool);available=np.asarray(trace['available'],bool)
    mask=(t>=int(start_ns))&(t<=int(end_ns));t=t[mask];alarm=alarm[:,mask];available=available[:,mask]
    if len(alarm)!=385 or len(cases)!=384:raise ValueError('All 384 attacks and one clean replay are required')
    if np.any(alarm&~available):raise ValueError('An unsupported alarm was emitted')
    clean=set(t[alarm[0]].tolist());rows=[]
    for i,c in enumerate(cases,1):
        on=int(c['protocol_onset_ns']);prefix=t<=on
        np.testing.assert_array_equal(alarm[i,prefix],alarm[0,prefix])
        np.testing.assert_array_equal(available[i,prefix],available[0,prefix])
        events=t[alarm[i]]
        if np.any(np.diff(events)<60000000000):raise ValueError('Shared reporting interval changed')
        post=events[events>on];first=int(post[0]) if len(post) else None
        delay=180. if first is None else min(180.,(first-on)/1e9)
        horizon=(t>on)&(t<=on+180000000000)
        rows.append(dict(case_id=c['case_id'],before5m=first is not None and first<int(c['before5m_deadline_ns']),
            before10m=first is not None and first<int(c['before10m_deadline_ns']),
            within180s=first is not None and first<=on+180000000000,capped_delay_s=delay,
            first_alarm_ns=first,first_alarm_also_in_clean_replay=first in clean,
            supported_fraction_first180s=float(np.mean(available[i,horizon])) if horizon.any() else 0.))
    na=int(alarm[0].sum());hours=(int(end_ns)-int(start_ns))/3.6e12
    summary=dict(cases=384,before5m=sum(r['before5m'] for r in rows),before10m=sum(r['before10m'] for r in rows),
        within180s=sum(r['within180s'] for r in rows),normal_alarms=na,normal_exposure_h=hours,
        FA_per_hour=na/hours,capped_delay_s=float(np.mean([r['capped_delay_s'] for r in rows])),
        before5m_coincident_clean=sum(r['before5m'] and r['first_alarm_also_in_clean_replay'] for r in rows),
        mean_support_first180s=float(np.mean([r['supported_fraction_first180s'] for r in rows])))
    return summary,rows
