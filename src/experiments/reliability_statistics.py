"""Conditional onset-group statistics of frozen event records; no detector fitting."""
import math
import numpy as np
ROLES = ('DEVELOPMENT_VALIDATION', 'INSPECTED_CROSS_DAY_CHECK')
METRICS = ('before5m', 'before10m', 'within180s', 'mean_delay_s', 'strict_before5m', 'strict_before10m')

def require(ok, message):
    if not bool(ok): raise ValueError(message)

def boolean(value):
    if value is True or value == 'True': return True
    if value is False or value == 'False': return False
    raise ValueError('Expected explicit Boolean: ' + str(value))

def clean_case(row, catalog, deadlines):
    r = dict(row); c = catalog[r['case_id']]
    for k in ('role', 'role_id', 'onset_group_id', 'family', 'direction', 'protocol_onset_ns'):
        require(str(r[k]) == str(c[k]), 'Case identity differs: ' + k)
    require(float(r['nominal_plateau_rate_mps']) == float(c['nominal_plateau_rate_mps']), 'Case rate differs')
    first = r['first_post_onset_alarm_ns']; first = int(first) if first not in ('', None) else None
    onset = int(c['protocol_onset_ns']); require(first is None or first > onset, 'Alarm not after onset')
    delay = (first-onset)/1e9 if first is not None else None
    saved = r['full_followup_delay_s']
    require((delay is None and saved in ('', None)) or (delay is not None and saved not in ('', None)
            and math.isclose(delay, float(saved), abs_tol=1e-8, rel_tol=1e-12)), 'Saved delay differs')
    r.update(first_post_onset_alarm_ns=first, full_followup_delay_s=delay,
             pre_onset_alarm=boolean(r['pre_onset_alarm']), detected_180s=boolean(r['detected_180s']))
    require(r['detected_180s'] == (delay is not None and delay <= 180.), '180-s detection differs')
    cap = delay if r['detected_180s'] else 180.
    require(math.isclose(float(r['capped_delay_180s']), cap, abs_tol=1e-8, rel_tol=1e-12), 'Miss-inclusive delay differs')
    r['capped_delay_180s'] = cap
    for b in (5, 10):
        d = deadlines[(r['case_id'], b)]; require(int(r['deadline%dm_ns'%b]) == d, 'Deadline differs')
        good = first is not None and first < d
        for key, expected in [('before%dm'%b,good), ('strict_before%dm'%b,good and not r['pre_onset_alarm'])]:
            r[key] = boolean(r[key]); require(r[key] == expected, 'Displacement decision differs: '+key)
    return r

def ordered(rows):
    by_id = {r['case_id']:r for r in rows}; require(len(by_id)==len(rows), 'Duplicate case')
    return [by_id[k] for k in sorted(by_id)]

def summary(rows, alarms, hours):
    rows=ordered(rows); require(bool(rows) and hours>0, 'Invalid cases/exposure')
    return dict(cases=len(rows),onset_groups=len({r['onset_group_id'] for r in rows}),
        before5m=sum(r['before5m'] for r in rows),before10m=sum(r['before10m'] for r in rows),
        within180s=sum(r['detected_180s'] for r in rows),mean_delay_s=float(np.mean([r['capped_delay_180s'] for r in rows])),
        normal_alarms=int(alarms),unique_normal_hours=float(hours),FA_per_hour=int(alarms)/hours,
        strict_before5m=sum(r['strict_before5m'] for r in rows),strict_before10m=sum(r['strict_before10m'] for r in rows),
        cases_with_pre_onset_alarm=sum(r['pre_onset_alarm'] for r in rows))

def check_summary(rows, source, hours):
    s=summary(rows,int(source['normal_alarms']),hours)
    pairs=dict(cases='cases',onset_groups='onset_groups',before5m='before5m',before10m='before10m',within180s='detected_180s',
        mean_delay_s='capped_mean_delay_180s',FA_per_hour='FA_per_hour',strict_before5m='strict_before5m',strict_before10m='strict_before10m')
    for target,old in pairs.items():
        require(math.isclose(float(s[target]),float(source[old]),abs_tol=1e-8,rel_tol=1e-12),'Summary differs: '+target)
    require(math.isclose(float(source['normal_hours']),hours,abs_tol=1e-12),'Unique exposure differs')
    return s

def group_values(rows):
    rows=ordered(rows); groups=sorted({r['onset_group_id'] for r in rows})
    require(len(groups)==8 and len(rows)==384,'Expected eight complete onset groups / 384 variants')
    values=[]
    for g in groups:
        rr=[r for r in rows if r['onset_group_id']==g]; require(len(rr)==48,'Onset grid incomplete')
        values.append([sum(r['before5m'] for r in rr),sum(r['before10m'] for r in rr),sum(r['detected_180s'] for r in rr),
            float(np.mean([r['capped_delay_180s'] for r in rr])),sum(r['strict_before5m'] for r in rr),sum(r['strict_before10m'] for r in rr)])
    return groups,np.asarray(values,float)

def bootstrap(values,draws):
    require(values.shape==(8,len(METRICS)),'Unexpected group statistic shape')
    require(draws.ndim==2 and draws.shape[1]==8 and draws.min()>=0 and draws.max()<8,'Invalid group resampling')
    point=values.sum(0);point[3]/=8.
    samples=values[draws].sum(1);samples[:,3]/=8.
    bounds=np.percentile(samples,[2.5,97.5],axis=0)
    return point,bounds[0],bounds[1]

def paired_values(left,right):
    a,b=ordered(left),ordered(right)
    require([r['case_id'] for r in a]==[r['case_id'] for r in b],'Paired case populations differ')
    require(all(x['role']==y['role'] and x['onset_group_id']==y['onset_group_id'] for x,y in zip(a,b)),'Paired groups differ')
    ga,va=group_values(a);gb,vb=group_values(b);require(ga==gb,'Group order differs')
    return ga,va-vb

def intervals(values,draws,**identity):
    point,lo,hi=bootstrap(values,draws)
    return [dict(identity,metric=k,estimate=float(point[j]),lower95=float(lo[j]),upper95=float(hi[j]),
        cases=384,onset_groups=8,bootstrap_replicates=len(draws),
        interval_scope='Conditional on fixed recording/checkpoint/attack grid; entire onset groups resampled') for j,k in enumerate(METRICS)]
