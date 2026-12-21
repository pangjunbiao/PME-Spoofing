"""Full-population metrics; missing evidence never removes an attack case."""
import numpy as np
from src.data.attack_profiles import crossing_delay_s,distance
from src.evaluation.metrics import case_metrics,classification,summarize
from src.evaluation.conditions import condition_rows
from src.data.texcup import write_csv
from src.experiments.records import append_csv


def evaluate(out,dataset,method,group,repetition,trace,ids,cases,deadlines,recipe,save=True,exposure_bounds=None,diagnostics=False):
    t=trace['time_ns'];lookup={str(v):i for i,v in enumerate(ids)};rows=[]
    meta=dict(dataset=dataset,repetition=repetition,method=method,comparison_group=group)
    for c in cases:
        i=lookup[c['case_id']];on=int(c['protocol_onset_ns']);prefix=t<=on
        if not np.array_equal(trace['alarm'][i,prefix],trace['alarm'][0,prefix]):raise ValueError('Pre-onset alarm independence failed')
        if not np.array_equal(trace['available'][i,prefix],trace['available'][0,prefix]):raise ValueError('Pre-onset support independence failed')
        if np.any(np.diff(t[trace['alarm'][i]])<60_000_000_000):raise ValueError('Shared report waiting period violated')
        r=case_metrics(t,trace['alarm'][i],trace['available'][i],c,deadlines,event_source=trace['emitted_source'][i] if diagnostics else None)
        r['onset_motion_proxy']=c.get('onset_motion_proxy','UNKNOWN')
        d=r['full_followup_delay_s']
        r['added_displacement_at_alarm_m']=None if d is None else float(distance(d,c['family'],float(c['nominal_plateau_rate_mps']),recipe))
        for h in (15,30,60,120):r['detected_%ds'%h]=bool(d is not None and d<=h)
        rows.append(dict(meta,**r))
    start,end=exposure_bounds if exposure_bounds is not None else (int(t[0]),int(t[-1]))
    role=cases[0]['role'];hours=(int(end)-int(start))/1e9/3600.;alarms=int(trace['alarm'][0].sum())
    metrics=[dict(meta,**r) for r in summarize(rows,{role:alarms},{role:hours})]
    cls=classification(t,trace['ranking_score_pre_shared_holdoff'],trace['alarm'],cases,np.asarray(ids),int(start),int(end),role,'FIXED_POLICY_PRE_SHARED_HOLDOFF')
    cls=[dict(meta,**r) for r in cls]
    if save:
        append_csv(out/'results/CASE_METRICS.csv',rows);append_csv(out/'results/ROLE_COHORT_METRICS.csv',metrics)
        append_csv(out/'results/EPISODE_CLASSIFICATION.csv',cls)
        append_csv(out/'results/BY_CONDITION.csv',[dict(meta,role=role,**r) for r in condition_rows(rows)])
    return rows,metrics,cls


def curves(rows,recipe):
    """Success at each budget and time, using the unchanged full denominator."""
    output=[]
    for cohort in ('ALL','weak','fast'):
        from src.evaluation.cohorts import member
        rr=[r for r in rows if member(r,cohort)]
        if not rr:continue
        for budget in np.arange(.5,10.01,.5):
            if budget in (5.,10.):count=sum(r['before%dm'%int(budget)] for r in rr)
            else:count=sum(r['added_displacement_at_alarm_m'] is not None and r['added_displacement_at_alarm_m']<budget for r in rr)
            output.append(dict(cohort=cohort,axis='ADDED_DISPLACEMENT_BUDGET_M',value=float(budget),successes=int(count),cases=len(rr),percent=100.*count/len(rr)))
        for seconds in range(0,181,5):
            count=sum(r['full_followup_delay_s'] is not None and r['full_followup_delay_s']<=seconds for r in rr)
            output.append(dict(cohort=cohort,axis='DETECTION_DELAY_S',value=seconds,successes=int(count),cases=len(rr),percent=100.*count/len(rr)))
    return output


def deadlines_for(cases,recipe):
    return {(c['case_id'],budget):int(c['protocol_onset_ns'])+int(round(crossing_delay_s(budget,c['family'],float(c['nominal_plateau_rate_mps']),recipe)*1e9)) for c in cases for budget in (5,10)}
