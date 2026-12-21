"""Append-only event/case records; unique normal exposure is not multiplied."""
import csv
from pathlib import Path
import numpy as np
from src.evaluation.metrics import case_metrics,summarize,classification
from src.data.texcup import require
from src.evaluation.conditions import condition_rows

def append_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);exists=path.exists()
    with path.open('a',encoding='utf-8' if exists else 'utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if not exists:writer.writeheader()
        writer.writerows(rows)

def record(out,repetition,spec,role,ids,r,cases,deadlines):
    from src.detection.alarm_events import events
    t=r['time_ns'];lookup={str(v):i for i,v in enumerate(ids)};rows=[]
    for c in cases:
        i=lookup[c['case_id']];prefix=t<=int(c['protocol_onset_ns']);require(np.array_equal(r['alarm'][i,prefix],r['alarm'][0,prefix]),'Pre-onset stream independence failed')
        require(np.all(np.diff(t[r['alarm'][i]])>=60000000000),'Shared waiting period failed')
        row=case_metrics(t,r['alarm'][i],r['available'][i],c,deadlines);row['onset_motion_proxy']=c.get('onset_motion_proxy','UNKNOWN');rows.append(row)
    rn=role['role'];hours=(int(role['last_GNSS_ns'])-int(role['first_GNSS_ns']))/1e9/3600.;count=int(r['alarm'][0].sum());summary=summarize(rows,{rn:count},{rn:hours});meta=dict(repetition=repetition,method=spec['name'],comparison_group=spec['group'])
    for name,rr in [('CASE_METRICS.csv',rows),('ROLE_COHORT_METRICS.csv',summary),('ALL_ALARM_EVENTS.csv',events(rn,ids,r))]:append_csv(out/'results'/name,[dict(meta,**x) for x in rr])
    append_csv(out/'results/BY_CONDITION.csv',[dict(meta,role=rn,**x) for x in condition_rows(rows)])
    class_rows=[]
    for label,key in [('PRE_SHARED_HOLDOFF_FIXED_POLICY','ranking_score_pre_shared_holdoff'),('LEGACY_POLICY_CONDITIONED','score')]:class_rows+=classification(t,r[key],r['alarm'],cases,ids,int(role['first_GNSS_ns']),int(role['last_GNSS_ns']),rn,label)
    append_csv(out/'results/EPISODE_CLASSIFICATION.csv',[dict(meta,**x) for x in class_rows])
    target=out/'inference/full'/repetition/spec['name'];target.mkdir(parents=True,exist_ok=True);np.savez_compressed(target/(role['role_id']+'.npz'),stream_ids=ids,**r)
    if spec['name'] in ('PME_GSD_MLP','GSD_NO_ACCUMULATION','PME_ORDINARY_SCALE_ONLY','STANDALONE_CFC_LONG'):
        target=out/'inference/samples'/repetition/spec['name'];target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/(role['role_id']+'.npz'),stream_ids=ids[:3],**{k:v if k.endswith('time_ns') else v[:3] for k,v in r.items()})
    return dict(meta,**next(x for x in summary if x['cohort']=='ALL'))
