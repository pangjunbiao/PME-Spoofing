"""Explicit full-follow-up budget metrics and capped-delay accounting."""
import numpy as np
from src.evaluation.cohorts import member

def case_metrics(t,alarm,available,case,deadlines,horizon=180.,event_source=None):
    onset=int(case['protocol_onset_ns']);post=np.flatnonzero(alarm&(t>onset))
    first=int(t[post[0]]) if len(post) else None
    delay=(first-onset)/1e9 if first is not None else None
    detected=delay is not None and delay<=horizon
    pre=bool(np.any(alarm&(t<=onset)))
    r={k:case[k] for k in ('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns')}
    r.update(first_post_onset_alarm_ns=first,full_followup_delay_s=delay,pre_onset_alarm=pre,
        detected_180s=bool(detected),capped_delay_180s=delay if detected else horizon,
        first180s_supported_fraction=float(np.mean(available[(t>onset)&(t<=onset+int(horizon*1e9))])))
    for b in (5,10):
        deadline=deadlines[(case['case_id'],b)]
        success=first is not None and first<deadline
        r['before%dm'%b]=bool(success);r['strict_before%dm'%b]=bool(success and not pre)
        r['deadline%dm_ns'%b]=deadline
    if event_source is not None:
        if np.shape(event_source)!=np.shape(t):raise ValueError('Event path clock differs')
        code=int(event_source[post[0]]) if len(post) else 0;r['first_emitting_path']={0:None,1:'SHORT',2:'LONG',3:'BOTH'}[code]
    return r

def summarize(rows,normal_alarms,normal_hours):
    out=[]
    for role in dict.fromkeys(r['role'] for r in rows):
        for cohort in ('ALL','weak','fast'):
            rr=[r for r in rows if r['role']==role and member(r,cohort)]
            if not rr:continue
            n=len(rr);det=[r['full_followup_delay_s'] for r in rr if r['detected_180s']]
            r=dict(role=role,cohort=cohort,cases=n,onset_groups=len(set(x['onset_group_id'] for x in rr)),
                detected_180s=sum(x['detected_180s'] for x in rr),
                capped_mean_delay_180s=float(np.mean([x['capped_delay_180s'] for x in rr])),
                detected_only_median_delay_s=float(np.median(det)) if det else None,
                normal_alarms=normal_alarms[role],normal_hours=normal_hours[role],FA_per_hour=normal_alarms[role]/normal_hours[role])
            for b in (5,10):
                key='before%dm'%b;r[key]=sum(x[key] for x in rr);r[key+'_pct']=100.*r[key]/n
                r['strict_'+key]=sum(x['strict_'+key] for x in rr)
            out.append(r)
    return out

def auroc(positive,negative):
    p=np.asarray(positive,float);n=np.asarray(negative,float)
    if not len(p) or not len(n):return None
    # Exact pairwise tie-aware ranking; no package-dependent rank convention.
    return float(np.mean((p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:])))

def classification(t,scores,alarm,cases,ids,start,end,role,score_kind):
    normal=[];normal_dec=[];excluded=0
    for a in range(int(start),int(end),180000000000):
        m=(t>=a)&(t<min(a+180000000000,int(end)+1))
        v=scores[0,m];v=v[np.isfinite(v)]
        if not len(v):excluded+=1
        normal.append(float(v.max()) if len(v) else None);normal_dec.append(bool(alarm[0,m].any()))
    out=[]
    lookup={v:i for i,v in enumerate(ids.tolist())}
    for cohort in ('ALL','weak','fast'):
        pp=[];tp=0;missing=0;total=0
        for c in cases:
            if not member(c,cohort):continue
            total+=1;i=lookup[c['case_id']];on=int(c['protocol_onset_ns']);m=(t>on)&(t<=on+180000000000)
            v=scores[i,m];v=v[np.isfinite(v)]
            if len(v):pp.append(float(v.max()))
            else:missing+=1
            tp+=bool(alarm[i,m].any())
        fp=sum(normal_dec);fn=total-tp
        f1=2.*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        out.append(dict(role=role,cohort=cohort,score_kind=score_kind,episode_AUROC=auroc(pp,normal) if not missing and not excluded else None,F1=f1,
          TP=tp,FP=fp,FN=fn,positive_episodes=total,finite_positive_scores=len(pp),missing_positive_scores=missing,
          normal_episodes=len(normal),missing_normal_scores=excluded,normal_block_s=180,
          final_partial_normal_block_included=True,independent_episodes=False))
    return out
