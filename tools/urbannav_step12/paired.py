"""Training-only paired histories and explicitly censored training attacks."""
from pathlib import Path
import json
import numpy as np
from build_attacks import eligible_onsets,select_onsets,inject_positions,deadline_ns


def training_cases(g,raw,bounds,recipe_path,minimum_followup_s=30.):
    recipe=json.loads(Path(recipe_path).read_text());p=recipe['protocol']
    eligible=eligible_onsets(g,raw,dict(minimum_supported_prehistory_s=120.,maximum_gnss_factor_interval_s=2.5),minimum_followup_s)
    eligible=eligible[(eligible.time_ns>=bounds['fit_start_ns']) &
                      (eligible.time_ns<=bounds['fit_end_ns']-int(minimum_followup_s*1e9))].reset_index(drop=True)
    onsets=select_onsets(eligible,8);cases=[];positions=[g['position_EN_m']]
    for onset in onsets.to_dict('records'):
        on=int(onset['time_ns'])
        for family in p['families']:
            for rate in p['plateau_rates_mps']:
                for direction,vector in p['directions_EN'].items():
                    attacked,_,_=inject_positions(g,on,family,rate,vector,p)
                    d5,_=deadline_ns(on,5.,family,rate,p)
                    cases.append(dict(case_id='MEDIUM_PAIRED_%06d'%(len(cases)+1),recording='Medium-Urban-1',
                        onset_group_id='MEDIUM_ONSET_%02d'%onset['onset_group_index'],family=family,
                        nominal_plateau_rate_mps=rate,direction=direction,protocol_onset_ns=on,deadline5m_ns=d5))
                    positions.append(attacked['position_EN_m'])
    if len(cases)!=384:raise ValueError('Training cohort changed')
    return cases,np.stack(positions),onsets


def paired_examples(history,ok,t,cases,bounds):
    normal=np.flatnonzero(ok[0]&(t>=bounds['fit_start_ns'])&(t<=bounds['fit_end_ns']))
    if len(normal)<30:raise ValueError('Insufficient supported normal training histories')
    positive=[];clean=[];weights=[];times=[];case_index=[];eligible=[]
    for i,c in enumerate(cases,1):
        end=min(int(c['deadline5m_ns']),int(c['protocol_onset_ns'])+180000000000,int(bounds['fit_end_ns']))
        m=np.flatnonzero(ok[i]&ok[0]&(t>int(c['protocol_onset_ns']))&(t<end))
        if len(m):eligible.append((i,m))
    if not eligible:raise ValueError('No supported positive/clean training pairs')
    for i,m in eligible:
        positive.append(history[i,m]);clean.append(history[0,m]);times.append(t[m]);case_index.extend([i]*len(m))
        weights.append(np.full(len(m),1./len(eligible)/len(m)))
    result=dict(normal_x=history[0,normal].astype(np.float32),positive_x=np.concatenate(positive).astype(np.float32),
        matched_clean_x=np.concatenate(clean).astype(np.float32),positive_p=np.concatenate(weights),
        positive_time_ns=np.concatenate(times).astype(np.int64),normal_time_ns=t[normal].astype(np.int64),
        case_index=np.array(case_index,np.int64))
    if not all(np.isfinite(result[k]).all() for k in ('normal_x','positive_x','matched_clean_x')):raise ValueError('Nonfinite training histories')
    if not np.isclose(result['positive_p'].sum(),1.):raise ValueError('Invalid case-balanced pair weights')
    if np.any(result['positive_time_ns']>=bounds['fit_end_ns']):raise ValueError('Training pair crosses fitting endpoint')
    return result,dict(normal_rows=len(normal),positive_pairs=len(result['positive_p']),eligible_cases=len(eligible),
        matching='clean and attacked histories at exactly the same output timestamp',
        positive_window='strict before min(5m,180s,fitting_end)',right_censoring=True,
        clean_pair_used_at_runtime=False)
