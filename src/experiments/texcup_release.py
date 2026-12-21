"""Re-execute frozen policies from verified learned outputs; preserve all repeats."""
import copy
import json
import numpy as np
from src.config import read_config
from src.data.texcup import read_csv,write_csv
from src.data.attack_profiles import distance
from src.experiments.release_support import load_npz,save_npz,require
from src.experiments.selection import composite,run_rule
from src.experiments import policies
from src.experiments.records import append_csv
from src.evaluation.release_metrics import evaluate,curves

JOBS={'PROTECTED_MLP':'PROTECTED','ORDINARY_MLP':'ORDINARY','CONTEXT_FIXED_MLP':'CONTEXT_FIXED',
      'PROTECTED_CFC':'PROTECTED','ORDINARY_CFC':'ORDINARY','PROTECTED_GRU':'PROTECTED'}


def input_for(data,representation):
    prefix=representation+'__'
    return {k[len(prefix):]:v for k,v in data.items() if k.startswith(prefix) and k!=prefix+'motion_bin'}


def old_cases(rows,role):
    cc=[r for r in rows if r['repetition']=='REPETITION_1' and r['method']=='PME_GSD_MLP' and r['role']==role]
    result=[];deadlines={}
    for r in cc:
        v={k:r[k] for k in ['case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns','onset_motion_proxy']}
        v['protocol_onset_ns']=int(v['protocol_onset_ns']);v['nominal_plateau_rate_mps']=float(v['nominal_plateau_rate_mps']);result.append(v)
        for budget in (5,10):deadlines[(v['case_id'],budget)]=int(r['deadline%dm_ns'%budget])
    require(len(result)==384 and len({x['case_id'] for x in result})==384,'Verified TEX-CUP case catalog incomplete')
    return result,deadlines


def normalize_case(r,recipe):
    x=dict(r)
    for k in ['protocol_onset_ns','deadline5m_ns','deadline10m_ns']:x[k]=int(x[k])
    for k in ['before5m','before10m','strict_before5m','strict_before10m','detected_180s','pre_onset_alarm']:x[k]=str(x[k]).lower()=='true'
    delay=x['full_followup_delay_s'];x['full_followup_delay_s']=None if delay=='' else float(delay)
    x['nominal_plateau_rate_mps']=float(x['nominal_plateau_rate_mps']);x['capped_delay_180s']=float(x['capped_delay_180s'])
    d=x['full_followup_delay_s'];x['added_displacement_at_alarm_m']=None if d is None else float(distance(d,x['family'],x['nominal_plateau_rate_mps'],recipe))
    return x


def run_texcup(root,out,parent,config,log):
    recipe=read_config(root/'configs/attacks/existing_v1.yaml')['protocol']
    calibration=json.loads((parent/'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json').read_text())
    require(not calibration['held_results_used'],'Learning calibration used held outcomes')
    original_cases=read_csv(parent/'results/CASE_METRICS.csv')
    expected=read_csv(parent/'results/ROLE_COHORT_METRICS.csv');expected={(r['repetition'],r['method'],r['role'],r['cohort']):r for r in expected}
    common=json.loads((parent/'calibration/COMMON_FIT_SELECTION.json').read_text())['selected']
    regression=[];all_rows=[];summaries=[]
    for file in sorted((parent/'policy_inputs').glob('*.npz')):
        data=load_npz(file);rid=file.stem;role=next(r['role'] for r in original_cases if r['role_id']==rid)
        cases,deadlines=old_cases(original_cases,role);bounds=(int(data['short_time_ns'][0]),int(data['short_time_ns'][-1]))
        all_inputs={rep:input_for(data,rep) for rep in ('PROTECTED','ORDINARY','CONTEXT_FIXED')}
        for repetition in ('REPETITION_1','REPETITION_2','REPETITION_3'):
            scores=load_npz(parent/'predictions'/repetition/file.name)
            fit_selection=json.loads((parent/'calibration'/(repetition+'_FIT_SELECTION.json')).read_text())
            cp,_=composite(data['short_time_ns'],scores['PHYSICAL_MLP'],data['long_time_ns'],scores['PROTECTED_MLP'],fit_selection['transform'])
            cals=calibration['repetitions'][repetition]['GSD_calibration']
            for spec in calibration['specifications']:
                lp,sp=spec['long'],spec['short'];rep=JOBS[lp];inp=all_inputs[rep];bins=data[rep+'__motion_bin']
                if spec['policy']=='STATISTICAL':
                    rr=run_rule(all_inputs['PROTECTED'] if spec['input']=='COMMON_PME' else cp,
                        common[spec['kind']] if spec['input']=='COMMON_PME' else fit_selection['selected'][spec['kind']])
                else:rr=policies.run(inp,bins,data['short_time_ns'],scores[lp],scores[sp],cals[lp+'__'+sp],spec['policy'])
                rows,metrics,cls=evaluate(out,'TEX_CUP',spec['name'],spec['group'],repetition,rr,data['stream_ids'],cases,deadlines,recipe,exposure_bounds=bounds)
                all_rows+=rows;summaries+=metrics
                for m in metrics:
                    want=expected[(repetition,spec['name'],role,m['cohort'])]
                    fields=('before5m','before10m','normal_alarms','detected_180s','strict_before5m','strict_before10m')
                    require(all(m[k]==int(want[k]) for k in fields),'Learning-policy replay differs: '+str((repetition,spec['name'],role,m['cohort'])))
                    regression.append(dict(repetition=repetition,method=spec['name'],role=role,cohort=m['cohort'],matched=True))
                if spec['name'] in ('PME_GSD_MLP','COMMON_PME_CUSUM','COMMON_PME_EWMA','STANDALONE_MLP_LONG','STANDALONE_CFC_LONG','STANDALONE_GRU_LONG'):
                    append_csv(out/'results/DETECTION_CURVES.csv',[dict(dataset='TEX_CUP',method=spec['name'],repetition=repetition,role=role,**x) for x in curves(rows,recipe)])
                save_npz(out/'inference/full/TEX_CUP'/repetition/spec['name']/file.name,dict(stream_ids=data['stream_ids'],**rr))
            # The declared guard range is re-executed with full reset/waiting state.
            cal=cals['PROTECTED_MLP__PHYSICAL_MLP']
            for mult in config['GSD_long_guard_multipliers']:
                changed=copy.deepcopy(cal)
                for key in ('global_guard','moving_guard'):changed['default'][key]*=mult
                rr=policies.run(all_inputs['PROTECTED'],data['PROTECTED__motion_bin'],data['short_time_ns'],scores['PROTECTED_MLP'],scores['PHYSICAL_MLP'],changed)
                _,mm,_=evaluate(out,'TEX_CUP','GSD_GUARD_X_%g'%mult,'REGISTERED_OPERATING_POINT',repetition,rr,data['stream_ids'],cases,deadlines,recipe,save=False,exposure_bounds=bounds)
                append_csv(out/'results/OPERATING_POINTS.csv',[dict(operating_parameter='LONG_GUARD_MULTIPLIER',operating_value=mult,**x) for x in mm])
            log('TEX-CUP policy replay %s %s: 31 methods verified against accepted results.',role,repetition)
    write_csv(out/'audit/TEX_CUP_POLICY_REGRESSION.csv',regression)
    require(len(regression)==837,'TEX-CUP method/cohort coverage incomplete')
    # The selected historical checkpoint is preserved as its own identified run.
    selected=[];proxy={r['case_id']:r['onset_motion_proxy'] for r in original_cases if r['repetition']=='REPETITION_1' and r['method']=='PME_GSD_MLP'}
    for r in read_csv(parent/'results/frozen_reference/CASE_METRICS.csv'):
        x=normalize_case(r,recipe);x['onset_motion_proxy']=proxy[x['case_id']]
        selected.append(dict(dataset='TEX_CUP',repetition='SELECTED_17_29_43',method='PME_GSD_SELECTED',comparison_group='PROPOSED_SELECTED',**x))
    append_csv(out/'results/SELECTED_CHECKPOINT_CASE_METRICS.csv',selected)
    selected_summary=[dict(dataset='TEX_CUP',repetition='SELECTED_17_29_43',method='PME_GSD_SELECTED',comparison_group='PROPOSED_SELECTED',execution='REUSED_HASH_VERIFIED_FROZEN_REPRODUCTION',**r) for r in read_csv(parent/'results/frozen_reference/ROLE_COHORT_METRICS.csv')]
    write_csv(out/'results/SELECTED_CHECKPOINT_ROLE_METRICS.csv',selected_summary)
    write_csv(out/'results/SELECTED_CHECKPOINT_EPISODE_CLASSIFICATION.csv',read_csv(parent/'results/frozen_reference/EPISODE_CLASSIFICATION.csv'))
    from src.evaluation.conditions import condition_rows
    for role in sorted({x['role'] for x in selected}):
        rr=[x for x in selected if x['role']==role]
        append_csv(out/'results/BY_CONDITION.csv',[dict(dataset='TEX_CUP',repetition='SELECTED_17_29_43',method='PME_GSD_SELECTED',comparison_group='PROPOSED_SELECTED',role=role,**x) for x in condition_rows(rr)])
        append_csv(out/'results/DETECTION_CURVES.csv',[dict(dataset='TEX_CUP',method='PME_GSD_SELECTED',repetition='SELECTED_17_29_43',role=role,**x) for x in curves(rr,recipe)])
    return dict(rows=all_rows,summary=summaries,selected_rows=selected,selected_summary=selected_summary,regression_checks=len(regression))
