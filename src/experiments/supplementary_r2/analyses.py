"""Recalculate results from indexed r=2 records; never select favourable rows."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
from .common import *

def pick(source,*names):
    for name in names:
        if name in source.entries:return name
    raise ValueError('Required source artifact absent: '+str(names))
def mechanism_source(root,explicit=None):return locate(root,'TEX-CUP_MECHANISM_VALIDATION_R2_*',explicit)
def ablation(source):
    summary=source.csv(pick(source,'results/UPDATED_ABLATION.csv','csv/UPDATED_ABLATION.csv'))
    cases=source.csv(pick(source,'results/UPDATED_ABLATION_CASE_METRICS.csv','csv/UPDATED_ABLATION_CASE_METRICS.csv'))
    require(len(summary)==12 and len(cases)==4608,'Complete six-configuration ablation grid required')
    for r in summary:verify_cases([x for x in cases if x['role']==r['role'] and x['method']==r['method']],r)
    reference([r for r in summary if r['method']=='PME_GSD_FULL'])
    return cases,summary

def paired(run,source):
    run.add('mechanism',source);cases,summary=ablation(source)
    path=pick(source,'results/CASE_PAIRED_MECHANISM.csv','csv/PAIRED_SCALE_CASES.csv')
    raw=source.csv(path);require(len(raw)==768,'Every evaluated attack must have a paired record, including unavailable pairs')
    require({(r['role'],r['case_id']) for r in raw}=={(r['role'],r['case_id']) for r in cases if r['method']=='PME_GSD_FULL'},'Paired population differs from evaluated attacks')
    rows=[];unavailable=[]
    for role in ROLES:
        rr=[r for r in raw if r['role']==role];valid=[r for r in rr if int(r['valid_paired_windows'])>0]
        unavailable.extend(dict(role=role,case_id=r['case_id'],reason='No valid jointly supported pre-5-m window') for r in rr if int(r['valid_paired_windows'])==0)
        result=dict(role=role,evaluated_attacks=len(rr),valid_paired_attacks=len(valid),unavailable_paired_attacks=len(rr)-len(valid),paired_windows=sum(int(r['valid_paired_windows']) for r in valid))
        for field,target in [('ordinary_raw_change','ordinary_raw_change'),('protected_raw_change','protected_raw_change'),('protected_floor_fraction','protected_floor_fraction_per_attack')]:
            values=np.asarray([float(r[field]) for r in valid]);require(np.isfinite(values).all(),'Nonfinite valid paired statistic')
            if field.endswith('fraction'):require(np.all((values>=0)&(values<=1)),'Invalid floor frequency')
            q=np.quantile(values,[.25,.5,.75]) if len(values) else [None,None,None]
            result.update({target+'_'+k:float(v) if v is not None else None for k,v in zip(('q25','median','q75'),q)})
        rows.append(result)
    write_csv(run.out/'results/PAIRED_SCALE_SUMMARY.csv',rows);write_csv(run.out/'results/PAIRED_SCALE_CASES.csv',raw)
    write_csv(run.out/'results/PAIRED_MEASUREMENTS_UNAVAILABLE.csv',unavailable,fields=['role','case_id','reason'])
    write_csv(run.out/'results/UPDATED_ABLATION.csv',summary);write_csv(run.out/'results/UPDATED_ABLATION_CASE_METRICS.csv',cases)
    printable=[]
    for r in rows:
        strings=[]
        for f in ('ordinary_raw_change','protected_raw_change','protected_floor_fraction_per_attack'):
            x=[r[f+'_'+k] for k in ('median','q25','q75')]
            strings.append(('%.6g [%.6g, %.6g]'%tuple(x)) if x[0] is not None and 'fraction' not in f else
                           ('%.2f%% [%.2f%%, %.2f%%]'%tuple(100*v for v in x)) if x[0] is not None else 'Unavailable')
        printable.append([r['role']]+strings+[str(r['valid_paired_attacks'])+'/384',r['unavailable_paired_attacks']])
        run.log.info('PAIRED %s | ordinary %s | protected %s | floor %s | valid %s/384 | unavailable %s',r['role'],*strings,r['valid_paired_attacks'],r['unavailable_paired_attacks'])
    table(run.out,'PAIRED_SCALE_SUMMARY','Paired raw-scale changes and protected-floor activity.',
          ['Partition','Ordinary raw change [Q1,Q3]','Protected raw change [Q1,Q3]','Floor active [Q1,Q3]','Valid / total','Unavailable'],printable)
    run.checks.update(all_768_attacks_retained=True,reference_r2_passed=True,change='Within-attack median attacked-minus-clean raw scale; then equal-attack median and quartiles',
                      floor_frequency='Within-attack fraction then equal-attack median and quartiles',intervals_are_quartiles_not_confidence_intervals=True)

def factorial(run,source):
    run.add('readout_factorial',source)
    summary=source.csv('tables/TEXCUP_READOUT_R2_FULL_FACTORIAL.csv');cases=source.csv('results/CASE_METRICS.csv')
    require(len(summary)==16 and len(cases)==6144,'Incomplete 2x2x2 by two-partition factorial')
    for r in summary:verify_cases([x for x in cases if x['role']==r['role'] and x['method']==r['method']],r)
    reference([r for r in summary if r['method']=='MLP__PROTECTED__GSD'])
    for role in ROLES:
        rr=[r for r in summary if r['role']==role]
        require(len({r['method'] for r in rr})==8,'Duplicate factorial cells')
        table(run.out,'FULL_FACTORIAL_'+role,'Complete neural-readout factorial: '+role+'.',
              ['Readout','Scale','Decision']+HEADERS,[[r['readout'],r['scale'],r['decision']]+metrics(r) for r in rr])
        for r in rr:run.log.info('%s | %s | %s',role,r['method'],' / '.join(metrics(r)))
    write_csv(run.out/'results/FULL_FACTORIAL_R2.csv',summary);write_csv(run.out/'results/CASE_METRICS.csv',cases)
    run.copy(source,'calibration/FROZEN_BEFORE_EVALUATION.json','calibration/FROZEN_BEFORE_EVALUATION.json')
    run.checks.update(reference_r2_passed=True,checked_case_records=len(cases),complete_cells=16)

def cost(run,source):
    run.add('decision_cost',source)
    allrows=source.csv('results/ALL_EVALUATED_POINTS.csv');selected=source.csv('results/SELECTED_OPERATING_POINTS.csv')
    defaults=source.csv('results/UNCHANGED_DEFAULT_POINTS.csv');require(len(selected)==32,'All four budgets/rules/partitions are required')
    reference([r for r in defaults if r['rule']=='CORROBORATED'])
    lookup={(r['role'],r['rule'],r['setting_id']):r for r in allrows};require(len(lookup)==len(allrows),'Duplicate operating points')
    total=0
    for r in allrows:
        path='case_metrics/'+r['role']+'/'+r['rule']+'__'+r['setting_id']+'.csv';cc=source.csv(path);verify_cases(cc,r)
        run.copy(source,path);total+=len(cc)
    for r in selected:require(all(r[k]==lookup[(r['role'],r['rule'],r['setting_id'])][k] for k in lookup[(r['role'],r['rule'],r['setting_id'])]),'Selected metrics differ from all evaluated points')
    for rule in ('GLOBAL','CONTEXT_ONLY','CORROBORATED','DIRECT'):
        for budget in ('0','1','2','4'):
            rr=[r for r in selected if r['rule']==rule and r['budget_development_normal_alarms']==budget]
            require(len(rr)==2 and rr[0]['setting_id']==rr[1]['setting_id'] and rr[0]['multiplier']==rr[1]['multiplier'],'Cross-day threshold changed')
    frozen=source.json('audit/GRID_AND_SELECTION_RULES_FROZEN.json')
    require(frozen['parameters']==PARAMS and frozen['selection']['cross_day_retuning'] is False,'Frozen threshold protocol differs')
    development=[r for r in allrows if r['role']==ROLES[0]]
    positive=sorted({int(r['normal_alarms']) for r in development if int(r['normal_alarms'])>0})
    require([0]+positive[:3]==[0,1,2,4],'The registered attainable development budgets changed')
    for rule in ('GLOBAL','CONTEXT_ONLY','CORROBORATED','DIRECT'):
        evaluated=[r for r in development if r['rule']==rule]
        require(sorted(float(r['multiplier']) for r in evaluated)==sorted(frozen['grid']),'Development threshold grid is incomplete')
        for budget in (0,1,2,4):
            feasible=[r for r in evaluated if int(r['normal_alarms'])<=budget]
            require(bool(feasible),'Registered development budget is infeasible')
            chosen=min(feasible,key=lambda r:(-int(r['before5m']),float(r['capped_mean_delay_180s']),int(r['normal_alarms']),abs(np.log(float(r['multiplier']))),-float(r['multiplier']),r['setting_id']))
            reported=next(r for r in selected if r['role']==ROLES[0] and r['rule']==rule and int(r['budget_development_normal_alarms'])==budget)
            require(reported['setting_id']==chosen['setting_id'],'Operating point violates registered development selection')
    names=dict(GLOBAL='Global guard',CONTEXT_ONLY='Motion context only',CORROBORATED='Corroborated GSD',DIRECT='Direct decisions')
    for role in ROLES:
        rows=[]
        for rule in names:
            grouped={}
            for r in selected:
                if r['role']==role and r['rule']==rule:grouped.setdefault(r['setting_id'],[]).append(r)
            for rr in sorted(grouped.values(),key=lambda rr:min(int(r['budget_development_normal_alarms']) for r in rr)):
                r=rr[0];budget=', '.join(str(v) for v in sorted(int(x['budget_development_normal_alarms']) for x in rr))
                rows.append([budget,names[rule],'%.6g'%float(r['multiplier'])]+metrics(r))
        ref=next(r for r in defaults if r['role']==role and r['rule']=='CORROBORATED');rows.append(['Default','Proposed','1.00']+metrics(ref))
        table(run.out,'OPERATING_POINTS_'+role,'Complete development-selected operating points: '+role+'.',['Dev. NA budget','Rule','Multiplier']+HEADERS,rows)
    for name in ('ALL_EVALUATED_POINTS.csv','SELECTED_OPERATING_POINTS.csv','UNCHANGED_DEFAULT_POINTS.csv','DEVELOPMENT_SELECTION.csv'):
        run.copy(source,'results/'+name)
    for name in ('GRID_AND_SELECTION_RULES_FROZEN.json','DEVELOPMENT_SELECTED_POINTS_FROZEN.json'):
        run.copy(source,'audit/'+name)
    # Reuse the exact matrix renderer already distributed; only input type conversion.
    converted=[]
    for raw in selected:
        r=dict(raw)
        for k in ('budget_development_normal_alarms','before5m','before10m','detected_180s','normal_alarms','cases'):r[k]=int(r[k])
        for k in ('multiplier','FA_per_hour','normal_hours','capped_mean_delay_180s'):r[k]=float(r[k])
        converted.append(r)
    refs={role:dict(next(r for r in defaults if r['role']==role and r['rule']=='CORROBORATED')) for role in ROLES}
    for r in refs.values():r['before5m']=int(r['before5m']);r['FA_per_hour']=float(r['FA_per_hour'])
    from src.experiments.gsd_cost_matrix import matrix_view
    matrix_view(converted,refs,[0,1,2,4],run.out/'figures')
    run.checks.update(reference_r2_passed=True,selected_rows=len(selected),checked_case_records=total,
                      matched_cost_not_assumed_from_budget=True,no_cross_day_retuning=True,development_selection_recomputed=True)
    run.log.info('All %d selected rows and %d attack cases verified; matrix: %s',len(selected),total,run.out/'figures/GSD_COST_BUDGET_MATRIX_V2.pdf')

CONTROLS=[('PME_ORDINARY_SCALE','Ordinary scale'),('FLOOR_ONLY','Floor-only scale'),('LONG_ONLY','Long only'),
          ('SHORT_ONLY','Short only'),('DIRECT_READOUT_DECISIONS','Direct decisions'),('GLOBAL','Global guard'),('CONTEXT_ONLY','Context-only guard')]
def intervals(run,mechanism,decision):
    run.add('mechanism',mechanism);run.add('decision_cost',decision);cases,summary=ablation(mechanism)
    default=decision.csv('results/UNCHANGED_DEFAULT_POINTS.csv')
    reference([r for r in default if r['rule']=='CORROBORATED'])
    resource=Path(__file__).parent/'resources/ONSET_GROUP_RESAMPLES.npz';identity=js(resource.with_suffix('.json'))
    require(sha(resource)==identity['sha256'],'Registered bootstrap draws changed')
    with np.load(resource,allow_pickle=False) as d:draws={k:d[k] for k in d.files}
    result=[];paired=[]
    for role in ROLES:
        left=sorted([r for r in cases if r['role']==role and r['method']=='PME_GSD_FULL'],key=lambda r:r['case_id'])
        for control,label in CONTROLS:
            if control in ('GLOBAL','CONTEXT_ONLY'):
                s=next(r for r in default if r['role']==role and r['rule']==control and float(r['multiplier'])==1.)
                right=decision.csv('case_metrics/'+role+'/'+control+'__'+s['setting_id']+'.csv')
            else:
                s=next(r for r in summary if r['role']==role and r['method']==control);right=[r for r in cases if r['role']==role and r['method']==control]
            verify_cases(right,s);right=sorted(right,key=lambda r:r['case_id'])
            require([r['case_id'] for r in left]==[r['case_id'] for r in right],'Paired attack identities differ')
            groups=sorted({r['onset_group_id'] for r in left});require(draws[role].shape==(10000,8),'Invalid bootstrap draws')
            values=[]
            for x,y in zip(left,right):
                require(all(x[k]==y[k] for k in ('role','onset_group_id','protocol_onset_ns','deadline5m_ns','deadline10m_ns')),'Paired group/deadline differs')
                paired.append(dict(role=role,control=control,case_id=x['case_id'],onset_group_id=x['onset_group_id'],
                    before5m_delta=int(boolean(x['before5m']))-int(boolean(y['before5m'])),
                    before10m_delta=int(boolean(x['before10m']))-int(boolean(y['before10m']))))
            for metric in ('before5m','before10m'):
                v=np.asarray([sum(int(boolean(x[metric]))-int(boolean(y[metric])) for x,y in zip(left,right) if x['onset_group_id']==g) for g in groups])
                lo,hi=np.quantile(v[draws[role]].sum(1),[.025,.975]);estimate=int(v.sum())
                result.append(dict(role=role,control=control,label=label,metric=metric,estimate=estimate,lower95=float(lo),upper95=float(hi),
                    delta_normal_alarms=-int(s['normal_alarms']),attacks=384,onset_groups=8,bootstrap_replicates=10000,confirmation_count=2))
                run.log.info('%s | %s | %s: %+d [%g, %g]; normal-alarm difference %+d',role,label,metric,estimate,lo,hi,-int(s['normal_alarms']))
    write_csv(run.out/'results/PAIRED_COMPONENT_INTERVALS_R2.csv',result);write_csv(run.out/'results/PAIRED_CASE_DIFFERENCES.csv',paired)
    atomic(run.out/'audit/ONSET_GROUP_RESAMPLES.npz',resource.read_bytes());json_out(run.out/'audit/RESAMPLING_DESIGN.json',identity)
    for role in ROLES:
        rows=[]
        for control,label in CONTROLS:
            rr=[r for r in result if r['role']==role and r['control']==control]
            rows.append([label]+['%+d [%g, %g]'%(r['estimate'],r['lower95'],r['upper95']) for r in rr]+['%+d'%rr[0]['delta_normal_alarms']])
        table(run.out,'INTERVALS_'+role,'Conditional paired component effects: '+role+'.',['Control','Delta before 5 m [95% interval]','Delta before 10 m [95% interval]','Delta normal alarms'],rows)
    from .plots import draw_intervals
    draw_intervals(result,run.out)
    run.checks.update(reference_r2_passed=True,paired_contrasts=28,attacks_per_partition=384,bootstrap_draws=10000,onset_groups_per_partition=8,
                      variant_wise_independence_assumed=False,normal_alarm_differences_bootstrapped=False,all_seven_controls_retained=True)
