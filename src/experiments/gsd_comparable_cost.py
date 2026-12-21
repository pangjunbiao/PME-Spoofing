"""Development-selected threshold operating points; finalized r=2 unchanged."""
import copy
import csv
import hashlib
import io as stdio
import json
import logging
import platform
import sys
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from src.experiments import mechanism_validation_io as io
from src.experiments import gsd_cost_policies as engine
from src.experiments.texcup_release import input_for
from src.experiments.texcup_ablations import rebase_inputs
from src.experiments.gsd_controls import operating_grid, save_decisions
from src.evaluation.metrics import case_metrics, summarize
from src.detection import gsd
from src.experiments.supplementary_r2.layout import candidate_runs

NAME = 'TEX-CUP_GSD_COMPARABLE_COST_R2'
PARAMS = dict(tau_s=30., kappa=.25, eta=.5, persistence_rows=2)
ROLES = io.ROLES
RID = {'DEVELOPMENT_FIT':'day_2019_05_09__DEVELOPMENT_FIT',
       ROLES[0]:'day_2019_05_09__DEVELOPMENT_VALIDATION',
       ROLES[1]:'day_2019_05_12__INSPECTED_CROSS_DAY_CHECK'}
EXPECTED = {ROLES[0]:(158,266,345,0,58.91949183377604), ROLES[1]:(175,236,321,0,69.31684768595834)}
LABELS = dict(GLOBAL='Global guard', CONTEXT_ONLY='Motion context only',
              CORROBORATED='Proposed corroborated guard', DIRECT='Direct decisions')
SELECTION = dict(objective='Maximize before5m subject to development normal-alarm count ceiling',
                 tie_breakers=['Lower all-attack capped mean delay','Fewer normal alarms','Multiplier closest to 1 in log scale','Larger multiplier','Setting ID'],
                 budgets='Zero plus the three smallest distinct positive attainable development alarm counts pooled across all four declared grids',
                 additional_budgets=3, cross_day_retuning=False,
                 figure_rule='Two-panel matrix: development alarm-budget columns; before5m count and actual FA/h in every cell; original default separate',
                 default_included_as_reference=True)


def utc():return datetime.now(timezone.utc).isoformat()
def sha_bytes(value):return hashlib.sha256(value).hexdigest()
def signature(value):return sha_bytes(json.dumps(value,sort_keys=True,separators=(',',':')).encode())


def unpack(data):
    shape = tuple(int(x) for x in data['shape'])
    out = dict(time_ns=data['time_ns'])
    for key in ('alarm','available'):
        out[key] = np.unpackbits(data[key+'_bits'],axis=1,count=shape[1],bitorder='little').astype(bool)
    io.require(out['alarm'].shape == shape and len(out['time_ns']) == shape[1], 'Packed stream dimensions differ')
    return out


def prepare(L,A,role,model):
    data = L.arrays('policy_inputs/'+RID[role]+'.npz')
    raw = A.arrays('readouts/'+role+'.npz')
    for a,b in [('stream_ids','stream_ids'),('short_time_ns','short_time_ns'),('long_time_ns','long_time_ns')]:
        io.require(np.array_equal(data[a],raw[b]),'Readout/feature clock or stream identity differs')
    transform = L.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')['normal_transforms']['PROTECTED']
    inp = rebase_inputs(input_for(data,'PROTECTED'),data['PROTECTED__motion_bin'],transform,model['normal_transform'])
    prep = dict(inputs=inp,bins=data['PROTECTED__motion_bin'],ids=data['stream_ids'],
                short_time=data['short_time_ns'],long_readout=raw['MLP__PROTECTED'],short_readout=raw['MLP__SHORT'])
    io.require(len(prep['ids'])==385 and str(prep['ids'][0])==RID[role], 'Incomplete normal/attack streams')
    if role == 'DEVELOPMENT_FIT':
        prep['inputs'] = {k:v.copy() if k=='time_ns' else v[:1].copy() for k,v in inp.items()}
        for key in ('bins','long_readout','short_readout'):prep[key] = prep[key][:1].copy()
        prep['ids'] = prep['ids'][:1].copy()
    return prep


def catalog(B,role):
    original = [r for r in B.csv('results/CASE_METRICS.csv') if r['role']==role and r['method']=='PME_GSD_FULL']
    io.require(len(original)==384 and len({r['case_id'] for r in original})==384,'Case catalog incomplete')
    fields = ('case_id','role_id','role','onset_group_id','family','nominal_plateau_rate_mps','direction','protocol_onset_ns')
    cases = [{k:r[k] for k in fields} for r in original]
    deadlines = {}
    for c,r in zip(cases,original):
        c['protocol_onset_ns'] = int(c['protocol_onset_ns']);c['nominal_plateau_rate_mps'] = float(c['nominal_plateau_rate_mps'])
        for b in (5,10):deadlines[(c['case_id'],b)] = int(r['deadline%dm_ns'%b])
    return cases,deadlines


def evaluate(trace,prep,cases,deadlines,rule,point,multiplier):
    t = trace['time_ns'];ids = {str(v):i for i,v in enumerate(prep['ids'])};records=[]
    for c in cases:
        i = ids[c['case_id']];prefix=t<=int(c['protocol_onset_ns'])
        for key in ('alarm','available'):
            io.require(np.array_equal(trace[key][i,prefix],trace[key][0,prefix]),'Pre-onset prefix differs from normal control')
        io.require(np.all(np.diff(t[trace['alarm'][i]])>=60_000_000_000),'Shared 60s report suppression violated')
        row = case_metrics(t,trace['alarm'][i],trace['available'][i],c,deadlines)
        records.append(dict(rule=rule,setting_id=point,multiplier=float(multiplier),**row))
    role=cases[0]['role'];hours=(int(prep['short_time'][-1])-int(prep['short_time'][0]))/3.6e12
    count=int(trace['alarm'][0].sum())
    result = next(r for r in summarize(records,{role:count},{role:hours}) if r['cohort']=='ALL')
    result.update(rule=rule,setting_id=point,multiplier=float(multiplier))
    return records,result


def require_same(trace,old,ids):
    io.require(np.array_equal(ids,old['stream_ids']),'Reference stream IDs differ')
    unpacked=unpack(old)
    io.require(np.array_equal(trace['time_ns'],unpacked['time_ns']),'Reference time axis differs')
    for key in ('alarm','available'):io.require(np.array_equal(trace[key],unpacked[key]),'Reference '+key+' differs')


def select_points(rows,grid):
    io.require(bool(rows) and all(r['role']==ROLES[0] for r in rows),'Selection accepts development results only')
    positive=sorted({int(r['normal_alarms']) for r in rows if int(r['normal_alarms'])>0})
    budgets=[0]+positive[:SELECTION['additional_budgets']];selected=[]
    for budget in budgets:
        for rule in engine.RULES:
            feasible=[r for r in rows if r['rule']==rule and int(r['normal_alarms'])<=budget]
            if not feasible:
                selected.append(dict(rule=rule,budget_normal_alarms=budget,feasible=False))
                continue
            chosen=min(feasible,key=lambda r:(-int(r['before5m']),float(r['capped_mean_delay_180s']),int(r['normal_alarms']),abs(np.log(float(r['multiplier']))),-float(r['multiplier']),r['setting_id']))
            selected.append(dict(rule=rule,budget_normal_alarms=budget,feasible=True,
                                 setting_id=chosen['setting_id'],multiplier=chosen['multiplier'],
                                 development_normal_alarms=chosen['normal_alarms'],development_FA_per_hour=chosen['FA_per_hour'],
                                 development_before5m=chosen['before5m'],development_delay_s=chosen['capped_mean_delay_180s']))
    return budgets,selected


def source_identity(root,L,A,B,role,model,grid,prepared):
    # Identity contains no outcome-dependent threshold choice or cross-day metric.
    digest=hashlib.sha256()
    arrays=dict(prepared['inputs'])
    arrays.update(bins=prepared['bins'],stream_ids=prepared['ids'],short_time_ns=prepared['short_time'],
                  long_readout=prepared['long_readout'],short_readout=prepared['short_readout'])
    for key in sorted(arrays):
        value=np.ascontiguousarray(arrays[key]);digest.update(key.encode());digest.update(value.dtype.str.encode())
        digest.update(str(value.shape).encode());digest.update(value.tobytes())
    return dict(schema='GSD_COST_R2_V1',role=role,model=model,grid=grid,
                exact_operational_arrays_sha256=digest.hexdigest(),
                learning_inputs=io.sha(L.file('policy_inputs/'+RID[role]+'.npz')),
                readout_cache=io.sha(A.file('readouts/'+role+'.npz')),
                sources={p:io.sha(root/p) for p in ('src/experiments/gsd_cost_policies.py','src/detection/gsd.py','src/experiments/gsd_controls.py',
                                                  'src/experiments/texcup_ablations.py','src/experiments/texcup_release.py')})


def replay_or_reuse(root,out,prep,model,role,rule,point,multiplier,identity,log,accepted=None):
    token=signature(dict(identity=identity,rule=rule,multiplier=multiplier))
    relative='decisions/'+role+'/'+rule+'__'+point+'.npz'
    cache_relative='checkpoints/'+role+'/'+rule+'__'+point+'.json'
    reused=None
    # Only checkpoints with exactly matching operational inputs/model/engine qualify.
    for folder in candidate_runs(root,NAME+'_*'):
        if folder==out:continue
        path=folder/cache_relative
        try:
            record=json.loads(path.read_text(encoding='utf-8'));file=folder/relative
            if record['signature']==token and io.sha(file)==record['sha256']:
                data=io.arrays(file);trace=unpack(data)
                io.require(np.array_equal(data['stream_ids'],prep['ids']),'Cached stream identity differs')
                reused=str(folder.name);break
        except (OSError,KeyError,ValueError):continue
    else:trace=None
    if trace is None:
        if accepted is not None:
            trace=unpack(accepted);reused='Verified accepted B/r=2 reference (full stream equality checked first)'
        else:trace=engine.replay(prep,model,rule,multiplier)
    save_decisions(out/relative,trace,prep['ids'])
    io.write_json(out/cache_relative,dict(signature=token,sha256=io.sha(out/relative),reused_from=reused,
                                         complete_continuous_replay=True,default_score_thresholding_used=False))
    log.info('%s | %s | multiplier %.6g | %s',role,rule,multiplier,'verified cache reused' if reused else 'complete continuous replay')
    return trace


def run(root,argv=None,output_parent=None):
    parser=__import__('argparse').ArgumentParser(description='Four fixed decision rules, development-selected thresholds, unchanged r=2 reference; no training.')
    parser.parse_args(argv)
    root=Path(root).resolve();run_id=NAME+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_')+uuid.uuid4().hex[:6]
    out=(Path(output_parent) if output_parent is not None else root/'outputs')/run_id;out.mkdir(parents=True)
    log=logging.getLogger(run_id);log.setLevel(logging.INFO);log.propagate=False
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(str(out/'run_log.txt'),encoding='utf-8')]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));log.addHandler(h)
    status='FAILED_REQUIRES_REVIEW';code=1
    try:
        log.info('GSD comparable observed false-alarm cost: four rules; no training, no method changes.')
        parents={k:io.Parent(root,io.PINS[k],log) for k in ('learning','backbone','B')};L,A,B=(parents[k] for k in ('learning','backbone','B'))
        calibration=B.json('calibration/FROZEN_BEFORE_EVALUATION.json')
        io.require(calibration['parameters']==PARAMS and calibration['normal_FIT_only'],'Finalized calibration/parameters differ')
        model=copy.deepcopy(calibration['models']['PROTECTED']);grid=[float(x) for x in operating_grid()]
        io.require(len(grid)==26 and min(grid)==.125 and max(grid)==8. and 1. in grid,'Previously declared 26-point grid changed')
        registration=dict(parameters=PARAMS,grid=grid,grid_origin='Previously declared operating_grid: [1/8,8], half-power broad grid plus 0.5:0.1:2.0; no cross-day outcomes used',
                          rules=engine.RULES,selection=SELECTION,model=model,created_utc=utc(),
                          short_path_fixed_in_ABC=True,neural_guards_and_support_cutoff_fixed=True,
                          direct_common_threshold_multiplier=True,normal_exposure='Unique original short-clock segment, each counted once',
                          old_results_review='Previous r=3 GSD sweep also changed short thresholds; joint parameter sweep changed non-threshold settings. They do not supply this fixed-r=2, short-fixed A--C sweep. Accepted B defaults and independent operational caches are reused.')
        io.write_json(out/'audit/GRID_AND_SELECTION_RULES_FROZEN.json',registration)
        # FIT is used only for the reference calibration and a diagnostic normal replay.
        fit=prepare(L,A,'DEVELOPMENT_FIT',model);fit_identity=source_identity(root,L,A,B,'DEVELOPMENT_FIT',model,grid,fit);fit_rows=[]
        for rule in engine.RULES:
            for k,m in enumerate(grid):
                point='T%02d'%k;d=replay_or_reuse(root,out,fit,model,'NORMAL_FIT',rule,point,m,fit_identity,log)
                count=int(d['alarm'][0].sum());hours=(int(fit['short_time'][-1])-int(fit['short_time'][0]))/3.6e12
                fit_rows.append(dict(rule=rule,setting_id=point,multiplier=m,normal_alarms=count,normal_hours=hours,FA_per_hour=count/hours))
        io.write_csv(out/'calibration/NORMAL_FIT_GRID.csv',fit_rows);del fit
        all_summary=[];references=[];point_map={};selection_hash=None
        for role in ROLES:
            if role==ROLES[1]:
                io.require(selection_hash==io.sha(out/'audit/DEVELOPMENT_SELECTED_POINTS_FROZEN.json'),'Development selection changed before cross-day replay')
                io.write_json(out/'audit/CROSS_DAY_STARTED_AFTER_SELECTION.json',dict(started_utc=utc(),frozen_selection_sha256=selection_hash,retuning=False))
            prep=prepare(L,A,role,model);cases,deadlines=catalog(B,role)
            canonical=gsd.run(prep['short_time'],prep['inputs']['time_ns'],prep['inputs'],prep['long_readout'],prep['short_readout'],prep['bins'],model,persistence_count=2)
            actual=engine.replay(prep,model,'CORROBORATED',1.)
            old=B.arrays('decisions/'+role+'/PME_GSD_FULL.npz')
            require_same(canonical,old,prep['ids']);require_same(actual,old,prep['ids'])
            direct=engine.replay(prep,model,'DIRECT',1.);direct_old=B.arrays('decisions/'+role+'/DIRECT_READOUT_DECISIONS.npz');require_same(direct,direct_old,prep['ids'])
            _,ref=evaluate(canonical,prep,cases,deadlines,'CORROBORATED','DEFAULT',1.)
            expected=EXPECTED[role]
            io.require(tuple(ref[k] for k in ('before5m','before10m','detected_180s','normal_alarms'))==expected[:4] and abs(ref['capped_mean_delay_180s']-expected[4])<1e-10,'Official r=2 default metrics do not reproduce')
            references.append(ref);log.info('REFERENCE PASSED %s | %s / %s / %s | NA %s | delay %.2f s',role,ref['before5m'],ref['before10m'],ref['detected_180s'],ref['normal_alarms'],ref['capped_mean_delay_180s'])
            identity=source_identity(root,L,A,B,role,model,grid,prep)
            requested={(rule,'T%02d'%k,m) for rule in engine.RULES for k,m in enumerate(grid)} if role==ROLES[0] else {
                (r['rule'],r['setting_id'],r['multiplier']) for r in selected if r['feasible']}
            default_id='T%02d'%grid.index(1.)
            requested|={(rule,default_id,1.) for rule in engine.RULES}
            for rule,point,m in sorted(requested):
                accepted=old if rule=='CORROBORATED' and m==1. else direct_old if rule=='DIRECT' and m==1. else None
                d=replay_or_reuse(root,out,prep,model,role,rule,point,m,identity,log,accepted)
                records,summary=evaluate(d,prep,cases,deadlines,rule,point,m)
                io.write_csv(out/'case_metrics'/role/(rule+'__'+point+'.csv'),records)
                all_summary.append(summary);point_map[(role,rule,point)]=summary
            if role==ROLES[0]:
                budgets,selected=select_points([r for r in all_summary if r['role']==role],grid)
                io.write_json(out/'audit/DEVELOPMENT_SELECTED_POINTS_FROZEN.json',dict(created_utc=utc(),budgets_normal_alarms=budgets,selection=SELECTION,points=selected,grid=grid))
                selection_hash=io.sha(out/'audit/DEVELOPMENT_SELECTED_POINTS_FROZEN.json')
                io.write_csv(out/'results/DEVELOPMENT_SELECTION.csv',selected)
            del prep,canonical,actual,direct
        selected_summary=[]
        for role in ROLES:
            for point in selected:
                if not point['feasible']:continue
                metric=point_map[(role,point['rule'],point['setting_id'])]
                selected_summary.append(dict(budget_development_normal_alarms=point['budget_normal_alarms'],development_selected=True,**metric))
        io.write_csv(out/'results/ALL_EVALUATED_POINTS.csv',all_summary)
        io.write_csv(out/'results/SELECTED_OPERATING_POINTS.csv',selected_summary)
        io.write_csv(out/'results/UNCHANGED_DEFAULT_POINTS.csv',[r for r in all_summary if r['multiplier']==1.])
        io.write_json(out/'audit/REFERENCE_REGRESSIONS.json',dict(status='PASSED',full_histories_checked=2310,reference_metrics=references,direct_default_histories_unchanged=True))
        io.write_json(out/'audit/INPUT_LEDGER.json',{k:p.record() for k,p in parents.items()})
        from src.experiments.gsd_cost_presentation import present
        presentation=present(out,selected_summary,all_summary,budgets,log)
        io.write_json(out/'audit/PRESENTATION_DECISION.json',presentation)
        io.write_json(out/'environment.json',dict(python=sys.version,numpy=np.__version__,platform=platform.platform()))
        io.atomic_bytes(out/'REPORT.md',report_text(selected_summary,all_summary,budgets,presentation).encode('utf-8'))
        status='COMPLETED_REQUIRES_REVIEW';code=0
    except Exception:
        log.exception('Comparable-cost study did not complete; no finalized model changed.')
        io.atomic_bytes(out/'ERROR.txt',traceback.format_exc().encode('utf-8'))
    finally:
        for name in ('tools/supplementary_r2/run.py','src/experiments/gsd_cost_policies.py','src/experiments/gsd_comparable_cost.py','src/experiments/gsd_cost_presentation.py','src/experiments/gsd_cost_matrix.py','src/experiments/gsd_cost_replot.py','src/experiments/mechanism_validation_io.py','src/detection/gsd.py','src/experiments/gsd_controls.py','src/evaluation/metrics.py','tests/test_gsd_comparable_cost.py'):
            if (root/name).is_file():io.atomic_bytes(out/'code_snapshot'/name,(root/name).read_bytes())
        io.write_json(out/'run_manifest.json',dict(run_id=run_id,status=status,exit_code=code,parameters=PARAMS,no_training=True,official_method_changed=False))
        log.info('Run status: %s',status)
        for h in handlers:h.flush()
        review=io.make_review(out)
        for h in handlers:log.removeHandler(h);h.close()
        print('REVIEW ZIP VERIFIED:',review);print('RESULTS FOLDER:',out)
    return code


def report_text(selected,all_rows,budgets,presentation):
    return '''# GSD at comparable observed false-alarm cost

The official r=2 method, readouts, transformations, support cutoff and neural normalization guards remain fixed. Global, context-only and corroborated rules change only the long guard policy. Their short-path rules are identical, including r=2 confirmation; shared suppression may still change the emitted short/long reports. Direct decisions are a separate complete-stage control.

Each alternative uses a complete continuous decision replay including candidate-triggered resets, path waiting and shared 60s report suppression. Thresholding a saved default trajectory is not used. Recorded pre-onset history is retained and the decision engine receives no onset or case label. No monotonicity assumption is used.

The common 26-point grid was previously declared on development data and spans positive multipliers from 1/8 to 8, including 1. For the three GSD rules only H/H_mov are multiplied together. For direct decisions the long and short learned-score thresholds are multiplied together. No calibration is refitted. Normal-FIT replays are recorded separately.

The selection objective maximizes development before-5m detection within a normal-alarm-count budget. The first tie-breaker minimizes capped mean delay, then normal alarms, log-distance from multiplier1, larger multiplier, and setting ID. Budgets are zero and the three smallest positive attainable development counts. All choices are frozen before the new cross-day replays. Cross-day thresholds are transferred unchanged; false-alarm rates are observed, never forced equal. This remains an inspected cross-day check, not a new blind test.

All attacks, including unavailable evidence, misses and late reports, remain in the established denominator of384. Each method counts the unique normal segment once. Delay uses180s for misses/later reports. First alarms must be strictly after onset; displacement deadlines may exceed180s. All evaluated settings, complete alarm/support histories and per-case metrics are retained. Source records and reference regressions are in audit/.

Numerical results appear in tables/SELECTED_OPERATING_POINTS.md and results/SELECTED_OPERATING_POINTS.csv. Before-10m, within180s, normal counts/FA per hour and capped mean delay accompany the before5m result. UNCHANGED_DEFAULT_POINTS.csv retains multiplier1 for all four rules. Ties or improvements over the proposed default are not removed.

Presentation: '''+json.dumps(presentation,ensure_ascii=False)+'''

Interpretation must compare actual false-alarm costs. Equal development budget ceilings do not imply identical development rates or matched cross-day rates. Points describe this finite grid and these two recordings; they do not establish universal optimality or a continuous ROC curve. A/C isolate guard policy with fixed short rules; D assesses the full decision stage.
'''


main=run
