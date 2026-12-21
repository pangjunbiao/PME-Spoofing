"""Final supplementary activity: audit and analyse accepted frozen evidence."""
import argparse,csv,io,json,logging,math,platform,shutil,sys,traceback,unittest,uuid
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from src.experiments import reliability_io as rio
from src.experiments import reliability_statistics as rs
from src.training.calibrate import load_frozen

NAME='TEX-CUP Repeated-Fit Reliability and Supporting Controls'
EXPECTED={'DEVELOPMENT_VALIDATION':(154,269,345,0),'INSPECTED_CROSS_DAY_CHECK':(169,236,321,0)}
LABELS=dict(DIRECT='Single-window',CUSUM='CUSUM',EWMA='EWMA',SR='Shiryaev-Roberts',MLP='Standalone MLP',CFC='Standalone CfC')
PAYLOAD='632b28de83588a1d24e1f8d5bc93b2c0d13129d15c344c80c6bbaed1800e632e'

class Evidence:
    def __init__(self,parents,catalog,deadlines,hours,out,log):
        self.parents,self.catalog,self.deadlines,self.hours=parents,catalog,deadlines,hours
        self.out,self.log=out,log;self.rows={};self.summaries={};self.input_case_rows=[]
    def ingest(self,source,casefile,summaryfile,keep,identify):
        parent=self.parents[source]
        raw=rio.read_rows(parent,casefile,lambda r:r['role'] in rs.ROLES and keep(r))
        groups=defaultdict(list)
        for r in raw:
            clean=rs.clean_case(r,self.catalog,self.deadlines);aid=identify(r)
            groups[(aid,r['role'])].append(clean)
            self.input_case_rows.append(dict(clean,analysis_id=aid,source_activity=source))
        ss=rio.read_rows(parent,summaryfile,lambda r:r['role'] in rs.ROLES and r['cohort']=='ALL' and keep(r))
        look={(identify(r),r['role']):r for r in ss}
        rs.require(len(look)==len(ss) and set(look)==set(groups),'Source summary identities differ: '+source)
        for key,rows in groups.items():
            rs.group_values(rows)
            value=rs.check_summary(rows,look[key],self.hours[key[1]])
            rs.require(key not in self.rows,'Duplicate analysis method/role')
            self.rows[key]=rows;self.summaries[key]=dict(value,role=key[1],configuration=key[0],source_activity=source)
        self.log('%s: checked %d case records and %d complete method/role summaries.',source,len(raw),len(groups))

def audit_fits(parent,catalog,deadlines,out,log):
    recipe=parent.json('audit/learning_registration.json')
    rs.require(recipe['short_training_backend']=='NUMPY_ORIGINAL_FLOAT64','Short training backend differs')
    rs.require(recipe['training_dtype']=={'LONG':'float32','SHORT':'float64'} and recipe['inference_dtype']=='float64','Precision recipe differs')
    rs.require(recipe['seed_groups']==[[101,103,107],[211,223,227],[307,311,313]],'Declared seed groups differ')
    checks={'MLP_LONG':(4,393,20,.003),'MLP_SHORT':(16,3009,8,.001)}
    for kind,(width,_,epochs,lr) in checks.items():
        rs.require(recipe['widths'][kind]==width and recipe['epochs'][kind]==epochs and recipe['learning_rates'][kind]==lr,'Training recipe differs: '+kind)
    rs.require(recipe['batch_sizes']=={'LONG':128,'SHORT':256} and recipe['weight_decay']=={'LONG':.0001,'SHORT':.001},'Optimizer schedule differs')
    rs.require(recipe['gradient_clip_norm']==1. and recipe['minimum_updates_per_epoch']==8,'Optimization budget differs')
    cal=parent.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')
    rs.require(cal['held_results_used'] is False,'Fitting record permits held-result selection')
    population={}
    for job,path,file in [('PROTECTED_MLP','LONG','fitting/TRAINING_POPULATION_LONG_PROTECTED.csv'),
                          ('PHYSICAL_MLP','SHORT','fitting/TRAINING_POPULATION_SHORT_PHYSICAL.csv')]:
        rows=parent.csv(file);rs.require(len(rows)==384,'Fitting case grid differs')
        for r in rows:
            c=catalog[r['case_id']];on=int(c['protocol_onset_ns']);end=min(on+180_000_000_000,deadlines[(r['case_id'],5)])
            rs.require(c['role']==r['role']=='DEVELOPMENT_FIT' and r['path']==path,'Non-FIT training case')
            rs.require(int(r['onset_ns'])==on and int(r['strict_deadline_ns'])==end and rs.boolean(r['later_rows_excluded']),'Early fitting window differs')
        population[job]=sum(int(r['positive_rows']) for r in rows)
        rio.copy_evidence(parent,file,out,'audit/fitting_populations/'+Path(file).name)
    ledger=[];seeds_rows=[]
    for number,seeds in enumerate(recipe['seed_groups'],1):
        rep='REPETITION_%d'%number;rc=cal['repetitions'][rep]
        rs.require(rc['seeds']==seeds,'Model seed group differs')
        fit=parent.arrays('fitting/FIT_predictions/'+rep+'.npz')
        for job,kind,normal in [('PROTECTED_MLP','MLP_LONG',667),('PHYSICAL_MLP','MLP_SHORT',3343)]:
            mc=rc['models'][job];width,params,epochs,lr=checks[kind]
            rs.require([r['seed'] for r in mc['replicas']]==seeds and mc['kind']==kind,'Replica identity differs')
            guard=float(mc['neural_guard']);maximum=float(np.nanmax(fit[job][0]));peak=guard*maximum
            rs.require(guard>0 and math.isclose(guard,peak+max(1e-8,1e-7*peak),abs_tol=1e-11,rel_tol=1e-11),'Normal neural guard differs')
            for seed,declared in zip(seeds,mc['replicas']):
                prefix='fitting/model_artifacts/'+rep+'/'+job+'/seed_%d'%seed
                meta=parent.json(prefix+'.json');checkpoint=parent.file(prefix+'.pt','FROZEN_CHECKPOINT_IDENTITY_ONLY')
                for key in ('seed','kind','parameters','epochs','learning_rate','normal_rows','positive_rows','initial_sha256','checkpoint_sha256'):
                    rs.require(meta[key]==declared[key],'Calibration/model metadata differs: '+key)
                rs.require(meta['parameters']==params and meta['width']==width and meta['epochs']==epochs and meta['learning_rate']==lr,'Architecture/fitting budget differs')
                rs.require(meta['normal_rows']==normal and meta['positive_rows']==population[job],'Fitting population differs')
                rs.require(meta['inference_dtype']=='float64' and rio.sha(checkpoint)==meta['checkpoint_sha256'],'Checkpoint/precision differs')
                rs.require(meta['training_dtype']==('float64' if kind=='MLP_SHORT' else 'float32'),'Training dtype differs')
                if kind=='MLP_SHORT':rs.require(meta['training_backend']=='NUMPY_ORIGINAL_FLOAT64','Short initialization/optimizer recipe differs')
                ledger.append(dict(repetition=rep,job=job,seed=seed,parameters=params,training_dtype=meta['training_dtype'],
                    inference_dtype=meta['inference_dtype'],checkpoint_sha256=meta['checkpoint_sha256'],normal_rows=normal,
                    positive_rows=population[job],neural_guard=guard))
                rio.copy_evidence(parent,prefix+'.json',out,'audit/fit_replicas/'+rep+'/'+job+'/seed_%d.json'%seed)
        g=rc['GSD_calibration']['PROTECTED_MLP__PHYSICAL_MLP']
        rs.require(g['default']['future_FA_guarantee'] is False and g['default']['normal_rows']==667,'GSD calibration scope differs')
        seeds_rows.append(dict(repetition=rep,seeds=seeds,normal_only_GSD_calibration=g,models={k:rc['models'][k]['neural_guard'] for k in ('PROTECTED_MLP','PHYSICAL_MLP')}))
        log('%s: all six replica identities and early-FIT/normal-calibration recipe checks passed.',rep)
    rio.write_json(out/'audit/READOUT_FIT_RECIPE_AUDIT.json',dict(passed=True,replicas=ledger,ensembles=seeds_rows,
        scope='Three fresh readout-ensemble fits, six replicas per ensemble; upstream IMU/context/PME fitting fixed. Long training float32, original short NumPy training float64.'))
    rio.copy_evidence(parent,'audit/learning_registration.json',out,'audit/ORIGINAL_READOUT_TRAINING_RECIPE.json')
    return ledger

def audit_fresh_events(evidence,out,log):
    parent=evidence.parents['learning'];events=defaultdict(list)
    file=parent.file('results/ALL_ALARM_EVENTS.csv','OFFLINE_EMITTED_EVENT_AUDIT')
    with file.open(encoding='utf-8-sig',newline='') as f:
        for number,r in enumerate(csv.DictReader(f),1):
            if r['method']=='PME_GSD_MLP' and r['role'] in rs.ROLES:
                events[(r['repetition'],r['stream_id'])].append(int(r['alarm_time_ns']))
            if number%400000==0:log('Readout event audit: scanned %d saved event rows.',number)
    checks=[]
    for number in (1,2,3):
        rep='REPETITION_%d'%number
        for role in rs.ROLES:
            key=('FRESH__'+rep,role);rr=evidence.rows[key]
            rid=rr[0]['role_id'];normal=events[(rep,rid)]
            rs.require(len(normal)==evidence.summaries[key]['normal_alarms'],'Fresh normal alarm count differs')
            for r in rr:
                on=int(r['protocol_onset_ns']);tt=sorted(events[(rep,r['case_id'])]);post=[t for t in tt if t>on]
                rs.require((post[0] if post else None)==r['first_post_onset_alarm_ns'],'Saved fresh first alarm differs')
                rs.require(any(t<=on for t in tt)==r['pre_onset_alarm'],'Saved fresh pre-onset alarm differs')
                checks.append(dict(repetition=rep,role=role,case_id=r['case_id'],passed=True))
    rio.write_csv(out/'audit/FRESH_CASE_EVENT_CHECKS.csv',checks)
    log('Readout event audit: all %d fresh evaluation cases agree with complete emitted-event records.',len(checks))

def normal_controls(parent,method,role):
    a=rio.unpack(parent.arrays('decisions/'+role+'/'+method+'.npz'))
    return int(a['alarm'][0].sum()),a

def check_selected(root,evidence,out):
    rows=[];model,_=load_frozen(root,PAYLOAD)
    for role in rs.ROLES:
        aid='MLP__PROTECTED__GSD';key=(aid,role);s=evidence.summaries[key]
        rs.require((s['before5m'],s['before10m'],s['within180s'],s['normal_alarms'])==EXPECTED[role],'Selected main results differ')
        count,a=normal_controls(evidence.parents['backbone'],aid,role)
        expected_path=root/'models/frozen_reference/expected'/(evidence.rows[key][0]['role_id']+'.npz')
        with np.load(expected_path,allow_pickle=False) as z:
            lookup={str(v):j for j,v in enumerate(z['stream_ids'])};order=[lookup[str(v)] for v in a['stream_ids']]
            rs.require(np.array_equal(a['time_ns'],z['time_ns']),'Selected stream clock differs')
            for field in ('alarm','available'):
                rs.require(np.array_equal(a[field],z[field][order]),'Selected reference event/support stream differs')
                rows.append(dict(role=role,field=field,complete_histories=len(order),passed=True))
        rs.require(count==s['normal_alarms'],'Selected normal stream differs')
    rio.write_csv(out/'audit/SELECTED_REFERENCE_STREAM_CHECKS.csv',rows)
    rio.write_json(out/'protocol/SELECTED_CHECKPOINT_RETAINED.json',dict(seeds=[17,29,43],replicas_per_path=3,
        payload_manifest_sha256=PAYLOAD,global_guard=model['global_guard'],moving_guard=model['moving_guard'],
        fresh_repetitions_not_used_to_replace_selected_checkpoint=True))

def audit_packed(evidence,out,log):
    checks=[]
    grid=evidence.parents['guards'].json('protocol/REGISTERED_BEFORE_NEW_REPLAY.json')['operating_multipliers']
    for (aid,role),rr in evidence.rows.items():
        if aid.startswith(('MLP__','CFC__')):source='backbone';name=aid
        elif aid.startswith('GUARD__'):
            source='guards';method=aid[len('GUARD__'):]
            name=method+('_%02d'%grid.index(1.) if method=='GSD' else '_99')
        else:continue
        count,a=normal_controls(evidence.parents[source],name,role)
        rs.require(count==evidence.summaries[(aid,role)]['normal_alarms'],'Packed normal alarms differ')
        rs.require(not np.any(a['alarm']&~a['available']),'Unsupported emitted alarm in packed decisions')
        lookup={str(v):j for j,v in enumerate(a['stream_ids'])};t=a['time_ns']
        for r in rr:
            on=int(r['protocol_onset_ns']);times=t[a['alarm'][lookup[r['case_id']]]];post=times[times>on]
            first=int(post[0]) if len(post) else None
            rs.require(first==r['first_post_onset_alarm_ns'] and bool(np.any(times<=on))==r['pre_onset_alarm'],'Packed case event differs')
            checks.append(dict(role=role,configuration=aid,case_id=r['case_id'],passed=True))
    rio.write_csv(out/'audit/PACKED_EVENT_CHECKS.csv',checks)
    log('All %d backbone/guard case records agree with their complete packed event streams.',len(checks))

def make_uncertainty(evidence,config,out,log):
    marginal=[];paired=[];group_rows=[];draws_saved={}
    ids=['MLP__PROTECTED__GSD']+list(LABELS)
    contrasts=[('MLP__PROTECTED__GSD',control) for control in
        ('ABLATION__PME_ORDINARY_SCALE','ABLATION__LONG_ONLY','ABLATION__SHORT_ONLY','ABLATION__DIRECT_READOUT_DECISIONS',
         'GUARD__GSD_ALWAYS_GLOBAL','GUARD__GSD_CONTEXT_ONLY')]
    for backbone in ('MLP','CFC'):
        contrasts += [(backbone+'__PROTECTED__GSD',backbone+'__'+s) for s in ('ORDINARY__GSD','PROTECTED__DIRECT','ORDINARY__DIRECT')]
    for index,role in enumerate(rs.ROLES):
        rng=np.random.RandomState(config['bootstrap_seed']+index)
        draws=rng.randint(0,8,size=(config['bootstrap_replicates'],8)).astype(np.uint8)
        draws_saved[role]=draws
        for aid in ids:
            groups,values=rs.group_values(evidence.rows[(aid,role)])
            marginal.extend(rs.intervals(values,draws,role=role,configuration=aid,
                normal_alarms=evidence.summaries[(aid,role)]['normal_alarms'],FA_per_hour=evidence.summaries[(aid,role)]['FA_per_hour']))
            for g,v in zip(groups,values):group_rows.append(dict(role=role,configuration=aid,onset_group_id=g,**dict(zip(rs.METRICS,v.tolist()))))
        for left,right in contrasts:
            groups,values=rs.paired_values(evidence.rows[(left,role)],evidence.rows[(right,role)])
            delta=evidence.summaries[(left,role)]['normal_alarms']-evidence.summaries[(right,role)]['normal_alarms']
            paired.extend(rs.intervals(values,draws,role=role,left=left,right=right,
                delta_normal_alarms=delta,contrast='Left minus right; positive count favours left; negative mean delay favours left',
                normal_alarm_difference_is_fixed_not_bootstrapped=True))
        log('%s: %d paired onset-group resamples; no attack-wise independent sampling.',role,len(draws))
    rio.write_csv(out/'results/CONDITIONAL_ONSET_UNCERTAINTY.csv',marginal)
    rio.write_csv(out/'results/PAIRED_COMPONENT_INTERVALS.csv',paired)
    rio.write_csv(out/'audit/ONSET_GROUP_STATISTICS.csv',group_rows)
    np.savez_compressed(out/'audit/ONSET_GROUP_RESAMPLES.npz',**draws_saved)
    return marginal,paired

def condition_breakdown(evidence,out):
    result=[]
    for role in rs.ROLES:
        for aid in ['MLP__PROTECTED__GSD']+list(LABELS):
            rr=evidence.rows[(aid,role)]
            for axis in ('family','nominal_plateau_rate_mps','direction','onset_group_id','family_rate_direction'):
                groups=defaultdict(list)
                for r in rr:
                    value=' / '.join(str(r[k]) for k in ('family','nominal_plateau_rate_mps','direction')) if axis=='family_rate_direction' else str(r[axis])
                    groups[value].append(r)
                for value,rows in sorted(groups.items()):
                    s=rs.summary(rows,0,1.)
                    result.append(dict(role=role,configuration=aid,axis=axis,condition=value,
                        **{k:s[k] for k in ('cases','onset_groups','before5m','before10m','within180s','mean_delay_s','strict_before5m','strict_before10m')}))
    rio.write_csv(out/'results/ATTACK_CONDITION_BREAKDOWN.csv',result)
    return len(result)

def supporting_appendices(parents,out):
    jobs={'backbone':['results/ROLE_COHORT_METRICS.csv','results/PAIRED_EFFECTS.csv','tables/MODEL_SIZE_AND_PRECISION.csv','protocol/REGISTERED_BEFORE_FITTING.json'],
          'guards':['results/ROLE_COHORT_METRICS.csv','tables/GUARD_MECHANISM_METRICS.csv','tables/NORMAL_FIT_BUDGETED_POINTS.csv','calibration/FROZEN_BEFORE_HELD_REPLAY.json'],
          'published':['results/MAIN_PUBLISHED_COMPARISON.csv','results/ALL_DECLARED_OPERATING_POINTS.csv','results/PAIRED_NORMAL_DIAGNOSTICS.csv','audit/SOURCE_AND_EQUATION_MAP.json','audit/COMPARATOR_INDEPENDENCE.json'],
          'cost':['results/COMPONENT_TIMES.csv','results/ROLE_COMPUTATIONAL_COST.csv','results/DEPLOYMENT_ASSETS.csv','audit/ENVIRONMENT.json']}
    for source,names in jobs.items():
        for name in names:rio.copy_evidence(parents[source],name,out,'appendix/'+source+'/'+Path(name).name)
    # Whole-history phases and process peaks retain their original measurement scope.
    phases=parents['cost'].csv('results/COMPONENT_TIMES.csv');costs=parents['cost'].csv('results/ROLE_COMPUTATIONAL_COST.csv')
    lookup={(r['method'],r['role']):r for r in costs};grouped=defaultdict(list)
    for r in phases:grouped[(r['method'],r['role'],r['component'])].append(float(r['seconds']))
    rows=[]
    for (method,role,component),v in sorted(grouped.items()):
        c=lookup[(method,role)];rs.require(len(v)==3 and all(x>=0 and math.isfinite(x) for x in v),'Cost repetition scope differs')
        rows.append(dict(method=method,role=role,component=component,replays=3,median_phase_seconds=float(np.median(v)),
                         median_amortized_ms_per_GNSS_epoch=1000*float(np.median(v))/int(c['GNSS_epochs']),
                         scope='Complete-history normal CPU replay; excludes loading/auditing/output; not online-update latency'))
    rio.write_csv(out/'results/COMPONENT_COST_DETAIL.csv',rows)

def compact_intervals(out,marginal,paired):
    for name,rows in [('CONDITIONAL_ONSET_UNCERTAINTY',marginal),('PAIRED_COMPONENT_INTERVALS',paired)]:
        if name.startswith('CONDITIONAL'):
            head=['| Recording | Detector | Metric | Estimate | Conditional 95% interval |','|---|---|---|---:|---|']
            identity=lambda r:LABELS.get(r['configuration'],'Selected PME-GSD')
        else:
            head=['| Recording | Contrast (left minus right) | Metric | Difference | Conditional 95% interval |','|---|---|---|---:|---|']
            identity=lambda r:rio.label(r['left'])+' minus '+rio.label(r['right'])
        for r in rows:
            if r['metric'] not in ('before5m','before10m','within180s','mean_delay_s'):continue
            head.append('| %s | %s | %s | %.2f | [%.2f, %.2f] |'%(
                '9 May' if r['role']==rs.ROLES[0] else '12 May',identity(r),r['metric'],r['estimate'],r['lower95'],r['upper95']))
        head+=['','Intervals resample eight onset groups within each fixed recording; they exclude readout-fitting and new-drive uncertainty. Normal alarm counts are not resampled. No multiple-comparison significance claim.','']
        (out/'results'/(name+'.md')).write_text('\n'.join(head),encoding='utf-8')

def main(root,arguments=None):
    argparse.ArgumentParser(description=NAME).parse_args(arguments)
    root=Path(root).resolve();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ_')+uuid.uuid4().hex[:6]
    out=root/'outputs'/('TEX-CUP_REPEATED_FIT_RELIABILITY_AND_SUPPORTING_CONTROLS_'+stamp)
    for n in ('audit','results','protocol','appendix','figures'): (out/n).mkdir(parents=True,exist_ok=False)
    logger=logging.getLogger(out.name);logger.setLevel(logging.INFO)
    handlers=[logging.StreamHandler(sys.stdout),logging.FileHandler(out/'run_log.txt',encoding='utf-8')]
    for h in handlers:h.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'));logger.addHandler(h)
    log=logger.info;code=1
    record=dict(run_id=out.name,activity=NAME,started_utc=datetime.now(timezone.utc).isoformat(),status='RUNNING',exit_code=1,
                new_training=False,new_detector_replay=False,thresholds_changed=False,selected_checkpoint_replaced=False)
    try:
        config=json.loads((root/'configs/experiments/supplement_reliability.json').read_text())
        rs.require(config['activity']==NAME and config['bootstrap_replicates']==10000 and config['confidence_level']==.95,'Declared analysis protocol differs')
        log('%s: audit and statistical analysis of saved fits/streams; no training or detector search.',NAME)
        rio.write_json(out/'audit/ANALYSIS_ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,
            numpy=np.__version__,platform=platform.platform(),activity='Saved-evidence statistical analysis only; no training, GPU work or new cost measurement'))
        parents={k:rio.Reviewed(root,pin,log) for k,pin in config['parents'].items()}
        required={'foundation','learning','backbone','guards','ablations','baselines','cost','published','robustness'}
        rs.require(set(parents)==required,'Supporting parent set differs')
        accepted=parents['robustness'].json('protocol/FROZEN_BEFORE_SCORING.json')
        for name,digest in accepted['numerical_sources'].items():rs.require(rio.sha(root/name)==digest,'Frozen numerical method changed: '+name)
        frozen=dict(config,analysis_sources={p:rio.sha(root/p) for p in ('src/experiments/supplement_reliability.py','src/experiments/reliability_statistics.py','src/experiments/reliability_io.py','src/experiments/reliability_plots.py')},
            analysis_only=True,selection='All three recipe-compatible fresh ensembles retained; selected checkpoint separately reported',
            sampling='10000 common within-recording paired resamples of eight full onset groups; no population-wide drive inference')
        rio.write_json(out/'protocol/FROZEN_BEFORE_ANALYSIS.json',frozen)
        text=io.StringIO();tests=unittest.TextTestRunner(stream=text,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('tests.test_supplement_reliability'))
        (out/'audit/VERIFICATION_TESTS.txt').write_text(text.getvalue(),encoding='utf-8');rs.require(tests.wasSuccessful(),'Reliability verification failed')
        foundation=parents['foundation'];catalog={r['case_id']:r for r in foundation.csv('foundation/offline_only/case_manifest.csv','OFFLINE_RELIABILITY_ANALYSIS')}
        rs.require(len(catalog)==1152,'Original case catalog differs')
        deadlines={(r['case_id'],int(float(r['error_budget_m']))):int(r['deadline_ns']) for r in foundation.csv('foundation/offline_only/case_deadlines.csv','OFFLINE_RELIABILITY_ANALYSIS')}
        hours={}
        for r in foundation.csv('foundation/role_support.csv'):
            if r['role'] in rs.ROLES:
                a=foundation.arrays('foundation/operational/RTK/normal/'+r['role_id']+'.npz');hours[r['role']]=(int(a['time_ns'][-1])-int(a['time_ns'][0]))/1e9/3600.
        evidence=Evidence(parents,catalog,deadlines,hours,out,log)
        evidence.ingest('backbone','results/CASE_METRICS.csv','results/ROLE_COHORT_METRICS.csv',lambda r:True,lambda r:r['method'])
        evidence.ingest('baselines','results/PRIMARY_CASE_METRICS.csv','results/PRIMARY_ROLE_METRICS.csv',lambda r:True,lambda r:r['method'])
        evidence.ingest('ablations','results/CASE_METRICS.csv','results/ROLE_COHORT_METRICS.csv',lambda r:True,lambda r:'ABLATION__'+r['method'])
        evidence.ingest('guards','results/CASE_METRICS.csv','results/ROLE_COHORT_METRICS.csv',
            lambda r:float(r['multiplier'])==1. and r['method'] in ('GSD','GSD_ALWAYS_GLOBAL','GSD_CONTEXT_ONLY'),lambda r:'GUARD__'+r['method'])
        evidence.ingest('learning','results/CASE_METRICS.csv','results/ROLE_COHORT_METRICS.csv',lambda r:r['method']=='PME_GSD_MLP',lambda r:'FRESH__'+r['repetition'])
        check_selected(root,evidence,out);log('Selected reference: all 770 full alarm/support streams and original main counts retained.')
        replicas=audit_fits(parents['learning'],catalog,deadlines,out,log);audit_fresh_events(evidence,out,log);audit_packed(evidence,out,log)
        for role in rs.ROLES:
            base=evidence.rows[('MLP__PROTECTED__GSD',role)]
            for alias in ('ABLATION__PME_GSD_FULL','GUARD__GSD'):
                for a,b in zip(rs.ordered(base),rs.ordered(evidence.rows[(alias,role)])):
                    rs.require(a['first_post_onset_alarm_ns']==b['first_post_onset_alarm_ns'],'Selected control alias differs')
        fitrows=[];ranges=[]
        for role in rs.ROLES:
            for aid in ['MLP__PROTECTED__GSD']+['FRESH__REPETITION_%d'%i for i in (1,2,3)]:
                s=dict(evidence.summaries[(aid,role)]);s['fit_type']='Selected existing checkpoint' if aid.startswith('MLP') else 'Fresh readout-ensemble fit'
                s['seeds']='17,29,43' if aid.startswith('MLP') else ','.join(map(str,config_seed(parents['learning'],aid)))
                fitrows.append(s)
                log('%s | %s: <5m %d/384; <10m %d/384; within180s %d/384; normal alarms %d; FA/h %.5f; delay %.2f s.',role,aid,s['before5m'],s['before10m'],s['within180s'],s['normal_alarms'],s['FA_per_hour'],s['mean_delay_s'])
            rr=[r for r in fitrows if r['role']==role and r['fit_type']=='Fresh readout-ensemble fit']
            for metric in ('before5m','before10m','within180s','mean_delay_s','normal_alarms','FA_per_hour'):
                v=[r[metric] for r in rr];ranges.append(dict(role=role,metric=metric,fresh_ensembles=3,minimum=min(v),maximum=max(v),selected_checkpoint_excluded=True))
        rio.metric_table(out/'results/READOUT_FIT_RELIABILITY',fitrows);rio.write_csv(out/'results/FRESH_FIT_RANGES.csv',ranges)
        marginal,paired=make_uncertainty(evidence,config,out,log);compact_intervals(out,marginal,paired)
        nconditions=condition_breakdown(evidence,out)
        rio.metric_table(out/'results/COMPLETE_BACKBONE_FACTORIAL',[s for (aid,role),s in evidence.summaries.items() if aid.startswith(('MLP__','CFC__'))])
        rio.metric_table(out/'results/COMPLETE_GUARD_CONTROLS',[s for (aid,role),s in evidence.summaries.items() if aid.startswith('GUARD__')])
        supporting_appendices(parents,out)
        rio.write_csv(out/'audit/VALIDATED_CASE_INPUTS.csv',evidence.input_case_rows)
        from src.experiments.reliability_plots import draw
        draw(paired,out)
        rio.write_json(out/'protocol/PREVIOUS_SUPPLEMENTARY_DECISIONS.json',dict(
            mechanism=dict(figures=1,tables=1,scope='Declared-span mechanism and tested causal validity'),
            robustness=dict(figures=1,tables=2,source_run=config['parents']['robustness']['run_id'],
                required_note='IMU gaps reset the vertical proxy and may cause prolonged unsupported monitoring; do not claim general outage robustness'),
            final_activity_scope='Readout-fit variability, conditional sampling uncertainty and complete frozen supporting controls'))
        (out/'REPORT.md').write_text(REPORT,encoding='utf-8')
        rio.write_json(out/'audit/INPUT_BINDINGS.json',{k:p.record for k,p in parents.items()})
        record.update(status='COMPLETED_REQUIRES_REVIEW',exit_code=0,verification_tests=tests.testsRun,verified_fresh_replicas=len(replicas),
            validated_case_records=len(evidence.input_case_rows),readout_fit_rows=len(fitrows),conditional_interval_rows=len(marginal),
            paired_interval_rows=len(paired),condition_breakdown_rows=nconditions)
        code=0;log('Completed: three audited fresh ensembles, conditional onset intervals and supporting appendices. No model or guard changed.')
    except Exception:
        record.update(status='FAILED_REQUIRES_REVIEW',error=traceback.format_exc());logger.exception('%s could not complete.',NAME)
    finally:
        record['ended_utc']=datetime.now(timezone.utc).isoformat();rio.write_json(out/'run_manifest.json',record)
        for name in ('main.py','configs/experiments/supplement_reliability.json','src/experiments/supplement_reliability.py',
                     'src/experiments/reliability_statistics.py','src/experiments/reliability_io.py','src/experiments/reliability_plots.py','tests/test_supplement_reliability.py'):
            p=root/name
            if p.is_file():
                target=out/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        log('Run status: %s. Results: %s',record['status'],out)
        for h in handlers:h.flush();h.close();logger.removeHandler(h)
        print('REVIEW ZIP VERIFIED: '+str(rio.package(out)),flush=True)
    return code

def config_seed(parent,aid):
    return parent.json('calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')['repetitions'][aid[len('FRESH__'):]]['seeds']

REPORT='''# TEX-CUP repeated-fit reliability and supporting controls

This activity audits saved fits and emitted streams and computes new conditional
statistical summaries. It performs no detector training, new inference, architecture
search, threshold selection or replacement of the original selected checkpoint.

READOUT_FIT_RELIABILITY reports the selected checkpoint separately from three
fresh six-replica ensembles. All compatible fresh fits are retained. Upstream IMU,
context, PME features/floors and their fitting data remain fixed; this is readout-fit
variability, not whole-pipeline refitting or independent driving replication.
Individual fits and their ranges are preserved; the selected row is not averaged
with the fresh fits. Complete emitted-event records verify all fresh case decisions.

CONDITIONAL_ONSET_UNCERTAINTY and PAIRED_COMPONENT_INTERVALS resample the eight
onset groups of each fixed recording, keeping each group's 48 variants together.
The same 10000 draws are used for paired methods. Percentile intervals are
conditional on the fixed recording, attack grid and fitted checkpoint. They exclude
new-drive and fitting uncertainty. With only eight groups they are exploratory,
not precise population guarantees. No attack-wise independence or multiple-testing
significance claim is made. Positive paired count differences favour the left
configuration; negative delay differences favour it. False-alarm differences stay
fixed because one unique normal history is observed per role; they are not onset
bootstrap estimates. Different models/fits do not add normal exposure hours.

Before-5-m/10-m counts use strict continuous injected-displacement deadlines over
complete follow-up. Mean delay assigns 180 s to misses and late detections. Strict
counts additionally require no emitted alarm before/on onset. They are exported
alongside original counts and must not be confused with different thresholds.
All original cases, difficult conditions and unfavourable contrasts are retained.

Complete backbone factorial and guard controls are supplied so that the compact
main comparison is not interpreted as isolating each ingredient. All 26 frozen
alarm settings per decision policy remain in the guard appendix. No held-out
operating point is selected from these curves. Detailed profile/rate/direction/onset
coverage is supplied for the selected method and all six independent baselines.

The published-comparator appendix preserves input/algorithm adaptations, exclusions
and diagnostic limitations. It establishes no faithful author reproduction or broad
SOTA superiority. Cost phases, assets and process peaks retain the original normal
CPU complete-history measurement scope. They are amortized processing measurements,
not per-update latency, hard real-time guarantees or bounded streaming-state RAM.

The earlier mechanism and robustness results are preserved. Gap-induced context
reinitialization remains a material availability limitation, not an outage-robustness
success. UrbanNav is paused. These analyses of two inspected TEX-CUP recordings
cannot replace independent external validation. Zero observed normal alarms over
the recorded short exposure is not a future zero-false-alarm guarantee.
'''
