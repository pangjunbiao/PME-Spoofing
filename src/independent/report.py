"""Counts-first reporting; development selection and cross-day check stay separate."""
from pathlib import Path
import numpy as np
from src.data.texcup import write_csv,read_csv
from src.utils.provenance import write_json
from src.experiments.records import append_csv
LABELS={'DIRECT':'Single-window','CUSUM':'CUSUM','EWMA':'EWMA','SR':'Shiryaev–Roberts','MLP':'MLP','CFC':'CfC','PME_GSD_SELECTED':'PME–GSD'}


def save_npz(path,values):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_name(path.stem+'.writing.npz');np.savez_compressed(temporary,**values);temporary.replace(path)


def write_events(out,method,role,trace,ids,seed=False):
    ii,jj=np.where(trace['alarm']);rows=[dict(method=method,role_label=role,stream_id=str(ids[i]),time_ns=int(trace['time_ns'][j])) for i,j in zip(ii,jj)];append_csv(out/('results/SEED_EMITTED_EVENTS.csv' if seed else 'results/ALL_EMITTED_EVENTS.csv'),rows);return len(rows)


def count_row(r,execution):
    n=int(r['cases']);b5=int(r['before5m']);b10=int(r['before10m']);method=r['method'];role=r['role']
    return dict(dataset='TEX_CUP',role=role,interpretation='DEVELOPMENT_SELECTION' if role=='DEVELOPMENT_VALIDATION' else 'ALREADY_INSPECTED_CROSS_DAY_CHECK',method=method,detector=LABELS[method],execution=execution,cases=n,before5m=b5,before5m_detected_total=str(b5)+'/'+str(n),before10m=b10,before10m_detected_total=str(b10)+'/'+str(n),detected_180s=int(r['detected_180s']),detected180_detected_total=str(int(r['detected_180s']))+'/'+str(n),normal_alarms=int(r['normal_alarms']),normal_hours=float(r['normal_hours']),FA_per_hour=float(r['FA_per_hour']),capped_mean_delay_180s=float(r['capped_mean_delay_180s']))


def report_tables(out,metrics,previous,config,chosen,fitting):
    roles=['DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'];methods=['CUSUM','EWMA','SR','DIRECT','MLP','CFC','PME_GSD_SELECTED']
    rows=[count_row(r,'REUSED_FROZEN_V2_STATISTICAL' if r['method'] in ('DIRECT','CUSUM','EWMA','SR') else 'NEW_STANDALONE_NEURAL_V3') for r in metrics if r['cohort']=='ALL' and r['role'] in roles]
    rows += [count_row(r,'REUSED_HASH_VERIFIED_FROZEN_SELECTED_RESULT') for r in previous if r.get('cohort','ALL')=='ALL' and r['method']=='PME_GSD_SELECTED' and r['role'] in roles]
    if len(rows)!=14 or len({(r['role'],r['method']) for r in rows})!=14:raise ValueError('Expected seven methods in each TEX-CUP role')
    rows.sort(key=lambda r:(roles.index(r['role']),methods.index(r['method'])));write_csv(out/'tables/MAIN_INDEPENDENT_COMPARISON_COUNTS.csv',rows)
    text='# TEX-CUP baseline comparison\n\n'
    for role in roles:
        text+='## '+('Development validation — used for model/guard selection' if role==roles[0] else 'Cross-day check — settings frozen before scoring; historically inspected')+'\n\n| Detector | Before 5 m (n/N) | Before 10 m (n/N) | Within 180 s (n/N) | Normal alarms | Observed FA/h | Delay (s)* |\n|---|---:|---:|---:|---:|---:|---:|\n'
        for r in rows:
            if r['role']==role:text+='| %s | %s | %s | %s | %d | %.5f | %.2f |\n'%(r['detector'],r['before5m_detected_total'],r['before10m_detected_total'],r['detected180_detected_total'],r['normal_alarms'],r['FA_per_hour'],r['capped_mean_delay_180s'])
        text+='\n'
    text+='*Delay averages all attack cases: a detection within 180 s contributes its observed delay; misses and later detections contribute 180 s. This is the same delay definition used in the historical test table. All attack variants remain in denominators. Variants share recordings; they are not independent vehicle drives. Zero observed normal alarms over short exposure does not establish a zero population false-alarm rate.\n\nEach neural row is a predeclared three-seed ensemble. Per-seed counts, all searched models, selected parameters and guard sensitivity are saved separately. PME–GSD uses its original frozen selected result; it was not retrained or tuned in this extension. These are independent conventional/neural baseline implementations, not six faithful published-method reproductions. The four statistical rows reuse the reviewed V2 results without retuning. New neural guards are selected under a declared 5/h observed development-normal budget; actual FA/h is shown and these are not identical matched-FAR settings. UrbanNav is outside this repair.\n'
    (out/'tables/MAIN_TABLE_COUNTS.md').write_text(text,encoding='utf-8');pooled=[]
    for method in methods:
        rr=[r for r in rows if r['method']==method];n=sum(r['cases'] for r in rr);h=sum(r['normal_hours'] for r in rr);fa=sum(r['normal_alarms'] for r in rr);b5=sum(r['before5m'] for r in rr);b10=sum(r['before10m'] for r in rr);d180=sum(r['detected_180s'] for r in rr)
        pooled.append(dict(detector=LABELS[method],method=method,interpretation='DESCRIPTIVE_POOL_INCLUDES_SELECTION_ROLE_NOT_INDEPENDENT_TEST',cases=n,before5m=b5,before10m=b10,detected_180s=d180,detected180_detected_total=str(d180)+'/'+str(n),before5m_detected_total=str(b5)+'/'+str(n),before10m_detected_total=str(b10)+'/'+str(n),normal_alarms=fa,normal_hours=h,FA_per_hour=fa/h,capped_mean_delay_180s=sum(r['cases']*r['capped_mean_delay_180s'] for r in rr)/n))
    write_csv(out/'tables/COMBINED_TEX_CUP_COUNTS_DESCRIPTIVE.csv',pooled);sizes=[]
    for kind,rec in fitting.items():sizes.append(dict(method=kind,ensemble_members=len(rec['members']),parameters=sum(m['parameters'] for m in rec['members']),array_bytes=sum(m['array_bytes'] for m in rec['members']),**rec['profile']))
    write_csv(out/'results/NEURAL_MODEL_SIZE.csv',sizes)
    write_json(out/'protocol/METHOD_CARDS.json',dict(labels=LABELS,physical_frontend='Independent finite-memory GNSS/IMU comparison; past course anchors inertial velocity and displacement predictions; an additional nonholonomic course residual compares gyro-propagated heading with current GNSS motion; no navigation KF or proposed modules',classical=chosen['classical'],neural=chosen['neural'],likelihoods='CUSUM signed Gaussian mean-shift working charts; SR Gaussian variance-inflation working likelihood; empirical calibration, no distributional false-alarm guarantee',references=['https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm','https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc324.htm'],faithful_published_detector_reproduction=False))
    write_json(out/'tables/REPORTING_CONTRACT.json',dict(counts_not_percentages=True,detection_within_180s_in_main_table=True,delay_label='Delay (s); misses/late detections contribute 180 s',development_validation_used_for_selection=True,cross_day_already_inspected=True,original_proposed_checkpoint_preserved=True,all_cases_retained=True,guaranteed_method_winner=False,UrbanNav_changed=False));figures(out,rows)
    (out/'REPORT.md').write_text('# Standard Baselines V3\n\nStart with tables/MAIN_TABLE_COUNTS.md and audit/COMPETITIVE_BASELINE_SUMMARY.json. Selection grids are in calibration/. Read protocol/METHOD_CARDS.json for implementation details; table names remain simple. protocol/FROZEN_BEFORE_CROSS_DAY.json records the protocol before cross-day scoring. Full arrays stay in inference/full/; fixed samples, event logs, tests, hashes and tables enter the REVIEW ZIP.\n\nThis run preserves four frozen V2 statistical implementations and replaces GRU/LSTM with independent MLP/CfC models. New neural checkpoints use validation event metrics and a declared observed normal budget. Historical results, the proposed detector and UrbanNav remain unchanged. Development selection can improve baselines but cannot guarantee which detector wins.\n',encoding='utf-8');return len(rows)


def figures(out,primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none'});folder=out/'figures';folder.mkdir(exist_ok=True);roles=['DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK'];titles=['Development selection','Inspected cross-day check'];fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax,role,title in zip(axes,roles,titles):
        rr=[r for r in primary if r['role']==role];x=np.arange(len(rr));ax.bar(x-.19,[r['before5m'] for r in rr],.38,label='Before 5 m');ax.bar(x+.19,[r['before10m'] for r in rr],.38,label='Before 10 m');ax.set_xticks(x);ax.set_xticklabels([r['detector'] for r in rr],rotation=45,ha='right');ax.set_title(title);ax.set_ylim(0,max(r['cases'] for r in rr));ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Timely detected variants (count)');axes[-1].legend(fontsize=7);fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(folder/('BASELINE_DETECTION_COUNTS.'+ext),bbox_inches='tight',dpi=180)
    plt.close(fig);rows=read_csv(out/'results/OPERATING_POINTS.csv');fig,axes=plt.subplots(1,2,figsize=(9,3.4),sharey=True)
    for ax,role,title in zip(axes,roles,titles):
        for method in ('DIRECT','CUSUM','EWMA','SR','MLP','CFC'):
            rr=[r for r in rows if r['role']==role and r['base_method']==method and r['cohort']=='ALL'];rr.sort(key=lambda r:float(r['guard_multiplier']));ax.plot([float(r['FA_per_hour']) for r in rr],[int(r['before5m']) for r in rr],'o-',ms=3,label=LABELS[method])
        ax.set_title(title);ax.set_xlabel('Observed false alarms / normal hour');ax.grid(alpha=.2)
    axes[0].set_ylabel('Detected before 5 m (count)');axes[-1].legend(fontsize=6);fig.tight_layout()
    for ext in ('pdf','svg','png'):fig.savefig(folder/('BASELINE_DETECTION_FALSE_ALARM.'+ext),bbox_inches='tight',dpi=180)
    plt.close(fig)


def reference_evaluation(root,out,parents,rows,recipe,log):
    if not (out/'audit/OPERATIONAL_INFERENCE_COMPLETED.json').is_file():raise ValueError('Reference access before operational inference completed')
    from src.evaluation.reference_error import texcup_reference_frames,error_rows
    frames,bindings=texcup_reference_frames(root,parents['foundation'].folder);evaluated=error_rows(rows,frames,recipe);write_csv(out/'results/REFERENCE_POINT_ERROR_AT_ALARM.csv',evaluated);write_json(out/'audit/REFERENCE_BOUNDARY.json',dict(reference_read_after_inference=True,fitted_reference_parameters=False,primary_budget='ADDED_SPOOFING_DISPLACEMENT',reference_point_scope='Original supplied reference point; no trajectory/clock/lever-arm fit for evaluation',bindings=bindings));log('Independent offline reference evaluation: %d primary attack records; no fitted parameter changed.',len(evaluated));return dict(rows=len(evaluated),reference_for_evaluation_only=True)
