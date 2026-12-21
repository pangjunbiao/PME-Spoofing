"""External benchmark preparation; no detector, reference read, or fitting."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from attack_profiles import distance, crossing_delay_s

NS=1_000_000_000
RTK_FIELDS=frozenset(['time_ns','position_EN_m','usable','position_scale_m','receiver_mode'])


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


def write_csv(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    (data if isinstance(data,pd.DataFrame) else pd.DataFrame(data)).to_csv(path,index=False,float_format='%.15g')


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def runtime_gnss(values):
    """The original detector's five-field operational GNSS contract."""
    if not RTK_FIELDS.issubset(values):raise ValueError('Missing calibrated operational GNSS field')
    g={k:values[k].copy() for k in sorted(RTK_FIELDS)}
    t=g['time_ns'];n=len(t)
    if t.dtype!=np.int64 or t.ndim!=1 or n<2 or not np.all(np.diff(t)>0):
        raise ValueError('GNSS timestamps must be ordered integer nanoseconds')
    if g['position_EN_m'].shape!=(n,2):raise ValueError('GNSS positions must be Nx2 metres')
    for k in RTK_FIELDS-{'time_ns','position_EN_m'}:
        if g[k].shape!=(n,):raise ValueError('GNSS shape differs: '+k)
    use=g['usable'].astype(bool)
    if not np.isfinite(g['position_EN_m'][use]).all():raise ValueError('A usable position is nonfinite')
    if not (np.isfinite(g['position_scale_m'][use]) & (g['position_scale_m'][use]>0)).all():
        raise ValueError('A usable metric GNSS scale is invalid')
    return g


def check_recipe(recipe):
    p=recipe['protocol']
    expected=dict(onsets_per_role=8,minimum_pre_onset_history_s=120.,
        families=['SMOOTH_RAMP','LINEAR_RAMP_CONTROL','SMOOTH_RATE_CHANGE'],
        plateau_rates_mps=[.05,.1,.2,.5],ramp_up_s=10.,rate_change_start_s=60.,
        rate_change_transition_s=20.,rate_change_multiplier=2.)
    for k,v in expected.items():
        if p[k]!=v:raise ValueError('Registered TEX-CUP recipe changed: '+k)
    if p['directions_EN']!={'EAST':[1.,0.],'WEST':[-1.,0.],'NORTH':[0.,1.],'SOUTH':[0.,-1.]}:
        raise ValueError('Registered directions changed')
    if recipe['error_budgets_m']!=[5.,10.] or recipe['maximum_training_target_delay_seconds']!=180.:
        raise ValueError('Registered budgets/horizon changed')
    return p


def required_followup_s(recipe):
    p=check_recipe(recipe)
    continuous=max([180.]+[crossing_delay_s(b,f,v,p) for b in recipe['error_budgets_m']
             for f in p['families'] for v in p['plateau_rates_mps']])
    # Conservatively express the continuous requirement on the stored ns clock.
    return int(math.ceil(continuous*NS))/NS


def supported_blocks(g,factors,maximum_interval_s):
    t=g['time_ns'];n=len(t)
    if not np.array_equal(t,factors['time_ns']):raise ValueError('GNSS/factor clocks differ')
    if not np.array_equal(factors['start_ns'][1:],t[:-1]):raise ValueError('Factors are not consecutive GNSS intervals')
    dt=np.r_[0.,np.diff(t)/NS]
    good=(factors['valid'].astype(bool)&g['usable'].astype(bool)&np.r_[False,g['usable'][:-1].astype(bool)]&
          (dt>0)&(dt<=maximum_interval_s)&(factors['segment_id']>=0))
    blocks=[];start=None;last=None;sid=None
    for k in range(1,n):
        if good[k]:
            if start is None or k!=last+1 or int(factors['segment_id'][k])!=sid:
                if start is not None:blocks.append((start,last,sid))
                start=k;sid=int(factors['segment_id'][k])
            last=k
        elif start is not None:
            blocks.append((start,last,sid));start=None;last=None;sid=None
    if start is not None:blocks.append((start,last,sid))
    return [dict(first_factor_index=a,last_factor_index=b,segment_id=s,
                 supported_start_ns=int(factors['start_ns'][a]),supported_end_ns=int(t[b]))
            for a,b,s in blocks]


def eligible_onsets(g,factors,cfg,followup_s):
    """Uses only timestamps, support and fixed protocol durations."""
    t=g['time_ns'];pre_ns=round(cfg['minimum_supported_prehistory_s']*NS)
    follow_ns=int(math.ceil(followup_s*NS))
    blocks=supported_blocks(g,factors,cfg['maximum_gnss_factor_interval_s'])
    rows=[]
    for block in blocks:
        a=block['supported_start_ns'];b=block['supported_end_ns']
        selected=np.flatnonzero((t>=a+pre_ns)&(t<=b-follow_ns)&g['usable'].astype(bool))
        for k in selected:
            rows.append(dict(gnss_index=int(k),time_ns=int(t[k]),segment_id=block['segment_id'],
                supported_start_ns=a,supported_end_ns=b,
                supported_history_s=(int(t[k])-a)/NS,supported_followup_s=(b-int(t[k]))/NS))
    rows=sorted(rows,key=lambda x:x['time_ns'])
    if len({r['time_ns'] for r in rows})!=len(rows):raise ValueError('Overlapping eligible support blocks')
    return pd.DataFrame(rows,columns=['gnss_index','time_ns','segment_id','supported_start_ns',
        'supported_end_ns','supported_history_s','supported_followup_s'])


def select_onsets(eligible,count):
    if len(eligible)<count:raise ValueError('Fewer than eight eligible onsets; the benchmark is not generated')
    ranks=np.rint(np.linspace(0,len(eligible)-1,count)).astype(np.int64)
    if len(np.unique(ranks))!=count:raise ValueError('Onset ranks are not unique')
    selected=eligible.iloc[ranks].copy().reset_index(drop=True)
    selected.insert(0,'onset_group_index',np.arange(1,count+1,dtype=np.int64))
    selected['eligible_rank_zero_based']=ranks
    return selected


def inject_positions(normal,onset_ns,family,rate,direction,protocol):
    t=normal['time_ns'];age=(t-int(onset_ns))/NS
    amount=distance(age,family,rate,protocol)
    delta=amount[:,None]*np.asarray(direction,float)[None]
    attacked={k:v.copy() for k,v in normal.items()}
    attacked['position_EN_m']=normal['position_EN_m']+delta
    before=t<=int(onset_ns)
    if not np.array_equal(attacked['position_EN_m'][before],normal['position_EN_m'][before],equal_nan=True):
        raise ValueError('Pre-onset positions changed')
    for k in RTK_FIELDS-{'position_EN_m'}:
        if not np.array_equal(attacked[k],normal[k],equal_nan=True):raise ValueError('Position-only injection changed '+k)
    return attacked,delta,amount


def deadline_ns(onset_ns,budget_m,family,rate,protocol):
    delay=crossing_delay_s(budget_m,family,rate,protocol)
    return int(onset_ns)+int(math.ceil(delay*NS)),float(delay)


def read_inputs(step02,cfg):
    step02=Path(step02)
    status=json.loads((step02/'run_manifest.json').read_text(encoding='utf-8'))
    if status['status']!='COMPLETED_REQUIRES_REVIEW' or status.get('detector_fitted') or status.get('attacks_generated'):
        raise ValueError('A completed, detector-free Step-02 package is required')
    review=json.loads((step02/'review/CALIBRATION_REVIEW.json').read_text(encoding='utf-8'))
    if review.get('deep_reference_read') is not False or review['force_fit']['rank']!=3:
        raise ValueError('Step-02 calibration boundary/rank differs')
    m=json.loads((step02/'review/package_manifest.json').read_text(encoding='utf-8'))
    bindings={}
    for row in m['files']:
        relative=Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe Step-02 manifest path')
        # Only consume calibration and prepared sensor arrays. Offline fit targets
        # and all reference tables are unnecessary for benchmark generation.
        if relative.parts[0] not in ['calibration','prepared']:continue
        path=step02/relative
        if not path.is_file() or path.stat().st_size!=row['size_bytes'] or sha256(path)!=row['sha256']:
            raise ValueError('Step-02 source changed: '+str(relative))
        bindings[relative.as_posix()]=row['sha256']
    frozen_path=step02/'calibration/frozen_medium_calibration.json'
    frozen=json.loads(frozen_path.read_text(encoding='utf-8'));frozen_hash=sha256(frozen_path)
    if frozen['calibration_recording']!=cfg['calibration_recording'] or frozen['deep_reference_read'] is not False:
        raise ValueError('Expected Medium-only normal sensor calibration')
    recording=cfg['evaluation_recording'];src=step02/'prepared'/recording/'operational'
    g=runtime_gnss(load_npz(src/'gnss.npz'));factors=load_npz(src/'imu_interval_factors.npz')
    prov=json.loads((src.parent/'provenance.json').read_text(encoding='utf-8'))
    if prov['frozen_calibration_sha256']!=frozen_hash:raise ValueError('External factors do not match the frozen calibration')
    valid=factors['valid'].astype(bool)
    if np.any(factors['latest_used_available_ns'][valid]>factors['time_ns'][valid]):
        raise ValueError('A prepared IMU factor used a future observation')
    return g,factors,bindings,frozen_hash,status,review


def diagnostic_plots(out,recipe,onsets,gnss_time):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=Path(out)/'plots';dest.mkdir(parents=True,exist_ok=True)
    p=recipe['protocol'];age=np.linspace(0,205,1201)
    fig,ax=plt.subplots(figsize=(8,4))
    for f in p['families']:ax.plot(age,distance(age,f,.05,p),label=f.replace('_',' ').title())
    for v in [5,10]:ax.axhline(v,color='grey',ls='--',lw=.8);ax.text(2,v+.12,str(v)+' m',fontsize=8)
    ax.set_xlabel('Seconds after onset');ax.set_ylabel('Added displacement at 0.05 m/s (m)')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'registered_profiles.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.5));origin=int(gnss_time[0])
    for i,r in enumerate(onsets.to_dict('records')):
        onset=(int(r['time_ns'])-origin)/NS
        ax.plot([onset-120,onset+205],[i+1,i+1],lw=3,color='lightgrey')
        ax.scatter([onset],[i+1],color='tab:blue',s=28)
    ax.set_yticks(range(1,len(onsets)+1));ax.set_ylabel('Onset group')
    ax.set_xlabel('Seconds from recording start; marker = onset, bar = required 120 s history / 205 s follow-up')
    ax.grid(alpha=.2);fig.tight_layout();fig.savefig(dest/'fixed_onset_coverage.png',dpi=150);plt.close(fig)


def build_benchmark(step02,out,cfg,recipe,log):
    step02=Path(step02);out=Path(out);p=check_recipe(recipe)
    if cfg['evaluation_recording']!='Deep-Urban-1' or cfg['calibration_recording']!='Medium-Urban-1':
        raise ValueError('Changing the calibration/evaluation roles requires a separate protocol')
    if cfg['onsets']!=p['onsets_per_role'] or cfg['minimum_supported_prehistory_s']!=p['minimum_pre_onset_history_s']:
        raise ValueError('External adaptation changes the registered onset count/history')
    if cfg['onset_selection']!='EQUALLY_SPACED_RANKS_OF_CHRONOLOGICALLY_ELIGIBLE_GNSS_EPOCHS':
        raise ValueError('Unknown onset policy')
    g,factors,bindings,cal_hash,parent,cal_review=read_inputs(step02,cfg)
    followup=required_followup_s(recipe)
    eligible=eligible_onsets(g,factors,cfg,followup)
    write_csv(out/'offline_only/ELIGIBLE_ONSETS.csv',eligible)
    onsets=select_onsets(eligible,cfg['onsets'])
    write_csv(out/'offline_only/SELECTED_ONSETS.csv',onsets)
    # Freeze the selection before generating the first altered position stream.
    write_json(out/'protocol/ONSET_SELECTION_LOCK.json',dict(recording=cfg['evaluation_recording'],
        policy=cfg['onset_selection'],eligible_epochs=len(eligible),onsets=cfg['onsets'],
        minimum_prehistory_s=cfg['minimum_supported_prehistory_s'],minimum_followup_s=followup,
        selected_onsets_ns=[int(x) for x in onsets.time_ns],selection_uses_numerical_positions=False,
        selection_uses_motion_or_detector_scores=False,selection_uses_reference=False,
        selected_csv_sha256=sha256(out/'offline_only/SELECTED_ONSETS.csv')))
    for sub in ['operational/normal','operational/attacks','operational/shared','offline_only/labels','calibration']:
        (out/sub).mkdir(parents=True,exist_ok=True)
    src=step02/'prepared'/cfg['evaluation_recording']
    # The physical factors are shared unchanged by every attacked GNSS stream.
    shared_file=out/'operational/shared/Deep-Urban-1__imu_interval_factors.npz'
    shutil.copyfile(src/'operational/imu_interval_factors.npz',shared_file)
    for relative in ['calibration/frozen_medium_calibration.json','calibration/frame_conventions.json']:
        shutil.copyfile(step02/relative,out/relative)
    shutil.copyfile(src/'startup_calibration.json',out/'calibration/Deep-Urban-1__startup_calibration.json')
    shutil.copyfile(src/'operational/frame.json',out/'operational/shared/Deep-Urban-1__frame.json')
    normal_path=out/'operational/normal/Deep-Urban-1.npz';np.savez_compressed(normal_path,**g)
    records=[dict(case_id='NORMAL',recording=cfg['evaluation_recording'],file=normal_path.relative_to(out).as_posix(),
              bytes=normal_path.stat().st_size,sha256=sha256(normal_path),
              shared_imu_file=shared_file.relative_to(out).as_posix(),shared_imu_sha256=sha256(shared_file))]
    cases=[];deadlines=[];checks=[];index=0
    # to_dict preserves integer nanoseconds; iterrows can coerce mixed numeric rows to float.
    for on in onsets.to_dict('records'):
        onset=int(on['time_ns']);group=int(on['onset_group_index'])
        for family in p['families']:
            for rate in p['plateau_rates_mps']:
                for direction,unit in p['directions_EN'].items():
                    index+=1;case_id='URBANNAV_EXT_%06d'%index
                    attacked,delta,amount=inject_positions(g,onset,family,rate,unit,p)
                    runtime=out/'operational/attacks'/(case_id+'.npz')
                    np.savez_compressed(runtime,**attacked)
                    d5,delay5=deadline_ns(onset,5.,family,rate,p)
                    d10,delay10=deadline_ns(onset,10.,family,rate,p)
                    t=g['time_ns'];after=t>onset
                    labels=out/'offline_only/labels'/(case_id+'.npz')
                    np.savez_compressed(labels,time_ns=t,added_EN_m=delta,added_norm_m=amount,
                        attack_active=(t>=onset),strictly_post_onset=after,
                        before_5m=(after&(t<d5)),before_10m=(after&(t<d10)),
                        within_180s=(after&(t<=onset+180*NS)))
                    row=dict(case_id=case_id,recording=cfg['evaluation_recording'],role=cfg['external_evaluation_role'],
                        onset_group_id='URBANNAV_ONSET_%02d'%group,family=family,
                        nominal_plateau_rate_mps=rate,direction=direction,
                        protocol_onset_ns=onset,onset_gnss_index=int(on['gnss_index']),
                        first_changed_observation_ns=int(t[np.flatnonzero(after)[0]]),
                        first_GNSS_ns=int(t[0]),last_GNSS_ns=int(t[-1]),
                        supported_history_s=float(on['supported_history_s']),
                        supported_followup_s=float(on['supported_followup_s']),
                        runtime_file=runtime.relative_to(out).as_posix(),runtime_sha256=sha256(runtime),
                        labels_file=labels.relative_to(out).as_posix(),labels_sha256=sha256(labels),
                        before5m_deadline_ns=d5,before10m_deadline_ns=d10,
                        before5m_crossing_delay_s=delay5,before10m_crossing_delay_s=delay10,
                        frozen_calibration_sha256=cal_hash)
                    cases.append(row)
                    records.append(dict(case_id=case_id,recording=cfg['evaluation_recording'],
                        file=row['runtime_file'],bytes=runtime.stat().st_size,sha256=row['runtime_sha256'],
                        shared_imu_file=shared_file.relative_to(out).as_posix(),shared_imu_sha256=records[0]['shared_imu_sha256']))
                    for budget,deadline,delay in [(5.,d5,delay5),(10.,d10,delay10)]:
                        deadlines.append(dict(case_id=case_id,error_budget_m=budget,onset_ns=onset,
                            deadline_ns=deadline,deadline_delay_s=delay,
                            observations_strictly_before_deadline=int(np.sum(after&(t<deadline))),
                            full_180s_followup=True,full_budget_crossing_followup=True))
                    # Read saved bytes back; correctness is not inferred from construction alone.
                    saved=runtime_gnss(load_npz(runtime));saved_labels=load_npz(labels)
                    if not np.array_equal(saved['position_EN_m'],attacked['position_EN_m'],equal_nan=True):raise ValueError('Saved attack changed')
                    for key in RTK_FIELDS-{'position_EN_m'}:
                        if not np.array_equal(saved[key],g[key],equal_nan=True):raise ValueError('Saved attack changed '+key)
                    observed_delta=saved['position_EN_m']-g['position_EN_m']
                    finite=np.isfinite(observed_delta).all(axis=1)
                    err=float(np.max(np.abs(observed_delta[finite]-delta[finite])))
                    if err>1e-9:raise ValueError('Injected offset does not match the saved labels')
                    if not np.array_equal(saved_labels['time_ns'],t):raise ValueError('Offline label clock differs')
                    if not np.array_equal(saved['position_EN_m'][~after],g['position_EN_m'][~after],equal_nan=True):raise ValueError('Saved pre-onset history changed')
                    checks.append(dict(case_id=case_id,pre_onset_equal=True,quality_and_support_equal=True,
                        shared_imu_unchanged=True,offset_label_max_abs_error_m=err,
                        full_history_preserved=True,full_followup_preserved=True))
        log.info('Prepared onset group %d / 8; %d / 384 attack streams',group,index)
    if index!=384 or len(cases)!=384:raise ValueError('Registered external variant count differs')
    if sha256(shared_file)!=bindings['prepared/'+cfg['evaluation_recording']+'/operational/imu_interval_factors.npz']:
        raise ValueError('Physical IMU factors changed during injection')
    if sha256(out/'calibration/frozen_medium_calibration.json')!=cal_hash:raise ValueError('Frozen sensor calibration changed')
    for relative,digest in bindings.items():
        if sha256(step02/relative)!=digest:raise ValueError('A Step-02 source changed during generation')
    write_csv(out/'operational_manifest.csv',records)
    write_csv(out/'offline_only/case_manifest.csv',cases)
    write_csv(out/'offline_only/budget_deadlines.csv',deadlines)
    write_csv(out/'review/CASE_CHECKS.csv',checks)
    diagnostic_plots(out,recipe,onsets,g['time_ns'])
    result=dict(status='COMPLETED_REQUIRES_REVIEW',stage=cfg['stage'],recording=cfg['evaluation_recording'],
        parent_step02_run_id=parent['run_id'],step02_review_accepted=True,
        source_calibration_hdop_multiplier=cal_review['quality_calibration']['multiplier_m_per_hdop'],
        source_force_correction_mps2=cal_review['force_correction_mps2'],
        eligible_onset_epochs=len(eligible),selected_onsets=8,attack_variants=index,
        families=len(p['families']),rates=len(p['plateau_rates_mps']),directions=len(p['directions_EN']),
        required_supported_history_s=cfg['minimum_supported_prehistory_s'],required_followup_s=followup,
        gnss_epochs=len(g['time_ns']),supported_imu_factors=int(factors['valid'].sum()),
        changed_operational_field='position_EN_m ONLY',original_step02_files_unchanged=True,
        frozen_calibration_sha256=cal_hash,external_reference_read=False,
        detector_fitted=False,detector_evaluated=False,alarm_thresholds_selected=False,
        reset_at_onset=False,all_cases_keep_full_recording=True,
        labels_in_operational_arrays=False,all_variants_remain_in_denominator=True,
        sensor_transfer_protocol='NORMAL_CALIBRATED; NOT COMPLETELY ZERO-SHOT',
        next_stage='Frozen PME-GSD replay using the registered source models, context, normalizers and r=2 decision policy; no external attack-outcome tuning')
    write_json(out/'review/BENCHMARK_REVIEW.json',result)
    return result
