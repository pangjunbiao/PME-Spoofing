"""Coverage, deadline-success delay and complete deployed-component accounting."""
import json
import numpy as np
from src.data.texcup import read_csv,write_csv
from src.experiments.release_support import load_npz
from src.experiments.external_normal import exposure_hours
from src.experiments.records import append_csv
from src.experiments.release_support import save_npz


def sample_target(out,path):
    """Keep trace filenames below Windows path limits; retain role in the data."""
    relative=path.relative_to(out/'inference/full')
    names={'day_2019_05_09__DEVELOPMENT_FIT.npz':'FIT.npz',
        'day_2019_05_09__DEVELOPMENT_VALIDATION.npz':'VALIDATION.npz',
        'day_2019_05_12__INSPECTED_CROSS_DAY_CHECK.npz':'CROSS_DAY.npz'}
    return out/'inference/samples/release'/relative.with_name(names.get(relative.name,relative.name))


def diagnostic_tables(root,out,foundation,physical,comparators,learning,external):
    bounds={r['role_id']:(int(r['first_GNSS_ns']),int(r['last_GNSS_ns'])) for r in read_csv(foundation/'foundation/role_support.csv')}
    bounds['URBANNAV_DEEP_NORMAL']=(int(external['g']['time_ns'][0]),int(external['g']['time_ns'][-1]))
    coverage=[];event_count=0
    event_path=out/'results/ALL_ALARM_EVENTS.csv'
    event_path.write_text('inference_artifact,normal_stream_id,stream_id,alarm_time_ns\n',encoding='utf-8-sig')
    for path in sorted((out/'inference/full').rglob('*.npz')):
        if 'chunks' in path.parts:continue
        r=load_npz(path)
        if not all(k in r for k in ['time_ns','available','stream_ids']):continue
        start,end=bounds[str(r['stream_ids'][0])];hours=(end-start)/1e9/3600.
        supported=exposure_hours(r['time_ns'],start,end,r['available'][0])
        coverage.append(dict(inference_artifact=path.relative_to(out).as_posix(),normal_stream_id=str(r['stream_ids'][0]),
            unique_normal_hours=hours,decision_score_support_hours=supported,decision_score_support_fraction=supported/hours,
            meaning='Supported emitted-score timeline, which can include policy waiting masks; not a sensor availability probability'))
        ii,jj=np.where(r['alarm']);events=[dict(inference_artifact=path.relative_to(out).as_posix(),normal_stream_id=str(r['stream_ids'][0]),
            stream_id=str(r['stream_ids'][i]),alarm_time_ns=int(r['time_ns'][j])) for i,j in zip(ii,jj)]
        append_csv(event_path,events);event_count+=len(events)
        # Fixed case indices chosen from registration order, never from outcomes.
        chosen=np.unique(np.array([0,1,min(193,len(r['stream_ids'])-1),len(r['stream_ids'])-1]))
        sampled={k:v if k.endswith('time_ns') else v[chosen] for k,v in r.items()}
        target=sample_target(out,path)
        save_npz(target,sampled)
    write_csv(out/'results/NORMAL_DECISION_SUPPORT_COVERAGE.csv',coverage)
    rows=read_csv(out/'results/CASE_METRICS.csv')+read_csv(out/'results/SELECTED_CHECKPOINT_CASE_METRICS.csv');groups={}
    for r in rows:groups.setdefault((r['dataset'],r['repetition'],r['method'],r['role']),[]).append(r)
    delays=[]
    for key,rr in sorted(groups.items()):
        for budget in (5,10):
            successful=[];capped=[]
            for r in rr:
                delay=None if r['full_followup_delay_s']=='' else float(r['full_followup_delay_s'])
                deadline=(int(r['deadline%dm_ns'%budget])-int(r['protocol_onset_ns']))/1e9
                if r['before%dm'%budget]=='True' and delay is not None:successful.append(delay)
                capped.append(deadline if delay is None else min(delay,deadline))
            delays.append(dict(zip(['dataset','repetition','method','role'],key),error_budget_m=budget,cases=len(rr),
                timely_detections=len(successful),timely_only_median_delay_s=float(np.median(successful)) if successful else None,
                timely_only_p90_delay_s=float(np.quantile(successful,.9)) if successful else None,
                deadline_capped_all_case_mean_delay_s=float(np.mean(capped)),
                interpretation='Success-only delay accompanied by detected/total; missed/late cases contribute their own budget deadline to the secondary capped mean'))
    write_csv(out/'results/DEADLINE_SUCCESS_DELAY.csv',delays)
    components=[]
    for path,name in [(foundation/'foundation/frozen_models/imu_context_model.npz','TEX_CUP_IMU_ONLY_CONTEXT_EXTRATREES'),
            (foundation/'foundation/frozen_models/imu_force_model.json','TEX_CUP_FORCE_CALIBRATION'),
            (root/'models/frozen_reference/CALIBRATION.json','TEX_CUP_PRIMARY_EVIDENCE_AND_GSD_CALIBRATION'),
            (physical/'external_physical/calibration/EXTERNAL_MOTION_PRIOR.npz','EXTERNAL_IMU_ONLY_CONTEXT_EXTRATREES'),
            (physical/'external_physical/calibration/FORCE_MODEL.json','EXTERNAL_FORCE_CALIBRATION'),
            (comparators/'comparators/pads_o_adapted/LODA_MODEL.npz','PADS_ADAPTED_LODA'),
            (comparators/'comparators/pads_o_adapted/MODEL.json','PADS_ADAPTED_CALIBRATION'),
            (comparators/'comparators/gaussian_metric_fusion/MODEL.json','GAUSSIAN_FUSION_CALIBRATION')]:
        components.append(dict(component=name,format=path.suffix.lstrip('.'),stored_file_bytes=path.stat().st_size))
    for path in sorted((root/'models/frozen_reference').glob('*_seed*.npz')):
        components.append(dict(component='SELECTED_'+path.stem,format='npz',stored_file_bytes=path.stat().st_size))
    cal=out/'calibration/EXTERNAL_FROZEN_VARIANTS.json'
    components.append(dict(component='EXTERNAL_NORMAL_CALIBRATION_AND_PREDECLARED_SENSITIVITY_VARIANTS',format='json',stored_file_bytes=cal.stat().st_size))
    write_csv(out/'results/DEPLOYED_COMPONENT_FILE_SIZES.csv',components)
    metadata=json.loads((learning/'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json').read_text())['repetitions'];cost=[]
    for rep,record in metadata.items():
        for job,model in record['models'].items():
            files=list((learning/'fitting/model_artifacts'/rep/job).glob('*.pt'))
            cost.append(dict(repetition=rep,job=job,kind=model['kind'],replicas=len(model['replicas']),
                parameters=sum(int(x['parameters']) for x in model['replicas']),checkpoint_file_bytes=sum(p.stat().st_size for p in files),
                scope='Stored training checkpoint bytes; distinguish from deployed-array RAM and measured inference latency'))
    write_csv(out/'results/CONTROL_MODEL_PARAMETER_AND_CHECKPOINT_SIZES.csv',cost)
    protocols=[]
    for r in read_csv(foundation/'foundation/role_support.csv'):
        protocols.append(dict(dataset='TEX_CUP',role=r['role'],normal_hours=(int(r['last_GNSS_ns'])-int(r['first_GNSS_ns']))/1e9/3600.,
            synthetic_attack_variants=384,onset_groups=8,physical_recordings_total_for_collection=2,scope='Existing inspected roles; no independent blind-test claim'))
    cal=json.loads((out/'calibration/EXTERNAL_FROZEN_VARIANTS.json').read_text())
    cutoff=cal['weight_variants']['1.0']['diagnostics']['calibration_scope']['fit_cutoff_ns']
    from src.experiments.external_normal import load_drive,MEDIUM
    from src.config import read_config
    g,_,_=load_drive(physical,MEDIUM,read_config(root/'configs/data/external_normal.yaml')['receiver_protocol'])
    protocols.append(dict(dataset='URBANNAV_MEDIUM',role='NORMAL_FIT_CALIBRATION',normal_hours=(cutoff-int(g['time_ns'][0]))/1e9/3600.,synthetic_attack_variants=0,onset_groups=0,physical_recordings_total_for_collection=2,scope='Calibration only'))
    protocols.append(dict(dataset='URBANNAV_MEDIUM',role='NORMAL_CHECK_NO_REFIT',normal_hours=(int(g['time_ns'][-1])-cutoff)/1e9/3600.,synthetic_attack_variants=0,onset_groups=0,physical_recordings_total_for_collection=2,scope='Separate CHECK tail; not used for fitting/selection'))
    protocols.append(dict(dataset='URBANNAV_DEEP',role='HELD_EVALUATION',normal_hours=(int(external['g']['time_ns'][-1])-int(external['g']['time_ns'][0]))/1e9/3600.,synthetic_attack_variants=384,onset_groups=8,physical_recordings_total_for_collection=2,scope='One held physical drive, synthetic variants; Medium-normal-calibrated transfer'))
    write_csv(out/'tables/DATASET_AND_PROTOCOL.csv',protocols)
    return dict(normal_support_records=len(coverage),deadline_delay_records=len(delays),deployed_components=len(components),control_model_groups=len(cost),alarm_events=event_count)
