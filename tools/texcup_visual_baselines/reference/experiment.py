"""Matched sensor-replacement experiment; no reference trajectory at inference."""
from __future__ import annotations
import hashlib,json,datetime
from pathlib import Path
import sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'source'))
from core import pme,short_physics,readouts
from transfer import replay
from benchmark import cases_and_positions,metrics
from pipeline import fit_physical_calibration,physical_representation,histories,fit_guards,detect_camera
from fit_camera import training_examples,fit
from visual_odometry import align_visual_to_gnss


def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def js(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')


def verify_source():
    binding=json.loads((HERE/'source/SOURCE_BINDING.json').read_text())
    for r in binding['files']:
        if sha(HERE/'source'/r['path'])!=r['sha256']:
            raise IOError('Original IMU/GSD source binding changed: '+r['path'])


def prepare_inputs(foundation,protocol,destination):
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    audit={}
    for role,name in protocol['roles'].items():
        root=Path(foundation)
        g=load(root/'operational/RTK/normal'/(name+'.npz'))
        f=load(root/'factors'/(name+'__1s.npz'));c=load(root/'context'/(name+'.npz'))
        start=int(g['time_ns'][0])+int(protocol['clip_offset_from_role_first_epoch_s']*1e9)
        end=start+int(protocol['clip_duration_s']*1e9)
        mask=(g['time_ns']>=start)&(g['time_ns']<=end)
        ix=np.flatnonzero(mask)
        if len(ix)<400 or np.any(np.diff(ix)!=1):raise RuntimeError('Invalid registered GNSS clip')
        n=len(g['time_ns']);a,b=int(ix[0]),int(ix[-1])+1
        def cut(data):return {k:v[a:b].copy() if v.ndim and len(v)==n else v.copy() for k,v in data.items()}
        g,f,c=cut(g),cut(f),cut(c)
        f['anchor_index']=f['anchor_index']-a;f['available'][f['anchor_index']<0]=False
        f['anchor_index']=np.maximum(f['anchor_index'],0)
        for label,data in [('gnss',g),('imu_factors',f),('imu_context',c)]:
            np.savez_compressed(destination/(role+'_'+label+'.npz'),**data)
        audit[role]=dict(source_role=name,start_ns=int(g['time_ns'][0]),end_ns=int(g['time_ns'][-1]),
            epochs=len(g['time_ns']),usable=int(g['usable'].sum()),
            native_IMU_factors_retained=True,reference_trajectory_in_operational_package=False)
    js(destination/'INPUT_AUDIT.json',audit)
    return audit


def fit_camera_model(inputs,visual,out,protocol):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    g=load(Path(inputs)/'FIT_gnss.npz')
    camera=align_visual_to_gnss(load(visual),g['time_ns'])
    np.savez_compressed(out/'FIT_ALIGNED_VISUAL.npz',**camera)
    model=fit_physical_calibration(g,camera)
    cases,positions=cases_and_positions(g,protocol)
    print('Camera FIT: forming protected motion evidence for 384 training variants',flush=True)
    runtime,x,ok=physical_representation(g,camera,positions,model['scale_floors'])
    inp,lh,lok,sh,sok=histories(runtime,x,ok,model['normal_transform'])
    datasets={};audit={}
    for lane,h,good,t,receipt in [('long',lh,lok,g['time_ns'][::5],runtime['time_ns']),
                                 ('short',sh,sok,g['time_ns'],camera['available_ns'])]:
        datasets[lane],audit[lane]=training_examples(h,good,t,receipt,cases)
    nets={lane:[fit(lane,datasets[lane],out/'learned',seed) for seed in protocol['seeds']] for lane in ('long','short')}
    model=fit_guards(g,camera,model,nets,protocol['accumulation'])
    js(out/'CAMERA_MODEL.json',model);js(out/'TRAINING_AUDIT.json',audit)
    files=[out/'CAMERA_MODEL.json']+sorted((out/'learned').glob('*'))
    lock=dict(files=[dict(path=str(p.relative_to(out)),sha256=sha(p)) for p in files],
        locked_at_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        fitting_recording='2019May09',evaluation_performance_used=False,
        source_IMU_model_changed=False,camera_readout_fitting_is_required=True)
    js(out/'MODEL_LOCK.json',lock)
    print('Camera model locked BEFORE 12 May detector replay',flush=True)
    return model,nets


def frozen_camera(model_folder):
    root=Path(model_folder);lock=json.loads((root/'MODEL_LOCK.json').read_text())
    for r in lock['files']:
        if sha(root/r['path'])!=r['sha256']:raise IOError('Camera lock identity mismatch')
    model=json.loads((root/'CAMERA_MODEL.json').read_text())
    return model,{lane:[load(root/'learned'/('%s_seed%d.npz'%(lane,s))) for s in (17,29,43)] for lane in ('long','short')}


def imu_decisions(inputs,role,positions):
    g=load(Path(inputs)/(role+'_gnss.npz'));f=load(Path(inputs)/(role+'_imu_factors.npz'))
    c=load(Path(inputs)/(role+'_imu_context.npz'))
    model=json.loads((HERE/'source/IMU_R2_MODEL.json').read_text())
    nets={lane:[load(HERE/'source'/('%s_seed%d.npz'%(lane,s))) for s in (17,29,43)] for lane in ('long','short')}
    geo=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    if not geo:raise RuntimeError('No supported original IMU geometry')
    raw=pme.score_positions(positions,g['time_ns'],geo,model['scale_floors'])
    runtime,t=pme.scheduled(raw,geo,g['time_ns']);runtime['time_ns']=t
    inp,lp=readouts.predict_long(nets['long'],runtime,model['normal_transform'])
    x,ok=short_physics.features(g,f,c,positions)
    sp=readouts.predict_short(nets['short'],x,ok)
    return replay(inp,runtime['motion_bin'],g['time_ns'],lp,sp,model)


def evaluate(inputs,visual,model_folder,protocol,out,role='CHECK'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    verify_source();g=load(Path(inputs)/(role+'_gnss.npz'))
    camera=align_visual_to_gnss(load(visual),g['time_ns'])
    np.savez_compressed(out/'ALIGNED_VISUAL.npz',**camera)
    cases,positions=cases_and_positions(g,protocol)
    js(out/'ATTACK_CASES.json',cases)
    model,nets=frozen_camera(model_folder)
    summary=[]
    for name in ('IMU','STEREO'):
        print('Matched %s replay: 384 attacks and one clean history'%name,flush=True)
        trace=imu_decisions(inputs,role,positions) if name=='IMU' else detect_camera(g,camera,positions,model,nets)
        np.savez_compressed(out/(name+'_DECISIONS.npz'),**trace)
        totals,rows=metrics(trace,cases,g['time_ns'][0],g['time_ns'][-1])
        totals=dict(method=name,**totals);summary.append(totals)
        js(out/(name+'_CASE_METRICS.json'),rows)
        print(json.dumps(totals,indent=2),flush=True)
    import pandas as pd
    pd.DataFrame(summary).to_csv(out/'SENSOR_COMPARISON.csv',index=False)
    js(out/'RESULTS.json',summary)
    return summary
