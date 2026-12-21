"""Operational feature construction; no onset, labels or reference enter the math."""
import numpy as np
from src.reproduction import npz
from src.data.texcup import child,require
from src.data.operational_loader import load_rtk
from src.evidence import pme,short_physics
from src.evidence.mechanism import declared_span_check
from src.models import readouts
from src.training.calibrate import fit_normal_transform
REPS=('PROTECTED','ORDINARY','CONTEXT_FIXED')
def build_role(parent,role,records,floors,out,batch,log):
    d=parent/'foundation';rid=role['role_id'];g=load_rtk(d/'operational/RTK/normal'/(rid+'.npz'));f=npz(d/'factors'/(rid+'__1s.npz'));c=npz(d/'context'/(rid+'.npz'))
    geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c));ordered=[r for r in records if r['role_id']==rid and r['case_id']];spec=[None]+ordered;ids=np.asarray([rid]+[r['case_id'] for r in ordered]);folder=out/'representations/full';folder.mkdir(parents=True,exist_ok=True);files=[]
    for a in range(0,len(spec),batch):
        pos=[]
        for row in spec[a:a+batch]:
            x=g if row is None else load_rtk(child(parent,row['file']))
            for k in ('time_ns','usable','position_scale_m','receiver_mode'):require(np.array_equal(x[k],g[k]),'Operational geometry differs: '+k)
            pos.append(x['position_EN_m'])
        pos=np.asarray(pos);raw=pme.score_positions(pos,g['time_ns'],geom,floors);rt,t=pme.scheduled(raw,geom,g['time_ns']);sf,ok=short_physics.features(g,f,c,pos)
        record={'rt_'+k:v for k,v in rt.items()};record.update(long_time_ns=t,short_time_ns=g['time_ns'],stream_ids=ids[a:a+len(pos)],short_features=sf,short_available=ok)
        p=folder/(rid+'__batch_%04d.npz'%a);np.savez_compressed(p,**record);files.append(p);log('%s representations %d/%d complete histories',role['role'],a+len(pos),len(spec))
    return files,declared_span_check(g['position_EN_m'],g['time_ns'],geom,floors,role['role'],artifact_directory=out/'audit/F5_fixed_design'/rid)
def load_role(files):
    chunks=[npz(p) for p in files];return {k:chunks[0][k] if k.endswith('time_ns') else np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
def subset_normal(data):return {k:v if k.endswith('time_ns') else v[:1] for k,v in data.items()}
def runtime(data,rep,floors):
    r={k[3:]:v for k,v in data.items() if k.startswith('rt_')};r['time_ns']=data['long_time_ns']
    if rep=='ORDINARY':r['heading_first_protected']=r['heading_first_raw_v2']/r['null_scale']
    elif rep=='CONTEXT_FIXED':
        b=np.clip(np.nan_to_num(r['motion_bin'],nan=0.).astype(int),0,2);r['heading_first_protected']=r['heading_first_raw_v2']/np.asarray(floors['by_motion_bin'])[b]
    elif rep!='PROTECTED':raise ValueError(rep)
    return r
def fit_normal_models(data,role,floors):
    cut=int(role['first_GNSS_ns'])+int(.6*(int(role['last_GNSS_ns'])-int(role['first_GNSS_ns'])));out={}
    for rep in REPS:
        r=runtime(data,rep,floors);m=r['available'][0]&(r['time_ns']<=cut);out[rep]=fit_normal_transform(r['heading_first_protected'][0],r['motion_bin'][0],m,r['persistent_gain_min_eigenvalue'][0],r['remaining_rms'][0])
    return out
def long_inputs(data,rep,model,floors):
    r=runtime(data,rep,floors);inp=readouts.pack_inputs(r,model,'heading_first_protected',True);readouts.expose_quality_factors(inp,r,model)
    z=inp['z'];dt=np.r_[5.,np.diff(inp['time_ns'])/1e9]
    f=np.stack([np.clip(np.nan_to_num(z,nan=0.,posinf=12.,neginf=-12.),-12.,12.)/4.,np.nan_to_num(inp['quality'],nan=0.),inp['available'].astype(float),np.broadcast_to(np.minimum(dt,15.)/5.,z.shape),np.broadcast_to((dt>15.).astype(float),z.shape),inp['gain_factor'],inp['fit_factor']],axis=-1).astype(np.float32)
    return inp,f,r['motion_bin']
def short_inputs(data,rep):
    x=data['short_features']
    if rep=='MAGNITUDE':x=x.copy();x[:,:,8:]=0.
    elif rep!='PHYSICAL':raise ValueError(rep)
    return x,data['short_available']
