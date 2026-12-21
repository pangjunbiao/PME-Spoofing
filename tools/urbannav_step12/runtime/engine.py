"""Source-selected comparators, normal-only fitting, no attack labels."""
from pathlib import Path
import json
import numpy as np
from baselines import navigation as nav,statistics as stats,networks
from published import native,ma_gls,legacy_pads,legacy_motion

HERE=Path(__file__).resolve().parent
MA_CONFIG=dict(minimum_heading_speed_mps=.5,covariance_floor=1e-6,covariance_shrinkage=.1,
               mahony_kp=1.,mahony_ki=.3,maximum_imu_age_s=.02)

def load(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}

def startup_imu(imu,source_startup):
    end=int(source_startup['calibration_available_ns']);t=imu['time_ns']
    m=(t>=int(source_startup['start_ns']))&(t<end)&imu['valid']&(imu['available_time_ns']<=end)
    ix=np.flatnonzero(m)
    if len(ix)<100:raise ValueError('Trusted native startup unavailable')
    # The native startup is IMU-only. It is not a reference trajectory.
    return native.unit(np.mean(imu['force_mps2'][ix],axis=0)),np.asarray(source_startup['correction_radps'])

def ma_native(g,imu,factors,startup,log=lambda *x:None):
    """Reuse exact, unlearned native SO(3) integrals; independently filter tilt.

    No corrected PME force factor, context classifier, reference trajectory,
    protected evidence or learned feature enters this adapter.
    """
    q=g['time_ns'];t=imu['time_ns'];up0,bg=startup_imu(imu,startup)
    up=np.full((len(q),3),np.nan);yaw=np.zeros(len(q));u=up0.copy();bias=np.zeros(3)
    good=factors['valid'].astype(bool).copy();up[0]=u
    for k in range(1,len(q)):
        if good[k]:
            support=nav.causal_interval_samples(imu,int(q[k-1]),int(q[k]),.02)
            if support is None:raise ValueError('Native support differs from verified raw factors')
            indices,durations=support
            for i,h in zip(indices,durations):
                f=imu['force_mps2'][i];w=imu['gyro_radps'][i]-bg
                e=np.cross(native.unit(f),u);bias-=MA_CONFIG['mahony_ki']*e*h
                angle=-(w-bias+MA_CONFIG['mahony_kp']*e)*h
                theta=float(np.linalg.norm(angle))
                if theta>1e-14:
                    axis=angle/theta;c=np.cos(theta);s=np.sin(theta)
                    u=native.unit(c*u+s*np.cross(axis,u)+(1-c)*axis*np.dot(axis,u))
            B=native.basis(up[k-1]);v=factors['delta_rotation'][k]@B[:,0]
            yaw[k]=yaw[k-1]+np.arctan2(v@B[:,1],v@B[:,0])
        else:u=up0.copy();bias[:]=0.;yaw[k]=0.
        up[k]=u
        if k%400==0:log('Independent native tilt: %d/%d GNSS intervals',k,len(q))
    return dict(time_ns=q.copy(),beta=factors['beta_raw_mps'].copy(),
        Jv=factors['force_correction_jacobian_s'].copy(),dR=factors['delta_rotation'].copy(),
        up=up,relative_yaw=yaw,available=good,duration_s=factors['duration_s'].copy())

def subset_g(g,mask):return {k:v[mask] for k,v in g.items()}
def subset_raw(r,mask):return {k:v[mask] if np.ndim(v)>0 and len(v)==len(mask) else v for k,v in r.items()}

def guards_from_normal(score,mask):
    x=np.asarray(score)[np.asarray(mask,bool)&np.isfinite(score)]
    if len(x)<30:raise ValueError('Too few supported normal fitting scores')
    level=max(0.,float(x.max()))
    return level+max(1e-6,level*1e-6)

def trim_rep(rep,mask):
    return dict(time_ns=rep['time_ns'][mask],features=rep['features'][:,mask],
        available=rep['available'][:,mask],history_supported=rep['history_supported'][:,mask],
        groups={key:{k:v[:,mask] for k,v in group.items()} for key,group in rep['groups'].items()})

def load_networks():
    import torch
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    settings=json.loads((HERE/'assets/source_config.json').read_text())
    selected=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    models={}
    for kind in ('MLP','CFC'):
        models[kind]=[networks.load_model(HERE/('assets/%s_seed%d.npz'%(kind,seed)),kind,56,
            selected[kind]['profile'],'cpu',settings['neural']['dropout']) for seed in (17,29,43)]
    return models

def physical_for(g,imu,cal):
    cal=dict(cal);cal.update(nav.startup(imu,cal['settings']['startup_s']))
    return nav.physical(g,imu,cal)

def pads_physical(ph):
    dt=np.r_[0.,np.diff(ph['time_ns'])/1e9];yaw=np.zeros(len(dt));middle=np.zeros(len(dt))
    for k in range(1,len(dt)):
        if ph['available'][k]:
            middle[k]=yaw[k-1]+.5*ph['body'][k,2]*dt[k]
            yaw[k]=yaw[k-1]+ph['body'][k,2]*dt[k]
    return dict(time_ns=ph['time_ns'].copy(),available=ph['available'].copy(),
        segment=ph['segment'].copy(),acceleration_local_mps2=ph['acceleration_local'].copy(),
        interval_heading_rad=middle,relative_yaw_rad=yaw)

def calibrate(g,imu,raw_ma,bounds,nets,log):
    config=json.loads((HERE/'assets/source_config.json').read_text())
    original=json.loads((HERE/'assets/BASELINE_CALIBRATION.json').read_text())
    neural=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    scaler=json.loads((HERE/'assets/NEURAL_TRAINING_SCALER.json').read_text())
    fit=(g['time_ns']>=bounds['fit_start_ns'])&(g['time_ns']<=bounds['fit_end_ns'])
    physical_fit=fit&(g['time_ns']>=bounds['fit_start_ns']+3000000000)
    cal=nav.calibrate(g,imu,config['physical'],physical_fit)
    ph=physical_for(g,imu,cal);rep=nav.residuals(g,ph,g['position_EN_m'][None],config['physical'])
    models={};audit={}
    for kind in ('CUSUM','EWMA','SR','DIRECT'):
        source=original['classical'][kind];ch=source['whitener']
        # Only the selected physical window and its trailing velocity anchor
        # enter this statistic. Keep that history inside the fitting span.
        margin_ns=int((float(ch['window'])+3.)*1e9)
        mask=fit&(g['time_ns']>=bounds['fit_start_ns']+margin_ns)
        fit_rep=trim_rep(rep,mask)
        white=nav.fit_whitener(fit_rep,ch['window'],ch['view'],ch['quality'])
        inp=nav.statistical_input(fit_rep,white)
        scores,_=stats.statistic(inp,kind,source['parameter'],source['persistence'])
        guard=guards_from_normal(scores,np.isfinite(scores))
        models[kind]=dict(whitener=white,parameter=source['parameter'],persistence=source['persistence'],guard=guard)
        audit[kind]=dict(normal_rows=int(np.isfinite(scores).sum()),working_parameter_search=False)
        log('Normal calibration: %s; %d scores',kind,audit[kind]['normal_rows'])
    for kind in ('MLP','CFC'):
        scores=networks.predict(rep,scaler,nets[kind],neural[kind]['profile'],config['neural'],'cpu')
        mask=fit&(g['time_ns']>=bounds['fit_start_ns']+95000000000)
        guard=guards_from_normal(scores,np.broadcast_to(mask,scores.shape))
        models[kind]=dict(profile=neural[kind]['profile'],guard=guard,persistence=1)
        audit[kind]=dict(normal_rows=int(np.isfinite(scores[:,mask]).sum()),
            source_training_scaler_frozen=True,weights_frozen=True,architecture_search=False)
        log('Normal calibration: %s; %d scores',kind,audit[kind]['normal_rows'])
    # Source-selected Ma settings; all normal covariance/guard fits stay in FIT.
    gf=subset_g(g,fit);rf=subset_raw(raw_ma,fit)
    ma_cal=native.mounting_fit(gf,rf,MA_CONFIG)
    obs=ma_gls.observation_windows(gf,rf,gf['position_EN_m'][None],ma_cal,MA_CONFIG,5)
    cov=ma_gls.fit_covariance(gf,obs,5,MA_CONFIG)
    scores=ma_gls.statistics(gf,obs,cov,5,[0])[0]
    ma_guard=guards_from_normal(scores,np.isfinite(scores))
    models['MA']=dict(sensor_fit=ma_cal,covariance=cov,guard=ma_guard,window=5,order=0)
    audit['MA']=dict(normal_rows=int(np.isfinite(scores).sum()),nominal_budget_per_hour=5.,
        integer_fit_event_budget=int(np.floor(5*(bounds['fit_end_ns']-bounds['fit_start_ns'])/3.6e12)),
        order_or_window_search=False)
    source_pads=json.loads((HERE/'assets/SOURCE_PADS_O.json').read_text())
    pads_settings=dict(source_pads['variants']['PADS_O_BOUNDED_SCREENING_ADAPTED'],
        maximum_accepted_anchor_age_s=1e12,GP_length_grid_s=[15.],GP_nugget_grid=[.2],
        LODA_minimum_projections=55,LODA_maximum_projections=55)
    pp=pads_physical(ph);pf={k:v[fit] for k,v in pp.items()}
    pads_model,hist,trials=legacy_pads.fit(gf,pf,pads_settings)
    models['PADS']=dict(model=pads_model,settings=pads_settings)
    audit['PADS']=dict(normal_rows=pads_model['normal_rows'],fixed_length_s=15.,fixed_nugget=.2,
        projections=len(hist['bins']),GP_hyperparameter_search=False,anchor_expiry_cutoff=False)
    log('Normal calibration: MM-VIDC %d windows; PADS-O %d features',audit['MA']['normal_rows'],audit['PADS']['normal_rows'])
    return dict(independent_physical=cal,methods=models,source_training_scaler=scaler),hist,audit

def independent_replay(g,ph,positions,cal,nets,log=lambda *x:None):
    config=json.loads((HERE/'assets/source_config.json').read_text())
    rep=nav.residuals(g,ph,positions,config['physical']);traces={}
    for kind in ('CUSUM','EWMA','SR','DIRECT'):
        m=cal['methods'][kind];inp=nav.statistical_input(rep,m['whitener'])
        traces[kind]=stats.run(inp,kind,m['parameter'],m['persistence'],m['guard'])
    for kind in ('MLP','CFC'):
        m=cal['methods'][kind]
        score=networks.predict(rep,cal['source_training_scaler'],nets[kind],m['profile'],config['neural'],'cpu')
        traces[kind]=stats.trace(g['time_ns'],score,m['guard'])
    return traces

def ma_replay(g,raw,positions,cal):
    m=cal['methods']['MA'];M=m['window'];o=m['order']
    obs=ma_gls.observation_windows(g,raw,positions,m['sensor_fit'],MA_CONFIG,M)
    scores=ma_gls.statistics(g,obs,m['covariance'],M,[o])[o]
    return stats.trace(g['time_ns'],scores,m['guard'])

def pads_replay(g,physical,positions,cal,hist,log):
    settings=cal['methods']['PADS']['settings'];model=cal['methods']['PADS']['model']
    # No onset enters the detector. Reuse only an exactly identical observed
    # prefix, with its complete state, found directly from the input positions.
    starts=[]
    for p in positions[1:]:
        different=np.flatnonzero(np.any(p!=positions[0],axis=1))
        starts.append(int(different[0]) if len(different) else len(p))
    cache=legacy_pads.Kernels(settings)
    normal,states=legacy_pads.run(g,physical,settings,model,hist,cache=cache,checkpoint_indices=set(starts))
    b=len(positions);n=len(g['time_ns']);out={k:np.empty((b,n),dtype=normal[k].dtype) for k in ('alarm','available','score','raw_score')}
    for k in out:out[k][0]=normal[k]
    checks=[]
    for i,p in enumerate(positions[1:],1):
        gg=dict(g,position_EN_m=p);start=starts[i-1]
        tr,_=legacy_pads.run(gg,physical,settings,model,hist,cache=cache,start=start,
            initial_state=states[start],prefix=normal)
        if i in (1,49,193,384):
            full,_=legacy_pads.run(gg,physical,settings,model,hist,cache=cache)
            for key in ('alarm','available'):np.testing.assert_array_equal(tr[key],full[key])
            np.testing.assert_allclose(tr['raw_score'],full['raw_score'],atol=1e-10,rtol=1e-10,equal_nan=True)
            checks.append(dict(stream_index=i,full_replay_matches_prefix_state=True))
        for key in out:out[key][i]=tr[key]
        if i%24==0:log('PADS-O continuous replay: %d/384 histories',i)
    out['time_ns']=g['time_ns'];return out,checks
