"""Calibration-only targets and an unchanged causal-factor construction."""
import numpy as np
from src.imu.factors import causal_prefix, interval_factors
from src.data.urbannav_reference import exact_reference, enu_from_body


def startup_gyro(imu, reference, config):
    t=imu['time_ns'];rt=reference['time_ns']
    ix=np.searchsorted(rt,t,side='right')-1;safe=np.maximum(ix,0)
    speed=np.linalg.norm(reference['velocity_body_mps'],axis=1)
    mask=(ix>=0)&(t<t[0]+int(config['startup_window_s']*1e9))
    mask&=(t-rt[safe]>=0)&(t-rt[safe]<=int(config['reference_label_age_s']*1e9))
    mask&=(speed[safe]<config['startup_max_reference_speed_mps'])
    mask&=np.isin(reference['quality'][safe],config['reference_quality_codes'])
    if mask.sum()<config['startup_min_samples']:
        raise ValueError('Insufficient reference-supported quiet calibration startup; gyro centering not guessed')
    zero=np.median(imu['omega_radps'][mask],axis=0)
    return zero,dict(samples=int(mask.sum()),reference_role='CALIBRATION_ONLY',
        estimator='COMPONENTWISE_MEDIAN',bias_radps=zero.tolist(),
        angular_rate_std_radps=np.std(imu['omega_radps'][mask],axis=0).tolist(),
        held_startup_refit=False)


def make_raw_factors(imu, receiver, gyro_zero, config, log=None):
    t=imu['time_ns'];q=receiver['time_ns'];keep=q>=t[0]
    q=q[keep]
    if len(q)<3:raise ValueError('Insufficient receiver queries after the first IMU observation')
    prefix=causal_prefix(t,imu['measured_accel_mps2'],imu['omega_radps'],
        np.zeros(len(t),np.uint16),q,0,len(t),np.asarray(gyro_zero),
        hold_s=config['maximum_imu_age_s'],force_history_s=1.,
        min_force_samples=config['force_history_min_samples'],log=log)
    dummy=dict(bias=[0.,0.,0.],cov=(np.eye(3)*1e-6).tolist(),quantile=1.)
    factors=interval_factors(prefix,dummy,1.)
    return factors,prefix,{k:np.asarray(v)[keep] for k,v in receiver.items()}


def calibration_targets(reference, factors, prefix, span_in_body_m, gravity_mps2, quality_codes):
    ref,exact=exact_reference(reference,factors['time_ns'])
    R=enu_from_body(ref['roll_pitch_heading_deg'])
    omega=prefix['omega']
    # body_T_SPAN locates the SPAN reference origin in the Xsens body frame.
    # v_SPAN = v_body_origin + R (omega x r_body_to_SPAN).
    v=np.einsum('nij,nj->ni',R,ref['velocity_body_mps']-np.cross(omega,np.asarray(span_in_body_m)))
    a=factors['anchor_index'];h=factors['actual_duration_s']
    increment=v-v[a]+np.array([0.,0.,gravity_mps2])*h[:,None]
    target=np.einsum('nji,nj->ni',R[a],increment)
    valid=factors['available']&exact&exact[a]&np.isfinite(target).all(1)
    valid&=np.isin(ref['quality'],quality_codes)&np.isin(ref['quality'][a],quality_codes)
    relative=np.einsum('nji,njk->nik',R[a],R)
    diff=np.einsum('nji,njk->nik',relative,factors['delta_R'])
    cosine=np.clip((np.trace(diff,axis1=1,axis2=2)-1)/2,-1,1)
    return target,valid,np.rad2deg(np.arccos(cosine)),ref,R


def apply_force_model(factors, model):
    out={k:np.asarray(v).copy() for k,v in factors.items()}
    out['beta_corrected_mps']=out['beta_raw_mps']-np.einsum('nij,j->ni',out['bias_response_J_seconds'],model['bias'])
    out['beta_corrected_mps'][~out['available']]=np.nan
    h=out['actual_duration_s']
    out['uncertainty_region_shape_m2ps2']=h[:,None,None]**2*float(model['quantile'])**2*np.asarray(model['cov'])
    return out


def fit_force_model(factors,target,valid,config):
    t=factors['time_ns'];cut=int(t[0])+int(config['fit_fraction']*(int(t[-1])-int(t[0])))
    fit=valid&(t<cut);check=valid&(t>=cut)
    if fit.sum()<config['minimum_fit_intervals'] or check.sum()<config['minimum_check_intervals']:
        raise ValueError('Insufficient eligible calibration fit/check intervals; reference quality rule was not relaxed')
    J=factors['bias_response_J_seconds'];raw=factors['beta_raw_mps'];h=factors['actual_duration_s']
    design=J[fit]/h[fit,None,None]
    response=(raw[fit]-target[fit])/h[fit,None]
    A=design.reshape(-1,3);b=response.reshape(-1)
    bias,_,rank,s=np.linalg.lstsq(A,b,rcond=None)
    if rank!=3 or not np.isfinite(bias).all():raise ValueError('Force correction is not identifiable')
    residual=(raw-target-np.einsum('nij,j->ni',J,bias))/np.maximum(h[:,None],1e-12)
    cov=np.cov(residual[fit],rowvar=False)+np.eye(3)*config['covariance_ridge_m2ps4']
    precision=np.linalg.inv(cov)
    distances=np.sqrt(np.maximum(0.,np.einsum('ni,ij,nj->n',residual[fit],precision,residual[fit])))
    quantile=max(float(np.quantile(distances,config['region_quantile'])),1e-6)
    model=dict(bias=bias.tolist(),cov=cov.tolist(),quantile=quantile,
        interpretation='Fixed effective force correction and empirical residual-rate region; no formal coverage guarantee.',
        fit_cutoff_ns=cut,fit_intervals=int(fit.sum()),check_intervals=int(check.sum()),
        design_rank=int(rank),design_condition=float(s[0]/s[-1]))
    uncorrected=(raw-target)/np.maximum(h[:,None],1e-12)
    return model,residual,uncorrected,fit,check


def residual_summary(values,mask):
    norms=np.linalg.norm(values[mask],axis=1)
    if not len(norms):return dict(rows=0)
    return dict(rows=len(norms),median_norm_mps2=float(np.median(norms)),
        p95_norm_mps2=float(np.quantile(norms,.95)),rms_norm_mps2=float(np.sqrt(np.mean(norms**2))))


def canonical_factors(factors):
    # UrbanNav body is RFU. The existing TEX-CUP native-to-FRD mapping implies
    # native LFDown; the documented proper rotation is diag(-1,+1,-1).
    C=np.diag([-1.,1.,-1.]);out={k:np.asarray(v).copy() for k,v in factors.items()}
    for k in ('beta_raw_mps','beta_corrected_mps'):
        out[k]=out[k]@C.T
    for k in ('bias_response_J_seconds','delta_R','uncertainty_region_shape_m2ps2'):
        out[k]=np.einsum('ij,njk,kl->nil',C,out[k],C.T)
    return out
