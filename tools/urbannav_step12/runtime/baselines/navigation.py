"""Independent finite-memory GNSS/IMU consistency, without a navigation KF.

Native IMU is reduced causally. Past GNSS velocity anchors a finite inertial
prediction; velocity/displacement residuals are formed in the anchor frame.
No proposed factor, drift bank, protected scale or learned motion prior enters.
"""
import numpy as np
WINDOWS=(5.,15.,30.,60.)
BASE_NAMES=('speed','speed_change','GNSS_course_rate','IMU_forward_acceleration','IMU_left_acceleration','IMU_yaw_rate','force_norm_minus_g','gyro_norm','position_scale','velocity_uncertainty','actual_interval','moving_anchor')
FEATURE_NAMES=BASE_NAMES+tuple('h%d_%s'%(h,n) for h in WINDOWS for n in ('dv_forward','dv_left','dp_forward_per_s','dp_left_per_s','q_dv_forward','q_dv_left','q_dp_forward_per_s','q_dp_left_per_s','course_lateral','q_course_lateral','supported'))

def unit(x):
    x=np.asarray(x,float);n=float(np.linalg.norm(x))
    if not np.isfinite(n) or n<1e-10:raise ValueError('Undefined inertial direction')
    return x/n

def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi

def sensor_basis(up):
    e=np.array([1.,0.,0.]);e-=up*np.dot(e,up)
    if np.linalg.norm(e)<.1:e=np.array([0.,1.,0.]);e-=up*np.dot(e,up)
    e=unit(e);return np.stack([e,np.cross(up,e)],axis=1)

def rotate(v,angle):
    c=np.cos(angle);s=np.sin(angle);return np.stack([c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1]],axis=-1)

def startup(imu,seconds=8.):
    m=(imu['time_ns']<=int(imu['time_ns'][0])+int(seconds*1e9))&imu['valid']
    if m.sum()<100:raise ValueError('Insufficient trusted calibration startup')
    if 'available_time_ns' in imu:m &= imu['available_time_ns']<=int(imu['time_ns'][0])+int(seconds*1e9)
    return dict(up_sensor=unit(np.median(imu['force_mps2'][m],axis=0)).tolist(),gyro_bias_radps=np.median(imu['gyro_radps'][m],axis=0).tolist(),startup_samples=int(m.sum()))

def causal_interval_samples(imu,a,b,age_s):
    t=imu['time_ns'];age=int(age_s*1e9)
    lo=max(0,int(np.searchsorted(t,int(a)-age,side='left')));hi=int(np.searchsorted(t,b,side='left'))
    ix=np.arange(lo,hi)
    if 'available_time_ns' in imu:ix=ix[imu['available_time_ns'][ix]<=b]
    if not len(ix):return None
    ts=t[ix];left=np.maximum(ts,a);right=np.minimum(np.r_[ts[1:],b],np.minimum(ts+age,b));m=right>left
    ix,left,right=ix[m],left[m],right[m]
    if not len(ix) or not imu['valid'][ix].all() or left[0]!=a or right[-1]!=b or np.any(left[1:]!=right[:-1]):return None
    return ix,(right-left).astype(float)/1e9

def intervals(g,imu,cal,settings):
    q=g['time_ns'];n=len(q);values=np.zeros((n,6));ok=np.zeros(n,bool)
    up=np.asarray(cal['up_sensor'],float).copy();bias=np.asarray(cal['gyro_bias_radps'])
    for k in range(1,n):
        if 'factor_support' in imu and not imu['factor_support'][k]:continue
        dt=(int(q[k])-int(q[k-1]))/1e9
        if dt<=0 or dt>settings['maximum_GNSS_gap_s']:continue
        support=causal_interval_samples(imu,int(q[k-1]),int(q[k]),settings['maximum_imu_age_s'])
        if support is None:continue
        ix,wts=support
        f=(wts[:,None]*imu['force_mps2'][ix]).sum(0)/dt
        w=(wts[:,None]*imu['gyro_radps'][ix]).sum(0)/dt-bias
        angle=-w*dt;theta=float(np.linalg.norm(angle))
        if theta>1e-12:
            axis=angle/theta;up=up*np.cos(theta)+np.cross(axis,up)*np.sin(theta)+axis*np.dot(axis,up)*(1-np.cos(theta))
        fn=float(np.linalg.norm(f));up=unit(up)
        if 9.1<fn<10.5 and np.linalg.norm(w)<settings['tilt_correction_max_gyro_radps']:
            a=1-np.exp(-dt/settings['tilt_time_constant_s']);up=unit((1-a)*up+a*f/fn)
        values[k,:2]=f@sensor_basis(up);values[k,2]=np.dot(w,up);values[k,3]=fn
        values[k,4]=np.linalg.norm(w);values[k,5]=dt;ok[k]=True
    return dict(time_ns=q.copy(),values=values,available=ok)

def mean_velocity(g,p,span=3):
    p=np.asarray(p,float);b,n,_=p.shape;v=np.zeros_like(p);good=np.zeros(n,bool);duration=np.ones(n);noise=np.ones(n)
    # A trailing GNSS secant is an interval-average velocity, not an endpoint velocity.
    t=g['time_ns'];broken=np.r_[0,np.cumsum((~g['usable'][1:])|(~g['usable'][:-1])|(np.diff(t)>2_500_000_000))]
    for k in range(span,n):
        a=k-span;dt=(int(t[k])-int(t[a]))/1e9
        if broken[k]!=broken[a] or dt<=0:continue
        v[:,k]=(p[:,k]-p[:,a])/dt;good[k]=True;duration[k]=dt;noise[k]=np.sqrt(g['position_scale_m'][k]**2+g['position_scale_m'][a]**2)/dt
    return v,good,duration,np.maximum(noise,.005)

def calibrate(g,imu,settings,fit_mask=None):
    cal=startup(imu,settings['startup_s']);raw=intervals(g,imu,cal,settings);v,vg,_,_=mean_velocity(g,g['position_EN_m'][None]);v=v[0];speed=np.linalg.norm(v,axis=1);dt=np.r_[1.,np.diff(g['time_ns'])/1e9];dv=np.r_[0.,np.diff(speed)]/dt
    target=np.c_[dv,speed*raw['values'][:,2]];m=raw['available']&vg&np.r_[False,vg[:-1]]&(speed>1.)&(speed<45.)&(np.abs(dv)<6.)&(np.abs(raw['values'][:,2])<.6)
    if fit_mask is not None:m &= np.asarray(fit_mask,bool)
    if m.sum()<40:raise ValueError('Need 40 moving normal calibration intervals')
    a=raw['values'][m,:2];b=target[m];u,s,vt=np.linalg.svd((a-a.mean(0)).T@(b-b.mean(0)));rot=u@np.diag([1.,np.linalg.det(u@vt)])@vt
    # Fixed normal-only mounting, force offset and a bounded conventional lever arm.
    transformed=raw['values'][:,:2]@rot;omega=raw['values'][:,2];odot=np.r_[0.,np.diff(omega)]/dt
    lever=np.zeros((len(dt),2,2));lever[:,0,0]=-omega**2;lever[:,1,1]=-omega**2;lever[:,0,1]=-odot;lever[:,1,0]=odot
    design=np.concatenate([np.broadcast_to(np.eye(2),(len(dt),2,2)),lever],axis=2)[m].reshape(-1,4);y=(target-transformed)[m].reshape(-1)
    ridge=np.diag([1e-4,1e-4,25.,25.]);coef=np.linalg.solve(design.T@design+ridge,design.T@y);coef[2:]=np.clip(coef[2:],-2.,2.)
    fitted=transformed+coef[:2]+np.einsum('nij,j->ni',lever,coef[2:]);residual=fitted[m]-target[m]
    return dict(cal,sensor_to_vehicle=rot.tolist(),force_offset_mps2=coef[:2].tolist(),antenna_offset_m=coef[2:].tolist(),mounting_fit_rows=int(m.sum()),mounting_singular_values=s.tolist(),normal_median_acceleration_residual_mps2=float(np.median(np.linalg.norm(residual,axis=1))),settings=settings,source='Normal FIT GNSS/IMU only; no reference trajectory or proposed calibration')

def physical(g,imu,cal):
    a=intervals(g,imu,cal,cal['settings']);t=(g['time_ns']-int(g['time_ns'][0]))/1e9;n=len(t);body=a['values'].copy();body[:,:2]=body[:,:2]@np.asarray(cal['sensor_to_vehicle'])+np.asarray(cal['force_offset_mps2']);dt=np.r_[0.,np.diff(t)];w=body[:,2];wd=np.r_[0.,np.diff(w)]/np.maximum(dt,1e-6);lf,ll=cal['antenna_offset_m'];body[:,0]+=-w*w*lf-wd*ll;body[:,1]+=wd*lf-w*w*ll
    vel=np.zeros((n,2));moment=np.zeros((n,2));direction=np.zeros((n,2));yaw=np.zeros(n);segment=np.zeros(n,int);accel=np.zeros((n,2));seg=0
    for k in range(1,n):
        if not a['available'][k]:seg+=1;segment[k]=seg;continue
        segment[k]=seg;ymid=yaw[k-1]+w[k]*dt[k]/2;yaw[k]=yaw[k-1]+w[k]*dt[k];accel[k]=rotate(body[k,:2],ymid)
        vel[k]=vel[k-1]+accel[k]*dt[k];moment[k]=moment[k-1]+accel[k]*dt[k]*(t[k]+t[k-1])/2;direction[k]=direction[k-1]+np.array([np.cos(ymid),np.sin(ymid)])*dt[k]
    return dict(time_ns=g['time_ns'],t=t,body=body,acceleration_local=accel,velocity_integral=vel,moment_integral=moment,direction_integral=direction,segment=segment,available=a['available'])

def residuals(g,phys,positions,settings):
    p=np.asarray(positions,float);b,n,_=p.shape;v,vg,vd,vnoise=mean_velocity(g,p,settings['GNSS_velocity_span_rows']);span=settings['GNSS_velocity_span_rows'];t=phys['t'];A=phys['velocity_integral'];M=phys['moment_integral'];C=phys['direction_integral'];seg=phys['segment'];correction=np.zeros((n,2));average_yaw=np.zeros(n);supported=vg&phys['available']
    for k in range(span,n):
        a=k-span
        if seg[a]!=seg[k]:supported[k]=False;continue
        correction[k]=(M[k]-M[a]-t[a]*(A[k]-A[a]))/vd[k];d=C[k]-C[a];average_yaw[k]=np.arctan2(d[1],d[0])
    speed=np.linalg.norm(v,axis=2);course=np.arctan2(v[:,:,1],v[:,:,0]);features=np.zeros((b,n,len(FEATURE_NAMES)),np.float32);features[:,:,0]=speed
    dt=np.r_[1.,np.diff(t)];features[:,1:,1]=np.diff(speed,axis=1)/dt[None,1:];features[:,1:,2]=wrap(np.diff(course,axis=1))/dt[None,1:]
    features[:,:,3:8]=phys['body'][None,:,0:5];features[:,:,6]-=9.80665;features[:,:,8]=g['position_scale_m'][None];features[:,:,9]=vnoise[None];features[:,:,10]=dt[None];features[:,:,11]=speed>.5
    grouped={}
    for wi,h in enumerate(settings['windows_s']):
        raw=np.zeros((b,n,4));quality=np.zeros_like(raw);course_lateral=np.zeros((b,n,1));course_quality=np.zeros_like(course_lateral);course_ok=np.zeros((b,n),bool);ok=np.zeros((b,n),bool)
        for k in range(n):
            a=int(np.searchsorted(t,t[k]-h,side='right')-1)
            if a<span or a>=k or not supported[k] or not supported[a] or seg[a]!=seg[k]:continue
            elapsed=t[k]-t[a]
            if elapsed>h+settings['maximum_GNSS_gap_s']:continue
            angle=course[:,a]-average_yaw[a];integ=A[k]-A[a]+correction[a]-correction[k];disp=correction[a]*elapsed+t[k]*(A[k]-A[a])-(M[k]-M[a])
            observed_v=v[:,k]-v[:,a];observed_p=p[:,k]-p[:,a]-v[:,a]*elapsed
            rv=rotate(observed_v-rotate(np.broadcast_to(integ,(b,2)),angle),-course[:,a]);rp=rotate(observed_p-rotate(np.broadcast_to(disp,(b,2)),angle),-course[:,a])/elapsed
            low=speed[:,a]<settings['heading_min_speed_mps']
            if low.any():
                rv[low,0]=np.linalg.norm(observed_v[low],axis=1)-np.linalg.norm(integ);rv[low,1]=0.;rp[low,0]=(np.linalg.norm(observed_p[low],axis=1)-np.linalg.norm(disp))/elapsed;rp[low,1]=0.
            predicted_course=course[:,a]+wrap(average_yaw[k]-average_yaw[a]);nhc=rotate(v[:,k],-predicted_course)[:,1];nhc[low]=0.;course_ok[:,k]=~low;course_lateral[:,k,0]=nhc;course_quality[:,k,0]=nhc/max(.01,float(np.hypot(vnoise[k],vnoise[a])));raw[:,k]=np.c_[rv,rp];sv=max(.01,float(np.hypot(vnoise[k],vnoise[a])));sp=max(.01,float(np.sqrt(g['position_scale_m'][k]**2+g['position_scale_m'][a]**2+elapsed**2*vnoise[a]**2)/elapsed));quality[:,k]=raw[:,k]/np.array([sv,sv,sp,sp]);ok[:,k]=True
        grouped[str(int(h))]=dict(raw=raw,quality=quality,course=course_lateral,course_quality=course_quality,course_available=course_ok,available=ok)
        offset=len(BASE_NAMES)+wi*11;features[:,:,offset:offset+4]=raw;features[:,:,offset+4:offset+8]=quality;features[:,:,offset+8:offset+9]=course_lateral;features[:,:,offset+9:offset+10]=course_quality;features[:,:,offset+10]=ok
    available=supported[None]&np.logical_or.reduce([x['available'] for x in grouped.values()])&(t[None]>=settings['warmup_s']);history_supported=np.broadcast_to(supported,(b,n)).copy()
    return dict(time_ns=g['time_ns'],features=features,available=available,history_supported=history_supported,groups=grouped)

def fit_whitener(rep,key,view,quality):
    obj=rep['groups'][key];cols={'velocity':[0,1],'position':[2,3],'joint':[0,1,2,3],'course':[0]}[view];channel=('course_quality' if quality else 'course') if view=='course' else ('quality' if quality else 'raw');x=obj[channel][0][:,cols];x=x[(obj['course_available'] if view=='course' else obj['available'])[0]]
    if len(x)<100:raise ValueError('Insufficient normal residual calibration')
    center=np.median(x,axis=0);scale=np.maximum(1.4826*np.median(np.abs(x-center),axis=0),1e-3);y=np.clip((x-center)/scale,-6.,6.);cov=np.cov(y.T);cov=np.atleast_2d(cov);cov=.9*cov+.1*np.eye(len(cols));chol=np.linalg.cholesky(cov+np.eye(len(cols))*1e-6)
    return dict(window=key,view=view,quality=quality,columns=cols,center=center.tolist(),scale=scale.tolist(),cholesky=chol.tolist(),normal_rows=len(x))

def statistical_input(rep,model):
    g=rep['groups'][model['window']];channel=('course_quality' if model['quality'] else 'course') if model['view']=='course' else ('quality' if model['quality'] else 'raw');x=g[channel][:,:,model['columns']];shape=x.shape;x=(x-np.asarray(model['center']))/np.asarray(model['scale']);z=np.linalg.solve(np.asarray(model['cholesky']),x.reshape(-1,shape[-1]).T).T.reshape(shape)
    return dict(time_ns=rep['time_ns'],innovation=z,available=(g['course_available'] if model['view']=='course' else g['available'])&rep['available'])
