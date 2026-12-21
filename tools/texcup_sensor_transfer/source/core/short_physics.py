"""Frozen short physical features; labels and reference are not inputs."""
import numpy as np
def kernel_integral(left,right,a,b,c,d):
    # Recent mean velocity over[a,b] minus earlier mean over[c,d].
    def primitive(x,l,r):return -.5*(np.maximum(r-x,0.)**2-np.maximum(l-x,0.)**2)/(r-l)
    return (primitive(right,a,b)-primitive(left,a,b))-(primitive(right,c,d)-primitive(left,c,d))

def force_intervals(factor,context):
    f=np.zeros_like(factor['beta_corrected_mps'],dtype=float)
    f[1:]=np.einsum('nij,nj->ni',context['R'][:-1],factor['beta_corrected_mps'][1:])
    good=factor['available'].astype(bool)&(factor['anchor_index']==np.maximum(np.arange(len(f))-1,0))
    good&=np.isfinite(f).all(axis=1)&(factor['actual_duration_s']>0.)&(factor['actual_duration_s']<=2.5)
    return f,good

def geometry(g,factor,context,horizon=3,aggregate=3,velocity_average=2):
    t=np.asarray(g['time_ns'],np.int64);n=len(t);f,fgood=force_intervals(factor,context)
    out=[]
    for k in range(n):
        if not context['ready'][k]:continue
        qs=np.arange(k-aggregate+1,k+1)
        earliest=int(qs[0]-horizon-velocity_average)
        if earliest<0:continue
        if context['segment'][earliest]!=context['segment'][k]:continue
        force=[];endpoint=[];gnss_scale=[];imu_bound=[];moments=[];valid=True
        for q in qs:
            b=q;a=q-velocity_average;d=q-horizon;c=d-velocity_average
            if not (t[b]>t[a]>=t[d]>t[c]):valid=False;break
            if not np.all(g['usable'][[a,b,c,d]]):valid=False;break
            ix=np.arange(c+1,b+1)
            if not np.all(fgood[ix]):valid=False;break
            # All integration times are relative to current output, not large
            # floating epoch numbers. Kernels integrate interval means.
            ts=(t[np.arange(c,b+1)]-t[k])/1e9;dt=np.diff(ts)
            abcd=(float((t[a]-t[k])/1e9),float((t[b]-t[k])/1e9),float((t[c]-t[k])/1e9),float((t[d]-t[k])/1e9))
            weight=kernel_integral(ts[:-1],ts[1:],*abcd)/dt
            if np.min(weight)<-1e-8 or np.max(weight)>1+1e-8:raise ValueError('Invalid force kernel')
            force.append(np.sum(weight[:,None]*f[ix],axis=0))
            moments.append(float(np.sum(weight*dt)))
            endpoint.append([a,b,c,d])
            sig=np.maximum(g['position_scale_m'][[a,b,c,d]],.02)
            da=(t[b]-t[a])/1e9;db=(t[d]-t[c])/1e9
            gnss_scale.append(np.sqrt((sig[0]**2+sig[1]**2)/da**2+(sig[2]**2+sig[3]**2)/db**2))
            shapes=factor['uncertainty_region_shape_m2ps2'][ix]
            axes=np.sqrt(np.maximum(0.,np.linalg.eigvalsh(shapes)[...,-1]))
            imu_bound.append(float(np.sum(np.abs(weight)*axes)))
        if not valid:continue
        up=context['up'][k];axis=np.eye(3)[np.argmin(np.abs(up))]
        e1=axis-up*(axis@up);e1/=np.linalg.norm(e1)
        plane=np.c_[e1,np.cross(up,e1)]
        u=np.asarray(force)@plane
        moment=np.asarray(moments);Q0=(moment/np.linalg.norm(moment))[:,None]
        age=(t[qs]-t[k])/1e9;design=np.c_[moment,age,age**2]
        U,s,_=np.linalg.svd(design/np.maximum(np.linalg.norm(design,axis=0),1e-12),full_matrices=False)
        Q2=U[:,s>1e-9*s[0]]
        out.append(dict(k=k,indices=np.asarray(endpoint),imu=u,gnss_scale=np.asarray(gnss_scale),
            moment_s=moment,Q0=Q0,Qpoly=Q2,
            imu_conditional_error_bound=np.asarray(imu_bound),
            low_motion_fraction=float(np.mean(context['low_motion_score'][qs]>.95)),
            context_age_s=(int(t[k])-int(context['gravity_context_time_ns'][k]))/1e9,
            raw_history_s=(int(t[k])-int(t[earliest]))/1e9))
    return out

def score(positions,times,geometry,mode='profile'):
    p=np.asarray(positions,float)
    if p.ndim==2:p=p[None]
    scores=np.full((len(p),len(times)),np.nan)
    rms=np.full_like(scores,np.nan);amplitude=np.full_like(scores,np.nan);bank=np.full_like(scores,np.nan)
    for w in geometry:
        ix=w['indices'];a,b,c,d=ix.T
        da=(times[b]-times[a])/1e9;db=(times[d]-times[c])/1e9
        observed=(p[:,b]-p[:,a])/da[None,:,None]-(p[:,d]-p[:,c])/db[None,:,None]
        if not np.isfinite(observed).all():raise ValueError('Nonfinite supported GNSS endpoint')
        target=w['imu'];ng=np.linalg.norm(observed,axis=-1);ni=np.linalg.norm(target,axis=-1)
        if mode.startswith('center') or mode=='protected':
            q=w['Q0'];v=observed-np.einsum('ni,kij->knj',q,np.einsum('ni,knj->kij',q,observed))
            u=target-q@(q.T@target)
            A=np.sum(v*u[None],axis=(1,2));B=np.sum(v[:,:,0]*u[None,:,1]-v[:,:,1]*u[None,:,0],axis=1)
            denom=np.hypot(A,B);co=np.divide(A,denom,out=np.ones_like(A),where=denom>1e-12);si=np.divide(B,denom,out=np.zeros_like(B),where=denom>1e-12)
            rotated=np.stack([co[:,None]*v[:,:,0]-si[:,None]*v[:,:,1],si[:,None]*v[:,:,0]+co[:,None]*v[:,:,1]],axis=-1)
            residual=rotated-u[None];J0=np.sum(residual**2,axis=(1,2))
            if mode=='protected':
                Q=w['Qpoly'];r=residual-np.einsum('ni,kij->knj',Q,np.einsum('ni,knj->kij',Q,residual))
                J1=np.sum(r*r,axis=(1,2));s=np.sqrt(np.maximum(0.,J0-J1)/len(target))
                vp=observed-np.einsum('ni,kij->knj',Q,np.einsum('ni,knj->kij',Q,observed));up=target-Q@(Q.T@target)
                ap=np.sum(vp*up[None],axis=(1,2));bp=np.sum(vp[:,:,0]*up[None,:,1]-vp[:,:,1]*up[None,:,0],axis=1)
                e=np.sum(vp*vp,axis=(1,2))+np.sum(up*up)-2*np.hypot(ap,bp)
                bank[:,w['k']]=np.sqrt(np.maximum(0.,e)/max(1,len(target)-Q.shape[1]))
            else:s=np.sqrt(J0/len(target))
        elif mode=='norm':error=np.abs(ng-ni[None,:]);s=np.sqrt(np.mean(error**2,axis=1))
        elif mode=='profile':
            # Profile one common planar rotation; no reference heading.
            A=np.sum(observed*target[None],axis=(1,2))
            B=np.sum(observed[:,:,0]*target[None,:,1]-observed[:,:,1]*target[None,:,0],axis=1)
            squared=np.sum(observed**2,axis=(1,2))+np.sum(target**2)-2*np.hypot(A,B)
            s=np.sqrt(np.maximum(squared,0.)/len(target))
        else:raise ValueError(mode)
        scores[:,w['k']]=s;rms[:,w['k']]=np.sqrt(np.mean(ng**2,axis=1));amplitude[:,w['k']]=np.sqrt(np.mean(ni**2))
    return dict(raw_error_mps=scores,bank_scale_mps=bank,GNSS_increment_rms_mps=rms,IMU_increment_rms_mps=amplitude,available=np.isfinite(scores))

def checks():
    # Constant acceleration must give the same averaged-velocity increment.
    left=np.arange(-7.,0.);right=left+1.
    w=kernel_integral(left,right,-2.,0.,-7.,-5.)
    result={'triangular_kernel_integral_equals_midpoint_difference':abs(w.sum()-5.)<1e-12,
            'kernel_nonnegative':bool((w>=0).all()),'kernel_max_at_most_one':bool((w<=1).all())}
    rng=np.random.default_rng(20261128);x=rng.normal(size=(5,2));angle=.7
    R=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    y=x@R;A=np.sum(x*y);B=np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0])
    e=np.sum(x*x)+np.sum(y*y)-2*np.hypot(A,B)
    result['profiled_planar_rotation_exact_identity']=abs(e)<1e-12
    if not all(result.values()):raise RuntimeError(str(result))
    return {k:bool(v) for k,v in result.items()}
def features(g,f,context,positions):
    geom=geometry(g,f,context,3,5)
    protected=score(positions,g['time_ns'],geom,'protected');center=score(positions,g['time_ns'],geom,'center_profile')
    ok=protected['available'];n=len(g['time_ns']);low=np.zeros(n)
    for w in geom:low[w['k']]=w['low_motion_fraction']
    t=g['time_ns'];dt=np.r_[1.,np.diff(t)/1e9]
    speed=np.zeros(positions.shape[:2]);speed[:,2:]=np.linalg.norm((positions[:,2:]-positions[:,:-2])/((t[2:]-t[:-2])/1e9)[None,:,None],axis=-1)
    ng=protected['GNSS_increment_rms_mps'];ni=protected['IMU_increment_rms_mps'];bank=protected['bank_scale_mps'];ce=center['raw_error_mps'];pe=protected['raw_error_mps']
    def broad(v):return np.broadcast_to(v,ok.shape)
    raw=[ng,ni,np.abs(ng-ni),speed,broad(g['position_scale_m']),broad(low),ok.astype(float),broad(np.minimum(dt,5.))]
    # Fixed physical unit .03m/s is a numerical compression unit, not a fitted confidence bound.
    raw += [ce/.03,pe/.03,bank/.03,ce/np.maximum(bank,.03),pe/np.maximum(bank,.03)]
    x=np.stack([np.log1p(np.maximum(v,0.)) if i not in [5,6,7] else v for i,v in enumerate(raw)],axis=-1)
    x=np.nan_to_num(x,nan=0.,posinf=20.,neginf=0.);x=np.clip(x,0.,20.).astype(np.float32)
    x[~ok]=0.
    return x,ok
