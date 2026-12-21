"""Raw-only causal sensor adapter; no PME/GSD/reference trajectory inputs.

Attitude gravity correction follows Mahony's IMU equations, independently
implemented and checked against Mayitzin/ahrs commit f462829... (MIT).
Full held-sample rotations/increments use the established unlearned SO(3)
preintegration primitive. Native logs, rather than a proposed learned feature,
are mandatory. Position-only injections and all original sensor timestamps stay.
"""
import hashlib
from pathlib import Path
import numpy as np
from .raw_preintegration import zoh_matrices, skew

NS = 1000000000
RAW_HASH = {'day_2019_05_09':'e57b7d40283fc6460136fc0b53e33f7e952f32aa858a312ee536cbc6aa9fd470',
            'day_2019_05_12':'50c0fd408667858eb2937750a1e735777a056c519c693e6c14a0ec8fbe31a82f'}


def unit(v):
    return np.asarray(v) / max(1e-12, float(np.linalg.norm(v)))


def basis(up):
    up = unit(up); x = np.array([1., 0., 0.]); x -= up*np.dot(up, x)
    if np.linalg.norm(x)<.1:
        x = np.array([0.,1.,0.]); x -= up*np.dot(up,x)
    x=unit(x)
    return np.column_stack((x,np.cross(up,x),up))


def rotate(v, a):
    c,s=np.cos(a),np.sin(a)
    return np.stack((c*v[...,0]-s*v[...,1],s*v[...,0]+c*v[...,1]),axis=-1)


def load_raw(root, day, raw_root=None):
    tag='2019May09-rover' if day.endswith('09') else '2019May12-rover'
    candidates=[]
    if raw_root is not None:candidates.append(Path(raw_root)/tag/'lord/lord_imu.log')
    candidates += [Path(root)/'data/TEX_CUP_GNSS_IMU_2Days'/tag/'lord/lord_imu.log',
                   Path(root)/'TEX_CUP_GNSS_IMU_2Days'/tag/'lord/lord_imu.log']
    matches=[p for p in candidates if p.is_file()]
    if not matches:raise ValueError('Original LORD log required for '+day+'; pass --raw-root. No legacy NPZ substitution.')
    p=matches[0];digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if digest!=RAW_HASH[day]:raise ValueError('Original LORD byte identity differs: '+str(p))
    a=np.loadtxt(str(p),comments='#',delimiter=',')
    t=np.rint((a[:,0]*604800.+a[:,1]+a[:,2])*1e9).astype(np.int64)+315964782000000000
    if a.shape[1]!=9 or not np.isfinite(a).all() or np.any(np.diff(t)<=0):raise ValueError('Invalid native IMU data')
    startup=t<=t[0]+60*NS
    return dict(time_ns=t,force=a[:,3:6],gyro=a[:,6:9],
                gyro_zero=a[startup,6:9].mean(0),startup_up=unit(a[startup,3:6].mean(0)),
                gravity=float(np.linalg.norm(a[startup,3:6].mean(0))),
                identity=dict(path=str(p),sha256=digest,rows=len(t),startup_samples=int(startup.sum()),
                              startup_available_ns=int(t[startup][-1]),reference_used=False))


def integrate(g, imu, cfg, log=lambda *a:None):
    """Exact raw preintegrals between GNSS times, with native-rate tilt update.

    Startup centering is the same IMU-only first 60s context for all roles of a
    day. Attitude proxy state is reinitialized at each role boundary. It never
    sees an attack or GNSS coordinate; gyro-only relative rotation is retained
    independently for Ma's finite-window propagation and the navigation KF.
    """
    q=g['time_ns']; t=imu['time_ns'];n=len(q)
    if imu['identity']['startup_available_ns']>int(q[0]):raise ValueError('Startup unavailable at role boundary')
    beta=np.full((n,3),np.nan); alpha=beta.copy(); JR=np.full((n,3,3),np.nan)
    JV=JR.copy();JP=JR.copy();dR=JR.copy();up=np.full((n,3),np.nan)
    good=np.zeros(n,bool);yaw=np.zeros(n);dt=np.r_[0.,np.diff(q)/1e9]
    i=int(np.searchsorted(t,q[0],side='right')-1);current=int(q[0]);u=imu['startup_up'].copy();b=np.zeros(3)
    up[0]=u;hold=int(cfg['maximum_imu_age_s']*NS)
    for k in range(1,n):
        R=np.eye(3);V=np.zeros(3);P=np.zeros(3);Jv=np.zeros((3,3));Jp=np.zeros((3,3));valid=dt[k]<=2.5
        while current<int(q[k]):
            nxt=int(t[i+1]) if i+1<len(t) else int(q[k])
            end=min(int(q[k]),nxt)
            if end<=current:
                if i+1<len(t):i+=1;continue
                break
            h=(end-current)/1e9
            if current-int(t[i])>hold or h>cfg['maximum_imu_age_s']+1e-8:
                valid=False
            f=imu['force'][i];w=imu['gyro'][i]-imu['gyro_zero']
            E,J1,J2=zoh_matrices(w,h)
            P += V*h + R@J2@f;Jp += Jv*h + R@J2
            V += R@J1@f;Jv += R@J1;R=R@E
            # Mahony IMU gravity-direction feedback, without a magnetometer.
            e=np.cross(unit(f),u)
            b -= cfg['mahony_ki']*e*h
            wc=w-b+cfg['mahony_kp']*e
            Ec,_,_=zoh_matrices(-wc,h);u=unit(Ec@u)
            current=end
            if i+1<len(t) and current==int(t[i+1]):i+=1
        if valid:
            beta[k],alpha[k],JV[k],JP[k],dR[k]=V,P,Jv,Jp,R
            # No magnetic yaw is invented: this relative yaw is only used to
            # carry a previously available GNSS-course anchor through low speed.
            B=basis(up[k-1]);v=R@B[:,0]
            yaw[k]=yaw[k-1]+np.arctan2(np.dot(v,B[:,1]),np.dot(v,B[:,0]))
            good[k]=True
        else:
            yaw[k]=0.;u=imu['startup_up'].copy();b[:]=0
        up[k]=u
        if k%1000==0:log('Native raw integration: %d/%d receiver intervals',k,n)
    return dict(time_ns=q,beta=beta,alpha=alpha,Jv=JV,Jp=JP,dR=dR,up=up,
                available=good,duration_s=dt,relative_yaw=yaw,
                gravity=imu['gravity'],gyro_zero=imu['gyro_zero'])


def velocity(g, p):
    """Backward quadratic endpoint derivative and its position coefficients."""
    p=np.asarray(p);t=g['time_ns'];v=np.full_like(p,np.nan);good=np.zeros(len(t),bool)
    for k in range(2,len(t)):
        if np.all(g['usable'][k-2:k+1]) and np.all(np.diff(t[k-2:k+1])==NS):
            v[:,k]=(3*p[:,k]-4*p[:,k-1]+p[:,k-2])/2.;good[k]=True
    return v,good


def heading(g, p, raw, cfg):
    v,vg=velocity(g,p);b,n=v.shape[:2];out=np.full((b,n),np.nan);last=np.full(b,np.nan)
    previous=np.zeros(b)
    for k in range(1,n):
        if not raw['available'][k]:last[:]=np.nan;continue
        current=last+raw['relative_yaw'][k]-previous
        moving=vg[k]&(np.linalg.norm(v[:,k],axis=1)>=cfg['minimum_heading_speed_mps'])
        current[moving]=np.arctan2(v[moving,k,1],v[moving,k,0])
        last=current;previous[:]=raw['relative_yaw'][k];out[:,k]=current
    return v,vg,out


def mounting_fit(g, raw, cfg):
    p=g['position_EN_m'][None];v,vg,course=heading(g,p,raw,cfg)
    x=[];y=[]
    for k in range(3,len(g['time_ns'])):
        if raw['available'][k] and vg[k] and vg[k-1] and np.isfinite(course[0,k-1]):
            x.append(raw['beta'][k]@basis(raw['up'][k-1])[:,:2])
            y.append(rotate(v[0,k]-v[0,k-1],-course[0,k-1]))
    x=np.asarray(x);y=np.asarray(y)
    if len(x)<100:raise ValueError('Insufficient normal FIT mounting observations')
    U,s,Vt=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
    rot=U@np.diag([1.,np.linalg.det(U@Vt)])@Vt
    offset=y.mean(0)-x.mean(0)@rot
    # Freeze a body-frame acceleration correction, fitted without reference.
    body_add=basis(raw['up'][0])[:,:2]@(rot@offset)
    return dict(sensor_to_vehicle=rot.tolist(),body_force_add_mps2=body_add.tolist(),
                mounting_rows=len(x),source='Original normal FIT GNSS and raw IMU only')


def initial_rotation(up, course, cal):
    """Sensor -> ENU; heading is a past/current measured course, never truth."""
    course=np.asarray(course);c,s=np.cos(course),np.sin(course);n=course.size
    Rz=np.zeros((n,3,3));Rz[:,0,0]=Rz[:,1,1]=c;Rz[:,0,1]=-s;Rz[:,1,0]=s;Rz[:,2,2]=1.
    mount=np.eye(3);mount[:2,:2]=np.asarray(cal['sensor_to_vehicle']).T
    return Rz@mount@basis(up).T
