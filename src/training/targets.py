"""Offline FIT targets only. Never imported by the operational loader or factor builder."""
import csv
import numpy as np

NATIVE_TO_FRD=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
REFERENCE_TO_IMU_FRD_M=np.array([19.3613,2.2008,1.0226])*.0254


def reference_targets(benchmark, role, queries):
    if role['role']!='DEVELOPMENT_FIT': raise ValueError('Only normal FIT reference targets may be prepared here')
    path=benchmark/'evaluation_only/reference'/role['source_day']/'reference_native_all_OFFLINE_ONLY.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=[r for r in csv.DictReader(stream) if int(role['first_GNSS_ns'])<=int(r['time_utc_ns'])<=int(role['last_GNSS_ns'])]
    t=np.array([int(r['time_utc_ns']) for r in rows],np.int64)
    if len(t)<3 or not np.all(np.diff(t)>0): raise ValueError('Reference time axis is invalid')
    def col(key): return np.array([float(r['original_'+key]) for r in rows])
    h,r,p=np.deg2rad(col('heading')),np.deg2rad(col('roll')),-np.deg2rad(col('pitch'))
    ch,sh,cr,sr,cp,sp=np.cos(h),np.sin(h),np.cos(r),np.sin(r),np.cos(p),np.sin(p)
    RN=np.stack((ch*cp,ch*sp*sr-sh*cr,ch*sp*cr+sh*sr,sh*cp,sh*sp*sr+ch*cr,sh*sp*cr-ch*sr,-sp,cp*sr,cp*cr),axis=-1).reshape(-1,3,3)
    lat,lon=np.deg2rad(col('latitude')),np.deg2rad(col('longitude'));sl,cl,sp,cp=np.sin(lon),np.cos(lon),np.sin(lat),np.cos(lat)
    EN=np.stack((-sp*cl,-sl,-cp*cl,-sp*sl,cl,-cp*sl,cp,np.zeros_like(lat),-sp),axis=-1).reshape(-1,3,3)
    RE=EN@RN; deriv=np.full_like(RE,np.nan); duration=(t[2:]-t[:-2])/1e9; good=(duration>0)&(duration<=3)
    deriv[1:-1][good]=(RE[2:][good]-RE[:-2][good])/duration[good,None,None]
    spin=RE.transpose(0,2,1)@deriv; spin=.5*(spin-spin.transpose(0,2,1))
    omega=np.c_[spin[:,2,1],spin[:,0,2],spin[:,1,0]]
    velocity=np.einsum('nij,nj->ni',EN,np.c_[col('speedNorth'),col('speedEast'),-col('speedVertical')])
    velocity+=np.einsum('nij,nj->ni',RE,np.cross(omega,REFERENCE_TO_IMU_FRD_M))
    up=np.c_[np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]
    ix=np.searchsorted(t,queries); ii=np.minimum(ix,len(t)-1); exact=(ix<len(t))&(t[ii]==queries)
    return dict(time_ns=queries.copy(),velocity_IMU_ECEF_mps=velocity[ii],rotation_ECEF_from_native=RE[ii]@NATIVE_TO_FRD,
                up_ECEF=up[ii],exact=exact,horizontal_speed_mps=np.hypot(col('speedNorth')[ii],col('speedEast')[ii]))


def factor_targets(reference, factors, gravity, cutoff_ns):
    a=factors['anchor_index'];h=factors['actual_duration_s'];t=factors['time_ns']
    target=np.einsum('nri,nr->ni',reference['rotation_ECEF_from_native'][a],
                     reference['velocity_IMU_ECEF_mps']-reference['velocity_IMU_ECEF_mps'][a]
                     +gravity*h[:,None]*reference['up_ECEF'][a])
    valid=(factors['available'] & reference['exact'] & reference['exact'][a]
           & np.isfinite(target).all(1) & (t<=cutoff_ns-int(10e9)))
    return dict(time_ns=t,anchor_index=a,target_beta_mps=target,fit_target_available=valid)
