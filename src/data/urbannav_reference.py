"""Offline calibration reference, confined to the assigned calibration drive.

The 20-column DMS layout and RFU-to-ENU attitude formula follow UrbanNav's
official gt_vis example. A held-drive reference is never opened here.
"""
from decimal import Decimal
from pathlib import Path
import numpy as np

NS = 1000000000
GPS_EPOCH_UNIX_S = 315964800


def dms(degree, minute, second, bound):
    d, m, s = float(degree), float(minute), float(second)
    if not np.isfinite([d,m,s]).all() or not 0<=m<60 or not 0<=s<60:
        raise ValueError('Invalid reference degrees/minutes/seconds')
    sign = -1. if str(degree).strip().startswith('-') else 1.
    value = sign * (abs(d) + m/60. + s/3600.)
    if abs(value)>bound:raise ValueError('Reference coordinate outside range')
    return value


def read_calibration_reference(path, role, expected_date, gps_utc_offset_s=18):
    if role != 'CALIBRATION_ONLY':
        raise ValueError('Held reference cannot be read by the calibration loader')
    raw=Path(path).read_text(encoding='utf-8-sig')
    if not all(word in raw[:1000] for word in ('UTCTime','VelBdyX','Roll','Heading')):
        raise ValueError('Reference header does not identify the official body-velocity format')
    rows=[];times=[];clock_errors=[]
    for line_number,line in enumerate(raw.splitlines(),1):
        parts=line.split()
        if not parts:continue
        try:Decimal(parts[0])
        except Exception:continue
        if len(parts)!=20:raise ValueError('Reference row %d requires 20 columns'%line_number)
        values=np.asarray([float(x) for x in parts],float)
        if not np.isfinite(values).all():raise ValueError('Nonfinite reference row')
        timestamp=int(Decimal(parts[0])*NS)
        gps=int((Decimal(GPS_EPOCH_UNIX_S)+Decimal(parts[1])*604800+
                 Decimal(parts[2])-Decimal(gps_utc_offset_s))*NS)
        if abs(gps-timestamp)>1000000:
            clock_errors.append(line_number)
        lat=dms(*parts[3:6],90);lon=dms(*parts[6:9],180)
        times.append(timestamp);rows.append([lat,lon,values[9],*values[10:]])
    t=np.asarray(times,np.int64);a=np.asarray(rows,float)
    if len(t)<10 or np.any(np.diff(t)<=0):raise ValueError('Reference time order or coverage invalid')
    from datetime import datetime,timezone
    dates={datetime.fromtimestamp(int(x)//NS,timezone.utc).strftime('%Y%m%d') for x in t}
    if dates!={expected_date} or clock_errors:
        raise ValueError('Reference date or GPS/UTC relation differs from the declared drive')
    quality=a[:,-1]
    if not np.array_equal(quality,np.rint(quality)):
        raise ValueError('Reference quality codes must be integers')
    return dict(time_ns=t, latitude_deg=a[:,0],longitude_deg=a[:,1],height_m=a[:,2],
                velocity_body_mps=a[:,3:6],acceleration_body_mps2=a[:,6:9],
                roll_pitch_heading_deg=a[:,9:12],quality=quality.astype(np.int16))


def enu_from_body(rph_deg):
    """Rz(-heading) Rx(pitch) Ry(roll), as in the official UrbanNav converter."""
    r,p,h=np.deg2rad(np.asarray(rph_deg,float)).T
    c,s=np.cos(-h),np.sin(-h);cr,sr=np.cos(r),np.sin(r);cp,sp=np.cos(p),np.sin(p)
    return np.stack((c*cr-s*sp*sr,-s*cp,c*sr+s*sp*cr,
                     s*cr+c*sp*sr,c*cp,s*sr-c*sp*cr,
                     -cp*sr,sp,cp*cr),axis=-1).reshape(-1,3,3)


def exact_reference(reference, queries):
    t=reference['time_ns'];q=np.asarray(queries,np.int64)
    ix=np.searchsorted(t,q);safe=np.minimum(ix,len(t)-1)
    exact=(ix<len(t))&(t[safe]==q)
    return {k:np.asarray(v)[safe] for k,v in reference.items()},exact


def surface_ecef(lat_deg,lon_deg,height=0.):
    lat,lon=np.deg2rad(lat_deg),np.deg2rad(lon_deg)
    e2=6.6943799901413165e-3
    n=6378137./np.sqrt(1-e2*np.sin(lat)**2)
    return np.stack(((n+height)*np.cos(lat)*np.cos(lon),
                     (n+height)*np.cos(lat)*np.sin(lon),
                     (n*(1-e2)+height)*np.sin(lat)),axis=-1)


def enu_axes(lat_deg,lon_deg):
    lat,lon=np.deg2rad(float(lat_deg)),np.deg2rad(float(lon_deg))
    return np.array([[-np.sin(lon),np.cos(lon),0.],
        [-np.sin(lat)*np.cos(lon),-np.sin(lat)*np.sin(lon),np.cos(lat)],
        [np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)]])


def horizontal_positions(receiver):
    lat=np.asarray(receiver['latitude_deg']);lon=np.asarray(receiver['longitude_deg'])
    axes=enu_axes(lat[0],lon[0]);xyz=surface_ecef(lat,lon)
    return (xyz-xyz[0])@axes[:2].T, dict(latitude_deg=float(lat[0]),longitude_deg=float(lon[0]),
        source='FIRST_RETAINED_RECEIVER_POSITION',height_convention='ZERO_HEIGHT_HORIZONTAL_SURFACE_PROJECTION')
