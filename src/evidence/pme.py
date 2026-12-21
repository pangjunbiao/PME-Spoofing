"""Frozen PME: operational positions and causal IMU geometry only.

Arithmetic retained from the verified V2/V3 research implementation. Normal
calibration, attack generation and offline evaluation are separate modules.
"""
import numpy as np
MOTION_CONFIG = dict(window_s=60., output_stride=5, minimum_intervals=15,
    low_motion_score_cut=.95, low_motion_history=5, context_samples=30,
    lateral_model_scale_mps=.10, low_motion_model_scale_mps=.02,
    receiver_position_floor_m=.02, lever_prior_scale_m=3.,
    onset_stride_s=10., rise_times_s=[0.,20.,60.], calibration_fraction=.60,
    calibration_purge_s=130., calibration_block_s=60., calibration_target=.90)
def need(condition,message):
    if not bool(condition): raise ValueError(message)

def orthogonal_basis(A):
    norms=np.linalg.norm(A,axis=0);scaled=A/np.maximum(norms,1e-12)
    U,s,_=np.linalg.svd(scaled,full_matrices=False)
    return U[:,s>1e-9*s[0]] if len(s) and s[0]>0 else U[:,:0]

def pull_basis(age,rise):
    age=np.asarray(age,float);u=np.maximum(age,0.)
    if rise<=0.:return u
    return np.where(u<rise,u*u/(2*rise),u-rise/2)

def make_geometry(times,usable,position_scale,context,use_low_motion=True):
    """No GNSS positions enter geometry, weights, context, or candidate bank."""
    t=np.asarray(times,np.int64);n=len(t);c=context
    need(np.array_equal(t,c['time_ns']),'M1/GNSS time mismatch')
    usable=np.asarray(usable,bool);sigma=np.asarray(position_scale,float)
    need(usable.shape==sigma.shape==t.shape,'Bad GNSS support/quality shape')
    dt=np.r_[np.nan,np.diff(t)/1e9];R=c['R'];segment=c['segment']
    good=usable&np.r_[False,usable[:-1]]&c['ready']&np.r_[False,c['ready'][:-1]]
    good&=(segment==np.r_[-1,segment[:-1]])&(dt>0)&(dt<=2.5)&np.isfinite(sigma)
    low=(c['low_motion_score']>MOTION_CONFIG['low_motion_score_cut'])
    low=low&np.r_[False,low[:-1]]&good
    if not use_low_motion:low[:]=False
    sv=np.sqrt(sigma**2+np.r_[sigma[:1],sigma[:-1]]**2)/np.maximum(dt,1e-6)
    wl=1/np.sqrt(sv**2+np.where(low,MOTION_CONFIG['low_motion_model_scale_mps'],MOTION_CONFIG['lateral_model_scale_mps'])**2)
    wf=1/np.sqrt(sv**2+MOTION_CONFIG['low_motion_model_scale_mps']**2)
    forward=R@np.array([0.,1.,0.]);windows=[]
    for k in range(0,n,MOTION_CONFIG['output_stride']):
        a=max(int(np.searchsorted(t,t[k]-int(MOTION_CONFIG['window_s']*1e9))),int(np.searchsorted(segment,segment[k])))
        if (t[k]-t[a])/1e9<MOTION_CONFIG['window_s']-2 or not c['ready'][k]:continue
        ix=np.arange(a,k+1);ix=ix[good[ix]]
        if len(ix)<MOTION_CONFIG['minimum_intervals']:continue
        vertical=c['up'][k];e1=forward[a]-vertical*(forward[a]@vertical)
        norm=np.linalg.norm(e1)
        if norm<.1:continue
        e1/=norm;plane=np.c_[e1,np.cross(vertical,e1)]
        # Relative heading only. A latest causal IMU-only anchor defines the
        # plane; no accurate whole-trip orientation or true heading is assumed.
        needed=np.unique(np.r_[ix,ix-1])
        fw=forward[needed]@plane
        fw/=np.maximum(np.linalg.norm(fw,axis=1)[:,None],1e-12)
        lookup={int(j):fw[ii] for ii,j in enumerate(needed)}
        f0=np.stack([lookup[int(i-1)] for i in ix]);f1=np.stack([lookup[int(i)] for i in ix])
        fm=f0+f1;fm/=np.maximum(np.linalg.norm(fm,axis=1)[:,None],1e-12)
        nm=np.c_[-fm[:,1],fm[:,0]]
        angle=np.arctan2(f0[:,0]*f1[:,1]-f0[:,1]*f1[:,0],np.sum(f0*f1,axis=1))
        omega=2*np.sin(angle/2)/dt[ix]
        lm=low[ix];indices=np.r_[ix,ix[lm]];directions=np.r_[nm,fm[lm]]
        weights=np.r_[wl[ix],wf[ix[lm]]]
        rows=len(indices);N0=np.zeros((rows+2,2))
        N0[:len(ix),0]=omega*wl[ix]
        N0[len(ix):rows,1]=-omega[lm]*wf[ix[lm]]
        N0[-2:]=np.eye(2)/MOTION_CONFIG['lever_prior_scale_m']
        Q0=orthogonal_basis(N0);G=[];templates=[]
        h=(t[indices]-t[a])/1e9;h0=(t[indices-1]-t[a])/1e9
        for onset in [None]+list(np.arange(10.,MOTION_CONFIG['window_s']-9,MOTION_CONFIG['onset_stride_s'])):
            for rise in ([0.] if onset is None else MOTION_CONFIG['rise_times_s']):
                alpha=np.ones(rows) if onset is None else (pull_basis(h-onset,rise)-pull_basis(h0-onset,rise))/dt[indices]
                G.append(np.r_[directions*weights[:,None]*alpha[:,None],np.zeros((2,2))])
                templates.append(dict(onset_ns=-1 if onset is None else int(t[a]+onset*1e9),rise_s=rise,already_active=onset is None))
        G=np.stack(G);design=np.stack([np.c_[N0,g] for g in G])
        Q1=np.zeros((len(G),rows+2,4));ranks=[]
        for j,A in enumerate(design):
            Q=orthogonal_basis(A);Q1[j,:,:Q.shape[1]]=Q;ranks.append(Q.shape[1])
        gain=np.stack([(g-Q0@(Q0.T@g)).T@(g-Q0@(Q0.T@g)) for g in G])
        windows.append(dict(k=k,a=a,indices=indices,directions=directions,weights=weights,
            Q0=Q0,Q1=Q1,design=design,G=G,templates=templates,design_ranks=np.asarray(ranks),
            pseudoinverse=np.stack([np.linalg.pinv(A,rcond=1e-9) for A in design]),
            gain_eigenvalues=np.linalg.eigvalsh(gain),normal_rows=rows,
            intervals=len(ix),low_motion_rows=int(lm.sum()),
            heading_sweep_deg=float(np.rad2deg(np.ptp(np.unwrap(np.arctan2(fm[:,1],fm[:,0]))))),
            gravity_context_time_ns=int(c['gravity_context_time_ns'][k])))
    return windows

def smallest_eigenvector(H):
    H=(H+np.swapaxes(H,-2,-1))*.5
    e,V=np.linalg.eigh(H);xi=V[...,0]
    tied=(e[...,1]-e[...,0])<=1e-10*np.maximum(1.,np.abs(e).sum(-1))
    xi=np.where(tied[...,None],np.array([1.,0.]),xi)
    return np.maximum(e[...,0],0.),xi

def evaluate_positions(positions,times,geometry,details=False):
    """Batch actual streams, never labels/paired normals/onsets.

    Shape K x N x 2 permits reuse of immutable geometry. Each stream's score
    depends exclusively on that stream and causal M1/quality context.
    """
    positions=np.asarray(positions,float)
    if positions.ndim==2:positions=positions[None]
    times=np.asarray(times,np.int64);K,N,_=positions.shape
    need(N==len(times),'Position/time shape mismatch')
    velocity=np.zeros_like(positions)
    velocity[:,1:]=(positions[:,1:]-positions[:,:-1])/((times[1:]-times[:-1])/1e9)[None,:,None]
    shape=(K,len(geometry));out={key:np.zeros(shape) for key in ['score','plugin','normal_energy','remaining_rms','rate_E_mps','rate_N_mps','gain_min_eigenvalue','profile_heading_rad','lever_forward_m','lever_lateral_m','persistent_rate_E_mps','persistent_rate_N_mps','plugin_persistent_rate_E_mps','plugin_persistent_rate_N_mps','persistent_gain_min_eigenvalue']}
    out['selected_template']=np.zeros(shape,np.int32)
    if details:
        for key in ('diag_J0','diag_J1_heading','diag_J1_joint','diag_null_heading_rad'):out[key]=np.zeros(shape)
    for j,w in enumerate(geometry):
        y=velocity[:,w['indices']]
        need(np.isfinite(y).all(),'Supported GNSS interval contains a nonfinite value')
        a=np.einsum('ni,kni->kn',w['directions'],y)
        rotated=np.c_[-w['directions'][:,1],w['directions'][:,0]]
        b=np.einsum('ni,kni->kn',rotated,y)
        B=np.pad(np.stack([a,b],axis=-1)*w['weights'][None,:,None],((0,0),(0,2),(0,0)))
        HB=np.einsum('kni,knj->kij',B,B)
        C0=np.einsum('ni,knj->kij',w['Q0'],B)
        H0=HB-np.einsum('kni,knj->kij',C0,C0)
        J0,xi0=smallest_eigenvector(H0)
        C1=np.einsum('bni,knj->kbij',w['Q1'],B)
        H1=HB[:,None]-np.einsum('kbni,kbnj->kbij',C1,C1)
        J1,xi1=smallest_eigenvector(H1)
        chosen=np.argmin(J1,axis=1);best=J1[np.arange(K),chosen]
        naive=np.einsum('ki,kbij,kj->kb',xi0,H1,xi0).min(1)
        out['score'][:,j]=np.sqrt(np.maximum(0.,J0-best))
        out['plugin'][:,j]=np.sqrt(np.maximum(0.,J0-naive))
        if details:
            out['diag_J0'][:,j]=J0;out['diag_J1_heading'][:,j]=naive;out['diag_J1_joint'][:,j]=best
            out['diag_null_heading_rad'][:,j]=np.arctan2(xi0[:,1],xi0[:,0])
        out['normal_energy'][:,j]=np.sqrt(J0)
        out['remaining_rms'][:,j]=np.sqrt(best/max(1,w['normal_rows']))
        out['selected_template'][:,j]=chosen
        out['gain_min_eigenvalue'][:,j]=w['gain_eigenvalues'][chosen,0]
        xi=xi1[np.arange(K),chosen]
        response=np.einsum('kni,ki->kn',B,xi)
        coef=np.einsum('kij,kj->ki',w['pseudoinverse'][chosen],response)
        out['profile_heading_rad'][:,j]=np.arctan2(xi[:,1],xi[:,0])
        out['lever_forward_m'][:,j]=coef[:,0];out['lever_lateral_m'][:,j]=coef[:,1]
        out['rate_E_mps'][:,j]=xi[:,0]*coef[:,2]-xi[:,1]*coef[:,3]
        out['rate_N_mps'][:,j]=xi[:,1]*coef[:,2]+xi[:,0]*coef[:,3]
        # An always-present, already-active drift channel gives Module 3 a
        # stable hypothesis in addition to the best-onset summary. No true
        # onset is needed to compute it. Rank must be checked before interpreting
        # its fitted vector; these are not confidence intervals.
        xp=xi1[:,0];rp=np.einsum('kni,ki->kn',B,xp)
        cp=np.einsum('ij,kj->ki',w['pseudoinverse'][0],rp)
        out['persistent_rate_E_mps'][:,j]=xp[:,0]*cp[:,2]-xp[:,1]*cp[:,3]
        out['persistent_rate_N_mps'][:,j]=xp[:,1]*cp[:,2]+xp[:,0]*cp[:,3]
        r0=np.einsum('kni,ki->kn',B,xi0);c0=np.einsum('ij,kj->ki',w['pseudoinverse'][0],r0)
        out['plugin_persistent_rate_E_mps'][:,j]=xi0[:,0]*c0[:,2]-xi0[:,1]*c0[:,3]
        out['plugin_persistent_rate_N_mps'][:,j]=xi0[:,1]*c0[:,2]+xi0[:,0]*c0[:,3]
        out['persistent_gain_min_eigenvalue'][:,j]=w['gain_eigenvalues'][0,0]
    out['time_index']=np.array([w['k'] for w in geometry],np.int64)
    return out
SCALE_CONFIG=dict(scale_floor_statistic='median normal-FIT training residual scale',
    motion_bins=[0.0,0.8],minimum_floor_training_windows=30,
    calibration_target_window_FPR=0.01,training_fraction=0.60,purge_s=130.,
    projection_relative_singular_cut=1e-9,scale_epsilon=1e-8,
    distribution_free_false_alarm_guarantee=False)
def motion_bin(fraction):
    x=np.asarray(fraction,float)
    return np.where(x<=0,0,np.where(x<SCALE_CONFIG['motion_bins'][1],1,2)).astype(np.int32)

def add_noise_geometry(geometry):
    result=[]
    for w in geometry:
        w=dict(w)
        A=np.concatenate([w['design'][0,:,:2]]+[g for g in w['G']],axis=1)
        Q=orthogonal_basis(A)
        w['noise_Q']=Q;w['noise_rank']=Q.shape[1]
        # An empirical residual-scale divisor, NOT a claimed chi-square dof.
        w['noise_divisor']=max(1,w['normal_rows']-Q.shape[1]-1)
        n=w['normal_rows']-w['low_motion_rows']
        w['motion_bin']=int(motion_bin(w['low_motion_rows']/max(n,1)))
        result.append(w)
    return result

def position_matrix(positions,times,w):
    p=np.asarray(positions,float)
    if p.ndim==2:p=p[None]
    dt=np.diff(np.asarray(times,np.int64))/1e9
    v=np.zeros_like(p);v[:,1:]=np.diff(p,axis=1)/dt[None,:,None]
    y=v[:,w['indices']];need(np.isfinite(y).all(),'Nonfinite supported position difference')
    a=np.einsum('ni,kni->kn',w['directions'],y)
    rd=np.c_[-w['directions'][:,1],w['directions'][:,0]]
    b=np.einsum('ni,kni->kn',rd,y)
    return np.pad(np.stack([a,b],axis=-1)*w['weights'][None,:,None],((0,0),(0,2),(0,0)))

def bank_error(positions,times,geometry,details=False):
    p=np.asarray(positions,float)
    if p.ndim==2:p=p[None]
    n=len(times);velocity=np.zeros_like(p)
    velocity[:,1:]=np.diff(p,axis=1)/(np.diff(times)/1e9)[None,:,None]
    result=np.zeros((len(p),len(geometry)))
    energies=np.zeros_like(result) if details else None
    for j,w in enumerate(geometry):
        y=velocity[:,w['indices']];need(np.isfinite(y).all(),'Nonfinite supported GNSS interval')
        a=np.einsum('ni,kni->kn',w['directions'],y)
        rd=np.c_[-w['directions'][:,1],w['directions'][:,0]]
        b=np.einsum('ni,kni->kn',rd,y)
        B=np.pad(np.stack([a,b],axis=-1)*w['weights'][None,:,None],((0,0),(0,2),(0,0)))
        # Direct residual avoids subtractive cancellation of two large energies.
        C=np.einsum('ni,knj->kij',w['noise_Q'],B)
        residual=B-np.einsum('ni,kij->knj',w['noise_Q'],C)
        H=np.einsum('kni,knj->kij',residual,residual)
        energy,_=smallest_eigenvector(H)
        result[:,j]=np.sqrt(energy/w['noise_divisor'])
        if details:energies[:,j]=energy
    return (result,energies) if details else result

def normalize(raw,bank_scale,bins,model):
    floors=np.asarray(model['by_motion_bin'])[bins]
    protected=np.maximum(bank_scale,floors[None,:])
    # Ablation: uncertainty estimated under H0 can absorb a coherent attack.
    n=np.asarray(raw['normal_rows_for_scale'],float)
    unprotected=np.maximum(raw['normal_energy']/np.sqrt(np.maximum(n[None,:]-3.,1.)),floors[None,:])
    result={
        'joint_protected':raw['score']/protected,
        'heading_first_protected':raw['plugin']/protected,
        'energy_protected':raw['normal_energy']/protected,
        'joint_null_scale_ablation':raw['score']/unprotected,
        'joint_raw_v2':raw['score'].copy(),
        'heading_first_raw_v2':raw['plugin'].copy(),
        'energy_raw_v2':raw['normal_energy'].copy(),
        'bank_error_scale':bank_scale.copy(),
        'protected_scale':protected,
        'null_scale':unprotected,
    }
    return result

def score_positions(positions,times,geometry,model,diagnostics=False):
    raw=evaluate_positions(positions,times,geometry,details=diagnostics)
    raw['normal_rows_for_scale']=np.asarray([w['normal_rows'] for w in geometry])
    measured=bank_error(positions,times,geometry,details=diagnostics)
    noise,perp=measured if diagnostics else (measured,None)
    result=normalize(raw,noise,np.asarray([w['motion_bin'] for w in geometry]),model)
    # Keep the original fitted drift/geometry interface for a later Module 3.
    # Scaled evidence does not turn these fitted rates into accurate velocity.
    for key,value in raw.items():
        if key not in ['score','plugin','normal_energy','time_index','normal_rows_for_scale']:
            result[key]=value
    shape=result['joint_protected'].shape
    for key,values in [
        ('motion_bin',[w['motion_bin'] for w in geometry]),
        ('noise_projection_rank',[w['noise_rank'] for w in geometry]),
        ('noise_scale_identifiable',[w['normal_rows']>w['noise_rank']+1 for w in geometry]),
        ('low_motion_rows',[w['low_motion_rows'] for w in geometry]),
        ('normal_rows',[w['normal_rows'] for w in geometry]),
        ('heading_sweep_deg',[w['heading_sweep_deg'] for w in geometry])]:
        result[key]=np.broadcast_to(np.asarray(values)[None,:],shape).copy()
    result['time_index']=raw['time_index']
    if diagnostics:
        result['diag_J_perp']=perp
        result['diag_projection_divisor']=np.broadcast_to(np.asarray([w['noise_divisor'] for w in geometry]),shape).copy()
        result['diag_ordinary_raw']=raw['normal_energy']/np.sqrt(np.maximum(raw['normal_rows_for_scale'][None,:]-3.,1.))
        result['diag_floor']=np.broadcast_to(np.asarray(model['by_motion_bin'])[np.asarray([w['motion_bin'] for w in geometry])],shape).copy()
        result['diag_protected_floor_active']=noise<result['diag_floor']
    return result
def scheduled(raw,geometry,times):
    schedule=np.arange(0,len(times),MOTION_CONFIG['output_stride']);K=raw['joint_raw_v2'].shape[0]
    lookup={int(k):j for j,k in enumerate(schedule)}
    out={k:np.full((K,len(schedule)),np.nan) for k in raw if k not in ['time_index','remaining_rms']}
    out['remaining_rms']=np.full((K,len(schedule)),np.nan)
    out['available']=np.zeros((K,len(schedule)),bool)
    for col,w in enumerate(geometry):
        j=lookup[w['k']];out['available'][:,j]=True
        for key in out:
            if key!='available':out[key][:,j]=raw[key][:,col]
    return out,times[schedule]
