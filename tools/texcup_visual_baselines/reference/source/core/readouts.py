"""Frozen NumPy MLP inference: two tanh layers, three-replica logit mean.

The long checkpoint tensors were losslessly exported from trusted fixed
PyTorch weights. Runtime loading uses allow_pickle=False. No ncps dependency.
"""
import numpy as np
WINDOW=13
def transform(score,bins,model):
    b=np.clip(np.nan_to_num(np.asarray(bins,dtype=float),nan=0.).astype(int),0,2)
    return (np.log1p(np.maximum(score,0.))-np.asarray(model['centers'])[b])/np.asarray(model['scales'])[b]

def direction_quality(east,north,gain,remaining,model):
    d=np.stack([east,north],axis=-1).astype(float)
    norm=np.linalg.norm(d,axis=-1)
    good=np.isfinite(d).all(axis=-1)&(norm>1e-12)&np.isfinite(gain)&np.isfinite(remaining)
    unit=np.zeros_like(d);np.divide(d,norm[...,None],out=unit,where=good[...,None])
    # Conditioning and fit residual are soft quality proxies, not probabilities.
    q=np.maximum(gain,0.)/(np.maximum(gain,0.)+model['gain_scale'])
    q=q/(1.+(np.maximum(remaining,0.)/model['remaining_scale'])**2)
    return unit,np.where(good,np.clip(q,0.,1.),0.)

def pack_inputs(runtime,model,field='joint_protected',heading=False):
    prefix='plugin_persistent' if heading else 'persistent'
    z=transform(runtime[field],runtime['motion_bin'],model)
    d,q=direction_quality(runtime[prefix+'_rate_E_mps'],runtime[prefix+'_rate_N_mps'],
                          runtime['persistent_gain_min_eigenvalue'],runtime['remaining_rms'],model)
    available=runtime['available'].astype(bool)&np.isfinite(z)
    # Scalar rules remain available even when directional geometry is weak.
    return dict(time_ns=runtime['time_ns'],z=z,available=available,direction=d,quality=q)
def windows(inputs):
    z=np.asarray(inputs['z'],float);ok=inputs['available']&np.isfinite(z)
    t=inputs['time_ns'];dt=np.r_[5.,np.diff(t)/1e9]
    f=np.stack([np.clip(np.nan_to_num(z,nan=0.,posinf=12.,neginf=-12.),-12.,12.)/4.,
        np.nan_to_num(inputs['quality'],nan=0.),ok.astype(float),
        np.broadcast_to(np.minimum(dt,15.)/5.,z.shape),
        np.broadcast_to((dt>15.).astype(float),z.shape)],axis=-1).astype(np.float32)
    if 'gain_factor' in inputs:
        f=np.concatenate([f,inputs['gain_factor'][...,None],inputs['fit_factor'][...,None]],axis=-1).astype(np.float32)
    padded=np.pad(f,((0,0),(WINDOW-1,0),(0,0)))
    # S,N,W,F; each endpoint uses only its own current/past stream.
    result=np.lib.stride_tricks.sliding_window_view(padded,WINDOW,axis=1).transpose(0,1,3,2).copy()
    indices=np.arange(len(t))[:,None]-np.arange(WINDOW-1,-1,-1)[None,:]
    age=(t[:,None]-t[np.maximum(indices,0)])/1e9
    valid=(indices>=0)&(age<=60.)
    result*=valid[None,:,:,None]
    return result,ok

def expose_quality_factors(inputs,runtime,normal_model):
    """Own current causal diagnostics; no reference, attack label or clean pair."""
    gain=np.maximum(runtime['persistent_gain_min_eigenvalue'],0.)
    residual=np.maximum(runtime['remaining_rms'],0.)
    inputs['gain_factor']=np.nan_to_num(gain/(gain+normal_model['gain_scale']),nan=0.)
    inputs['fit_factor']=np.nan_to_num(1./(1.+(residual/normal_model['remaining_scale'])**2),nan=0.)

def positive_score(logit):
    # Missing/unsupported z remains NaN and is masked by availability.
    with np.errstate(invalid='ignore'):
        return np.logaddexp(0.,np.asarray(logit,dtype=np.float64))

def predict(models,x,batch=2048):
    flat=x.reshape((-1,)+x.shape[-2:]);out=np.empty(len(flat),float)
    for a in range(0,len(flat),batch):
        v=np.asarray(flat[a:a+batch],dtype=float).reshape(len(flat[a:a+batch]),-1)
        logits=[]
        for net in models:
            h=np.tanh(v@net['W1']+net['b1']);h=np.tanh(h@net['W2']+net['b2'])
            logits.append((h@net['W3']+net['b3'])[:,0])
        out[a:a+len(v)]=np.logaddexp(0.,np.mean(logits,axis=0))
    return out.reshape(x.shape[:2])

def predict_short(models,x,ok):
    padded=np.pad(x,((0,0),(WINDOW-1,0),(0,0)))
    result=np.empty(x.shape[:2],float)
    for i in range(len(x)):
        w=np.lib.stride_tricks.sliding_window_view(padded[i:i+1],WINDOW,axis=1).transpose(0,1,3,2)
        result[i]=predict(models,w)[0]
    result[~ok]=np.nan
    return result

def predict_long(models,runtime,normal_model):
    inp=pack_inputs(runtime,normal_model,'heading_first_protected',True)
    expose_quality_factors(inp,runtime,normal_model)
    x,ok=windows(inp);value=predict(models,x);value[~ok]=np.nan
    return inp,value
