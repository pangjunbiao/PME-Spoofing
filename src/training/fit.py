"""Offline FIT-only training and bounded-memory, fixed-precision inference."""
import math,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from src.models.backbones import make_model,parameter_count
from src.data.texcup import require,write_csv
from src.utils.provenance import sha256_file,write_json

def windows(x,t,max_age=None):
    z=np.pad(np.asarray(x,np.float32),((0,0),(12,0),(0,0)))
    v=np.lib.stride_tricks.sliding_window_view(z,13,axis=1).transpose(0,1,3,2)
    if max_age is None:return v
    ix=np.arange(len(t))[:,None]-np.arange(12,-1,-1)[None,:]
    return v*((ix>=0)&((t[:,None]-t[np.maximum(ix,0)])/1e9<=max_age))[None,:,:,None]

def examples(x,t,ok,ids,cases,deadlines,path):
    require(all(c['role']=='DEVELOPMENT_FIT' for c in cases),'Training accepts FIT labels only')
    index={str(v):i for i,v in enumerate(ids)};normal=np.flatnonzero(ok[0]);eligible=[];audit=[]
    require(len(normal)>0,'No normal FIT examples')
    for c in cases:
        on=int(c['protocol_onset_ns']);end=min(on+180000000000,deadlines[(c['case_id'],5)])
        i=index[c['case_id']];ix=np.flatnonzero(ok[i]&(t>on)&(t<end))
        audit.append(dict(case_id=c['case_id'],role=c['role'],path=path,positive_rows=len(ix),onset_ns=on,strict_deadline_ns=end,later_rows_excluded=True))
        if len(ix):eligible.append((i,ix,True))
    require(bool(eligible),'No eligible FIT positive rows');xx=[];yy=[];ww=[]
    for i,ix,pos in [(0,normal,False)]+eligible:
        past=ix[:,None]-np.arange(12,-1,-1)[None,:];valid=past>=0
        if path=='LONG':valid&=(t[ix,None]-t[np.maximum(past,0)])/1e9<=60.
        a=x[i,np.maximum(past,0)].astype(np.float32,copy=True);a*=valid[...,None]
        xx.append(a);yy.append(np.full(len(ix),pos,np.float32));ww.append(np.full(len(ix),(.5/len(eligible) if pos else .5)/len(ix)))
    x=np.concatenate(xx);y=np.concatenate(yy);p=np.concatenate(ww);p/=p.sum()
    require(np.isfinite(x).all() and abs(p[y==0].sum()-.5)<1e-12 and abs(p[y==1].sum()-.5)<1e-12,'Invalid fitting weights or inputs')
    return (x,y,p),audit

def state_hash(state):
    h=hashlib.sha256()
    for k in sorted(state):
        v=state[k].detach().cpu().numpy();h.update(k.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
    return h.hexdigest()

def fit_one(kind,seed,train,c,device,checkpoint,log):
    if kind=='MLP_SHORT':
        require(c.get('short_training_backend')=='NUMPY_ORIGINAL_FLOAT64','Short training must explicitly retain the selected NumPy recipe')
        require(c['widths'][kind]==16,'The selected short recipe uses width16')
        from src.training.short_numpy import train as train_short
        learned,initial,history=train_short(seed,train,epochs=c['epochs'][kind],
            learning_rate=c['learning_rates'][kind],weight_decay=c['weight_decay']['SHORT'],
            batch_size=c['batch_sizes']['SHORT'],minimum_updates=c['minimum_updates_per_epoch'],
            clip_norm=c['gradient_clip_norm'],log=log)
        def as_model(values):
            net=make_model(kind,c['widths'][kind]).cpu().double()
            state={}
            for j,layer in enumerate((1,3,5),1):
                state['network.%d.weight'%layer]=torch.from_numpy(np.ascontiguousarray(values['W%d'%j].T))
                state['network.%d.bias'%layer]=torch.from_numpy(np.ascontiguousarray(values['b%d'%j]))
            net.load_state_dict(state);return net.eval()
        net=as_model(learned);initial_hash=state_hash(as_model(initial).state_dict())
        checkpoint=Path(checkpoint);checkpoint.parent.mkdir(parents=True,exist_ok=True)
        torch.save({k:v.detach().cpu().clone() for k,v in net.state_dict().items()},str(checkpoint))
        x,y,p=train
        meta=dict(kind=kind,seed=seed,width=c['widths'][kind],parameters=parameter_count(net),
            initial_sha256=initial_hash,checkpoint_sha256=sha256_file(checkpoint),epochs=c['epochs'][kind],
            learning_rate=c['learning_rates'][kind],normal_rows=int((y==0).sum()),positive_rows=int((y==1).sum()),
            training_device='cpu',training_backend='NUMPY_ORIGINAL_FLOAT64',training_dtype='float64',
            inference_dtype='float64',inference_device='cpu')
        write_json(checkpoint.with_suffix('.json'),meta);write_csv(checkpoint.with_suffix('.csv'),history)
        return net,meta,history
    torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    rng=np.random.default_rng(seed);net=make_model(kind,c['widths'][kind]).to(device=device,dtype=torch.float32)
    initial=state_hash(net.state_dict());path='SHORT' if kind=='MLP_SHORT' else 'LONG'
    opt=torch.optim.AdamW(net.parameters(),lr=c['learning_rates'][kind],weight_decay=c['weight_decay'][path])
    x,y,p=train;batch=c['batch_sizes'][path];steps=max(c['minimum_updates_per_epoch'],int(math.ceil(len(y)/batch)));history=[]
    for epoch in range(1,c['epochs'][kind]+1):
        losses=[];net.train()
        for _ in range(steps):
            ix=rng.choice(len(y),batch,replace=True,p=p)
            xx=torch.as_tensor(np.ascontiguousarray(x[ix]),device=device,dtype=torch.float32);target=torch.as_tensor(y[ix],device=device)
            opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(net(xx),target)
            require(bool(torch.isfinite(loss)),'Nonfinite training loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),c['gradient_clip_norm']);opt.step();losses.append(float(loss.detach().cpu()))
        history.append(dict(kind=kind,seed=seed,epoch=epoch,mean_loss=float(np.mean(losses)),updates=steps))
        log('Fitting %s seed %d epoch %d/%d loss %.6f',kind,seed,epoch,c['epochs'][kind],history[-1]['mean_loss'])
    checkpoint=Path(checkpoint);checkpoint.parent.mkdir(parents=True,exist_ok=True);torch.save({k:v.detach().cpu().clone() for k,v in net.state_dict().items()},str(checkpoint))
    meta=dict(kind=kind,seed=seed,width=c['widths'][kind],parameters=parameter_count(net),initial_sha256=initial,checkpoint_sha256=sha256_file(checkpoint),epochs=c['epochs'][kind],learning_rate=c['learning_rates'][kind],normal_rows=int((y==0).sum()),positive_rows=int((y==1).sum()),training_device=str(device),training_dtype='float32',inference_dtype='float64',inference_device='cpu')
    write_json(checkpoint.with_suffix('.json'),meta);write_csv(checkpoint.with_suffix('.csv'),history)
    return net.cpu().double().eval(),meta,history

def predict(nets,x,t,ok,path,batch=2048):
    out=np.full(ok.shape,np.nan,float)
    with torch.no_grad():
        for i in range(len(x)):
            w=windows(x[i:i+1],t,60. if path=='LONG' else None)[0]
            for a in range(0,len(t),batch):
                xx=torch.as_tensor(np.ascontiguousarray(w[a:a+batch]),dtype=torch.float64)
                z=np.mean([m(xx).cpu().numpy() for m in nets],axis=0);out[i,a:a+len(z)]=np.logaddexp(0.,z)
    out[~ok]=np.nan;return out
