"""Camera readout fitting on the registered 9 May clip only."""
from __future__ import annotations
import json,math
from pathlib import Path
import numpy as np


def training_examples(history,supported,measurement_ns,receipt_ns,cases):
    normal=history[0,supported[0]]
    if len(normal)<30:raise RuntimeError('Insufficient supported normal readout histories')
    positive=[];weights=[];timestamps=[]
    for i,c in enumerate(cases,1):
        onset=int(c['protocol_onset_ns'])
        end=min(int(c['before5m_deadline_ns']),onset+180000000000,int(measurement_ns[-1]))
        mask=supported[i]&(measurement_ns>onset)&(receipt_ns>onset)&(receipt_ns<end)
        if mask.any():
            positive.append(history[i,mask]);weights.append(np.full(mask.sum(),1./mask.sum()));timestamps.extend(receipt_ns[mask].tolist())
    if not positive:raise RuntimeError('No supported early attack readout examples')
    p=np.concatenate(weights);p/=p.sum()
    return dict(normal=normal.astype(np.float32),positive=np.concatenate(positive).astype(np.float32),p=p),dict(
        normal_histories=len(normal),positive_histories=len(p),eligible_cases=len(positive),
        first_positive_receipt_ns=min(timestamps),last_positive_receipt_ns=max(timestamps),
        measurement_after_onset_required=True,clean_pairs_used=False)


def fit(lane,data,out,seed):
    import torch
    from torch import nn
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    width=4 if lane=='long' else 16
    shape=data['positive'].shape[1:]
    net=nn.Sequential(nn.Flatten(),nn.Linear(int(np.prod(shape)),width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if lane=='long' else .001,weight_decay=.0001 if lane=='long' else .001)
    batch=128 if lane=='long' else 256;epochs=20 if lane=='long' else 8
    steps=max(8,int(math.ceil((len(data['normal'])+len(data['positive']))/batch)))
    losses=[]
    for epoch in range(epochs):
        values=[]
        for _ in range(steps):
            pi=rng.choice(len(data['positive']),batch,replace=True,p=data['p']);ni=rng.integers(0,len(data['normal']),size=batch)
            a=net(torch.from_numpy(np.ascontiguousarray(data['positive'][pi]))).flatten()
            b=net(torch.from_numpy(np.ascontiguousarray(data['normal'][ni]))).flatten()
            loss=.5*(nn.functional.softplus(-a).mean()+nn.functional.softplus(b).mean())
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            values.append(float(loss.detach()))
        losses.append(float(np.mean(values)))
    arrays={}
    for i,layer in enumerate((net[1],net[3],net[5]),1):
        arrays['W%d'%i]=layer.weight.detach().numpy().T.astype(float);arrays['b%d'%i]=layer.bias.detach().numpy().astype(float)
    probe=np.concatenate((data['normal'][:16],data['positive'][:16]))
    with torch.no_grad():expected=net(torch.from_numpy(probe)).flatten().numpy()
    h=probe.reshape(len(probe),-1).astype(float)
    h=np.tanh(h@arrays['W1']+arrays['b1']);h=np.tanh(h@arrays['W2']+arrays['b2'])
    observed=(h@arrays['W3']+arrays['b3'])[:,0]
    np.testing.assert_allclose(observed,expected,rtol=2e-5,atol=2e-5)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/('%s_seed%d.npz'%(lane,seed)),**arrays)
    meta=dict(lane=lane,seed=seed,epochs=epochs,widths=[width,width],history_shape=list(shape),
              fitting_recording='2019May09',test_recording_used=False,losses=losses,
              numpy_export_max_absolute_logit_error=float(np.max(np.abs(observed-expected))))
    (out/('%s_seed%d_TRAINING.json'%(lane,seed))).write_text(json.dumps(meta,indent=2))
    print('Camera %s readout fitted: seed %d'%(lane,seed),flush=True)
    return arrays
