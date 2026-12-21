"""Fixed paired/unpaired training and source standalone-network fits."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import torch
from torch import nn
from core import readouts
from baselines import networks
from run_step07 import load,js


class Net(nn.Module):
    def __init__(self,lane,dim):
        super().__init__();width=16 if lane=='long' else 32
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(dim,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        if lane=='short':
            for layer in self.network:
                if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,0.,layer.in_features**-.5);nn.init.zeros_(layer.bias)
    def forward(self,x):return self.network(x).squeeze(-1)


def fit_readout(lane,paired,seed,cache,out,emit):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);data=load(cache/(lane.upper()+'_PAIRS.npz'))
    net=Net(lane,int(np.prod(data['positive_x'].shape[1:])));batch=128 if lane=='long' else 256;epochs=20 if lane=='long' else 8
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if lane=='long' else .001,weight_decay=.0001 if lane=='long' else .001)
    steps=max(8,int(math.ceil((len(data['positive_x'])+len(data['normal_x']))/batch)));history=[]
    for epoch in range(1,epochs+1):
        losses=[];ranks=[]
        for _ in range(steps):
            ix=rng.choice(len(data['positive_x']),batch,replace=True,p=data['positive_p'])
            ni=rng.integers(0,len(data['normal_x']),size=batch)
            attack=net(torch.from_numpy(np.ascontiguousarray(data['positive_x'][ix])))
            normal=net(torch.from_numpy(np.ascontiguousarray(data['normal_x'][ni])))
            bce=.5*(nn.functional.softplus(-attack).mean()+nn.functional.softplus(normal).mean())
            if paired:
                clean=net(torch.from_numpy(np.ascontiguousarray(data['matched_clean_x'][ix])))
                ranking=nn.functional.softplus(-(attack-clean)).mean()
                loss=bce+.5*ranking;ranks.append(float(ranking.detach()))
            else:loss=bce
            if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),ranking_loss=float(np.mean(ranks)) if ranks else 0.,updates=steps))
        if epoch in (1,5,8,10,15,20):emit('%s %s seed %d epoch %d/%d: %.6f','paired' if paired else 'unpaired',lane,seed,epoch,epochs,history[-1]['loss'])
    net.double().eval();arrays={}
    for i,layer in enumerate([net.network[k] for k in (1,3,5)],1):
        arrays['W%d'%i]=layer.weight.detach().numpy().T.copy();arrays['b%d'%i]=layer.bias.detach().numpy().copy()
    probe=data['positive_x'][:23].astype(float)
    with torch.no_grad():expected=np.logaddexp(0.,net(torch.from_numpy(probe)).numpy())
    np.testing.assert_allclose(readouts.predict([arrays],probe[None])[0],expected,rtol=1e-12,atol=1e-12)
    stem=('paired' if paired else 'unpaired')+'_'+lane+'_seed'+str(seed)
    np.savez_compressed(out/(stem+'.npz'),**arrays);pd.DataFrame(history).to_csv(out/(stem+'_LOSS.csv'),index=False)
    js(out/(stem+'_TRAINING.json'),dict(seed=seed,lane=lane,paired=paired,pair_loss_weight=.5 if paired else 0.,epochs=epochs,
        width=16 if lane=='long' else 32,normal_examples=len(data['normal_x']),positive_pairs=len(data['positive_x']),
        input_channels=data['positive_x'].shape[-1],training_endpoint_ns=int(data['positive_time_ns'].max()),
        Deep_used=False,clean_pair_used_at_runtime=False,numpy_export_verified=True))


def worker(seed,cache_string,out_string,runtime_string):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cache,out,runtime=Path(cache_string),Path(out_string),Path(runtime_string)
    log=out/('seed%d_CONSOLE.txt'%seed)
    def emit(message,*args):
        line=message%args if args else message
        with log.open('a',encoding='utf-8') as f:f.write(line+'\n')
        if 'Baseline' not in line or any(('epoch %d/'%k) in line for k in (1,5,10,15,20,30,40)):print(line,flush=True)
    for paired in (False,True):
        for lane in ('long','short'):fit_readout(lane,paired,seed,cache,out,emit)
    rep=load(cache/'INDEPENDENT_REPRESENTATION.npz');cases=json.loads((cache/'cases.json').read_text())
    scaler=json.loads((cache/'SCALER.json').read_text());config=json.loads((runtime/'assets/source_config.json').read_text())
    selected=json.loads((runtime/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    for kind,epochs in (('MLP',40),('CFC',20)):
        _,meta=networks.fit(kind,rep,cases,None,None,scaler,selected[kind]['profile'],config['neural'],seed,
            out/('%s_seed%d.npz'%(kind,seed)),'cpu',emit,fixed_epochs=epochs)
        meta['training_cohort']='SAME_BROADER_MEDIUM_COHORT_AS_PROPOSED';js(out/('%s_seed%d_TRAINING.json'%(kind,seed)),meta)
    return seed
