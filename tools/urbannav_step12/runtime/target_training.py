"""Medium-only supervised fitting for every learned detector; no Deep inputs."""
from pathlib import Path
import json,math,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
from torch import nn
from baselines import networks,navigation
from core import pme,short_physics,readouts
import transfer as proposed
from engine import load,physical_for
from build_attacks import eligible_onsets,select_onsets,required_followup_s,inject_positions,deadline_ns

HERE=Path(__file__).resolve().parent

def save_json(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf-8')

def medium_cases(g,f,bounds):
    if not (1621218700000000000<=int(g['time_ns'][0])<1621218900000000000):
        raise ValueError('Training accepts the registered Medium recording only')
    recipe=json.loads((HERE/'texcup_source_recipe.json').read_text());protocol=recipe['protocol']
    followup=required_followup_s(recipe)
    eligible=eligible_onsets(g,f,dict(minimum_supported_prehistory_s=120.,maximum_gnss_factor_interval_s=2.5),followup)
    eligible=eligible[(eligible.time_ns>=bounds['fit_start_ns']) &
                      (eligible.time_ns<=bounds['fit_end_ns']-int(followup*1e9))].reset_index(drop=True)
    onsets=select_onsets(eligible,8);cases=[];positions=[g['position_EN_m']]
    for onset in onsets.to_dict('records'):
        on=int(onset['time_ns'])
        for family in protocol['families']:
            for rate in protocol['plateau_rates_mps']:
                for direction,vector in protocol['directions_EN'].items():
                    attacked,_,_=inject_positions(g,on,family,rate,vector,protocol)
                    d5,_=deadline_ns(on,5.,family,rate,protocol)
                    cases.append(dict(case_id='MEDIUM_FIT_%06d'%(len(cases)+1),role='DEVELOPMENT_FIT',
                        recording='Medium-Urban-1',role_id='MEDIUM_FIT',family=family,
                        onset_group_id='MEDIUM_ONSET_%02d'%onset['onset_group_index'],
                        protocol_onset_ns=on,nominal_plateau_rate_mps=rate,direction=direction,deadline5m_ns=d5))
                    positions.append(attacked['position_EN_m'])
    if len(cases)!=384:raise ValueError('Medium training population must have 384 cases')
    return cases,np.stack(positions),onsets

def example_population(history,ok,t,cases,bounds):
    normal=np.flatnonzero(ok[0]&(t>=bounds['fit_start_ns'])&(t<=bounds['fit_end_ns']))
    x=[history[0,normal]];y=[np.zeros(len(normal),np.float32)];weights=[np.full(len(normal),.5/len(normal))]
    eligible=[]
    for i,c in enumerate(cases,1):
        end=min(c['deadline5m_ns'],c['protocol_onset_ns']+180000000000,bounds['fit_end_ns'])
        selected=np.flatnonzero(ok[i]&(t>c['protocol_onset_ns'])&(t<end))
        if len(selected):eligible.append((i,selected))
    if len(normal)<30 or not eligible:raise ValueError('Insufficient Medium proposed fitting examples')
    for i,ix in eligible:
        x.append(history[i,ix]);y.append(np.ones(len(ix),np.float32))
        weights.append(np.full(len(ix),.5/len(eligible)/len(ix)))
    x=np.concatenate(x).astype(np.float32);y=np.concatenate(y);w=np.concatenate(weights);w/=w.sum()
    if not np.isfinite(x).all() or not np.isclose(w[y==0].sum(),.5):raise ValueError('Invalid class-balanced fitting population')
    return dict(x=x,y=y,p=w),dict(unique_normal_rows=len(normal),positive_rows=int((y==1).sum()),
        eligible_cases=len(eligible),normal_mass=.5,positive_mass=.5,positive_window='strict before min(5m,180s)')

def prepare(g,raw_factors,f,c,bounds,cal,model,imu,run,log):
    cache=run/'training_cache';cache.mkdir(parents=True)
    cases,positions,onsets=medium_cases(g,raw_factors,bounds)
    save_json(cache/'cases.json',cases);save_json(cache/'bounds.json',bounds)
    onsets.to_csv(cache/'MEDIUM_ONSETS.csv',index=False)
    np.save(cache/'medium_positions.npy',positions)
    geom=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    long_hist=[];long_ok=[];short_raw=[];short_ok=[];features=[];available=[];supported=[]
    ph=physical_for(g,imu,cal['independent_physical'])
    config=json.loads((HERE/'assets/source_config.json').read_text())
    for start in range(0,len(positions),24):
        pos=positions[start:start+24]
        raw=pme.score_positions(pos,g['time_ns'],geom,model['scale_floors'])
        runtime,t=pme.scheduled(raw,geom,g['time_ns']);runtime['time_ns']=t
        inp=readouts.pack_inputs(runtime,model['normal_transform'],'heading_first_protected',True)
        readouts.expose_quality_factors(inp,runtime,model['normal_transform']);x,ok=readouts.windows(inp)
        long_hist.append(x);long_ok.append(ok)
        x,ok=short_physics.features(g,f,c,pos);short_raw.append(x);short_ok.append(ok)
        rep=navigation.residuals(g,ph,pos,config['physical'])
        features.append(rep['features']);available.append(rep['available']);supported.append(rep['history_supported'])
        log('Medium fitting representations: %d/385 histories',min(start+24,385))
    lh=np.concatenate(long_hist);lo=np.concatenate(long_ok)
    sx=np.concatenate(short_raw);so=np.concatenate(short_ok)
    sh=np.lib.stride_tricks.sliding_window_view(np.pad(sx,((0,0),(12,0),(0,0))),13,axis=1).transpose(0,1,3,2)
    long_examples,la=example_population(lh,lo,t,cases,bounds)
    short_examples,sa=example_population(sh,so,g['time_ns'],cases,bounds)
    np.savez_compressed(cache/'LONG_EXAMPLES.npz',**long_examples)
    np.savez_compressed(cache/'SHORT_EXAMPLES.npz',**short_examples)
    rep=dict(time_ns=g['time_ns'],features=np.concatenate(features),available=np.concatenate(available),
        history_supported=np.concatenate(supported))
    fit=(g['time_ns']>=bounds['fit_start_ns'])&(g['time_ns']<=bounds['fit_end_ns'])
    rep['available'][:,~fit]=False
    np.savez_compressed(cache/'INDEPENDENT_REPRESENTATION.npz',**rep)
    scaler=networks.fit_scaler(rep,cases,config['neural']['minimum_supported_history_rows'],positive_window='180s')
    save_json(cache/'SCALER.json',scaler)
    save_json(cache/'POPULATION.json',dict(LONG=la,SHORT=sa,independent=scaler['population'],
        fitting_recording='Medium-Urban-1',test_recording_used=False,source_epochs_fixed=True,
        checkpoint_selection_from_Deep=False))
    return cache

class ProposedMLP(nn.Module):
    def __init__(self,lane):
        super().__init__();width=4 if lane=='long' else 16;dim=91 if lane=='long' else 169
        self.network=nn.Sequential(nn.Flatten(),nn.Linear(dim,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))
        if lane=='short':
            for layer in self.network:
                if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,0.,layer.in_features**-.5);nn.init.zeros_(layer.bias)
    def forward(self,x):return self.network(x).squeeze(-1)

def fit_proposed(lane,seed,cache,out,emit):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);data=load(cache/(lane.upper()+'_EXAMPLES.npz'))
    net=ProposedMLP(lane);epochs=20 if lane=='long' else 8;batch=128 if lane=='long' else 256
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if lane=='long' else .001,
        weight_decay=.0001 if lane=='long' else .001)
    steps=max(8,int(math.ceil(len(data['y'])/batch)));history=[]
    for epoch in range(1,epochs+1):
        net.train();losses=[]
        for _ in range(steps):
            ix=rng.choice(len(data['y']),batch,replace=True,p=data['p'])
            xx=torch.from_numpy(np.ascontiguousarray(data['x'][ix]));yy=torch.from_numpy(data['y'][ix])
            opt.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(net(xx),yy)
            if not torch.isfinite(loss):raise ValueError('Nonfinite proposed training loss')
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();losses.append(float(loss.detach()))
        history.append(dict(epoch=epoch,loss=float(np.mean(losses)),updates=steps))
        emit('Proposed %s seed %d epoch %d/%d loss %.6f',lane,seed,epoch,epochs,history[-1]['loss'])
    net=net.double().eval();layers=[net.network[i] for i in (1,3,5)]
    arrays={}
    for i,layer in enumerate(layers,1):
        arrays['W%d'%i]=layer.weight.detach().numpy().T.copy();arrays['b%d'%i]=layer.bias.detach().numpy().copy()
    path=out/('%s_seed%d.npz'%(lane,seed));np.savez_compressed(path,**arrays)
    probe=data['x'][:23].astype(float)
    with torch.no_grad():truth=np.logaddexp(0.,net(torch.from_numpy(probe)).numpy())
    prediction=readouts.predict([arrays],probe[None])[0]
    np.testing.assert_allclose(truth,prediction,atol=1e-12,rtol=1e-12)
    pd.DataFrame(history).to_csv(out/('%s_seed%d_LOSS.csv'%(lane,seed)),index=False)
    save_json(out/('%s_seed%d_TRAINING.json'%(lane,seed)),dict(seed=seed,lane=lane,epochs=epochs,
        width=4 if lane=='long' else 16,examples=len(data['y']),normal_examples=int((data['y']==0).sum()),
        fitting_recording='Medium-Urban-1',initialization='FROM_SCRATCH_SOURCE_ARCHITECTURE',
        source_recipe='20/8 epochs; AdamW; source learning rates, decay and batch sizes',
        numpy_export_checked=True,Deep_used=False))

def worker(seed,cache_string,out_string):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    cache,out=Path(cache_string),Path(out_string);out.mkdir(parents=True,exist_ok=True)
    logpath=out/('seed%d_CONSOLE.txt'%seed)
    def emit(message,*args):
        line=message%args if args else message
        with logpath.open('a',encoding='utf-8') as f:f.write(line+'\n')
        if 'epoch' not in line or any(('epoch %d/'%k) in line for k in (1,5,8,10,15,20,25,30,35,40)):
            print(line,flush=True)
    fit_proposed('long',seed,cache,out,emit);fit_proposed('short',seed,cache,out,emit)
    rep=load(cache/'INDEPENDENT_REPRESENTATION.npz');cases=json.loads((cache/'cases.json').read_text())
    scaler=json.loads((cache/'SCALER.json').read_text());config=json.loads((HERE/'assets/source_config.json').read_text())
    selected=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    for kind,epochs in [('MLP',40),('CFC',20)]:
        _,metadata=networks.fit(kind,rep,cases,None,None,scaler,selected[kind]['profile'],config['neural'],
            seed,out/('%s_seed%d.npz'%(kind,seed)),'cpu',emit,fixed_epochs=epochs)
        save_json(out/('%s_seed%d_TRAINING.json'%(kind,seed)),metadata)
    return seed

def fit_all(g,raw_factors,f,c,bounds,cal,model,imu,run,log):
    cache=prepare(g,raw_factors,f,c,bounds,cal,model,imu,run,log)
    cal['source_training_scaler']=json.loads((cache/'SCALER.json').read_text())
    out=run/'calibration/learned';out.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(worker,seed,str(cache.resolve()),str(out.resolve())) for seed in (17,29,43)]
        for task in as_completed(futures):log('Completed all four learned components for seed %d',task.result())
    config=json.loads((HERE/'assets/source_config.json').read_text());selected=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    nets={kind:[networks.load_model(out/('%s_seed%d.npz'%(kind,seed)),kind,56,selected[kind]['profile'],'cpu',config['neural']['dropout']) for seed in (17,29,43)] for kind in ('MLP','CFC')}
    learned={lane:[load(out/('%s_seed%d.npz'%(lane,seed))) for seed in (17,29,43)] for lane in ('long','short')}
    return nets,learned

def update_normal_guards(g,f,c,bounds,cal,model,nets,learned,imu):
    model,audit=proposed.fit_references(g,f,c,bounds,learned,model)
    # The balanced supervised scaler, like the neural weights, is fitted on
    # Medium only. This legacy dictionary key is consumed by the source runner.
    config=json.loads((HERE/'assets/source_config.json').read_text())
    rep=navigation.residuals(g,physical_for(g,imu,cal['independent_physical']),g['position_EN_m'][None],config['physical'])
    # fit_all writes the scaler beside the fitting cache; caller sets its value.
    scaler=cal['source_training_scaler']
    mask=(g['time_ns']>=bounds['fit_start_ns']+95000000000)&(g['time_ns']<=bounds['fit_end_ns'])
    from engine import guards_from_normal
    for kind in ('MLP','CFC'):
        profile=cal['methods'][kind]['profile']
        score=networks.predict(rep,scaler,nets[kind],profile,config['neural'],'cpu')
        cal['methods'][kind]['guard']=guards_from_normal(score,np.broadcast_to(mask,score.shape))
    return model,cal,audit
