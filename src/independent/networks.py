"""Standalone MLP and official ncps CfC; FIT gradients, development selection."""
from pathlib import Path
import numpy as np

def make_model(kind,channels,width,dropout=.1,history=16):
    from torch import nn
    if kind not in ('MLP','CFC'):raise ValueError('Unknown standalone family')
    class Detector(nn.Module):
        def __init__(self):
            super().__init__()
            if kind=='MLP':self.network=nn.Sequential(nn.Flatten(),nn.Linear(channels*history,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Dropout(dropout),nn.Linear(width,1))
            else:
                from ncps.torch import CfC
                self.rnn=CfC(channels,width,return_sequences=False,batch_first=True,backbone_units=width,backbone_layers=1,backbone_dropout=dropout);self.readout=nn.Linear(width,1)
        def forward(self,x,elapsed=None):
            if kind=='MLP':return self.network(x).squeeze(-1)
            if elapsed is None:y,_=self.rnn(x)
            else:
                # ncps 1.0.1 squeezes batched timespans to [B]; retain [B,1]
                # at the official CfCCell interface for correct hidden broadcasting.
                h=x.new_zeros((x.shape[0],width))
                for k in range(x.shape[1]):y,h=self.rnn.rnn_cell(x[:,k],h,elapsed[:,k:k+1])
            return self.readout(y).squeeze(-1)
    return Detector()


def batch_elapsed(time_ns,indices,starts,history):
    t=np.asarray(time_ns,np.int64);delta=np.r_[1.,np.diff(t)/1e9];out=np.zeros((len(indices),history),np.float32)
    for j,(_,k) in enumerate(indices):
        a=int(starts[k]);out[j,-(k-a+1):]=np.clip(delta[a:k+1],0.,2.5)
    return out


def history_bounds(rep,history,min_support):
    t=rep['time_ns'];n=len(t);starts=np.zeros(n,np.int64);last=0
    for k in range(n):
        if k and t[k]-t[k-1]>2_500_000_000:last=k
        starts[k]=max(last,k-history+1)
    c=np.c_[np.zeros(len(rep['available']),int),np.cumsum(rep['history_supported'],axis=1)];counts=c[:,np.arange(n)+1]-c[:,starts];return starts,rep['available']&(counts>=min_support)

def batch_histories(x,indices,starts,history):
    out=np.zeros((len(indices),history,x.shape[-1]),np.float32)
    for j,(i,k) in enumerate(indices):
        a=int(starts[k]);out[j,-(k-a+1):]=x[i,a:k+1]
    return out

def training_examples(rep,cases,history,min_support,positive_window="early5m"):
    starts,good=history_bounds(rep,history,min_support);normal=np.flatnonzero(good[0]);eligible=[]
    for i,c in enumerate(cases,1):
        on=int(c['protocol_onset_ns']);deadline=on+180_000_000_000 if positive_window=='180s' else min(on+180_000_000_000,int(c['deadline5m_ns']));ix=np.flatnonzero(good[i]&(rep['time_ns']>on)&(rep['time_ns']<deadline))
        if len(ix):eligible.append((i,ix))
    if not len(normal) or not eligible:raise ValueError('Empty early-detection fitting/validation population')
    ix=[(0,int(k)) for k in normal];y=[0.]*len(normal);w=[.5/len(normal)]*len(normal)
    for i,rows in eligible:ix.extend((i,int(k)) for k in rows);y.extend([1.]*len(rows));w.extend([.5/(len(eligible)*len(rows))]*len(rows))
    w=np.asarray(w,float)*len(w)
    return np.asarray(ix,np.int64),np.asarray(y,np.float32),w.astype(np.float32),starts,dict(unique_normal_rows=len(normal),early_positive_rows=sum(len(v) for _,v in eligible),eligible_attack_cases=len(eligible),total_cases=len(cases),later_attack_outputs='Excluded, never relabelled normal',normal_positive_mass='1/2 each; equal eligible-case positive mass',positive_window=positive_window)

def fit_scaler(rep,cases,min_support=8,positive_window="early5m"):
    ix,y,w,_,pop=training_examples(rep,cases,16,min_support,positive_window);values=rep['features'][ix[:,0],ix[:,1]].astype(float);ww=w.astype(float);ww/=ww.sum();center=(values*ww[:,None]).sum(0);variance=((values-center)**2*ww[:,None]).sum(0)
    return dict(mean=center.tolist(),scale=np.maximum(np.sqrt(variance),.01).tolist(),population=pop,scope='Labelled DEVELOPMENT_FIT examples only; no validation/check values')

def scaled(rep,scaler):
    x=np.clip((rep['features']-np.asarray(scaler['mean']))/np.asarray(scaler['scale']),-10.,10.).astype(np.float32);x[~rep['history_supported']]=0;return x

def save_model(path,model):
    values={k:v.detach().cpu().numpy() for k,v in model.state_dict().items()};path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.stem+'.writing.npz');np.savez_compressed(temp,**values);temp.replace(path);return dict(parameters=sum(v.size for v in values.values()),array_bytes=sum(v.nbytes for v in values.values()))

def load_model(path,kind,channels,profile,device,dropout=.1):
    import torch
    model=make_model(kind,channels,profile['hidden_width'],dropout,profile['history_rows'])
    with np.load(path,allow_pickle=False) as z:
        if not all(np.isfinite(z[k]).all() for k in z.files):raise ValueError('Nonfinite checkpoint')
        model.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files})
    return model.to(device).eval()

def _loss(model,x,examples,history,batch,device,time_ns):
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    ix,y,w,starts,_=examples;total=0.;count=0;model.eval()
    with torch.no_grad():
        for a in range(0,len(ix),batch):
            sl=slice(a,a+batch);h=torch.from_numpy(batch_histories(x,ix[sl],starts,history)).to(device);yy=torch.from_numpy(y[sl]).to(device);ww=torch.from_numpy(w[sl]).to(device);loss=(binary_cross_entropy_with_logits(model(h,torch.from_numpy(batch_elapsed(time_ns,ix[sl],starts,history)).to(device)),yy,reduction='none')*ww).mean();total+=float(loss.cpu())*len(ix[sl]);count+=len(ix[sl])
    return total/count

def fit(kind,train_rep,train_cases,val_rep,val_cases,scaler,profile,config,seed,path,device,log,fixed_epochs=None):
    import torch
    from torch import nn
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.backends.cudnn.enabled=False;torch.set_num_threads(int(config.get('cpu_threads',1)));torch.manual_seed(seed)
    if str(device).startswith('cuda'):torch.cuda.manual_seed_all(seed)
    history=profile['history_rows'];x=scaled(train_rep,scaler);train=training_examples(train_rep,train_cases,history,config['minimum_supported_history_rows'],config.get('positive_window','early5m'));vx=scaled(val_rep,scaler) if fixed_epochs is None else None;val=training_examples(val_rep,val_cases,history,config['minimum_supported_history_rows'],config.get('positive_window','early5m')) if fixed_epochs is None else None
    ix,y,w,starts,pop=train;model=make_model(kind,x.shape[-1],profile['hidden_width'],config['dropout'],history).to(device);optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']);rng=np.random.RandomState(seed);history_rows=[];best=np.inf;best_epoch=0;best_probe=None;bank=[];epochs=int(fixed_epochs or config['max_epochs']);size=None
    probe=torch.from_numpy(batch_histories(x,ix[:3],starts,history)).to(device)
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(ix));total=0.;count=0
        for a in range(0,len(order),config['batch_size']):
            chosen=order[a:a+config['batch_size']];h=torch.from_numpy(batch_histories(x,ix[chosen],starts,history)).to(device);yy=torch.from_numpy(y[chosen]).to(device);ww=torch.from_numpy(w[chosen]).to(device);optimizer.zero_grad();loss=(nn.functional.binary_cross_entropy_with_logits(model(h,torch.from_numpy(batch_elapsed(train_rep['time_ns'],ix[chosen],starts,history)).to(device)),yy,reduction='none')*ww).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite recurrent training loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip']);optimizer.step();total+=float(loss.detach().cpu())*len(chosen);count+=len(chosen)
        row=dict(epoch=epoch,training_loss=total/count);check=(fixed_epochs is None and (epoch in config.get('checkpoint_epochs',[1,5,10,20,40]) or epoch==epochs))
        if check:
            value=_loss(model,vx,val,history,config['prediction_batch_size'],device,val_rep['time_ns'])
            if not np.isfinite(value):raise ValueError('Nonfinite validation loss')
            row['validation_loss']=value
            bank_path=Path(path).with_name(Path(path).stem+'_epoch'+str(epoch)+'.npz');bank_size=save_model(bank_path,model);bank.append(dict(epoch=epoch,checkpoint=bank_path.name,validation_loss=value,**bank_size))
            if value<best:
                best=value;best_epoch=epoch;model.eval();size=save_model(path,model)
                with torch.no_grad():best_probe=model(probe,torch.from_numpy(batch_elapsed(train_rep['time_ns'],ix[:3],starts,history)).to(device)).detach().cpu().numpy()
        elif fixed_epochs is not None and epoch==epochs:
            best_epoch=epoch;model.eval();size=save_model(path,model)
            with torch.no_grad():best_probe=model(probe,torch.from_numpy(batch_elapsed(train_rep['time_ns'],ix[:3],starts,history)).to(device)).detach().cpu().numpy()
        history_rows.append(row);log('Baseline %s H%d W%d seed %d epoch %d/%d: FIT %.5f%s',kind,history,profile['hidden_width'],seed,epoch,epochs,row['training_loss'],(' VALID %.5f'%row['validation_loss']) if check else '')
    loaded=load_model(path,kind,x.shape[-1],profile,device,config['dropout'])
    with torch.no_grad():
        if not np.array_equal(loaded(probe,torch.from_numpy(batch_elapsed(train_rep['time_ns'],ix[:3],starts,history)).to(device)).cpu().numpy(),best_probe):raise ValueError('Exported checkpoint changed logits')
    return loaded,dict(kind=kind,seed=seed,profile=profile,best_epoch=best_epoch,best_validation_loss=None if fixed_epochs is not None else best,epochs_run=epochs,history=history_rows,training_population=pop,validation_population=val[-1] if val is not None else None,selection='Validation weighted BCE checkpoint; no cross-day/Deep selection' if fixed_epochs is None else 'Fixed selected search-seed epoch; FIT gradients only',checkpoint=Path(path).name,checkpoint_bank=bank,device=str(device),**size)

def predict(rep,scaler,models,profile,config,device,per_seed=False):
    import torch
    x=scaled(rep,scaler);starts,good=history_bounds(rep,profile['history_rows'],config['minimum_supported_history_rows']);ix=np.argwhere(good);score=np.full(good.shape,np.nan);individual=np.full((len(models),)+good.shape,np.nan) if per_seed else None
    for a in range(0,len(ix),config['prediction_batch_size']):
        batch=ix[a:a+config['prediction_batch_size']];h=torch.from_numpy(batch_histories(x,batch,starts,profile['history_rows'])).to(device)
        with torch.no_grad():logits=torch.stack([m(h,torch.from_numpy(batch_elapsed(rep['time_ns'],batch,starts,profile['history_rows'])).to(device)) for m in models]).cpu().numpy().astype(float)
        score[batch[:,0],batch[:,1]]=np.logaddexp(0.,logits.mean(0))
        if per_seed:
            for i in range(len(models)):individual[i,batch[:,0],batch[:,1]]=np.logaddexp(0.,logits[i])
    return (score,individual) if per_seed else score
