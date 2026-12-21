"""Fixed MLP readouts and published CfC/GRU comparison cells."""
import numpy as np
import torch
from torch import nn
from ncps.torch import CfCCell
WINDOW=13
class TemporalModel(nn.Module):
    def __init__(self,kind,size,input_size=5):
        super().__init__();self.kind=kind;self.size=size
        if kind=='CFC':
            self.cell=CfCCell(input_size,size,mode='default',backbone_activation='tanh',
                              backbone_units=size,backbone_layers=1,backbone_dropout=0.)
            self.head=nn.Linear(size,1)
        elif kind=='GRU':
            self.cell=nn.GRUCell(input_size,size);self.head=nn.Linear(size,1)
        elif kind=='WINDOW_MLP':
            self.network=nn.Sequential(nn.Flatten(),nn.Linear(WINDOW*input_size,size),
                nn.Tanh(),nn.Linear(size,size),nn.Tanh(),nn.Linear(size,1))
        else:raise ValueError(kind)
    def forward(self,x):
        if self.kind=='WINDOW_MLP':return self.network(x).squeeze(-1)
        h=torch.zeros((len(x),self.size),dtype=x.dtype,device=x.device)
        age=torch.zeros((len(x),1),dtype=x.dtype,device=x.device)
        for k in range(x.shape[1]):
            current=x[:,k];dt=current[:,3:4]*5.;ok=current[:,2:3]>.5
            age=age+dt
            reset=(age>15.)|(current[:,4:5]>.5)
            h=torch.where(reset,torch.zeros_like(h),h)
            if self.kind=='CFC':
                candidate,_=self.cell(current,h,torch.clamp(dt/5.,min=.001))
            else:candidate=self.cell(current,h)
            h=torch.where(ok,candidate,h*torch.exp(-dt/30.))
            age=torch.where(ok,torch.zeros_like(age),age)
        return self.head(h).squeeze(-1)

def parameter_count(model):return sum(p.numel() for p in model.parameters())

class ShortMLP(nn.Module):
 def __init__(self):
  super().__init__();self.network=nn.Sequential(nn.Flatten(),nn.Linear(169,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh(),nn.Linear(16,1))
  for layer in self.network:
   if isinstance(layer,nn.Linear):nn.init.normal_(layer.weight,0.,layer.in_features**-.5);nn.init.zeros_(layer.bias)
 def forward(self,x):return self.network(x).squeeze(-1)
def make_model(kind,width):
 if kind=='MLP_SHORT':return ShortMLP()
 return TemporalModel({'MLP_LONG':'WINDOW_MLP','CFC_LONG':'CFC','GRU_LONG':'GRU'}[kind],width,7)
