"""Paired conditional intervals; no operating point or example selection."""
from pathlib import Path
import numpy as np

def draw(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.experiments.reliability_statistics import ROLES
    controls=[('ABLATION__PME_ORDINARY_SCALE','Ordinary scale'),('ABLATION__LONG_ONLY','Long only'),
              ('ABLATION__SHORT_ONLY','Short only'),('ABLATION__DIRECT_READOUT_DECISIONS','Direct decisions'),
              ('GUARD__GSD_ALWAYS_GLOBAL','Always global guard'),('GUARD__GSD_CONTEXT_ONLY','Context-only guard')]
    lookup={(r['role'],r['right'],r['metric']):r for r in rows if r['left']=='MLP__PROTECTED__GSD'}
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8.0,5.5),sharey=True)
    positions=[];labels=[]
    for group,role in enumerate(ROLES):
        for index,(control,label) in enumerate(controls):
            y=12-group*7-index;positions.append(y);labels.append(('9 May: ' if group==0 else '12 May: ')+label)
            color=('#1261A0','#B96412')[group]
            for ax,metric in zip(axes,('before5m','before10m')):
                r=lookup[(role,control,metric)]
                ax.plot([r['lower95'],r['upper95']],[y,y],color=color,lw=1.4)
                ax.plot(r['estimate'],y,'o',color=color,ms=4)
            r=lookup[(role,control,'before10m')]
            axes[1].text(1.04,y,'%+d'%r['delta_normal_alarms'],transform=axes[1].get_yaxis_transform(),va='center',fontsize=7)
    axes[0].set_yticks(positions);axes[0].set_yticklabels(labels,fontsize=7.5)
    for ax,budget in zip(axes,(5,10)):
        ax.axvline(0,color='.45',ls=':',lw=.9);ax.axhline(5.5,color='.88',lw=.7)
        ax.grid(axis='x',color='.93',lw=.6);ax.set_ylim(-1,13)
        ax.set_xlabel('Full PME-GSD minus control\n(attack count)',fontsize=8)
        ax.set_title('Before %d m: conditional 95%% interval'%budget,fontsize=8.5)
    axes[1].text(1.04,1.035,'Change in\nnormal alarms',transform=axes[1].transAxes,ha='left',fontsize=7)
    fig.subplots_adjust(left=.27,right=.88,top=.91,bottom=.14,wspace=.16)
    folder=Path(out)/'figures';folder.mkdir(exist_ok=True)
    for ext in ('png','pdf','svg'):fig.savefig(folder/('S3_PAIRED_COMPONENT_INTERVALS.'+ext),dpi=220)
    plt.close(fig)
