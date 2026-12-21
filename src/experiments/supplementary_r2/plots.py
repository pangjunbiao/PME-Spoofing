"""Publication plots from verified numerical summaries only."""
import numpy as np

def draw_fixed_design(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .common import ROLES
    fields=['ordinary_scale_after','unfloored_protected_scale_after','final_scale_after']
    labels=['Ordinary residual scale','Unfloored protected scale','Final protected scale']
    colors=['#C45A00','#1261A0','#168575']
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(7.1,4.65),sharex=True)
    for col,role in enumerate(ROLES):
        rr=[r for r in rows if r['role']==role];amps=sorted({float(r['amplitude']) for r in rr})
        for row in (0,1):
            ax=axes[row,col]
            for key,label,color in zip(fields,labels,colors):
                if row==1 and key=='ordinary_scale_after':continue
                q=np.asarray([np.quantile([float(r[key])/float(r['scale_floor_before']) for r in rr if float(r['amplitude'])==a],[.25,.5,.75]) for a in amps])
                ax.plot(amps,q[:,1],color=color,label=label,lw=1.8,marker='o',ms=3,ls='--' if key=='final_scale_after' else '-')
                if key!='final_scale_after':ax.fill_between(amps,q[:,0],q[:,2],color=color,alpha=.12)
            ax.axhline(1.,color='.35',ls=':',lw=1.,label='Fixed scale floor');ax.grid(axis='y',color='.9',lw=.6)
            ax.set_title(('(%s) '%('abcd'[row*2+col]))+('9 May' if col==0 else '12 May')+(': ordinary and protected' if row==0 else ': protected-scale detail'),fontsize=9)
            if col==0:ax.set_ylabel('Scale / fixed normal-FIT floor')
            if row:ax.set_xlabel('Declared-span perturbation multiplier');ax.set_ylim(bottom=0)
    handles,labels0=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels0,loc='lower center',ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.09,right=.99,top=.94,bottom=.18,wspace=.28,hspace=.4)
    folder=out/'figures';folder.mkdir(exist_ok=True)
    for ext in ('pdf','png','svg'):fig.savefig(folder/('S1_PME_FIXED_DESIGN_MECHANISM.'+ext),dpi=240)
    plt.close(fig)
def draw_intervals(intervals, OUT):
    from .common import ROLES
    from .analyses import CONTROLS
    controls=CONTROLS
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8.3,6.1),sharey=True)
    positions=[];labels=[]
    for group,role in enumerate(ROLES):
        for index,(control,label) in enumerate(controls):
            y=14-group*8-index;positions.append(y);labels.append(('9 May: ' if group==0 else '12 May: ')+label)
            color=('#1261A0','#B96412')[group]
            for ax,metric in zip(axes,('before5m','before10m')):
                r=next(r for r in intervals if r['role']==role and r['control']==control and r['metric']==metric)
                ax.plot([r['lower95'],r['upper95']],[y,y],color=color,lw=1.5)
                ax.plot(r['estimate'],y,'o',color=color,ms=4)
            axes[1].text(1.035,y,'%+d'%r['delta_normal_alarms'],transform=axes[1].get_yaxis_transform(),va='center',fontsize=7.7)
    axes[0].set_yticks(positions);axes[0].set_yticklabels(labels,fontsize=7.7)
    for ax,budget in zip(axes,(5,10)):
        ax.axvline(0,color='.4',ls=':',lw=.85);ax.axhline(7,color='.86',lw=.8)
        ax.grid(axis='x',color='.92',lw=.6);ax.set_ylim(-1,15)
        ax.set_xlabel('Proposed minus control\n(attack count)',fontsize=8.4)
        ax.set_title('Before %d m: conditional 95%% interval'%budget,fontsize=8.5)
    axes[1].text(1.035,1.025,'Change in\nnormal alarms',transform=axes[1].transAxes,fontsize=7.7)
    fig.subplots_adjust(left=.275,right=.88,top=.92,bottom=.12,wspace=.18)
    for ext in ('pdf','png','svg'):fig.savefig(OUT/'figures'/('S3_PAIRED_COMPONENT_INTERVALS_R2.'+ext),dpi=300,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)
