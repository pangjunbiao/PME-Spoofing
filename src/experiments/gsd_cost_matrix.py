"""Matrix presentation only; no fitting, selection or decision replay."""


import numpy as np


ROLES = ('DEVELOPMENT_VALIDATION','INSPECTED_CROSS_DAY_CHECK')


RULES = ('GLOBAL','CONTEXT_ONLY','CORROBORATED','DIRECT')


ROW_NAMES = ('Global guard','Motion context\nonly','Corroborated\nGSD','Direct decisions')


TITLES = ('9 May: development validation','12 May: inspected cross-day')


def require(value,message):
    if not value:raise ValueError(message)


def prepare_matrix(raw, defaults, expected_budgets):
    integer=('budget_development_normal_alarms','before5m','before10m','detected_180s','normal_alarms','cases')
    floating=('multiplier','FA_per_hour','normal_hours','capped_mean_delay_180s')
    selected=[]
    for original in raw:
        r=dict(original)
        for k in integer:r[k]=int(r[k])
        for k in floating:r[k]=float(r[k])
        require(r['role'] in ROLES and r['rule'] in RULES,'Unexpected rule or partition')
        require(r['cases']==384 and 0<=r['before5m']<=r['before10m']<=384,'Detection-count bounds differ')
        require(0<=r['detected_180s']<=384 and 0<=r['capped_mean_delay_180s']<=180,'Metric bounds differ')
        require(r['multiplier']>0 and r['normal_hours']>0,'Invalid threshold or exposure')
        require(abs(r['normal_alarms']/r['normal_hours']-r['FA_per_hour'])<1e-9,'FA/h inconsistent with unique normal exposure')
        selected.append(r)
    budgets=sorted({r['budget_development_normal_alarms'] for r in selected})
    require(budgets==sorted(int(b) for b in expected_budgets),'Budget labels differ from selected rows')
    require(0 in budgets,'Zero development alarm budget missing')
    keys={(r['role'],r['rule'],r['budget_development_normal_alarms']) for r in selected}
    require(len(keys)==len(selected)==len(ROLES)*len(RULES)*len(budgets),'Duplicate or missing selected point')
    by_key={(r['role'],r['rule'],r['budget_development_normal_alarms']):r for r in selected}
    for rule in RULES:
        for budget in budgets:
            a=by_key[(ROLES[0],rule,budget)];b=by_key[(ROLES[1],rule,budget)]
            require(a['setting_id']==b['setting_id'] and a['multiplier']==b['multiplier'],'Cross-day threshold was changed')
            require(a['normal_alarms']<=budget,'Selected development point exceeds its budget')
    reference={}
    for role in ROLES:
        candidates=[r for r in defaults if r['role']==role and r['rule']=='CORROBORATED' and float(r['multiplier'])==1.]
        require(len(candidates)==1,'Original proposed default missing or duplicated')
        r=dict(candidates[0]);r['before5m']=int(r['before5m']);r['FA_per_hour']=float(r['FA_per_hour']);reference[role]=r
    return selected,reference,budgets


def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.labelsize':8.3,
                         'axes.titlesize':8.8,'xtick.labelsize':7.8,'ytick.labelsize':7.8,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    return plt


def save(fig,out,name):
    out.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','svg'):
        fig.savefig(str(out/(name+'.'+ext)),dpi=360,bbox_inches='tight',pad_inches=.055,facecolor='white')


def matrix_view(selected,reference,budgets,out):
    plt=setup()
    from matplotlib.colors import LinearSegmentedColormap,Normalize
    from matplotlib.cm import ScalarMappable
    cmap=LinearSegmentedColormap.from_list('paper_teal',['#F4F8FA','#C6DDE1','#79A9B5','#15536C'])
    norm=Normalize(vmin=0,vmax=384)
    fig=plt.figure(figsize=(7.25,3.45))
    axes=[fig.add_axes([.125,.245,.305,.53]),fig.add_axes([.615,.245,.305,.53])]
    lookup={(r['role'],r['rule'],r['budget_development_normal_alarms']):r for r in selected}
    for col,(ax,role,title) in enumerate(zip(axes,ROLES,TITLES)):
        values=np.asarray([[lookup[(role,rule,b)]['before5m'] for b in budgets] for rule in RULES])
        ax.imshow(values,cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
        ax.set_xticks(np.arange(len(budgets)));ax.set_xticklabels([str(b) for b in budgets])
        ax.xaxis.tick_top();ax.tick_params(axis='x',length=0,pad=6)
        ax.set_yticks(range(4));ax.set_yticklabels(ROW_NAMES,fontsize=7.7);ax.tick_params(axis='y',length=0,pad=6)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_xticks(np.arange(-.5,len(budgets),1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=2.);ax.tick_params(which='minor',bottom=False,top=False,left=False)
        for i,rule in enumerate(RULES):
            for j,budget in enumerate(budgets):
                r=lookup[(role,rule,budget)];rgb=cmap(norm(r['before5m']))[:3]
                luminance=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
                color='white' if luminance<.57 else '#173542'
                ax.text(j,i-.105,str(r['before5m']),ha='center',va='center',fontsize=10.1,fontweight='semibold',color=color)
                ax.text(j,i+.19,'FA/h %.2f'%r['FA_per_hour'],ha='center',va='center',fontsize=6.7,color=color,alpha=.95)
        ax.text(.5,1.33,'('+chr(97+col)+') '+title,transform=ax.transAxes,ha='center',va='bottom',fontsize=8.9)
        ref=reference[role]
        ax.scatter([-.015],[-.20],marker='*',s=72,facecolor='#E6BF55',edgecolor='#27343A',linewidth=.7,
                   transform=ax.transAxes,clip_on=False,zorder=5)
        ax.text(.07,-.20,'Proposed default: %d   |   FA/h %.2f'%(ref['before5m'],ref['FA_per_hour']),
                transform=ax.transAxes,ha='left',va='center',fontsize=7.7,color='#283C46')
    fig.text(.52,.865,'Development normal-alarm budget (count)',ha='center',fontsize=8.2)
    cax=fig.add_axes([.948,.245,.014,.53]);bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax)
    bar.set_ticks([0,96,192,288,384]);bar.ax.tick_params(length=2,labelsize=7.);bar.outline.set_linewidth(.4)
    bar.set_label('Before 5 m detections '+r'$\uparrow$',fontsize=7.5,labelpad=5)
    fig.text(.52,.055,'Large value: detections before 5 m (out of 384)    |    Small value: observed FA/h '+r'$\downarrow$',
             ha='center',fontsize=7.4,color='#435660')
    save(fig,out,'GSD_COST_BUDGET_MATRIX_V2');plt.close(fig)
