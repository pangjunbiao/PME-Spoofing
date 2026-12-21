"""Six-panel view of actual diagnostic traces; no detector logic."""
import numpy as np
from src.experiments import mechanism_validation_io as io
BLUE='#1764A0';ORANGE='#C05A05';PURPLE='#8053A5';GREEN='#147F72'

def shades(ax,t,mask,start,stop,color,alpha=.13,hatch=None):
    for k in np.flatnonzero(mask):
        a=max(start,float(t[k]));b=min(stop,float(t[k+1]) if k+1<len(t) else float(t[k])+5.)
        if b>a:ax.axvspan(a,b,color=color,alpha=alpha,lw=0,hatch=hatch,zorder=0)

def make_figure(items,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.titlesize':9.,'axes.labelsize':8.7,
        'xtick.labelsize':7.8,'ytick.labelsize':7.8,'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.75})
    role='INSPECTED_CROSS_DAY_CHECK';item=items[role];p=item['physical'];d=item['decision']
    cc=sorted([c for c in item['cases'] if c['family']=='SMOOTH_RAMP' and c['direction']=='EAST' and float(c['nominal_plateau_rate_mps'])==.1],key=lambda c:int(c['protocol_onset_ns']))
    io.require(len(cc)==8,'Fixed illustrative recipe missing');c=cc[3];i=int(np.flatnonzero(p['stream_ids']==c['case_id'])[0]);on=int(c['protocol_onset_ns'])
    post=np.flatnonzero(d['alarm'][i]&(d['time_ns']>on));first=int(d['time_ns'][post[0]]) if len(post) else None
    delay=(first-on)/1e9 if first is not None else None;path={0:None,1:'short',2:'long',3:'both'}[int(d['emitted_source'][i,post[0]]) if len(post) else 0]
    offset=float(io.distance(delay,c,item['recipe'])) if delay is not None else None;cross=(io.crossing(c,item['recipe'])-on)/1e9
    peak=int(np.argmax(np.where(p['available'][0],p['numerator'][0],-np.inf)));origin=int(p['time_ns'][peak])
    columns=[(i,on,max(75.,cross+10.,delay+12. if delay is not None else 0.),True,'Illustrative attack: 12 May\nSmooth ramp, 0.10 m/s, east'),
             (0,origin,45.,False,'Attack-free control: 12 May\nLargest normal fit improvement')]
    fig,axes=plt.subplots(3,2,figsize=(7.15,5.3));fig.subplots_adjust(left=.095,right=.985,top=.895,bottom=.195,wspace=.24,hspace=.19)
    figure_rows=[]
    for col,(j,zero,end,attack,title) in enumerate(columns):
        t=(p['time_ns']-zero)/1e9;st=(d['time_ns']-zero)/1e9;start=max(-30.,float(st[0]));stop=min(end,float(st[-1]));use=(t>=start)&(t<=stop)
        ax=axes[0,col]
        for key,color,style in (('ordinary',ORANGE,'--'),('protected',BLUE,'-')):
            ax.plot(t,np.where(p[key+'_raw'][j]>0,p[key+'_raw'][j],np.nan),color=color,ls=':',lw=.9,alpha=.8)
            ax.plot(t,p[key+'_scale'][j],color=color,ls=style,lw=1.7)
        ax.plot(t,p['floor'][j],color='.35',ls='-.',lw=1.1);ax.set_yscale('log')
        v=np.r_[p['ordinary_raw'][j,use],p['protected_raw'][j,use],p['floor'][j,use]];v=v[np.isfinite(v)&(v>0)]
        ax.set_ylim(float(v.min())/1.3,float(v.max())*1.5);ax.set_title(title,pad=8)
        ax=axes[1,col]
        for key,color,style in (('ordinary_evidence',ORANGE,'--'),('protected_evidence',BLUE,'-'),('floor_only_evidence',PURPLE,'-.')):ax.plot(t,p[key][j],color=color,ls=style,lw=1.55)
        v=np.r_[p['ordinary_evidence'][j,use],p['protected_evidence'][j,use],p['floor_only_evidence'][j,use]]
        ax.set_ylim(0.,max(1.,float(np.nanmax(v))*1.14));ax.yaxis.set_major_locator(MaxNLocator(4))
        ax=axes[2,col];shades(ax,t,d['corroboration'][j],start,stop,GREEN);shades(ax,t,d['long_waiting'][j],start,stop,'.5',.12)
        shades(ax,t,~d['long_input_available'][j],start,stop,'.7',.12,hatch='//')
        ax.plot(t,d['long_D'][j],color=BLUE,lw=1.75);ax.step(t,d['long_guard'][j],where='post',color='.12',ls='--',lw=1.2)
        v=d['long_D'][j,use];ymax=max(float(np.nanmax(v)) if np.isfinite(v).any() else 0.,float(np.nanmax(d['long_guard'][j,use])))*1.35
        ax.set_ylim(0.,ymax);ax.yaxis.set_major_locator(MaxNLocator(4))
        if attack and first is not None:
            k=int(np.searchsorted(p['time_ns'],first,side='right')-1);y=float(d['long_D'][j,k]) if np.isfinite(d['long_D'][j,k]) else .82*ymax
            ax.scatter([delay],[y],marker='v',s=32,color=GREEN,zorder=8)
            ax.text(.98,.96,'First report: %.3f s\n%.3f m; %s path'%(delay,offset,path),transform=ax.transAxes,ha='right',va='top',fontsize=7.8,color=GREEN,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=1.))
        else:ax.text(.98,.96,'No emitted alarm' if not attack else 'No post-onset alarm',transform=ax.transAxes,ha='right',va='top',fontsize=8.,color=GREEN)
        for row in range(3):
            ax=axes[row,col];ax.set_xlim(start,stop);ax.grid(axis='y',color='.92',lw=.55);ax.tick_params(length=3,width=.7,pad=2)
            ax.text(.015,.97,'('+chr(97+row*2+col)+')',transform=ax.transAxes,va='top',ha='left',fontsize=7.8,color='.3')
            ax.axvline(0.,color='.55' if attack else '.65',ls=':',lw=.9)
            if attack:
                ax.axvline(cross,color='.4',ls=':',lw=1.1)
                if first is not None:ax.axvline(delay,color=GREEN,ls=':',lw=1.,alpha=.8)
            if row<2:ax.set_xticklabels([])
        axes[0,col].text(cross if attack else 0.,.98,'5 m crossing' if attack else 'Normal peak',transform=axes[0,col].get_xaxis_transform(),ha='right',va='top',fontsize=7.2,color='.35',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.5))
        if attack:axes[0,col].text(0.,.98,'Onset',transform=axes[0,col].get_xaxis_transform(),ha='left',va='top',fontsize=7.2,color='.35',bbox=dict(facecolor='white',edgecolor='none',alpha=.85,pad=.5))
        axes[2,col].set_xlabel('Time from attack onset (s)' if attack else 'Time from normal peak (s)')
        for k in np.flatnonzero(use):
            r=dict(column=col+1,partition=role,case_id=str(p['stream_ids'][j]),time_ns=int(p['time_ns'][k]),relative_time_s=float(t[k]))
            for key in ('added_displacement_m','J0','J1_heading_first','J1_joint','J_perp','numerator','ordinary_raw','protected_raw','floor','ordinary_scale','protected_scale'):r[key]=float(p[key][j,k])
            r.update(D=float(d['long_D'][j,k]),H=float(d['long_guard'][j,k]),lower_guard_authorized=bool(d['corroboration'][j,k]),long_waiting=bool(d['long_waiting'][j,k]),supported=bool(d['long_input_available'][j,k]));figure_rows.append(r)
    axes[0,0].set_ylabel('Error scale\n(log scale)');axes[1,0].set_ylabel('Common numerator\ndivided by scale');axes[2,0].set_ylabel('Decision score $D_k$\nand active guard $H_k$')
    handles=[Line2D([],[],color=BLUE,lw=1.7,label='Protected scale / evidence'),Line2D([],[],color=ORANGE,lw=1.6,ls='--',label='Ordinary scale / evidence'),
        Line2D([],[],color=PURPLE,lw=1.6,ls='-.',label='Floor-only evidence'),Line2D([],[],color='.4',lw=1.,ls=':',label='Raw scales (before floor)'),
        Line2D([],[],color='.35',lw=1.1,ls='-.',label='Frozen scale floor'),Line2D([],[],color='.12',lw=1.2,ls='--',label='Active long guard'),
        Line2D([],[],color=GREEN,ls='none',marker='v',ms=4.5,label='First emitted alarm'),Patch(facecolor=GREEN,alpha=.18,label='Lower guard authorized'),Patch(facecolor='.5',alpha=.17,label='Long-path waiting period')]
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.54,.015),frameon=False,fontsize=7.4,columnspacing=1.2,handlelength=2.3)
    folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png','svg'):fig.savefig(str(folder/('SCALE_PROTECTION_AND_ALARM_FORMATION_V2.'+ext)),dpi=340,bbox_inches='tight',pad_inches=.05,facecolor='white')
    plt.close(fig);io.write_csv(out/'figure_data/SIX_PANEL_LONG_GRID.csv',figure_rows)
    result=dict(partition=role,case_id=c['case_id'],selection_rule='Fourth chronological onset; SMOOTH_RAMP 0.10 m/s EAST; not conditional on detection',
        onset_ns=on,first_5m_crossing_ns=io.crossing(c,item['recipe']),first_emitted_alarm_ns=first,exact_delay_s=delay,
        added_displacement_at_alarm_m=offset,emitting_path=path,successful_before5m=bool(first is not None and first<io.crossing(c,item['recipe'])),
        normal_control_id=str(p['stream_ids'][0]),normal_peak_ns=origin,normal_selection='Maximum supported normal numerator, earliest tie',
        all_evaluated_variants_in_aggregate=768,headings_or_post_onset_states_forced_equal=False,no_global_only_alarm_time_claim=True)
    io.atomic_bytes(folder/'CAPTION_AND_READING_GUIDE.md',GUIDE.encode());return result

GUIDE='''Caption: Scale protection and sequential alarm formation.

Left: fixed-recipe illustrative attack. Right: a separate unmodified normal-driving interval at its largest supported fit-improvement numerator. The same-time paired clean/attacked comparisons are in the aggregate summaries; the right panel is an additional high-response normal control.

Panels (a,b): ordinary/protected raw and floored scales, with the common frozen context floor. Panels (c,d): exactly the same finalized heading-first numerator divided by ordinary, protected and floor-only denominators. This is a scale-only comparison. Panels (e,f): actual pre-decision assisted D_k and active H_k of the finalized full detector; the blue line here is D_k. End-to-end controls separately use their matching fitted downstream components.

Vertical lines mark onset, the continuous first 5 m crossing and the first emitted report. The annotation gives delay, displacement and path. Green shading marks lower-guard authorization by motion context AND persistent short evidence. Grey shading marks long-path waiting; unsupported intervals are hatched when present. Score gaps are retained. The detector ran through the complete preceding history, without reset at the displayed boundary or onset.

This example is a timely success but is selected by its fixed recipe/onset index, not a success filter. All 768 variants remain in the aggregate. A short-path report need not coincide with a long-guard crossing. A fixed-state global reference does not establish a global-only detector alarm time.
'''
