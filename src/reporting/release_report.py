"""Review figures and transparent tables; no score-driven result selection."""
import json
from pathlib import Path
import numpy as np
from src.data.texcup import read_csv,write_csv
from src.utils.provenance import write_json


def label(name):
    return {'PME_GSD_SELECTED':'PME–GSD (selected)','PME_GSD_MLP':'PME–GSD (fresh)',
        'PADS_O_NATIVE_AHRS_ADAPTED_Q_1':'PADS-O adaptation','GAUSSIAN_PME_FUSION_Q_1':'Gaussian PME fusion',
        'STANDALONE_MLP_LONG':'MLP control','STANDALONE_CFC_LONG':'CfC control','STANDALONE_GRU_LONG':'GRU control',
        'COMMON_PME_CUSUM':'Common-PME CUSUM','COMMON_PME_EWMA':'Common-PME EWMA'}.get(name,name.replace('_',' '))


def numeric(v):
    return None if v in ('',None) else float(v)


def save_figure(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/(name+'.pdf'),bbox_inches='tight')
    fig.savefig(folder/(name+'.svg'),bbox_inches='tight')
    fig.savefig(folder/(name+'.png'),bbox_inches='tight',dpi=240)


def make_tables(out):
    metrics=read_csv(out/'results/ROLE_COHORT_METRICS.csv');groups={}
    for row in metrics:
        if row['dataset']=='TEX_CUP':groups.setdefault((row['dataset'],row['method'],row['comparison_group'],row['role'],row['cohort']),[]).append(row)
    averaged=[]
    for key,rows in sorted(groups.items()):
        r=dict(zip(['dataset','method','comparison_group','role','cohort'],key));r.update(repetitions=len(rows),cases_per_repetition=int(rows[0]['cases']),normal_hours=float(rows[0]['normal_hours']))
        for col in ('before5m_pct','before10m_pct','capped_mean_delay_180s','normal_alarms','FA_per_hour'):
            v=np.array([float(x[col]) for x in rows]);r[col+'_mean']=float(v.mean());r[col+'_sd']=float(v.std(ddof=1)) if len(v)>1 else 0.
        averaged.append(r)
    write_csv(out/'tables/TEX_CUP_ALL_REPETITIONS.csv',averaged)
    for title,group in [('ABLATIONS',('GSD_ABLATION','PME_ABLATION')),('SAME_BACKBONE',('SAME_BACKBONE',)),('BASELINES',('NEURAL_CONTROL','COMMON_PME','MATCHED_MLP','PROPOSED'))]:
        write_csv(out/'tables'/('TEX_CUP_'+title+'.csv'),[r for r in averaged if r['comparison_group'] in group])
    external=[r for r in read_csv(out/'results/EXTERNAL_PRIMARY_SUMMARY.csv') if r['cohort']=='ALL']
    write_csv(out/'tables/EXTERNAL_PRIMARY_AND_ABLATIONS.csv',external)
    write_csv(out/'tables/SELECTED_CHECKPOINT_RESULTS.csv',read_csv(out/'results/SELECTED_CHECKPOINT_ROLE_METRICS.csv'))
    write_json(out/'tables/POPULATION_AND_COMPARISON_NOTES.json',dict(
        selected_checkpoint='Historical frozen seeds 17/29/43, separately identified; not a seed-averaged result.',
        fresh_repetitions='Every accepted repetition retained. Mean/SD describe training variation, not independent vehicle trials.',
        added_displacement='5 m and 10 m measure injected horizontal spoofing offset, not vehicle travel distance.',
        false_alarm_exposure='Unique normal drive span per method; no duplicated attack prefixes.',
        missing_support='Retained in primary case denominator; separately disclose support.',
        external='Medium-normal-calibrated DGNSS transfer; one held physical drive with synthetic variants, not zero-shot or RF-spoofer validation.',
        published_comparison='PADS-O is a documented native-AHRS adaptation. Gaussian control is not original Rothmaier RF. Original Ceccato/RF methods excluded.'))
    return metrics,averaged,external


def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    folder=out/'figures';produced=[]
    fig,ax=plt.subplots(figsize=(8.5,2.9));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    boxes=[(.025,.47,.21,'GNSS positions\n+ quality'),(.025,.07,.21,'Native IMU\n+ trusted initialization'),
        (.29,.07,.21,'Causal IMU factors\nrotation + specific force'),(.56,.28,.20,'Protected Motion\nEvidence\nlong + short'),
        (.82,.28,.15,'Guarded Sequential\nDetection\nalarm stream')]
    for x,y,w,text in boxes:
        ax.add_patch(FancyBboxPatch((x,y),w,.25,boxstyle='round,pad=.012',fc='#edf3f8',ec='#355970'));ax.text(x+w/2,y+.125,text,ha='center',va='center',fontsize=7)
    for a,b in [((.25,.59),(.548,.46)),((.25,.195),(.278,.195)),((.515,.195),(.548,.33)),((.775,.405),(.808,.405))]:ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#355970'))
    ax.text(.5,.9,'Offline fitting and normal calibration are frozen before evaluation.\nReference and attack labels are not monitoring inputs.',ha='center',va='center',fontsize=8.5)
    save_figure(fig,folder,'F1_PIPELINE');plt.close(fig);produced.append('F1_PIPELINE')
    rows=read_csv(out/'results/DETECTION_CURVES.csv')
    panels=[('TEX_CUP','DEVELOPMENT_VALIDATION','TEX-CUP: 9 May'),('TEX_CUP','INSPECTED_CROSS_DAY_CHECK','TEX-CUP: 12 May'),('URBANNAV_DEEP','HELD_EVALUATION','UrbanNav: Deep')]
    wanted={'PME_GSD_SELECTED','PME_GSD_MLP','COMMON_PME_CUSUM','COMMON_PME_EWMA','PADS_O_NATIVE_AHRS_ADAPTED_Q_1','GAUSSIAN_PME_FUSION_Q_1'}
    colors=dict(PME_GSD_SELECTED='#2ca02c',PME_GSD_MLP='#d62728',COMMON_PME_CUSUM='#1f77b4',
        COMMON_PME_EWMA='#9467bd',PADS_O_NATIVE_AHRS_ADAPTED_Q_1='#ff7f0e',GAUSSIAN_PME_FUSION_Q_1='#17becf')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),sharey=True)
    for ax,(dataset,role,title) in zip(axes,panels):
        rr=[r for r in rows if r['dataset']==dataset and r['role']==role and r['cohort']=='ALL' and r['axis']=='ADDED_DISPLACEMENT_BUDGET_M' and r['method'] in wanted]
        for method in sorted({r['method'] for r in rr}):
            values={}
            for r in rr:
                if r['method']==method:values.setdefault(float(r['value']),[]).append(float(r['percent']))
            x=sorted(values);ax.plot(x,[np.mean(values[v]) for v in x],label=label(method),color=colors[method])
        ax.axvline(5,color='.65',ls=':',lw=1);ax.axvline(10,color='.65',ls=':',lw=1);ax.set(title=title,xlabel='Added-displacement budget (m)',ylim=(0,100));ax.grid(alpha=.2)
        ax.legend(fontsize=6,loc='upper left')
    axes[0].set_ylabel('Attacks detected before budget (%)');fig.tight_layout();save_figure(fig,folder,'F2_DETECTION_VS_ERROR_BUDGET');plt.close(fig);produced.append('F2_DETECTION_VS_ERROR_BUDGET')
    op=read_csv(out/'results/OPERATING_POINTS.csv');fig,axes=plt.subplots(1,3,figsize=(11,3.2),sharey=True)
    for ax,(dataset,role,title) in zip(axes,panels):
        rr=[r for r in op if r['dataset']==dataset and r['role']==role and r['cohort']=='ALL'];families={}
        for r in rr:
            name='GSD' if r['operating_parameter']=='LONG_GUARD_MULTIPLIER' else ('PADS-O adaptation' if r['method'].startswith('PADS') else 'Gaussian PME fusion')
            families.setdefault(name,{}).setdefault(float(r['operating_value']),[]).append(r)
        for name,settings in sorted(families.items()):
            xx=[];yy=[]
            for value,rrr in sorted(settings.items()):xx.append(np.mean([float(v['FA_per_hour']) for v in rrr]));yy.append(np.mean([float(v['before5m_pct']) for v in rrr]))
            ax.plot(xx,yy,'o-',ms=3,label=name,color={'GSD':'#2ca02c','PADS-O adaptation':'#ff7f0e','Gaussian PME fusion':'#17becf'}[name])
        ax.set(title=title,xlabel='Observed false alarms / normal hour',ylim=(0,100));ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('Detected before 5 m (%)');fig.tight_layout();save_figure(fig,folder,'F3_DETECTION_FALSE_ALARM_TRADEOFF');plt.close(fig);produced.append('F3_DETECTION_FALSE_ALARM_TRADEOFF')
    fig,axes=plt.subplots(1,3,figsize=(11,3.2),sharey=True)
    for ax,cohort in zip(axes,['ALL','weak','fast']):
        rr=[r for r in rows if r['dataset']=='URBANNAV_DEEP' and r['cohort']==cohort and r['axis']=='DETECTION_DELAY_S']
        for method in sorted({r['method'] for r in rr}):
            rrr=sorted([r for r in rr if r['method']==method],key=lambda v:float(v['value']));ax.step([float(x['value']) for x in rrr],[float(x['percent']) for x in rrr],where='post',label=label(method))
        ax.set(title='Deep: '+cohort,xlabel='Seconds after onset',ylim=(0,100));ax.grid(alpha=.2)
    axes[0].set_ylabel('Detected attacks / full cohort (%)');axes[-1].legend(fontsize=6);fig.tight_layout();save_figure(fig,folder,'F4_DETECTION_OVER_TIME');plt.close(fig);produced.append('F4_DETECTION_OVER_TIME')
    f5=read_csv(out/'results/F5_ALL_DECLARED_SPAN_SCALE.csv');fig,axes=plt.subplots(2,3,figsize=(10,5.2))
    fields=[('protected_residual_norm','Projected residual norm'),('J_perp','Protected residual cost'),('unfloored_protected_scale','Unfloored protected scale'),('scale_floor','Fixed floor'),('final_scale','Final protected scale'),('ordinary_scale','Ordinary scale')]
    for ax,(field,title) in zip(axes.flat,fields):
        before=np.array([float(r[field+'_before']) for r in f5]);after=np.array([float(r[field+'_after']) for r in f5]);ax.scatter(before,after,s=8,alpha=.5)
        low=min(before.min(),after.min());high=max(before.max(),after.max());pad=max((high-low)*.05,1e-8);ax.plot([low-pad,high+pad],[low-pad,high+pad],'k:',lw=1)
        ax.set(title=title,xlabel='Before declared-span injection',ylabel='After injection');ax.ticklabel_format(style='sci',scilimits=(-3,3),axis='both')
    fig.tight_layout();save_figure(fig,folder,'F5_FIXED_DESIGN_SCALE_MECHANISM');plt.close(fig);produced.append('F5_FIXED_DESIGN_SCALE_MECHANISM')
    from src.experiments.release_support import load_npz
    state=load_npz(out/'inference/full/PME_GSD_SELECTED/DEEP.npz')
    registered=read_csv(out/'protocol/EXTERNAL_REGISTERED_CASES.csv');chosen=[0,len(registered)//2,len(registered)-1]
    fig,axes=plt.subplots(3,1,figsize=(8.5,6),sharex=True)
    trace_sources=[]
    for ax,index in zip(axes,chosen):
        case=registered[index];stream=index+1;onset=int(case['protocol_onset_ns'])
        long_age=(state['long_time_ns']-onset)/1e9;short_age=(state['time_ns']-onset)/1e9
        lm=(long_age>=-60)&(long_age<=210);sm=(short_age>=-60)&(short_age<=210)
        ax.plot(long_age[lm],state['long_score'][stream,lm],label='Accumulated/assisted long score')
        ax.plot(short_age[sm],state['short_persistent'][stream,sm],label='Persistent short score',alpha=.8)
        if not (np.isfinite(state['long_score'][stream,lm]).any() or np.isfinite(state['short_persistent'][stream,sm]).any()):
            ax.text(.5,.45,'Evidence unavailable in this interval',transform=ax.transAxes,ha='center',va='center',color='.4')
        ax.axhline(1.,color='.35',ls=':',lw=1);ax.axvline(0,color='.6',ls='--',lw=1)
        alarms=short_age[sm&state['alarm'][stream]]
        for alarm in alarms:ax.axvline(alarm,color='#b33333',alpha=.5,lw=1)
        ax.set_title(case['case_id']+'; '+case['family']+', '+case['nominal_plateau_rate_mps']+' m/s',fontsize=8)
        ax.set_ylabel('Score / guard');ax.grid(alpha=.2)
        for k in np.flatnonzero(lm):trace_sources.append(dict(case_id=case['case_id'],path='LONG',seconds_from_onset=float(long_age[k]),score=float(state['long_score'][stream,k])))
        for k in np.flatnonzero(sm):trace_sources.append(dict(case_id=case['case_id'],path='SHORT_PERSISTENT',seconds_from_onset=float(short_age[k]),score=float(state['short_persistent'][stream,k])))
    axes[0].legend(fontsize=7);axes[-1].set_xlabel('Seconds relative to onset');fig.tight_layout()
    save_figure(fig,folder,'F5B_PREDECLARED_LONG_SHORT_ALARM_TRACES');plt.close(fig);produced.append('F5B_PREDECLARED_LONG_SHORT_ALARM_TRACES')
    write_csv(out/'results/F5B_TRACE_PLOT_SOURCE.csv',trace_sources)
    cases=read_csv(out/'results/CASE_METRICS.csv');cases=[r for r in cases if r['dataset']=='URBANNAV_DEEP' and r['method']=='PME_GSD_SELECTED']
    families=['SMOOTH_RAMP','LINEAR_RAMP_CONTROL','SMOOTH_RATE_CHANGE'];rates=[.05,.1,.2,.5];matrix=np.zeros((3,4));counts=np.zeros((3,4),int)
    for i,family in enumerate(families):
        for j,rate in enumerate(rates):
            rr=[r for r in cases if r['family']==family and float(r['nominal_plateau_rate_mps'])==rate];counts[i,j]=len(rr);matrix[i,j]=100*np.mean([r['before5m']=='True' for r in rr])
    fig,ax=plt.subplots(figsize=(6.2,3.5));im=ax.imshow(matrix,vmin=0,vmax=100,cmap='viridis')
    ax.set_xticks(range(4),[str(v) for v in rates]);ax.set_yticks(range(3),['Smooth ramp','Linear ramp','Smooth rate change']);ax.set_xlabel('Nominal plateau rate (m/s)');ax.set_title('Deep: selected PME–GSD, before 5 m')
    for i in range(3):
        for j in range(4):ax.text(j,i,'%.1f%%\n(n=%d)'%(matrix[i,j],counts[i,j]),ha='center',va='center',color='white' if matrix[i,j]<55 else 'black')
    fig.colorbar(im,ax=ax,label='Full-cohort success (%)');fig.tight_layout();save_figure(fig,folder,'F6_PERFORMANCE_ACROSS_CONDITIONS');plt.close(fig);produced.append('F6_PERFORMANCE_ACROSS_CONDITIONS')
    write_json(folder/'FIGURE_INDEX.json',dict(files=produced,formats=['PDF','SVG','PNG'],status='REVIEW_LAYOUT_NOT_FINAL_MANUSCRIPT_SELECTION',
        source_data=['results/DETECTION_CURVES.csv','results/OPERATING_POINTS.csv','results/F5_ALL_DECLARED_SPAN_SCALE.csv','results/CASE_METRICS.csv'],
        warning='Methods, populations and training repetitions retain their identities; no best-outcome subset is selected.'))
    return produced


def final_report(out,summary):
    text='# Registered Full Experiments and Results Release\n\n'
    text+='The registered suite has executed. Review raw records before choosing the manuscript layout.\n\n'
    text+='## Scope\n\nTEX-CUP selected checkpoint and all accepted fresh repetitions are identified separately. UrbanNav is Medium-normal-calibrated DGNSS transfer with held Deep synthetic attacks. PADS-O is a native-AHRS input adaptation; Gaussian fusion is a matched-evidence control. Exact original Ceccato/RF reproductions and universal SOTA superiority are not claimed.\n\n'
    text+='## Reading order\n\n1. audit/FULL_EXPERIMENT_SUMMARY.json and protocol/REGISTRATION_FROZEN_BEFORE_HELD_SCORES.json\n2. tables/SELECTED_CHECKPOINT_RESULTS.csv and tables/TEX_CUP_ALL_REPETITIONS.csv\n3. results/EXTERNAL_PRIMARY_SUMMARY.csv\n4. results/OPERATING_POINTS.csv, results/BY_CONDITION.csv and reference coverage/error tables\n5. figures/ and their complete source CSVs\n\n'
    text+='Full inference arrays remain under inference/full/ and are bound in the review archive scope. Interrupted runs can reuse only verified chunks with exactly matching code/config/parent signatures. No automatic winning-result selection is performed.\n'
    (out/'REPORT.md').write_text(text,encoding='utf-8')
