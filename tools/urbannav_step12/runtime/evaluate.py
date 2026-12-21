"""Offline metrics, called only after every detector trace has been saved."""
from pathlib import Path
import numpy as np
import pandas as pd

ORDER=('CUSUM','EWMA','SR','DIRECT','MLP','CFC','MA','PADS','PROPOSED')
NAMES=dict(CUSUM='CUSUM',EWMA='EWMA',SR='Shiryaev--Roberts',DIRECT='Single-window',
           MLP='MLP',CFC='CfC',MA='MM-VIDC (PVT-adapted)',PADS='PADS-O (adapted)',PROPOSED='Proposed')

def load_trace(path):
    with np.load(path,allow_pickle=False) as a:
        shape=tuple(a['shape'].tolist());n=shape[1]
        return dict(time_ns=a['time_ns'],stream_ids=a['stream_ids'],
            alarm=np.unpackbits(a['alarm_bits'],axis=1,count=n,bitorder='little').astype(bool),
            available=np.unpackbits(a['available_bits'],axis=1,count=n,bitorder='little').astype(bool))

def metrics(trace,cases):
    t=trace['time_ns'];alarm=trace['alarm'];available=trace['available'];ids=trace['stream_ids']
    if len(cases)!=384 or len(ids)!=385 or str(ids[0])!='NORMAL':raise ValueError('Evaluation population changed')
    index={str(x):i for i,x in enumerate(ids)};clean=set(t[alarm[0]].tolist());rows=[]
    for c in cases:
        i=index[str(c['case_id'])];on=int(c['protocol_onset_ns']);prefix=t<=on
        for key in ('alarm','available'):
            if not np.array_equal(trace[key][i,prefix],trace[key][0,prefix]):raise ValueError('Pre-onset independence failed: '+key)
        times=t[alarm[i]]
        if np.any(np.diff(times)<60000000000):raise ValueError('60 s reporting suppression failed')
        post=times[times>on];first=int(post[0]) if len(post) else None
        delay=(first-on)/1e9 if first is not None else None
        b5=first is not None and first<int(c['before5m_deadline_ns'])
        b10=first is not None and first<int(c['before10m_deadline_ns'])
        d180=delay is not None and delay<=180.
        horizon=(t>on)&(t<=on+180000000000)
        rows.append(dict(case_id=c['case_id'],onset_group_id=c['onset_group_id'],family=c['family'],
            rate_mps=float(c['nominal_plateau_rate_mps']),direction=c['direction'],protocol_onset_ns=on,
            first_post_onset_alarm_ns=first,full_followup_delay_s=delay,
            before5m=bool(b5),before10m=bool(b10),within180s=bool(d180),
            capped_delay_s=delay if d180 else 180.,pre_onset_alarm=bool(alarm[i,prefix].any()),
            first_alarm_also_in_clean_replay=first in clean,
            supported_fraction_first180s=float(np.mean(available[i,horizon]))))
    exposure=(int(t[-1])-int(t[0]))/3.6e12;na=int(alarm[0].sum())
    summary=dict(cases=384,before5m=sum(x['before5m'] for x in rows),before10m=sum(x['before10m'] for x in rows),
        within180s=sum(x['within180s'] for x in rows),normal_alarms=na,normal_exposure_h=exposure,
        FA_per_hour=na/exposure,capped_delay_s=float(np.mean([x['capped_delay_s'] for x in rows])),
        before5m_coincident_clean=sum(x['before5m'] and x['first_alarm_also_in_clean_replay'] for x in rows),
        mean_support_first180s=float(np.mean([x['supported_fraction_first180s'] for x in rows])))
    return summary,rows

def write_table(out,rows):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'URBANNAV_COMPARISON.csv',index=False,float_format='%.12g')
    lines=[r'\begin{table}[!t]',r'\caption{Detection performance on UrbanNav.}',r'\label{tab:urbannav_detection}',
        r'\centering',r'\scriptsize',r'\setlength{\tabcolsep}{2pt}',r'\renewcommand{\arraystretch}{1.12}',
        r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}',r'\toprule',
        r'Detector & 5 m$\uparrow$ & 10 m$\uparrow$ & 180 s$\uparrow$ & NA$\downarrow$ & FA/h$\downarrow$ & Delay (s)$\downarrow$ \\',r'\midrule']
    for r in rows:
        if r['method'] in ('MA','PROPOSED'):lines.append(r'\midrule')
        name=NAMES[r['method']]
        # No automatic bolding of a nonwinning numerical value.
        if r['method']=='PROPOSED':name=r'\textbf{'+name+'}'
        lines.append('%s & %d & %d & %d & %d & %.2f & %.2f \\\\'%(name,r['before5m'],r['before10m'],r['within180s'],r['normal_alarms'],r['FA_per_hour'],r['capped_delay_s']))
    lines.extend([r'\bottomrule',r'\end{tabular*}',r'\par\smallskip',r'\begin{minipage}{\columnwidth}',r'\scriptsize',
        'Counts are out of 384 synthetic attacks on Deep-Urban-1. All learned detectors are fitted on Medium-Urban-1 synthetic attacks with fixed architectures and recipes. NA: normal alarms on one clean Deep replay. Delay is capped at 180 s. Published rows are input adaptations. This is an exploratory protocol after earlier Deep results were inspected.',
        r'\end{minipage}',r'\end{table}'])
    (out/'URBANNAV_COMPARISON.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cells=[[NAMES[r['method']],str(r['before5m']),str(r['before10m']),str(r['within180s']),str(r['normal_alarms']),
            '%.2f'%r['FA_per_hour'],'%.2f'%r['capped_delay_s']] for r in rows]
    fig,ax=plt.subplots(figsize=(9,3.5));ax.axis('off')
    table=ax.table(cellText=cells,colLabels=['Detector','Before 5 m','Before 10 m','Within 180 s','NA','FA/h','Delay (s)'],
        cellLoc='center',loc='center',colWidths=[.30,.115,.12,.14,.06,.10,.12])
    table.auto_set_font_size(False);table.set_fontsize(8);table.scale(1,1.5)
    for (r,c),cell in table.get_celld().items():
        cell.set_linewidth(.35)
        if r==0:cell.set_text_props(weight='bold');cell.set_facecolor('#eeeeee')
        if c==0:cell.set_text_props(ha='left')
    ax.set_title('UrbanNav: Medium fitting / Deep test (exploratory)',fontsize=10,pad=12)
    fig.tight_layout();fig.savefig(out/'URBANNAV_COMPARISON.pdf',bbox_inches='tight')
    fig.savefig(out/'URBANNAV_COMPARISON.png',dpi=180,bbox_inches='tight');plt.close(fig)
