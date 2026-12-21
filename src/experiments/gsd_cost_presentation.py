"""Operating-point tables plus the verified detection/FA-cost matrix."""
import numpy as np
from src.experiments import mechanism_validation_io as io
from src.experiments.gsd_cost_matrix import RULES, prepare_matrix, matrix_view

LABELS = dict(GLOBAL='Global guard',CONTEXT_ONLY='Motion context only',
              CORROBORATED='Proposed corroborated guard',DIRECT='Direct decisions')
COLOURS = dict(GLOBAL='#4477AA',CONTEXT_ONLY='#D68C00',CORROBORATED='#228833',DIRECT='#AA3377')
MARKERS = dict(GLOBAL='o',CONTEXT_ONLY='s',CORROBORATED='^',DIRECT='D')


def present(out,selected,all_rows,budgets,log):
    roles=io.ROLES;lookup={(r['role'],r['rule'],r['setting_id']):r for r in all_rows}
    grouped={}
    for row in selected:
        key=(row['rule'],row['setting_id'])
        grouped.setdefault(key,set()).add(int(row['budget_development_normal_alarms']))
    md=['| Dev. alarm budget | Rule | Multiplier | Partition | Before 5m ↑ | Before 10m ↑ | Within 180s ↑ | NA ↓ | FA/h ↓ | Capped delay (s) ↓ |',
        '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    tex=[r'\begin{table*}[!t]',r'\caption{Development-selected decision operating points.}',
         r'\label{tab:gsd_cost_operating}',r'\centering\footnotesize',r'\setlength{\tabcolsep}{2pt}',
         r'\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llr*{12}{r}@{}}',r'\toprule',
         r'& & & \multicolumn{6}{c}{9 May: development validation} & \multicolumn{6}{c}{12 May: inspected cross-day check} \\',
         r'\cmidrule(lr){4-9}\cmidrule(lr){10-15}',
         r'Budget & Decision rule & Mult.'+2*r' & 5 m $\uparrow$ & 10 m $\uparrow$ & 180 s $\uparrow$ & NA $\downarrow$ & FA/h $\downarrow$ & Delay (s) $\downarrow$'+r' \\',r'\midrule']
    default=next(r for r in all_rows if r['role']==roles[0] and r['rule']=='CORROBORATED' and r['multiplier']==1.)
    entries=[(rule,point,','.join(str(v) for v in sorted(bs))) for (rule,point),bs in grouped.items()]
    if ('CORROBORATED',default['setting_id']) not in grouped:
        entries.append(('CORROBORATED',default['setting_id'],'Default'))
    entries.sort(key=lambda x:(x[2]=='Default',RULES.index(x[0]),float(lookup[(roles[0],x[0],x[1])]['multiplier'])))
    for rule,point,budget in entries:
        cells=[]
        for role in roles:
            r=lookup[(role,rule,point)]
            values=[str(int(r[k])) for k in ('before5m','before10m','detected_180s','normal_alarms')]
            values.extend('%.2f'%float(r[k]) for k in ('FA_per_hour','capped_mean_delay_180s'));cells.extend(values)
            md.append('| %s | %s | %.6g | %s | %s |'%(budget,LABELS[rule],r['multiplier'],'9 May' if role==roles[0] else '12 May',' | '.join(values)))
            log.info('SELECTED %s | budget %s | %s | multiplier %.6g | %s/%s/%s | NA %s | FA/h %.5f | capped delay %.2f s',
                     role,budget,rule,r['multiplier'],r['before5m'],r['before10m'],r['detected_180s'],r['normal_alarms'],r['FA_per_hour'],r['capped_mean_delay_180s'])
        tex.append('%s & %s & %.4g & %s'%(budget,{'GLOBAL':'Global','CONTEXT_ONLY':'Context only','CORROBORATED':'Corroborated','DIRECT':'Direct'}[rule],lookup[(roles[0],rule,point)]['multiplier'],' & '.join(cells))+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table*}'])
    io.atomic_bytes(out/'tables/SELECTED_OPERATING_POINTS.md',('\n'.join(md)+'\n').encode())
    io.atomic_bytes(out/'tables/SELECTED_OPERATING_POINTS.tex',('\n'.join(tex)+'\n').encode())
    # Presentation only: keep every selected budget and the original default.
    rows,reference,checked_budgets=prepare_matrix(selected,all_rows,budgets)
    folder=out/'figures';folder.mkdir(parents=True,exist_ok=True)
    matrix_view(rows,reference,checked_budgets,folder)
    plot_rows=[dict(point_kind='development-selected',**row) for row in selected]
    plot_rows.extend(dict(point_kind='unchanged-proposed-default',**reference[role]) for role in roles)
    io.write_csv(folder/'PLOT_SOURCE.csv',plot_rows)
    io.atomic_bytes(folder/'CAPTION_AND_READING_GUIDE.md',READING_GUIDE.encode('utf-8'))
    # A stable copy makes the newest figure easy to find in the project.
    stable=out.parent/'paper_figure/gsd_cost_v2';stable.mkdir(parents=True,exist_ok=True)
    names=['GSD_COST_BUDGET_MATRIX_V2.'+ext for ext in ('pdf','png','svg')]
    for name in names+['PLOT_SOURCE.csv','CAPTION_AND_READING_GUIDE.md']:
        io.atomic_bytes(stable/name,(folder/name).read_bytes())
    provenance=dict(source_run=str(out.resolve()),thresholds_reselected=False,
                    figure='GSD_COST_BUDGET_MATRIX_V2.pdf',
                    source_file_sha256={name:io.sha(out/'results'/name) for name in
                        ('SELECTED_OPERATING_POINTS.csv','ALL_EVALUATED_POINTS.csv')})
    io.write_json(stable/'MATRIX_SOURCE.json',provenance)
    log.info('Matrix figure: %s',folder/'GSD_COST_BUDGET_MATRIX_V2.pdf')
    log.info('Latest figure copy: %s',stable/'GSD_COST_BUDGET_MATRIX_V2.pdf')
    levels={role:sorted({int(r['normal_alarms']) for r in selected if r['role']==role}) for role in roles}
    return dict(main_presentation='two_panel_budget_matrix',observed_normal_count_levels=levels,
                figure='figures/GSD_COST_BUDGET_MATRIX_V2.pdf',no_interpolation=True,
                thresholds_selected_on_development_only=True,selected_rows=len(rows),
                color_limits=[0,384],columns_are_development_budget_ceilings=True,
                observed_FA_per_hour_displayed_in_every_cell=True)


READING_GUIDE = """Caption: Early detection and observed false-alarm cost at development-selected thresholds.

Rows are the four decision rules. Columns are development normal-alarm count ceilings, not equal observed false-alarm rates. Each cell shows before-5-m detections out of 384 (large) and actual observed FA/h (small). Both days use identical development-selected thresholds. The common color scale encodes detections only; darker color is not evidence of a better overall tradeoff. The unchanged proposed default appears below each matrix as a separate reference.

All budget columns are retained, including ties. Cross-day rates are observed, not retuned. All late, missed and unavailable cases remain in the established detection denominator. Numerical summaries retain before-10-m detection, within-180-s detection, normal alarm counts and capped mean delay. No interpolation or smoothing is used.
"""
