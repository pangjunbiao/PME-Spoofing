"""Comparison table and compact, reproducible experiment documentation."""
from pathlib import Path
import json

NAMES = {'IMU':'IMU reference', 'CUSUM':'CUSUM (GNSS--VO)',
         'PTC':'PTC-SLM detector (VO-adapted)', 'STEREO':'Proposed stereo adaptation'}


def write(root, rows, models, paired):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    ordered = [next(x for x in rows if x['method'] == name) for name in ('IMU','CUSUM','PTC','STEREO')]
    pd.DataFrame([dict(detector=NAMES[x['method']], **x) for x in ordered]).to_csv(
        root/'results/VISUAL_BASELINE_COMPARISON.csv', index=False)
    header = ['Detector','Before 5 m','Before 10 m','Within 180 s','NA','FA/h','Delay (s)']
    table_rows = [[NAMES[x['method']], x['before5m'], x['before10m'], x['within180s'],
                   x['normal_alarms'], '%.2f'%x['FA_per_hour'], '%.2f'%x['capped_delay_s']] for x in ordered]
    fig, ax = plt.subplots(figsize=(11.2,2.7)); ax.axis('off')
    table = ax.table(cellText=table_rows, colLabels=header, loc='center', cellLoc='center',
                     colWidths=[.34,.105,.11,.12,.065,.10,.13])
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1,1.65)
    for i in range(len(table_rows)+1):
        table[(i,0)].get_text().set_ha('left')
    ax.set_title('TEX-CUP sensor-adaptation segment: 384 attacks, 480 s normal exposure', fontsize=11, pad=8)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(root/('VISUAL_BASELINE_COMPARISON.'+ext), dpi=220, bbox_inches='tight')
    plt.close(fig)
    tex = [r'\begin{table}[!t]',r'\caption{Detection performance on the TEX-CUP sensor-adaptation segment.}',
           r'\label{tab:sensor_visual_baselines}',r'\centering\footnotesize',
           r'\setlength{\tabcolsep}{1.5pt}',r'\renewcommand{\arraystretch}{1.12}',
           r'\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}l*{6}{r}@{}}',
           r'\toprule',r'Detector & 5 m$\uparrow$ & 10 m$\uparrow$ & 180 s$\uparrow$ & NA$\downarrow$ & FA/h$\downarrow$ & Delay (s)$\downarrow$ \\',r'\midrule']
    for data in table_rows:
        tex.append(' & '.join(map(str,data))+r' \\')
    tex.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table}'])
    (root/'VISUAL_BASELINE_COMPARISON.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    text = ['# TEX-CUP stereo detector comparison','',
        'The original IMU and stereo detector configurations are unchanged. The new comparison adds independent CUSUM (GNSS--VO) and an explicitly adapted detector/alignment component of PTC-SLM. This is the original fixed sensor-adaptation segment, not the full-drive Table II and not a fresh blind recording.','',
        'All four rows retain all 384 attacks and the same 480 s normal exposure. New camera detectors use the same image-derived VO factors, horizontal GNSS observations, camera receipts, tracking gaps, synthetic profiles and shared 60 s report suppression. Their raw inputs contain neither IMU measurements nor reference trajectories. The IMU row remains a sensor-reference configuration with its original full-9-May fitting role.','',
        '## Results','', '| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']
    text.extend('| '+' | '.join(map(str,r))+' |' for r in table_rows)
    text += ['', '## Calibration and selection','',
        'Both new baselines calibrate their references and zero-normal-alarm operating points using the 9 May normal clip. Their finite grids are selected using the 384 synthetic attacks on that same 9 May fitting clip: before-5-m count, before-10-m count, within-180-s count, capped mean delay, then candidate identifier. No new 12 May baseline outcomes select a setting. The locked models and complete fitting grid are included. Zero fitting alarms do not guarantee zero evaluation alarms.', '',
        '- CUSUM selected: `'+models['CUSUM']['candidate']+'`.',
        '- PTC selected: `'+models['PTC']['candidate']+'`.', '',
        '## Detector definitions','',
        'CUSUM reuses the signed Gaussian mean-shift chart, clipping, confirmation, candidate resets and report suppression from the original independent-baseline source. Its new inputs are current GNSS--VO velocity innovations. A metric orthogonal alignment is fitted to preceding intervals, excluding the current GNSS interval. Normal references use 9 May only; neither protected PME features nor GSD scores are inputs.','',
        'PTC-SLM detector (VO-adapted) retains current-distance and window-sum checks, previous-step coordinate alignment, accepted-fix-only updates and frozen alignment following rejection. Shared 3-D stereo poses are matched to horizontal EN GNSS without creating GNSS altitude. Windows end at the current observation and alarms use the last required image receipt. Common timing support replaces the original sensor-rate-specific gate. Each visual reset reinitializes from available observations without attack-label access. The shared VO front end and detector-only scope replace the original visual front end and full joint navigation/mitigation optimizer. This is not an author-code reproduction.','',
        'Primary reference: Song et al. (2022), https://doi.org/10.3390/app12031386 . The mapping and executable tests are in METHOD_CARDS.md and test_baselines.py.','',
        '## Paired clean-replay diagnostics','',
        '| Detector | First within 180 s earlier than clean | Before 5 m and earlier than clean | Before 5 m at a clean alarm timestamp |',
        '|---|---:|---:|---:|']
    for item in paired:
        text.append('| %s | %d | %d | %d |' % (NAMES[item['method']],
            item['first_within180s_earlier_than_clean'], item['before5m_and_earlier_than_clean'],
            item['before5m_at_clean_alarm_timestamp']))
    text += ['', 'These offline diagnostics do not reclassify official event counts. A normal alarm can contribute to an attack replay count, so early-detection counts should be interpreted with normal alarms and paired checks. One normal alarm on this 480 s clip corresponds to 7.5 FA/h. Different selected methods need not have equal observed evaluation FA/h.','',
        '## Reproduction','',
        'Default execution replays packaged, image-derived VO factors and locked models. It does not reacquire or recompute native images. The original raw-image rebuild utility and its provenance remain in the reference bundle. Use --refit-baselines to repeat all 9 May baseline calibration and selection before 12 May replay; it does not refit the proposed models.','',
        'Authoritative outputs: results/VISUAL_BASELINE_COMPARISON.csv, per-case decision NPZs, independent case recounts, calibration/BASELINE_MODELS.json, calibration/FIT_SELECTION_GRID.csv and the validation reports.']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
