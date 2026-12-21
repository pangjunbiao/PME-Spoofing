"""Compact tables and an explicit experiment-scope report."""
from __future__ import annotations
import json
from pathlib import Path


def write_report(root,results,assets):
    root=Path(root);assets=Path(assets)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'IMU':'IMU motion reference','STEREO':'Stereo-camera motion reference'}
    header=['Motion reference','Before 5 m','Before 10 m','Within 180 s','NA','FA/h','Delay (s)']
    rows=[[names[r['method']],r['before5m'],r['before10m'],r['within180s'],r['normal_alarms'],
        '%.2f'%r['FA_per_hour'],'%.2f'%r['capped_delay_s']] for r in results]
    fig,ax=plt.subplots(figsize=(10,1.9));ax.axis('off')
    table=ax.table(cellText=rows,colLabels=header,loc='center',cellLoc='center',colWidths=[.32,.11,.12,.13,.07,.10,.13])
    table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.7)
    ax.set_title('TEX-CUP: bounded IMU-to-stereo replacement pilot',fontsize=11)
    fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(root/('SENSOR_COMPARISON.'+ext),dpi=220,bbox_inches='tight')
    plt.close(fig)
    latex=['\\begin{table}[!t]','\\caption{Sensor replacement on matched TEX-CUP clips.}',
        '\\label{tab:sensor_replacement}','\\centering\\footnotesize',
        '\\begin{tabular}{lrrrrrr}','\\toprule',
        'Motion reference & 5 m & 10 m & 180 s & NA & FA/h & Delay (s) \\\\', '\\midrule']
    for row in rows:latex.append(' & '.join(map(str,row))+' \\\\')
    latex+=['\\bottomrule','\\end{tabular}','\\end{table}']
    (root/'SENSOR_COMPARISON.tex').write_text('\n'.join(latex))
    text='''# TEX-CUP sensor-replacement pilot

This experiment replaces the independent IMU motion reference with stereo-camera motion. The cameras supply metric relative motion using an independently calibrated stereo baseline. No IMU, GNSS position, attack label or reference trajectory enters visual odometry.

The sensor-specific physical comparison and readouts must be adapted: camera velocity is not integrated IMU specific force. Protected normalization, the normal-data floor, reinforcement-only long accumulation, two-output short persistence and shared 60 s reporting retain their original roles. This is a test of the framework's adaptation, not a claim that IMU equations are sensor independent.

Both variants use the same 480 s clip of 12 May, 384 synthetic attacks, onset groups, displacement deadlines, actual alarm timestamps and normal exposure. The camera model is fitted on the registered 480 s clip of 9 May and locked before this 12 May detector comparison. The original IMU model and weights remain unchanged. All cases are retained, including unavailable visual evidence. No state reset uses the attack onset.

The original full-drive TEX-CUP table is a different experiment. This bounded pilot must not replace those full-drive counts. Previous results on TEX-CUP were already known; this is not a fresh blind external test. These reported operating points are not a comparison at a matched false-alarm budget. A 480 s normal clip gives an unstable FA/h estimate: one normal alarm corresponds to 7.5 FA/h.

Default execution reproduces detection from packaged, image-derived motion factors and frozen weights. It does not download or recompute images. `rebuild_vision.py` separately reacquires the declared native stereo pairs by verified HTTP byte ranges and repeats visual odometry.

## Observed results

'''
    text+='| '+' | '.join(header)+' |\n|'+'|'.join(['---']*len(header))+'|\n'
    text+='\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
    text+='\n\nThe CSV and per-case traces are authoritative. Clean-replay overlap and support coverage remain in the machine-readable results; an alarm coinciding with a clean replay is not independent evidence that the injected drift caused that alarm.\n'
    stereo=next(r for r in results if r['method']=='STEREO')
    text+='\nIn the stereo replay, %d of the %d first alarms before 5 m have exactly the same timestamps in the clean replay. These counts retain the established event metric and are not reclassified, but all early alarms cannot be attributed to the injected drift. The sensor-replacement result supports feasibility with a higher observed false-alarm cost; it does not establish equivalent reliability to the IMU variant.\n'%(stereo['before5m_coincident_clean'],stereo['before5m'])
    model=json.loads((assets/'camera_model/CAMERA_MODEL.json').read_text())
    text+='\n## Configuration details\n\n'
    text+='The original IMU detector uses its existing 60 s long-window physical model and original full-fitting-role checkpoints. The stereo adapter uses a 30 s motion window and newly fitted, sensor-specific readouts from the bounded fitting clip. This experiment tests practical adaptation; its rows do not isolate the sensor hardware as the only changed quantity.\n\n'
    if model['moving_guard']==model['global_guard']:
        text+='The stereo moving-context guard falls back to the global guard because its clean calibration has fewer than 30 supported moving-context windows. Thus this particular camera pilot does not demonstrate a benefit from lowering the moving-context threshold. Protected normalization and sequential accumulation remain active.\n'
    (root/'REPORT.md').write_text(text,encoding='utf-8')
