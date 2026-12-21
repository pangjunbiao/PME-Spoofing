"""Normal-drive diagnostics; GNSS is plotted, never used to estimate visual motion."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from experiment import load,js
from visual_odometry import align_visual_to_gnss
from pipeline import physical_representation


def build(assets,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    assets,out=Path(assets),Path(out);out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(8,4.7),sharex=True)
    model=__import__('json').loads((assets/'camera_model/CAMERA_MODEL.json').read_text())
    records={}
    for ax,role in zip(axes,('FIT','CHECK')):
        g=load(assets/'inputs'/(role+'_gnss.npz'));v=load(assets/'visual'/(role+'_VISUAL_MOTION.npz'))
        c=align_visual_to_gnss(v,g['time_ns']);dt=np.diff(g['time_ns'])/1e9
        gs=np.r_[np.nan,np.linalg.norm(np.diff(g['position_EN_m'],axis=0)/dt[:,None],axis=1)]
        vs=np.linalg.norm(c['velocity'],axis=1);vs[~c['interval_supported']]=np.nan
        raw,_,short=physical_representation(g,c,g['position_EN_m'],model['scale_floors'])
        age=(g['time_ns']-g['time_ns'][0])/1e9
        ax.plot(age,gs,color='.55',lw=.8,label='Observed GNSS speed')
        ax.plot(age,vs,color='black',lw=.8,label='Stereo-only speed')
        ax.set_title('9 May fitting clip' if role=='FIT' else '12 May evaluation clip',fontsize=10)
        ax.set_ylabel('Speed (m/s)');ax.grid(alpha=.2);ax.set_xlim(0,480)
        ok=c['interval_supported'];error=np.abs(gs[ok]-vs[ok])
        records[role]=dict(gnss_epochs=len(age),stereo_pairs=len(v['time_ns']),
            supported_visual_steps=int(v['step_supported'].sum()),tracking_resets=int(v['segment'].max()),
            supported_GNSS_aligned_visual_intervals=int(ok.sum()),scheduled_long_windows=int(raw['available'].shape[1]),
            supported_long_windows=int(raw['available'].sum()),supported_short_outputs=int(short.sum()),
            median_absolute_normal_speed_disagreement_mps=float(np.median(error)),
            p95_absolute_normal_speed_disagreement_mps=float(np.quantile(error,.95)),
            median_visual_receipt_delay_s=float(np.median((c['available_ns'][c['supported']]-g['time_ns'][c['supported']])/1e9)),
            GNSS_used_to_estimate_visual_motion=False,reference_used=False)
    axes[0].legend(frameon=False,fontsize=8);axes[-1].set_xlabel('Time from clip start (s)')
    fig.tight_layout()
    for ext in ('pdf','png'):fig.savefig(out/('MOTION_AUDIT.'+ext),dpi=200,bbox_inches='tight')
    plt.close(fig);js(out/'MOTION_SUPPORT_AUDIT.json',records)
    return records
