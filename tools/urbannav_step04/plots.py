"""Compact normal-only diagnostics, never attack performance plots."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def make_plots(run):
    run=Path(run);out=run/'plots';out.mkdir()
    fig,axes=plt.subplots(2,1,figsize=(9,4.5),layout='constrained')
    for ax,name in zip(axes,('Medium-Urban-1','Deep-Urban-1')):
        with np.load(run/'prepared'/name/'context.npz',allow_pickle=False) as a:
            t=(a['time_ns']-a['time_ns'][0])/1e9
            ax.plot(t,a['low_motion_score'],lw=.8,label='Medium-normal calibrated context')
            ax.axhline(.95,color='black',ls='--',lw=.7,label='Unchanged cutoff 0.95')
            ax.fill_between(t,0,1,where=a['ready'],color='gray',alpha=.12,label='Vertical proxy available')
        ax.set(title=name,ylabel='Context score',ylim=(0,1.02));ax.grid(alpha=.15)
    axes[0].legend(fontsize=7,ncol=3,loc='lower right');axes[-1].set_xlabel('Seconds from recording start')
    fig.savefig(out/'normal_context_availability.png',dpi=160);plt.close(fig)
    table=pd.read_csv(run/'review/CONTEXT_COMPATIBILITY.csv')
    fig,ax=plt.subplots(figsize=(6,3),layout='constrained')
    for i,name in enumerate(('Medium-Urban-1','Deep-Urban-1')):
        x=table[table.recording==name]
        ax.bar(np.arange(2)+i*.32,x.long_geometry_windows,width=.3,label=name)
    ax.set_xticks([.16,1.16],['Strict source context','Normal-calibrated context'])
    ax.set_ylabel('Supported long PME windows');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    fig.savefig(out/'context_compatibility.png',dpi=160);plt.close(fig)
