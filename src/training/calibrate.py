"""Frozen calibration loading only; this stage fits no parameters."""
import json
from pathlib import Path
import numpy as np
from src.utils.provenance import sha256_file

def load_frozen(root,expected_manifest):
    directory=Path(root)/'models/frozen_reference'
    manifest=directory/'PAYLOAD_MANIFEST.json'
    if sha256_file(manifest)!=expected_manifest:raise ValueError('Frozen payload manifest changed')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    for r in data['files']:
        p=directory/r['file']
        if p.is_symlink() or not p.is_file() or p.stat().st_size!=r['bytes'] or sha256_file(p)!=r['sha256']:
            raise ValueError('Frozen payload content changed: '+r['file'])
    models={}
    for path in ('long','short'):
        models[path]=[]
        for seed in (17,29,43):
            with np.load(str(directory/('%s_seed%d.npz'%(path,seed))),allow_pickle=False) as a:
                models[path].append({k:a[k] for k in a.files})
    return json.loads((directory/'CALIBRATION.json').read_text()),models

def fit_normal_transform(score, bins, mask, gain, remaining):
    """Offline first-part normal FIT only. No attack samples accepted."""
    x=np.log1p(np.maximum(np.asarray(score,dtype=float),0.))
    mask=np.asarray(mask,bool)&np.isfinite(x)
    if mask.sum()<30: raise ValueError('Insufficient normal FIT transform data')
    med=float(np.median(x[mask])); mad=float(1.4826*np.median(np.abs(x[mask]-med)))
    spread=max(mad,float(np.std(x[mask]))*.25,.05)
    centers=[];scales=[];counts=[]
    for b in range(3):
        m=mask&(bins==b); counts.append(int(m.sum()))
        if m.sum()>=30:
            mb=float(np.median(x[m])); sb=max(float(1.4826*np.median(np.abs(x[m]-mb))), .25*spread,.05)
        else: mb,sb=med,spread
        centers.append(mb);scales.append(sb)
    g=np.asarray(gain)[mask];g=g[np.isfinite(g)&(g>0)]
    r=np.asarray(remaining)[mask];r=r[np.isfinite(r)&(r>0)]
    return dict(centers=centers,scales=scales,counts=counts,
        gain_scale=max(float(np.median(g)) if len(g) else 1.,1e-12),
        remaining_scale=max(float(np.quantile(r,.95)) if len(r) else 1.,1e-9),
        fitting_rows=int(mask.sum()),score_transform='log1p(max(score,0))')
