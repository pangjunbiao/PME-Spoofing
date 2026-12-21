"""Optional additional real-data verification; no attack benchmark is scored."""
from pathlib import Path
import argparse,json
import numpy as np
from core import context,pme
from transfer import load_npz,save_json,fit_references,run_normal,sha

HERE=Path(__file__).resolve().parent

def verify(step02,run):
    step02,run=map(Path,(step02,run));p=run/'prepared/Medium-Urban-1'
    model=json.loads((run/'calibration/TRANSFER_MODEL.json').read_text())
    bounds=json.loads((step02/'calibration/medium_temporal_split.json').read_text())
    original=json.loads((HERE/'assets/TEXCUP_G0311_R2.json').read_text())['model']
    models={lane:[load_npz(HERE/('assets/%s_seed%d.npz'%(lane,seed))) for seed in (17,29,43)] for lane in ('long','short')}
    forest=load_npz(HERE/'assets/medium_context.npz')
    g=load_npz(p/'gnss.npz');f=load_npz(p/'factors.npz');c=load_npz(p/'context.npz')
    changed={k:v.copy() for k,v in g.items()}
    future=changed['time_ns']>bounds['fit_end_ns'];rng=np.random.default_rng(712)
    changed['position_EN_m'][future]+=rng.normal(size=(int(future.sum()),2))*1000
    fitted,_=fit_references(changed,f,c,bounds,models,original)
    maxdiff=0.
    for key in fitted:
        if key in ('scale_floors','normal_transform'):
            fields=('by_motion_bin','overall') if key=='scale_floors' else ('centers','scales','gain_scale','remaining_scale')
            for field in fields:maxdiff=max(maxdiff,float(np.max(np.abs(np.asarray(fitted[key][field])-np.asarray(model[key][field])))))
        elif isinstance(fitted[key],(int,float)):
            maxdiff=max(maxdiff,abs(float(fitted[key])-float(model[key])))
    if maxdiff>1e-12:raise ValueError('Future normal positions changed fitting')
    geometry=pme.add_noise_geometry(pme.make_geometry(g['time_ns'],g['usable'],g['position_scale_m'],c))
    age=(g['time_ns']-g['time_ns'][0])/1e9
    moved=g['position_EN_m']+age[:,None]*np.array([.2,-.1])[None]
    base=pme.bank_error(g['position_EN_m'],g['time_ns'],geometry)
    paired=pme.bank_error(moved,g['time_ns'],geometry)
    scale_error=float(np.max(np.abs(base-paired)))
    if scale_error>1e-8:raise ValueError('Declared active-drift scale invariance failed')
    prefix=[]
    for name in ('Medium-Urban-1','Deep-Urban-1'):
        p=run/'prepared'/name;gg=load_npz(p/'gnss.npz');ff=load_npz(p/'factors.npz')
        n=len(gg['time_ns'])*3//4
        cp,rp,lp,sp,ok,dp=run_normal({k:v[:n] for k,v in gg.items()},
            {k:v[:n] for k,v in ff.items()},forest,models,model)
        full=load_npz(p/'normal_decisions.npz');cut=full['time_ns']<=dp['time_ns'][-1]
        if not np.array_equal(dp['time_ns'],full['time_ns'][cut]):raise ValueError('Prefix clock differs')
        for key in ('alarm','available'):
            if not np.array_equal(dp[key],full[key][:,cut]):raise ValueError('Future data changed '+key)
        ref=load_npz(p/'normal_readouts.npz');lm=ref['long_time_ns']<=rp['time_ns'][-1]
        np.testing.assert_allclose(lp,ref['long_positive'][:,lm],atol=1e-10,rtol=1e-10,equal_nan=True)
        np.testing.assert_allclose(sp,ref['short_positive'][:,:n],atol=1e-10,rtol=1e-10,equal_nan=True)
        prefix.append(dict(recording=name,prefix_rows=n,alarm_mismatches=0,support_mismatches=0))
    payload=json.loads((HERE/'PAYLOAD_MANIFEST.json').read_text())
    for row in payload['files']:
        if sha(HERE/row['path'])!=row['sha256']:raise ValueError('Delivered source asset changed')
    result=dict(future_normal_positions_fit_max_difference=maxdiff,
        declared_active_drift_scale_max_difference=scale_error,causal_prefix_replays=prefix,
        source_neural_checkpoint_integrity=True,passed=True,
        no_attack_benchmark_loaded=True,Deep_reference_read=False)
    save_json(run/'review/REAL_DATA_VERIFICATION.json',result)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--step02-dir',required=True);ap.add_argument('--step04-dir',required=True)
    a=ap.parse_args();print(json.dumps(verify(a.step02_dir,a.step04_dir),indent=2))
