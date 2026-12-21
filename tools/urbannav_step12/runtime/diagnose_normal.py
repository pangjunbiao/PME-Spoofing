"""Attribute observed development normal reports to the actual GSD paths."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_development import load,representations
from core import context,readouts
import transfer as proposed


def diagnose(run):
    run=Path(run);manifest=json.loads((run/'run_manifest.json').read_text())
    source=Path(manifest['inputs']['2']['directory']);bounds=json.loads((run/'BOUNDS.json').read_text())
    sensor=json.loads((run/'calibration/SENSOR_FIT.json').read_text())
    g=load(source/'prepared/Medium-Urban-1/operational/gnss.npz')
    g['position_scale_m']=np.maximum(.02,sensor['hdop_multiplier']*g['hdop'])
    raw=load(source/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz')
    raw['beta_corrected_mps']=raw['beta_raw_mps']-raw['force_correction_jacobian_s']@np.asarray(sensor['force_correction_mps2'])
    f=proposed.adapt_factors(raw,sensor['force_covariance']);forest=load(run/'calibration/context.npz')
    c=context.motion_context(f,forest);initial=json.loads((run/'calibration/INITIAL_REFERENCES.json').read_text())
    hist,ok,sx,so,runtime,inp=representations(g,f,c,g['position_EN_m'][None],initial['scale_floors'],initial['normal_transform'])
    short=[load(run/('learned/short_w16_seed%d.npz'%s)) for s in (17,29,43)]
    sp=readouts.predict_short(short,sx,so);records=[]
    for model_file in sorted((run/'calibration').glob('w*_tau*.json')):
        key=model_file.stem;width=int(key.split('_')[0][1:]);model=json.loads(model_file.read_text())
        long=[load(run/('learned/long_w%d_seed%d.npz'%(width,s))) for s in (17,29,43)]
        lp=readouts.predict(long,hist);lp[~ok]=np.nan
        d=proposed.replay(inp,runtime['motion_bin'],g['time_ns'],lp,sp,model)
        saved=load(run/('review/'+key+'_DECISIONS.npz'))
        np.testing.assert_array_equal(d['alarm'][0],saved['alarm'][0])
        t=d['time_ns'];m=(t>=bounds['development_start_ns'])&(t<=bounds['development_end_ns'])
        short_candidates=proposed.path_candidates(g['time_ns'],d['short_persistent'])
        sc=set(g['time_ns'][short_candidates[0]].tolist());lc=set(d['long_time_ns'][d['long_candidate'][0]].tolist())
        reports=[]
        for time in t[d['alarm'][0]&m].tolist():
            paths=[]
            if time in sc:paths.append('SHORT')
            if time in lc:paths.append('LONG')
            assert paths
            reports.append(dict(time_ns=int(time),qualifying_paths=paths))
        records.append(dict(candidate=key,normal_reports=reports,normal_trace_recomputed_identically=True))
    result=dict(records=records,Deep_used=False,threshold_changed=False,
        interpretation='Report provenance identifies qualifying paths in these observed normal replays; it does not establish a universal cause or a successful fix.')
    (run/'review/NORMAL_REPORT_PROVENANCE.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run_directory');a=p.parse_args();diagnose(a.run_directory)
