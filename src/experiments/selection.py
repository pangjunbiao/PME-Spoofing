"""Finite, FIT-only statistical-policy selection."""
import numpy as np
from src.baselines import sequential
from src.training.calibrate import fit_normal_transform
from src.models.readouts import transform
from src.evaluation.metrics import case_metrics

def composite(st,sn,lt,ln,model=None):
    v=sn.copy();ix=np.searchsorted(st,lt)
    if not np.array_equal(st[ix],lt):raise ValueError('Composite clock mismatch')
    v[:,ix]=np.fmax(v[:,ix],ln);ok=np.isfinite(v);bins=np.zeros(v.shape,np.int32)
    if model is None:model=fit_normal_transform(v[0],bins[0],ok[0],np.ones(len(st)),np.ones(len(st)))
    z=transform(v,bins,model)
    return dict(time_ns=st,z=z,available=ok,direction=np.zeros(z.shape+(2,)),quality=np.ones(z.shape)),model

def fit_rules(inp,ids,cases,deadlines,grids,log):
    if any(c['role']!='DEVELOPMENT_FIT' for c in cases):raise ValueError('Selection accepts FIT cases only')
    normal={k:v if k=='time_ns' else v[:1] for k,v in inp.items()};lookup={str(v):i for i,v in enumerate(ids)};selected={};trials=[]
    for kind,grid in grids.items():
        best=None
        for params in grid:
            cal,env=sequential.calibrate(normal,params,int(inp['time_ns'][0]));r=sequential.run(inp,params,cal['threshold'],save_scores=False)
            rows=[case_metrics(inp['time_ns'],r['alarm'][lookup[c['case_id']]],inp['available'][lookup[c['case_id']]],c,deadlines) for c in cases]
            objective=(sum(r['strict_before5m'] for r in rows),-sum(r['capped_delay_180s'] for r in rows),sum(r['before5m'] for r in rows if r['family']=='SMOOTH_RAMP' and float(r['nominal_plateau_rate_mps'])==.05))
            trial=dict(kind=kind,parameters=dict(params),calibration=cal,FIT_objective=list(objective),FIT_cases=len(rows));trials.append(trial)
            if best is None or objective>best[0]:best=(objective,trial)
        selected[kind]=best[1];log('FIT selected %s from %d registered settings',kind,len(grid))
    return selected,trials

def run_rule(inp,spec):
    h=spec['calibration']['threshold'];r=sequential.run(inp,spec['parameters'],h);s=r['score']/h
    return dict(time_ns=inp['time_ns'],score=s,ranking_score_pre_shared_holdoff=s.copy(),alarm=r['alarm'],available=inp['available'])
