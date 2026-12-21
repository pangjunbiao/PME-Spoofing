"""Retain/replay the original strong MLP and CfC as additional fixed controls."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ.setdefault(key,'1')
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;RUNTIME=HERE/'runtime'
sys.path[:0]=[str(RUNTIME),str(RUNTIME/'proposed'),str(RUNTIME/'third_party')]
import argparse,json
import numpy as np
import pandas as pd
import torch
from baselines import networks,navigation,statistics
import engine
from run_step07 import load,js,need,save_trace,native_drive,verify
from evaluate import load_trace,metrics,write_table,NAMES


def main(run):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    meta=json.loads((run/'run_manifest.json').read_text());need(meta['status']=='COMPLETED_REQUIRES_REVIEW','Main comparison not complete')
    dirs={int(k):Path(v['directory']) for k,v in meta['inputs'].items()}
    for k in (1,2,3):verify(dirs[k],k==1)
    bundle=RUNTIME/'frozen_step07';cal=json.loads((bundle/'calibration/BASELINES.json').read_text())
    config=json.loads((RUNTIME/'assets/source_config.json').read_text());selected=json.loads((RUNTIME/'assets/SELECTED_NEURAL_MODELS.json').read_text())
    nets={kind:[networks.load_model(bundle/('calibration/learned/%s_seed%d.npz'%(kind,s)),kind,56,selected[kind]['profile'],'cpu',config['neural']['dropout']) for s in (17,29,43)] for kind in ('MLP','CFC')}
    g=load(dirs[3]/'operational/normal/Deep-Urban-1.npz');imu,raw,startup=native_drive(dirs[1],dirs[2],'Deep-Urban-1',g)
    ph=engine.physical_for(g,imu,cal['independent_physical'])
    records=pd.read_csv(dirs[3]/'operational_manifest.csv',dtype=str).to_dict('records');ids=[r['case_id'] for r in records]
    positions=np.stack([load(dirs[3]/r['file'])['position_EN_m'] for r in records]);parts={k:[] for k in nets}
    for start in range(0,385,16):
        rep=navigation.residuals(g,ph,positions[start:start+16],config['physical'])
        for kind in nets:
            score=networks.predict(rep,cal['source_training_scaler'],nets[kind],selected[kind]['profile'],config['neural'],'cpu')
            parts[kind].append(statistics.trace(g['time_ns'],score,cal['methods'][kind]['guard']))
        print('Original MLP/CfC controls:',min(start+16,385),'/385',flush=True)
    cases=pd.read_csv(dirs[3]/'offline_only/case_manifest.csv',dtype=str).to_dict('records');old=[]
    for kind in nets:
        trace=dict(time_ns=g['time_ns'],**{key:np.concatenate([p[key] for p in parts[kind]]) for key in ('alarm','available','score')})
        path=run/('original_control_decisions/'+kind+'.npz');save_trace(path,trace,ids)
        summary,_=metrics(load_trace(path),cases);old.append(dict(method=kind,detector=NAMES[kind],**summary))
    expected=pd.read_csv(bundle/'EXPECTED_COMPARISON.csv').set_index('method');actual=pd.DataFrame(old).set_index('method')
    cols=['before5m','before10m','within180s','normal_alarms']
    np.testing.assert_array_equal(actual.loc[['MLP','CFC'],cols].to_numpy(),expected.loc[['MLP','CFC'],cols].to_numpy())
    new=pd.read_csv(run/'results/URBANNAV_COMPARISON.csv').to_dict('records');combined=[];original={r['method']:r for r in old}
    for row in new:
        kind=row['method']
        if kind in original:
            combined.append(original[kind]);row=dict(row,method=kind+'_BROADER',detector=NAMES[kind])
            NAMES[kind+'_BROADER']=row['detector']
        if row['method']=='PROPOSED':row=dict(row,detector='Proposed')
        combined.append(row)
    NAMES['MLP']='MLP';NAMES['CFC']='CfC';NAMES['PROPOSED']='Proposed'
    write_table(run/'comparison_with_original_controls',combined)
    js(run/'review/ORIGINAL_NEURAL_CONTROLS.json',dict(passed=True,original_rows_reproduced=True,
        originals_always_retained=True,no_outcome_based_replacement=True,main_candidate_unchanged=True))
    print(pd.DataFrame(combined).to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();main(a.run)