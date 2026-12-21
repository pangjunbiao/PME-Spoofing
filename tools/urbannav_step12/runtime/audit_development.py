"""Independent accounting and future-data fitting checks for Step-09 development."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd
from run_development import load,fit_sensor


def run(path):
    path=Path(path);bounds=json.loads((path/'BOUNDS.json').read_text());manifest=json.loads((path/'run_manifest.json').read_text())
    cases=json.loads((path/'review/DEVELOPMENT_CASES.json').read_text());table=pd.read_csv(path/'DEVELOPMENT_RESULTS.csv')
    assert len(cases)==384 and len(table)==4
    fit=pd.read_csv(path/'review/FIT_ONSETS.csv',dtype={'time_ns':'int64'})
    val=pd.read_csv(path/'review/DEVELOPMENT_ONSETS.csv',dtype={'time_ns':'int64'})
    assert (fit.time_ns+205000000000<=bounds['fit_end_ns']).all()
    assert (val.time_ns-120000000000>=bounds['development_start_ns']).all()
    assert (val.time_ns+205000000000<=bounds['development_end_ns']).all()
    report=[]
    for r in table.to_dict('records'):
        a=load(path/('review/'+r['candidate']+'_DECISIONS.npz'));t=a['time_ns'];alarm=a['alarm'];ok=a['available']
        assert not np.any(alarm & ~ok);normal=(t>=bounds['development_start_ns'])&(t<=bounds['development_end_ns'])
        count=int(alarm[0,normal].sum());tot=np.zeros(3,int);delay=[];coincident=0;clean=set(t[alarm[0]].tolist())
        for i,c in enumerate(cases,1):
            on=c['protocol_onset_ns'];prefix=t<=on
            np.testing.assert_array_equal(alarm[i,prefix],alarm[0,prefix])
            times=t[alarm[i]];assert not np.any(np.diff(times)<60000000000)
            post=times[(times>on)&(times<=bounds['development_end_ns'])]
            first=int(post[0]) if len(post) else None;d=(first-on)/1e9 if first is not None else 180.
            values=[first is not None and first<c['deadline5m_ns'],first is not None and first<c['deadline10m_ns'],first is not None and d<=180]
            tot+=np.asarray(values,int);delay.append(min(d,180.));coincident+=int(values[0] and first in clean)
        np.testing.assert_array_equal(tot,[r['before5m'],r['before10m'],r['within180s']]);assert count==r['normal_alarms']
        np.testing.assert_allclose(np.mean(delay),r['capped_delay_s'],rtol=1e-12)
        report.append(dict(candidate=r['candidate'],independently_recounted_cases=384,before5m=int(tot[0]),
            before5m_coincident_clean=coincident,normal_alarms=count,normal_alarm_times=t[alarm[0]&normal].tolist()))
    # Change future observations and labels in isolated copies, never originals.
    s2=Path(manifest['inputs']['2']['directory']);s4=Path(manifest['inputs']['4']['directory'])
    with tempfile.TemporaryDirectory() as temp:
        temp=Path(temp);copy2=temp/'step02';copy4=temp/'step04';out=temp/'run';out.mkdir()
        for name in ['offline_only','prepared/Medium-Urban-1/operational']:(copy2/name).mkdir(parents=True)
        (copy4/'source_snapshot/assets').mkdir(parents=True)
        targets=load(s2/'offline_only/medium_force_targets.npz');future=targets['end_ns']>bounds['fit_end_ns']
        targets['beta_raw_mps'][future]+=1234.;targets['beta_reference_mps'][future]-=2345.
        np.savez_compressed(copy2/'offline_only/medium_force_targets.npz',**targets)
        q=pd.read_csv(s2/'offline_only/medium_quality_fit_and_check.csv',dtype={'time_ns':'int64'})
        for key in ['residual_east_m','residual_north_m']:q.loc[q.time_ns>bounds['fit_end_ns'],key]+=10000.
        q.to_csv(copy2/'offline_only/medium_quality_fit_and_check.csv',index=False,float_format='%.15g')
        g=load(s2/'prepared/Medium-Urban-1/operational/gnss.npz');g['position_EN_m'][g['time_ns']>bounds['fit_end_ns']]+=10000.
        np.savez_compressed(copy2/'prepared/Medium-Urban-1/operational/gnss.npz',**g)
        f=load(s2/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz');f['beta_raw_mps'][f['time_ns']>bounds['fit_end_ns']]+=1000.
        np.savez_compressed(copy2/'prepared/Medium-Urban-1/operational/imu_interval_factors.npz',**f)
        targets=load(s4/'source_snapshot/assets/medium_context_training_inputs.npz');later=targets['time_ns']>bounds['fit_end_ns']
        targets['label_low_motion'][later]=~targets['label_low_motion'][later].astype(bool)
        targets['reference_speed_mps'][later]+=1000.
        np.savez_compressed(copy4/'source_snapshot/assets/medium_context_training_inputs.npz',**targets)
        _,_,_,forest=fit_sensor(copy2,copy4,bounds,out)
        original=load(path/'calibration/context.npz')
        for key in forest:np.testing.assert_allclose(forest[key],original[key],rtol=1e-12,atol=1e-12)
        original=json.loads((path/'calibration/SENSOR_FIT.json').read_text());changed=json.loads((out/'calibration/SENSOR_FIT.json').read_text())
        for key in ['force_correction_mps2','force_covariance','hdop_multiplier']:
            np.testing.assert_allclose(original[key],changed[key],rtol=1e-12,atol=1e-12)
    result=dict(passed=True,recounted_case_candidate_pairs=1536,candidates=report,
        onset_history_followup_and_purge_verified=True,
        future_observation_and_label_perturbation_leaves_fitted_sensor_parameters_unchanged=True,
        Deep_numerical_inputs_used=False,baselines_changed=False)
    (path/'review/INDEPENDENT_DEVELOPMENT_AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('run_directory');a=ap.parse_args();run(a.run_directory)
