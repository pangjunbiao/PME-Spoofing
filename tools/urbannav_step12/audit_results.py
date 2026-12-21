"""Independent recount of original-benchmark traces; no fitting or tuning."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd


def audit(run):
    manifest=json.loads((run/'run_manifest.json').read_text());step3=Path(manifest['inputs']['3']['directory'])
    cases=pd.read_csv(step3/'offline_only/case_manifest.csv',dtype=str).to_dict('records');need=384
    if len(cases)!=need:raise ValueError('Evaluation case count changed')
    expected=pd.read_csv(run/'results/URBANNAV_COMPARISON.csv').to_dict('records')
    if (run/'results/PROPOSED_ABLATIONS.csv').exists():
        expected += [r for r in pd.read_csv(run/'results/PROPOSED_ABLATIONS.csv').to_dict('records') if r['method']!='PROPOSED']
    if (run/'original_control_decisions').is_dir():
        frozen=Path(__file__).parent/'runtime/frozen_step07/EXPECTED_COMPARISON.csv'
        expected += [dict(r,method=r['method']+'_ORIGINAL') for r in pd.read_csv(frozen).to_dict('records') if r['method'] in ('MLP','CFC')]
    rows=[]
    for row in expected:
        method=row['method'];original=method.endswith('_ORIGINAL')
        path=run/('original_control_decisions/'+method[:-9]+'.npz') if original else run/('decisions/'+method+'.npz')
        with np.load(path,allow_pickle=False) as z:
            n=int(z['shape'][1]);t=z['time_ns'];ids=z['stream_ids'];alarms=np.unpackbits(z['alarm_bits'],axis=1,count=n,bitorder='little').astype(bool)
            available=np.unpackbits(z['available_bits'],axis=1,count=n,bitorder='little').astype(bool)
        assert len(ids)==385 and str(ids[0])=='NORMAL';assert np.all(~alarms|available)
        lookup={str(x):i for i,x in enumerate(ids)};counts=np.zeros(3,int);delays=[];coincident=0;clean=set(t[alarms[0]].tolist())
        for c in cases:
            i=lookup[c['case_id']];on=int(c['protocol_onset_ns']);prefix=t<=on
            np.testing.assert_array_equal(alarms[i,prefix],alarms[0,prefix]);np.testing.assert_array_equal(available[i,prefix],available[0,prefix])
            ts=t[alarms[i]];assert np.all(np.diff(ts)>=60_000_000_000)
            post=ts[ts>on]
            if not len(post):delays.append(180.);continue
            first=int(post[0]);d=(first-on)/1e9;a=first<int(c['before5m_deadline_ns']);b=first<int(c['before10m_deadline_ns'])
            counts += [a,b,d<=180.];delays.append(min(d,180.));coincident+=int(a and first in clean)
        na=int(alarms[0].sum());hours=(int(t[-1])-int(t[0]))/3.6e12
        assert counts.tolist()==[row[k] for k in ('before5m','before10m','within180s')]
        assert na==row['normal_alarms'];assert abs(na/hours-row['FA_per_hour'])<1e-8
        assert abs(np.mean(delays)-row['capped_delay_s'])<1e-8
        rows.append(dict(method=method,before5m=int(counts[0]),before10m=int(counts[1]),within180s=int(counts[2]),normal_alarms=na,
            FA_per_hour=na/hours,capped_delay_s=float(np.mean(delays)),before5m_coincident_clean=coincident,independent_recount_passed=True))
    pd.DataFrame(rows).to_csv(run/'review/INDEPENDENT_RECOUNT.csv',index=False)
    result=dict(passed=True,methods=len(rows),attack_case_recounts=need*len(rows),all_384_cases_retained=True,
        integer_timestamps_checked=True,pre_onset_independence=True,supported_alarms_only=True,shared_60s_suppression=True,
        official_counts_not_reclassified_by_clean_overlap=True)
    (run/'review/INDEPENDENT_AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();audit(a.run)
