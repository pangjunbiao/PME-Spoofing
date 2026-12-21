import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'third_party'),str(HERE/'proposed')]
import ast,json,tempfile,unittest
import numpy as np
import engine
from baselines import navigation as nav,statistics as stats,networks
from published import ma_gls,legacy_pads,legacy_loda
from evaluate import metrics

class ComparisonTests(unittest.TestCase):
    def test_01_source_profiles(self):
        selected=json.loads((HERE/'assets/SELECTED_NEURAL_MODELS.json').read_text())
        self.assertEqual(selected['MLP']['profile'],dict(history_rows=32,hidden_width=32))
        self.assertEqual(selected['CFC']['profile'],dict(history_rows=32,hidden_width=64))

    def test_02_original_checkpoints_finite(self):
        for p in (HERE/'assets').glob('*seed*.npz'):
            for a in engine.load(p).values():self.assertTrue(np.isfinite(a).all())

    def test_03_official_cfc_weights_load(self):
        import torch
        net=networks.load_model(HERE/'assets/CFC_seed17.npz','CFC',56,dict(history_rows=32,hidden_width=64),'cpu')
        with torch.no_grad():v=net(torch.zeros(3,32,56),torch.ones(3,32))
        self.assertEqual(tuple(v.shape),(3,));self.assertTrue(torch.isfinite(v).all())

    def test_04_mlp_exported_state(self):
        import torch
        net=networks.load_model(HERE/'assets/MLP_seed17.npz','MLP',56,dict(history_rows=32,hidden_width=32),'cpu')
        with torch.no_grad():v=net(torch.zeros(2,32,56),torch.ones(2,32))
        self.assertEqual(tuple(v.shape),(2,))

    def test_05_late_native_sample_is_excluded(self):
        t=np.array([0,5000000,9000000],np.int64)
        imu=dict(time_ns=t,available_time_ns=np.array([0,5000000,11000000],np.int64),valid=np.ones(3,bool))
        ix,d=nav.causal_interval_samples(imu,0,10000000,.02)
        np.testing.assert_array_equal(ix,[0,1]);self.assertAlmostEqual(d.sum(),.01)

    def test_06_native_support_gap_rejected(self):
        imu=dict(time_ns=np.array([0,30000000],np.int64),available_time_ns=np.array([0,30000000],np.int64),valid=np.ones(2,bool))
        self.assertIsNone(nav.causal_interval_samples(imu,0,40000000,.02))

    def test_07_native_invalid_rejected(self):
        imu=dict(time_ns=np.array([0,5000000],np.int64),available_time_ns=np.array([0,5000000],np.int64),valid=np.array([True,False]))
        self.assertIsNone(nav.causal_interval_samples(imu,0,10000000,.02))

    def test_08_derivative_colored_covariance(self):
        B=ma_gls.derivative_matrix(5)
        np.testing.assert_array_equal(B.sum(1),0.)
        C=B@B.T;self.assertNotEqual(C[0,1],0.)

    def test_09_reporting_uses_unique_60_second_wait(self):
        t=np.array([0,1000000000,60000000000,61000000000],np.int64)
        np.testing.assert_array_equal(stats.reports(t,np.ones((1,4),bool)),[[True,False,True,False]])

    def test_10_statistic_is_prefix_causal(self):
        rng=np.random.default_rng(17);t=np.arange(150,dtype=np.int64)*1000000000
        data=dict(time_ns=t,innovation=rng.normal(size=(2,150,2)),available=np.ones((2,150),bool))
        for name,p in [('DIRECT',1.),('CUSUM',1.),('EWMA',.05),('SR',2.)]:
            a=stats.run(data,name,p,1,5.)
            pre={k:v[:80] if k=='time_ns' else v[:,:80] for k,v in data.items()}
            b=stats.run(pre,name,p,1,5.)
            np.testing.assert_array_equal(a['alarm'][:,:80],b['alarm'])

    def test_11_normal_fit_guard_not_quantile_search(self):
        x=np.arange(40,dtype=float)[None]
        self.assertGreater(engine.guards_from_normal(x,np.ones_like(x,bool)),39.)

    def test_12_gp_and_loda_fixed_source_settings(self):
        p=json.loads((HERE/'assets/SOURCE_PADS_O.json').read_text())
        self.assertEqual(p['GP']['length_s'],15.);self.assertEqual(p['GP']['nugget'],.2)
        self.assertEqual(p['LODA']['projections'],55)

    def test_13_histogram_training_edges_stable(self):
        rng=np.random.default_rng(712);X=rng.normal(size=(200,4))
        h,_=legacy_loda.fit(X,minimum=55,maximum=55)
        a=legacy_loda.score(h,X);fast=legacy_pads.FastLODA(h)
        np.testing.assert_allclose(a,[fast(x) for x in X],rtol=1e-10,atol=1e-10)

    def test_14_metric_endpoints_and_all_misses(self):
        t=np.arange(0,251,dtype=np.int64)*1000000000;alarm=np.zeros((385,251),bool)
        # First case exactly at 5 m -> failure there; within 180 s includes endpoint.
        alarm[1,180]=True
        cases=[dict(case_id='C%03d'%i,protocol_onset_ns='0',before5m_deadline_ns='180000000000',
            before10m_deadline_ns='205000000000',onset_group_id='G',family='F',nominal_plateau_rate_mps='.05',direction='E') for i in range(1,385)]
        tr=dict(time_ns=t,stream_ids=np.array(['NORMAL']+[c['case_id'] for c in cases]),alarm=alarm,available=np.ones_like(alarm))
        summary,rows=metrics(tr,cases)
        self.assertEqual(summary['cases'],384);self.assertEqual(summary['before5m'],0)
        self.assertEqual(summary['before10m'],1);self.assertEqual(summary['within180s'],1)
        self.assertEqual(summary['capped_delay_s'],180.)

    def test_15_normal_prefix_alert_not_attack_detection(self):
        t=np.arange(250,dtype=np.int64)*1000000000;a=np.zeros((385,250),bool);a[:,1]=True
        cases=[dict(case_id=str(i),protocol_onset_ns='5000000000',before5m_deadline_ns='10000000000',before10m_deadline_ns='20000000000',
            onset_group_id='G',family='F',nominal_plateau_rate_mps='.1',direction='N') for i in range(384)]
        s,r=metrics(dict(time_ns=t,stream_ids=np.array(['NORMAL']+[str(i) for i in range(384)]),alarm=a,available=np.ones_like(a)),cases)
        self.assertEqual(s['before5m'],0);self.assertEqual(s['normal_alarms'],1)

    def test_16_python38_source_syntax(self):
        for p in HERE.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,8))

    def test_17_proposed_r2_source_preserved(self):
        import transfer
        p=transfer.persistence(np.arange(3,dtype=np.int64)*1000000000,np.array([[.5,2.,3.]]),2)
        np.testing.assert_allclose(p,[[np.nan,.5,2.]],equal_nan=True)

if __name__=='__main__':unittest.main(verbosity=2)
