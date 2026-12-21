"""Source equation connections, no held fitting, causality and screening."""
import csv
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config
from src.baselines.published import onboard_ahrs as ah,pads_o_adapted as pads,loda,metric_fusion
from src.baselines.published.pads_core import residual_prediction
from src.experiments.published_calibration import verify_normal_parent,trace_rows

ROOT=Path(__file__).resolve().parents[1]


class PublishedExecutionTests(unittest.TestCase):
    def settings(self):
        cfg=copy.deepcopy(read_config(ROOT/'configs/comparisons/published_execution.yaml')['PADS_O']['settings'])
        cfg.update(GP_length_grid_s=[1.,5.],GP_nugget_grid=[.1],LODA_minimum_projections=8,LODA_maximum_projections=16)
        return cfg

    def stream(self,n=180):
        t=1621218776000000000+np.arange(n,dtype=np.int64)*1000000000
        p=np.c_[np.arange(n,dtype=float),.1*np.sin(np.arange(n)*.05)]
        g=dict(time_ns=t,position_EN_m=p,usable=np.ones(n,bool),position_scale_m=np.ones(n))
        m=dict(time_ns=t,acceleration_EN_mps2=np.zeros((n,2)),available=np.ones(n,bool))
        return g,m,int(t[120])

    def test_quaternion_identity_and_positive_quarter_turn(self):
        R=ah.quaternion_rotation([[0,0,0,1],[0,0,np.sqrt(.5),np.sqrt(.5)]])
        np.testing.assert_allclose(R[0],np.eye(3),atol=1e-12)
        np.testing.assert_allclose(R[1]@[1,0,0],[0,1,0],atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-12)

    def test_zero_quaternion_is_not_orientation(self):
        with self.assertRaises(ValueError):ah.quaternion_rotation([[0,0,0,0]])

    def test_motion_adapter_gravity_sign_at_rest(self):
        t=np.arange(3,dtype=np.int64)*1000000000
        s=dict(time_ns=t,quaternion_xyzw=np.tile([0,0,0,1.],(3,1)),available=np.ones(3,bool),latest_native_ns=t)
        f=dict(time_ns=t,anchor_index=np.array([0,0,1]),actual_duration_s=np.array([0.,1.,1.]),
            beta_corrected_mps=np.tile([0.,0.,-9.80665],(3,1)),available=np.array([False,True,True]))
        m=ah.motion_from_factors(s,f,dict(world_alignment=np.eye(3).tolist()))
        np.testing.assert_allclose(m['acceleration_EN_mps2'][1:],0,atol=1e-12)

    def test_alignment_rejects_held_role_before_access(self):
        with self.assertRaises(ValueError):ah.fit_alignment(None,None,0,'HELD_EVALUATION')

    def test_alignment_ignores_changed_CHECK_orientation_labels(self):
        n=100;t=np.arange(n,dtype=np.int64)*1000000000
        sample=dict(time_ns=t,quaternion_xyzw=np.tile([0,0,0,1.],(n,1)),available=np.ones(n,bool))
        ref=dict(time_ns=t,roll_pitch_heading_deg=np.zeros((n,3)),quality=np.ones(n,int))
        first=ah.fit_alignment(sample,ref,t[70],'CALIBRATION_ONLY')
        ref['roll_pitch_heading_deg'][70:,2]=90
        second=ah.fit_alignment(sample,ref,t[70],'CALIBRATION_ONLY')
        self.assertEqual(first['world_alignment'],second['world_alignment'])

    def test_AHRS_sampling_never_uses_a_future_sample(self):
        names=['field.header.stamp']+['field.orientation.'+x for x in 'xyzw']+['field.orientation_covariance'+str(x) for x in (0,4,8)]
        t=1621218776000000000
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'imu.csv'
            with p.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=names);writer.writeheader()
                for i in range(10):
                    v=dict(zip(names,[t+i*10000000,0,0,0,1,.01,.01,.01]));writer.writerow(v)
            q=np.array([t+5000000,t+25000000,t+200000000],np.int64);out=ah.sample_csv(p,q)
        self.assertEqual(out['available'].tolist(),[True,True,False])
        self.assertTrue(np.all(out['latest_native_ns']<=q))

    def test_GP_variance_matches_equation_core_solver(self):
        t=np.array([0,1000000000,2000000000],np.int64);query=3000000000;rel=(t-query)/1e9
        K=np.exp(-.5*(rel[:,None]-rel[None,:])**2/25)+np.eye(3)*.1;c=np.exp(-.5*rel**2/25)
        expected=residual_prediction(K,c,1.1,np.zeros(3))['variance']
        self.assertAlmostEqual(pads.variance_prediction(t,query,5.,.1),expected)

    def test_LODA_is_deterministic_and_roundtrips_without_pickle(self):
        rng=np.random.RandomState(5);X=rng.normal(size=(100,4))
        a,ma=loda.fit(X,minimum=8,maximum=16);b,mb=loda.fit(X,minimum=8,maximum=16)
        self.assertEqual(ma,mb)
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'loda.npz';np.savez_compressed(p,**a)
            with np.load(p,allow_pickle=False) as z:c={k:z[k] for k in z.files}
        np.testing.assert_array_equal(loda.score(a,X),loda.score(c,X))

    def test_LODA_outside_support_raises_anomaly_not_clipped_tail_density(self):
        x=np.linspace(-1,1,100);edges,density,_=loda.histogram(x)
        values=loda.projected_nll(np.array([0.,100.]),edges,density)
        self.assertGreater(values[1],values[0])

    def test_LODA_edge_roundoff_does_not_create_outside_support_anomaly(self):
        edges=np.array([-.4,0.,.4]);density=np.array([.5,2.])
        for edge in edges:
            expected=loda.projected_nll(np.array([edge]),edges,density)[0]
            perturbed=edge+np.array([-2e-15,0.,2e-15])
            np.testing.assert_array_equal(loda.projected_nll(perturbed,edges,density),np.full(3,expected))

    def test_LODA_real_outside_support_is_not_snapped_to_boundary(self):
        edges=np.array([-.4,0.,.4]);density=np.array([.5,2.])
        values=loda.projected_nll(np.array([-.4-1e-10,.4+1e-10]),edges,density)
        np.testing.assert_allclose(values,-np.log(1e-12))

    def test_LODA_roundoff_rule_scales_with_large_edges(self):
        edges=np.array([1e6,2e6,3e6]);density=np.array([.5,2.])
        for edge in edges:
            expected=loda.projected_nll(np.array([edge]),edges,density)[0]
            perturbed=np.array([np.nextafter(edge,-np.inf),edge,np.nextafter(edge,np.inf)])
            np.testing.assert_array_equal(loda.projected_nll(perturbed,edges,density),np.full(3,expected))

    def test_LODA_constant_channel_remains_finite(self):
        model,_=loda.fit(np.ones((60,4)),minimum=4,maximum=8)
        self.assertTrue(np.isfinite(loda.score(model,np.ones((10,4)))).all())

    def test_LODA_batch_and_single_scores_are_bit_identical(self):
        rng=np.random.RandomState(712);X=rng.normal(size=(500,4))
        model,_=loda.fit(X,minimum=8,maximum=32)
        np.testing.assert_array_equal(loda.score(model,X),np.array([loda.score(model,row) for row in X]))

    def test_detector_fitting_cannot_depend_on_CHECK_positions(self):
        g,m,cut=self.stream();cfg=self.settings();first,hist,_=pads.fit(g,m,cut,cfg)
        changed={k:v.copy() for k,v in g.items()};changed['position_EN_m'][g['time_ns']>=cut]+=10000.
        second,h2,_=pads.fit(changed,m,cut,cfg)
        self.assertEqual(first,second)
        for key in hist:np.testing.assert_array_equal(hist[key],h2[key])

    def test_fitted_guard_has_no_normal_FIT_candidates(self):
        g,m,cut=self.stream();cfg=self.settings();model,hist,_=pads.fit(g,m,cut,cfg)
        r=pads.run(g,m,cfg,model,hist)
        self.assertFalse(r['candidate'][g['time_ns']<cut].any())

    def test_GP_amplitude_uses_motion_constrained_residuals(self):
        g,m,cut=self.stream();cfg=self.settings();model,_,_=pads.fit(g,m,cut,cfg)
        mask=g['time_ns']<cut
        rr=pads.run({k:v[mask] for k,v in g.items()},{k:v[mask] for k,v in m.items()},cfg,model,None)['residual_EN_m']
        finite=np.isfinite(rr).all(1);expected=np.maximum(np.var(rr[finite],axis=0),cfg['minimum_sigma_m']**2)
        np.testing.assert_allclose(model['GP']['amplitude_m2'],expected,atol=1e-12)

    def test_future_measurements_cannot_change_earlier_scores_or_screening(self):
        g,m,cut=self.stream();cfg=self.settings();model,hist,_=pads.fit(g,m,cut,cfg)
        full=pads.run(g,m,cfg,model,hist);short=pads.run({k:v[:140] for k,v in g.items()},{k:v[:140] for k,v in m.items()},cfg,model,hist)
        for key in short:np.testing.assert_allclose(short[key],full[key][:140],equal_nan=True,atol=1e-12)

    def test_rejected_current_position_never_becomes_last_checked_position(self):
        g,m,cut=self.stream();cfg=self.settings();model,hist,_=pads.fit(g,m,cut,cfg)
        g['position_EN_m'][140:,0]+=1000.;r=pads.run(g,m,cfg,model,hist)
        ix=np.flatnonzero(r['screening_rejected'])
        self.assertTrue(len(ix)>0);self.assertTrue(np.all(r['last_accepted_index'][ix]<ix))

    def test_native_screening_candidates_are_not_erased_by_report_wait(self):
        t=np.arange(121,dtype=np.int64)*1000000000;candidate=np.ones(121,bool)
        a=pads.report_alarms(t,candidate)
        self.assertEqual(np.flatnonzero(a).tolist(),[0,60,120]);self.assertEqual(int(candidate.sum()),121)

    def test_missing_support_is_unavailable_not_a_normal_prediction(self):
        g,m,cut=self.stream();cfg=self.settings();model,hist,_=pads.fit(g,m,cut,cfg)
        m['available'][150]=False;r=pads.run(g,m,cfg,model,hist)
        self.assertFalse(r['available'][150]);self.assertTrue(np.isnan(r['score'][150]))

    def test_gaussian_control_is_not_labelled_original_RF_reproduction(self):
        cfg=read_config(ROOT/'configs/comparisons/published_execution.yaml')
        self.assertFalse(cfg['metric_fusion_control']['original_RF_method_reproduced'])
        self.assertFalse(cfg['PADS_O']['faithful_author_reproduction'])

    def gaussian_data(self):
        rng=np.random.RandomState(7);n=100;t=np.arange(n,dtype=np.int64)*1000000000
        return dict(long_time_ns=t,short_time_ns=t,long_heading_first_protected=np.abs(rng.normal(size=(1,n))),
            long_available=np.ones((1,n),bool),short_features=np.abs(rng.normal(size=(1,n,13))),short_available=np.ones((1,n),bool))

    def test_gaussian_control_fitting_ignores_CHECK_metrics(self):
        x=self.gaussian_data();model=metric_fusion.fit(x,70000000000)
        x['long_heading_first_protected'][:,70:]=1e10;x['short_features'][:,70:]=1e10
        self.assertEqual(model,metric_fusion.fit(x,70000000000))

    def test_gaussian_control_fitted_guard_and_unavailable_scores(self):
        x=self.gaussian_data();model=metric_fusion.fit(x,70000000000);x['short_available'][0,75]=False
        r=metric_fusion.run(x,model)
        self.assertFalse(r['candidate'][:70].any());self.assertTrue(np.isnan(r['score'][75]))

    def test_missing_normal_parent_is_not_accepted(self):
        pin=read_config(ROOT/'configs/comparisons/published_execution.yaml')['accepted_normal_parent']
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(Exception):verify_normal_parent(Path(temp),pin,lambda *args:None)

    def test_different_output_cadence_keeps_identical_drive_exposure(self):
        t=np.array([0,5000000000,10000000000],np.int64)
        r=dict(time_ns=t,alarm=np.zeros(3,bool),available=np.ones(3,bool))
        rows=trace_rows(r,6000000000,'control','matched',0,12000000000)
        self.assertAlmostEqual(sum(x['unique_full_span_hours'] for x in rows),12./3600)
        self.assertAlmostEqual(rows[1]['evidence_support_hours_right_endpoint'],4./3600)


if __name__=='__main__':unittest.main()
