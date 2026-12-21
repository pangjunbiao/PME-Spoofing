import unittest
import tempfile
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from visual_evidence import window_geometry, protected_fit, orthogonal_fit, short_features
from visual_odometry import align_visual_to_gnss
from benchmark import cases_and_positions, displacement, deadline, metrics
from fit_camera import training_examples


class ScientificChecks(unittest.TestCase):
    def test_direct_gzip_decoder_matches_hdf5_including_edge_chunks(self):
        import h5py
        from camera_data import StereoSource
        rng=np.random.default_rng(34)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'fixture.h5';arrays={s:rng.integers(0,256,(71,93),dtype=np.uint8) for s in ('port','star')}
            with h5py.File(p,'w') as f:
                for side,x in arrays.items():f.create_dataset(side,data=x,chunks=(16,32),compression='gzip',shuffle=True)
            class Raw:
                def read_ranges(self,extents):
                    data=p.read_bytes()
                    return [data[a:b+1] for a,b in extents]
            source=StereoSource.__new__(StereoSource);source.raw=Raw()
            with h5py.File(p,'r') as f:
                decoded=source._multipart_images({s:f[s] for s in arrays})
                for side in arrays:np.testing.assert_array_equal(decoded[side],f[side][:])

    def test_rectangular_alignment_preserves_metric_scale(self):
        rng=np.random.default_rng(31);x=rng.normal(size=(30,2));q=Rotation.from_rotvec([.1,.3,.2]).as_matrix()[:2]
        fitted=orthogonal_fit(x,x@q)
        np.testing.assert_allclose(fitted@fitted.T,np.eye(2),atol=1e-12)
        np.testing.assert_allclose(x@fitted,x@q,atol=1e-12)

    def test_protected_scale_is_invariant_to_declared_drift(self):
        rng=np.random.default_rng(32);n=30;t=np.arange(n+1,dtype=np.int64)*10**9
        r=Rotation.from_rotvec(np.column_stack((np.sin(np.arange(n+1)/10)*.02,np.zeros(n+1),np.arange(n+1)*.03))).as_matrix()
        sigma=rng.uniform(.05,.2,n);y=rng.normal(size=(n,3));x=rng.normal(size=(n,2))
        g=window_geometry(t,sigma,y,r);h=g['G'][:n]/g['w'][:,None]
        normal=protected_fit(x,g,.2)
        for amplitude in (.1,1.,10.):
            changed=protected_fit(x+h@(amplitude*rng.normal(size=(h.shape[1],2))),g,.2)
            self.assertAlmostEqual(normal['Jperp'],changed['Jperp'],places=8)
            self.assertAlmostEqual(normal['scale'],changed['scale'],places=10)
            self.assertLessEqual(changed['J1'],changed['J0']+1e-10)

    def test_short_feature_shape_and_finiteness(self):
        rng=np.random.default_rng(33)
        x=short_features(rng.normal(size=(4,5,2)),rng.normal(size=(5,3)),np.ones(5),np.ones(5))
        self.assertEqual(x.shape,(4,13));self.assertTrue(np.isfinite(x).all())

    def test_visual_receipt_delays_are_not_backdated(self):
        vt=np.arange(13,dtype=np.int64)*500000000
        visual=dict(time_ns=vt,position=np.column_stack((vt/1e9,np.zeros((len(vt),2)))),
            rotation=np.broadcast_to(np.eye(3),(len(vt),3,3)),segment=np.zeros(len(vt),int),
            step_supported=np.ones(len(vt),bool),inlier_fraction=np.ones(len(vt)))
        gt=np.arange(1,6,dtype=np.int64)*10**9+100000000
        aligned=align_visual_to_gnss(visual,gt)
        self.assertTrue(np.all(aligned['available_ns'][aligned['supported']]>=gt[aligned['supported']]))
        self.assertFalse(aligned['supported'][-1])
        np.testing.assert_allclose(aligned['position'][:-1,0],gt[:-1]/1e9)
        self.assertTrue(np.all(aligned['available_ns'][aligned['supported']]<=gt[-1]))

    def test_visual_support_does_not_bridge_a_tracking_reset(self):
        vt=np.arange(13,dtype=np.int64)*500000000;segment=np.r_[np.zeros(6,int),np.ones(7,int)]
        visual=dict(time_ns=vt,position=np.zeros((len(vt),3)),rotation=np.broadcast_to(np.eye(3),(len(vt),3,3)),
            segment=segment,step_supported=np.ones(len(vt),bool),inlier_fraction=np.ones(len(vt)))
        gt=np.array([2250000000,2750000000,3250000000,3750000000],np.int64)
        a=align_visual_to_gnss(visual,gt)
        self.assertFalse(a['supported'][1]);self.assertFalse(a['interval_supported'][2])

    def test_all_cases_preserved_and_pre_onset_positions_unchanged(self):
        t=np.arange(481,dtype=np.int64)*10**9
        g=dict(time_ns=t,position_EN_m=np.zeros((len(t),2)),usable=np.ones(len(t),bool))
        config=dict(attack_families=['SMOOTH_RAMP','LINEAR_RAMP_CONTROL','SMOOTH_RATE_CHANGE'],rates_mps=[.05,.1,.2,.5])
        cases,p=cases_and_positions(g,config);self.assertEqual(len(cases),384)
        for i,c in enumerate(cases,1):np.testing.assert_array_equal(p[i,t<=c['protocol_onset_ns']],p[0,t<=c['protocol_onset_ns']])
        self.assertEqual(len({c['case_id'] for c in cases}),384)
        for family in config['attack_families']:
            crossing=deadline(0,family,.05,10.)
            self.assertAlmostEqual(float(displacement(crossing/1e9,family,.05)),10.,places=8)

    def test_training_requires_measurement_after_onset_and_before_budget(self):
        h=np.ones((2,40,13,7),np.float32);ok=np.ones((2,40),bool);t=np.arange(40,dtype=np.int64)*10**9
        case=dict(protocol_onset_ns=5000000000,before5m_deadline_ns=15000000000)
        data,report=training_examples(h,ok,t,t+100000000,[case])
        self.assertGreater(report['first_positive_receipt_ns'],6000000000)
        self.assertLess(report['last_positive_receipt_ns'],15000000000)
        self.assertEqual(len(data['normal']),40)

    def test_events_use_strict_displacement_limits_and_actual_normal_exposure(self):
        t=np.arange(0,401,dtype=np.int64)*10**9;a=np.zeros((385,len(t)),bool)
        cases=[dict(case_id=str(i),protocol_onset_ns=120000000000,before5m_deadline_ns=150000000000,before10m_deadline_ns=180000000000) for i in range(384)]
        a[:,150]=True;summary,_=metrics(dict(time_ns=t,alarm=a,available=np.ones_like(a)),cases,0,400000000000)
        self.assertEqual(summary['before5m'],0);self.assertEqual(summary['before10m'],384)
        self.assertEqual(summary['normal_alarms'],1);self.assertAlmostEqual(summary['FA_per_hour'],9.)


if __name__=='__main__':unittest.main()
