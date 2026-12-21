"""Physical signs, reference boundaries, fitting split and causal factor checks."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from src.data.urbannav_reference import (dms,read_calibration_reference,enu_from_body,
    exact_reference,horizontal_positions)
from src.imu.external_calibration import (startup_gyro,make_raw_factors,fit_force_model,
    apply_force_model,canonical_factors,calibration_targets)
from src.experiments.external_physical import verify_input_parent
from src.training.external_context import fit_external_context,export_forest
from src.imu.context import predict_forest
from unittest.mock import patch


class ExternalPhysicalTests(unittest.TestCase):
    def test_held_context_fitting_is_rejected_before_loading(self):
        with self.assertRaises(ValueError):
            fit_external_context(None,None,0,None,'HELD_EVALUATION')

    def test_exported_context_matches_sklearn_prediction(self):
        from sklearn.ensemble import ExtraTreesClassifier
        rng=np.random.default_rng(83);X=rng.normal(size=(160,80));y=X[:,0]>0
        estimator=ExtraTreesClassifier(n_estimators=200,max_depth=8,min_samples_leaf=8,
            random_state=712,class_weight='balanced',n_jobs=2).fit(X,y)
        model=export_forest(estimator)
        np.testing.assert_allclose(predict_forest(X,model),estimator.predict_proba(X)[:,1],atol=1e-12)

    def test_context_check_labels_cannot_change_fitted_model(self):
        rng=np.random.default_rng(84);X=rng.normal(size=(180,80));low=X[:,0]>0
        times=1600000000000000000+np.arange(180,dtype=np.int64)*1000000000
        speed=np.where(low,0.,5.);velocity=np.c_[np.zeros(180),speed,np.zeros(180)]
        reference=dict(time_ns=times,velocity_body_mps=velocity,quality=np.ones(180,int))
        changed={k:v.copy() for k,v in reference.items()};changed['velocity_body_mps'][120:,1]=np.where(low[120:],5.,0.)
        factors=dict(time_ns=times)
        with patch('src.training.external_context.features',return_value=(X,np.ones(180,bool))):
            a,ma,_=fit_external_context(factors,reference,times[120],[1,2],'CALIBRATION_ONLY')
            b,mb,_=fit_external_context(factors,changed,times[120],[1,2],'CALIBRATION_ONLY')
        for key in a:np.testing.assert_array_equal(a[key],b[key])
        self.assertEqual(ma['fit'],mb['fit']);self.assertFalse(ma['held_reference_used'])

    def test_held_reference_rejected_before_open(self):
        with self.assertRaises(ValueError):
            read_calibration_reference(Path('/missing/held.txt'),'HELD_EVALUATION','20210521')

    def test_dms_sign_and_bounds(self):
        self.assertAlmostEqual(dms('-0',30,0,90),-.5)
        self.assertAlmostEqual(dms('22',18,0,90),22.3)
        with self.assertRaises(ValueError):dms(22,60,0,90)

    def test_cardinal_heading_axes_and_proper_rotation(self):
        R=enu_from_body([[0,0,0],[0,0,90],[10,20,35]])
        np.testing.assert_allclose(R[0],np.eye(3),atol=1e-12)
        np.testing.assert_allclose(R[1]@[0,1,0],[1,0,0],atol=1e-12)
        np.testing.assert_allclose(R.transpose(0,2,1)@R,np.broadcast_to(np.eye(3),R.shape),atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-12)

    def test_reference_matching_does_not_interpolate_or_shift(self):
        reference=dict(time_ns=np.array([100,200],np.int64),quality=np.array([1,2]))
        rows,ok=exact_reference(reference,np.array([100,150,200,250]))
        self.assertEqual(ok.tolist(),[True,False,True,False])

    def test_horizontal_receiver_origin_is_first_point(self):
        receiver=dict(latitude_deg=np.array([22.,22.00001]),longitude_deg=np.array([114.,114.00001]))
        p,origin=horizontal_positions(receiver)
        np.testing.assert_allclose(p[0],0,atol=1e-12)
        self.assertTrue((p[1]>0).all())
        self.assertEqual(origin['source'],'FIRST_RETAINED_RECEIVER_POSITION')

    def synthetic_factors(self):
        n=40;t=np.arange(n,dtype=np.int64)*1000000000
        target=np.tile([0.,0.,9.80665],(n,1));bias=np.array([.1,-.2,.03])
        f=dict(time_ns=t,anchor_index=np.maximum(np.arange(n)-1,0),actual_duration_s=np.ones(n),
            beta_raw_mps=target+bias,beta_corrected_mps=target+bias,
            bias_response_J_seconds=np.tile(np.eye(3),(n,1,1)),delta_R=np.tile(np.eye(3),(n,1,1)),
            available=np.ones(n,bool),uncertainty_region_shape_m2ps2=np.tile(np.eye(3),(n,1,1)))
        cfg=dict(fit_fraction=.7,minimum_fit_intervals=10,minimum_check_intervals=5,
                 covariance_ridge_m2ps4=1e-6,region_quantile=.995)
        return f,target,bias,cfg

    def test_constant_bias_recovery_and_check_exclusion(self):
        f,target,bias,cfg=self.synthetic_factors();valid=np.ones(40,bool)
        model,_,_,fit,check=fit_force_model(f,target,valid,cfg)
        np.testing.assert_allclose(model['bias'],bias,atol=1e-12)
        self.assertFalse(np.any(fit&check))
        changed=target.copy();changed[check]+=10
        model2,*_=fit_force_model(f,changed,valid,cfg)
        np.testing.assert_allclose(model2['bias'],bias,atol=1e-12)

    def test_insufficient_calibration_is_not_silently_relaxed(self):
        f,target,_,cfg=self.synthetic_factors()
        with self.assertRaises(ValueError):fit_force_model(f,target,np.zeros(40,bool),cfg)

    def test_canonical_rotation_preserves_vector_norms_and_bias_response(self):
        f,target,bias,cfg=self.synthetic_factors();model,*_=fit_force_model(f,target,np.ones(40,bool),cfg)
        corrected=apply_force_model(f,model);canonical=canonical_factors(corrected)
        np.testing.assert_allclose(np.linalg.norm(canonical['beta_corrected_mps'],axis=1),np.linalg.norm(target,axis=1))
        np.testing.assert_allclose(canonical['beta_corrected_mps'][0],[0,0,-9.80665],atol=1e-12)
        twice=canonical_factors(canonical)
        np.testing.assert_allclose(twice['beta_corrected_mps'],corrected['beta_corrected_mps'],atol=1e-12)

    def test_rest_force_target_keeps_gravity(self):
        f,_,_,_=self.synthetic_factors();f['available'][0]=False
        ref=dict(time_ns=f['time_ns'],velocity_body_mps=np.zeros((40,3)),
            roll_pitch_heading_deg=np.zeros((40,3)),quality=np.ones(40,dtype=int))
        prefix=dict(omega=np.zeros((40,3)))
        target,valid,angle,_,_=calibration_targets(ref,f,prefix,[0,0,.14],9.80665,[1,2])
        np.testing.assert_allclose(target[valid],np.tile([0,0,9.80665],(valid.sum(),1)),atol=1e-12)
        np.testing.assert_allclose(angle[valid],0,atol=1e-12)

    def test_startup_does_not_center_a_moving_reference(self):
        t=1600000000000000000+np.arange(1000,dtype=np.int64)*2500000
        imu=dict(time_ns=t,omega_radps=np.zeros((len(t),3)))
        ref=dict(time_ns=np.array([t[0],t[0]+1000000000,t[0]+2000000000]),
            velocity_body_mps=np.tile([0,10.,0],(3,1)),quality=np.ones(3,int))
        cfg=dict(startup_window_s=8,reference_label_age_s=1.1,startup_max_reference_speed_mps=.15,
                 startup_min_samples=100,reference_quality_codes=[1,2])
        with self.assertRaises(ValueError):startup_gyro(imu,ref,cfg)

    def test_native_factor_prefix_not_changed_by_future_samples(self):
        t=1600000000000000000+np.arange(1601,dtype=np.int64)*2500000
        imu=dict(time_ns=t,measured_accel_mps2=np.tile([0,0,9.80665],(len(t),1)),omega_radps=np.zeros((len(t),3)))
        receiver=dict(time_ns=t[::400],latitude_deg=np.zeros(5),longitude_deg=np.zeros(5))
        cfg=dict(maximum_imu_age_s=.05,force_history_min_samples=80)
        full,_,_=make_raw_factors(imu,receiver,np.zeros(3),cfg)
        before={k:v[:801] for k,v in imu.items()};rq={k:v[:3] for k,v in receiver.items()}
        short,_,_=make_raw_factors(before,rq,np.zeros(3),cfg)
        for key in short:np.testing.assert_allclose(short[key],full[key][:3],atol=1e-12,equal_nan=True)

    def test_missing_reviewed_parent_cannot_be_accepted(self):
        pin=dict(run_id='missing',manifest_sha256='0'*64,package_manifest_sha256='0'*64,input_audit_sha256='0'*64)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Exception):verify_input_parent(Path(d),pin,lambda *a:None)


if __name__=='__main__':unittest.main()
