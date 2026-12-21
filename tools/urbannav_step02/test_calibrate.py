import json
from pathlib import Path
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate import (NS, FactorIntegrator, ReferenceInterpolator,
    apply_quality_scale, fit_force_correction, fit_hdop_multiplier,
    inverse_transform, resolve_geometry, rfu_to_local_enu, rotation_integral,
    split_bounds, startup_correction)


def imu_fixture(t,force=None,gyro=None):
    t=np.asarray(t,np.int64);n=len(t)
    return dict(time_ns=t,available_time_ns=t.copy(),valid=np.ones(n,bool),
        gyro_radps=np.zeros((n,3)) if gyro is None else np.asarray(gyro,float),
        force_mps2=np.tile([0,0,9.8],(n,1)) if force is None else np.asarray(force,float))


class FrameTests(unittest.TestCase):
    def test_north_and_native_rfu_axes(self):
        np.testing.assert_allclose(rfu_to_local_enu(0,0,0)[0],np.eye(3),atol=1e-14)

    def test_east_heading(self):
        np.testing.assert_allclose(rfu_to_local_enu(0,0,90)[0]@[0,1,0],[1,0,0],atol=1e-14)

    def test_roll_uses_y_axis(self):
        np.testing.assert_allclose(rfu_to_local_enu(90,0,0)[0]@[1,0,0],[0,0,-1],atol=1e-14)

    def test_pitch_uses_x_axis(self):
        np.testing.assert_allclose(rfu_to_local_enu(0,90,0)[0]@[0,1,0],[0,0,1],atol=1e-14)

    def test_official_dcm_formula(self):
        phi,theta,psi=np.deg2rad([13,-7,-123])
        cr,sr,cp,sp,ch,sh=np.cos(phi),np.sin(phi),np.cos(theta),np.sin(theta),np.cos(psi),np.sin(psi)
        expected=[[ch*cr-sh*sp*sr,-sh*cp,ch*sr+sh*sp*cr],
                  [sh*cr+ch*sp*sr,ch*cp,sh*sr-ch*sp*cr],[-cp*sr,sp,cp*cr]]
        np.testing.assert_allclose(rfu_to_local_enu(13,-7,123)[0],expected,atol=1e-14)

    def test_geometry_transform_chain_and_signs(self):
        a=np.eye(4);a[:3,3]=[0,.86,-.31]
        s=np.eye(4);s[2,3]=.14;l=np.eye(4);l[2,3]=.28
        g=resolve_geometry({'matrices':{'ANTENNA_T_IMU':a,'body_T_SPAN':s,'CENTER_LiDAR_T_IMU':l}})
        np.testing.assert_allclose(g['span_origin_in_imu_m'],[0,0,-.14])
        np.testing.assert_allclose(g['span_to_antenna_displacement_rfu_m'],[0,.86,-.17])

    def test_inverse_rigid_transform(self):
        t=np.eye(4);t[:3,:3]=Rotation.from_rotvec([.2,-.1,.3]).as_matrix();t[:3,3]=[2,3,4]
        np.testing.assert_allclose(inverse_transform(t)@t,np.eye(4),atol=1e-14)

class FactorTests(unittest.TestCase):
    def test_constant_force_no_rotation(self):
        t=np.arange(0,101,dtype=np.int64)*10_000_000
        f=FactorIntegrator(imu_fixture(t),np.zeros(3),.02,0).factor(0,NS)
        np.testing.assert_allclose(f['beta_raw_mps'],[0,0,9.8],atol=1e-11)
        np.testing.assert_allclose(f['force_correction_jacobian_s'],np.eye(3),atol=1e-12)

    def test_constant_turn_analytic_integral(self):
        t=np.arange(0,101,dtype=np.int64)*10_000_000
        imu=imu_fixture(t,force=np.tile([1,0,0],(len(t),1)),gyro=np.tile([0,0,1],(len(t),1)))
        f=FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,NS)
        np.testing.assert_allclose(f['beta_raw_mps'],[np.sin(1),1-np.cos(1),0],atol=1e-12)

    def test_integral_zero_rate_limit(self):
        np.testing.assert_allclose(rotation_integral([0,0,0],2),2*np.eye(3))

    def test_offset_correction_recovers_truth(self):
        bias=np.array([.1,-.2,.3]);records=[]
        for h in [1.,2.,5.]:
            records.append(dict(force_correction_jacobian_s=h*np.eye(3),duration_s=h,
                                beta_raw_mps=h*(np.array([1,2,9])+bias),beta_reference_mps=h*np.array([1,2,9])))
        bf,meta=fit_force_correction(records,0.)
        np.testing.assert_allclose(bf,bias,atol=1e-14);self.assertEqual(meta['rank'],3)

    def test_unavailable_measurement_is_excluded(self):
        imu=imu_fixture([0,10_000_000,20_000_000],force=[[0,0,1],[100,0,1],[0,0,1]])
        imu['available_time_ns'][1]=50_000_000
        f=FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,20_000_000)
        np.testing.assert_allclose(f['beta_raw_mps'],[0,0,.02],atol=1e-14)

    def test_missing_gap_is_not_bridged(self):
        imu=imu_fixture([0,30_000_000,40_000_000])
        self.assertIsNone(FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,40_000_000))

    def test_invalid_observation_breaks_support(self):
        imu=imu_fixture([0,10_000_000,20_000_000]);imu['valid'][1]=False
        self.assertIsNone(FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,20_000_000))

    def test_future_values_cannot_change_factor(self):
        t=np.arange(0,101,dtype=np.int64)*10_000_000
        imu=imu_fixture(t)
        one=FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,500_000_000)
        imu['force_mps2'][t>500_000_000]=10000
        two=FactorIntegrator(imu,np.zeros(3),.02,0).factor(0,500_000_000)
        np.testing.assert_array_equal(one['beta_raw_mps'],two['beta_raw_mps'])

    def test_calibration_warmup_blocks_earlier_factor(self):
        imu=imu_fixture(np.arange(0,101,dtype=np.int64)*10_000_000)
        self.assertIsNone(FactorIntegrator(imu,np.zeros(3),.02,100_000_000).factor(0,NS))


class CalibrationTests(unittest.TestCase):
    def test_hdop_is_given_metric_calibration(self):
        k,use=fit_hdop_multiplier([[3,4],[6,8]],[1,2],[True,True])
        self.assertAlmostEqual(k,5.)
        sigma,valid=apply_quality_scale([1,2],[True,True],k,.02)
        np.testing.assert_allclose(sigma,[5,10])

    def test_persistent_normal_offset_not_removed(self):
        k,_=fit_hdop_multiplier([[3,4]]*3,[1,1,1],[True]*3)
        self.assertAlmostEqual(k,5.)

    def test_nonfit_values_cannot_change_quality_fit(self):
        k,_=fit_hdop_multiplier([[3,4],[1e9,1e9]],[1,1],[True,False])
        self.assertAlmostEqual(k,5.)

    def test_invalid_hdop_is_unavailable_not_one_metre(self):
        sigma,valid=apply_quality_scale([1,0,np.nan],[True]*3,4,.02)
        np.testing.assert_array_equal(valid,[True,False,False]);self.assertTrue(np.isnan(sigma[1:]).all())

    def test_purged_temporal_fit_and_check_are_disjoint(self):
        cfg={'normal_fit_fraction':.6,'boundary_purge_s':10}
        b=split_bounds(np.array([0,1000*NS]),np.array([0,1000*NS]),np.array([0,1000*NS]),cfg)
        self.assertEqual(b['fit_end_ns'],590*NS);self.assertEqual(b['check_start_ns'],610*NS)

    def test_reference_has_no_extrapolation(self):
        state=dict(time_ns=np.array([0,NS],np.int64),rotations=np.tile(np.eye(3),(2,1,1)),
            velocity_imu_mps=np.zeros((2,3)),position_antenna_m=np.zeros((2,3)),
            up=np.tile([0,0,1],(2,1)),valid=np.ones(2,bool))
        r=ReferenceInterpolator(state,1.5)
        self.assertIsNone(r.at(-1));self.assertIsNone(r.at(NS+1));self.assertIsNotNone(r.at(NS//2))

    def test_reference_gap_not_interpolated(self):
        state=dict(time_ns=np.array([0,2*NS],np.int64),rotations=np.tile(np.eye(3),(2,1,1)),
            velocity_imu_mps=np.zeros((2,3)),position_antenna_m=np.zeros((2,3)),
            up=np.tile([0,0,1],(2,1)),valid=np.ones(2,bool))
        self.assertIsNone(ReferenceInterpolator(state,1.5).at(NS))

    def test_recording_roles_are_explicit(self):
        cfg=json.loads((Path(__file__).parent/'settings.json').read_text())
        self.assertEqual(cfg['calibration_recording'],'Medium-Urban-1')
        self.assertEqual(cfg['external_recording'],'Deep-Urban-1')
        self.assertFalse(cfg['information_boundary']['deep_reference_read'])

    def test_startup_uses_time_weights_and_no_reference(self):
        cfg=json.loads((Path(__file__).parent/'settings.json').read_text())
        t=np.arange(0,1201,dtype=np.int64)*2_500_000
        imu=imu_fixture(t,gyro=np.tile([.001,-.002,.003],(len(t),1)))
        bg,detail=startup_correction(imu,cfg)
        np.testing.assert_allclose(bg,[.001,-.002,.003],atol=1e-14)
        self.assertEqual(detail['calibration_available_ns'],3*NS)

    def test_startup_motion_gate_is_enforced(self):
        cfg=json.loads((Path(__file__).parent/'settings.json').read_text())
        t=np.arange(0,1201,dtype=np.int64)*2_500_000
        imu=imu_fixture(t,gyro=np.tile([.5,0,0],(len(t),1)))
        with self.assertRaises(ValueError):startup_correction(imu,cfg)


if __name__=='__main__':unittest.main()
