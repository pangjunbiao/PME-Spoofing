"""Physical identities, sample-age expiry, missing support and future perturbations."""
import unittest
import numpy as np
from src.imu.factors import causal_prefix,zoh_matrices,interval_factors
from src.imu.context import features


class CausalFoundationTests(unittest.TestCase):
    def source(self):
        t=np.arange(301,dtype=np.int64)*10000000
        f=np.tile([0.,0.,9.81],(len(t),1));w=np.zeros_like(f);flags=np.zeros(len(t),np.uint32)
        q=np.arange(1,31,dtype=np.int64)*100000000
        return t,f,w,flags,q

    def run_prefix(self, data):
        t,f,w,flags,q=data
        return causal_prefix(t,f,w,flags,q,0,len(t),np.zeros(3))

    def test_stationary_specific_force_retains_gravity(self):
        p=self.run_prefix(self.source())
        np.testing.assert_allclose(p['V'][:,:,0],p['time_ns'][:,None]/1e9*np.array([0.,0.,9.81]),atol=1e-11)

    def test_exact_rotation_and_integrals(self):
        E,J,_=zoh_matrices(np.array([0.,0.,1.]),.5)
        expected=np.array([[np.cos(.5),-np.sin(.5),0],[np.sin(.5),np.cos(.5),0],[0,0,1.]])
        np.testing.assert_allclose(E,expected,atol=1e-14)
        np.testing.assert_allclose(E.T@E,np.eye(3),atol=1e-14)
        np.testing.assert_allclose(J@np.array([1.,0,0]),[np.sin(.5),1-np.cos(.5),0],atol=1e-14)

    def test_future_values_flags_and_truncation_do_not_change_past(self):
        original=self.source();baseline=self.run_prefix(original)
        t,f,w,flags,q=[x.copy() for x in original]
        future=t>1500000000;f[future]=1000;w[future]=20;flags[future]=31
        changed=self.run_prefix((t,f,w,flags,q))
        source_t,source_f,source_w,source_flags,source_q=original
        selected=source_t<=1500000000
        truncated=self.run_prefix((source_t[selected],source_f[selected],source_w[selected],source_flags[selected],source_q[source_q<=1500000000]))
        for key in ('R','V','segment','available','force_proxy','latest_IMU_ns'):
            np.testing.assert_allclose(baseline[key][q<=1500000000],changed[key][q<=1500000000],atol=0,rtol=0,equal_nan=True)
            np.testing.assert_allclose(baseline[key][q<=1500000000],truncated[key],atol=0,rtol=0,equal_nan=True)

    def test_expired_sample_is_not_extended_to_next_measurement(self):
        t=np.array([0,100000000],np.int64);f=np.tile([0.,0.,9.81],(2,1));w=np.zeros_like(f)
        p=causal_prefix(t,f,w,np.zeros(2,np.uint32),np.array([10000000,30000000,110000000],np.int64),0,2,np.zeros(3))
        self.assertEqual(p['available'].tolist(),[True,False,True])
        self.assertGreater(p['segment'][2],p['segment'][0])

    def test_factor_cannot_cross_support_break(self):
        data=list(self.source());data[3][100:111]=1;p=self.run_prefix(data)
        model=dict(bias=[0.,0.,0.],quantile=1.,cov=np.eye(3).tolist())
        factors=interval_factors(p,model,1.)
        for i in np.flatnonzero(factors['available']):
            self.assertEqual(p['segment'][i],p['segment'][factors['anchor_index'][i]])
        self.assertTrue((~factors['available']).any())

    def test_affine_bias_response(self):
        p=self.run_prefix(self.source());bias=np.array([.01,-.02,.03]);model=dict(bias=bias.tolist(),quantile=1.,cov=np.eye(3).tolist())
        f=interval_factors(p,model,1.);v=f['available']
        np.testing.assert_allclose(f['beta_corrected_mps'][v],f['beta_raw_mps'][v]-np.einsum('nij,j->ni',f['bias_response_J_seconds'][v],bias),atol=1e-13)

    def test_context_requires_consecutive_supported_factors(self):
        n=60;f=dict(time_ns=np.arange(n,dtype=np.int64)*1000000000,actual_duration_s=np.ones(n),beta_corrected_mps=np.ones((n,3)),
                  delta_R=np.tile(np.eye(3),(n,1,1)),available=np.ones(n,bool),anchor_index=np.maximum(np.arange(n)-1,0))
        X,valid=features(f);self.assertEqual(X.shape,(n,80));self.assertFalse(valid[:29].any())
        f['available'][30]=False;_,valid=features(f);self.assertFalse(valid[30:60].any())
