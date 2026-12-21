"""Tests of information boundaries, source decision equivalence and support."""
from pathlib import Path
import ast
import json
import unittest
import numpy as np
from core import context,pme,short_physics,readouts
from core.gsd_state import QBAState
import transfer as tr
import reference_r2

HERE=Path(__file__).resolve().parent

def factors(n=90):
    t=100000000000+np.arange(n,dtype=np.int64)*1000000000
    R=np.tile(np.eye(3),(n,1,1));b=np.tile([0.,0.,9.8],(n,1));good=np.ones(n,bool);good[0]=False
    return dict(time_ns=t,start_ns=np.r_[t[0],t[:-1]],duration_s=np.r_[0.,np.ones(n-1)],valid=good,
        beta_corrected_mps=b,delta_rotation=R,latest_used_sample_ns=t.copy(),latest_used_available_ns=t.copy())

def constant_forest(prob=1.):
    return dict(left=np.array([[-1]],np.int32),right=np.array([[-1]],np.int32),
        feature=np.zeros((1,1),np.int32),threshold=np.zeros((1,1)),
        probability=np.array([[prob]]),max_depth=np.array(0))

class TransferTests(unittest.TestCase):
    def test_01_source_core_hashes(self):
        for row in json.loads((HERE/'SOURCE_BINDING.json').read_text())['arithmetic']:
            if row['modification']=='NONE':self.assertEqual(tr.sha(HERE/row['file']),row['sha256'])

    def test_02_factor_adapter_preserves_physical_arrays(self):
        x=factors();f=tr.adapt_factors(x,np.eye(3))
        np.testing.assert_array_equal(f['beta_corrected_mps'],x['beta_corrected_mps'])
        np.testing.assert_array_equal(f['delta_R'],x['delta_rotation'])

    def test_03_reject_future_measurement(self):
        x=factors();x['latest_used_sample_ns'][5]+=1
        with self.assertRaises(ValueError):tr.adapt_factors(x,np.eye(3))

    def test_04_reject_future_availability(self):
        x=factors();x['latest_used_available_ns'][5]+=1
        with self.assertRaises(ValueError):tr.adapt_factors(x,np.eye(3))

    def test_05_reject_wrong_anchor(self):
        x=factors();x['start_ns'][5]-=1
        with self.assertRaises(ValueError):tr.adapt_factors(x,np.eye(3))

    def test_06_context_is_causal(self):
        x=tr.adapt_factors(factors(),np.eye(3));full=context.motion_context(x,constant_forest())
        pre=context.motion_context({k:v[:50] for k,v in x.items()},constant_forest())
        for k in ('low_motion_score','ready','up','R','gravity_context_time_ns'):
            np.testing.assert_allclose(full[k][:50],pre[k],equal_nan=True,atol=1e-12)

    def test_07_support_break_clears_plane(self):
        x=tr.adapt_factors(factors(),np.eye(3));x['available'][50]=False
        c=context.motion_context(x,constant_forest())
        self.assertTrue(c['ready'][49]);self.assertFalse(c['ready'][50]);self.assertFalse(c['ready'][79])

    def test_08_fixed_cutoff_is_not_relaxed(self):
        x=tr.adapt_factors(factors(),np.eye(3));c=context.motion_context(x,constant_forest(.95))
        self.assertFalse(c['ready'].any());self.assertEqual(context.CONFIG['low_motion_score_cut'],.95)

    def test_09_context_does_not_use_region_covariance(self):
        x=tr.adapt_factors(factors(),np.eye(3));a=context.motion_context(x,constant_forest())
        x['uncertainty_region_shape_m2ps2']*=1e9;b=context.motion_context(x,constant_forest())
        for k in ('low_motion_score','ready','up','R'):np.testing.assert_allclose(a[k],b[k],equal_nan=True)

    def test_10_short_features_do_not_use_region_covariance(self):
        x=tr.adapt_factors(factors(),np.eye(3));c=context.motion_context(x,constant_forest())
        t=x['time_ns'];positions=np.c_[np.arange(len(t)),np.zeros(len(t))]
        g=dict(time_ns=t,position_EN_m=positions,position_scale_m=np.ones(len(t)),usable=np.ones(len(t),bool))
        a,ok=short_physics.features(g,x,c,positions[None])
        x['uncertainty_region_shape_m2ps2']*=1e9;b,bok=short_physics.features(g,x,c,positions[None])
        np.testing.assert_array_equal(ok,bok);np.testing.assert_allclose(a,b,atol=1e-12)

    def test_11_short_physical_kernel_checks(self):
        self.assertTrue(all(short_physics.checks().values()))

    def test_12_readout_weights_are_original_shapes(self):
        for lane,dim in [('long',91),('short',169)]:
            for seed in (17,29,43):self.assertEqual(tr.load_npz(HERE/('assets/%s_seed%d.npz'%(lane,seed)))['W1'].shape[0],dim)

    def test_13_r2_persistence(self):
        t=np.arange(4,dtype=np.int64)*1000000000;s=np.array([[.5,2.,3.,.8]])
        np.testing.assert_allclose(tr.persistence(t,s),[[np.nan,.5,2.,.8]],equal_nan=True)

    def test_14_persistence_never_bridges_gap(self):
        t=np.array([0,1000000000,3000000000],np.int64)
        p=tr.persistence(t,np.array([[2.,3.,4.]]));self.assertTrue(np.isnan(p[0,2]))

    def test_15_persistence_requires_finite_current_value(self):
        p=tr.persistence(np.arange(3,dtype=np.int64)*1000000000,np.array([[2.,3.,np.nan]]))
        self.assertEqual(p[0,1],2.);self.assertTrue(np.isnan(p[0,2]))

    def test_16_path_waits_even_when_shared_would_suppress(self):
        t=np.array([0,10000000000,60000000000,70000000000],np.int64)
        np.testing.assert_array_equal(tr.path_candidates(t,np.full((1,4),2.)),[[True,False,True,False]])

    def test_17_readout_cannot_create_zero_long_accumulation(self):
        state=QBAState(1,dict(tau_s=30.,kappa=.25,eta=.5),np.inf)
        s,_,_=state.update(0.,[-2.],[True],[1.]);self.assertEqual(s[0]*max(1.,100.),0.)

    def test_18_long_support_gap_clears_state(self):
        state=QBAState(1,dict(tau_s=30.,kappa=.25,eta=.5),np.inf)
        state.update(0.,[3.],[True],[1.]);s,_,_=state.update(20.,[-1.],[True],[1.])
        self.assertEqual(float(s[0]),0.)

    def test_19_normal_guard_exceeds_every_fit_value(self):
        x=np.arange(31,dtype=float)[None];h=tr.normal_guard(x,np.ones_like(x,bool))
        self.assertGreater(h,30.)

    def test_20_normal_guard_rejects_inadequate_support(self):
        with self.assertRaises(ValueError):tr.normal_guard(np.ones((1,29)),np.ones((1,29),bool))

    def test_21_no_attack_fields_in_fit_interface(self):
        params=ast.parse(Path(tr.__file__).read_text())
        f=next(x for x in params.body if isinstance(x,ast.FunctionDef) and x.name=='fit_references')
        self.assertEqual([x.arg for x in f.args.args],['g','f','c','bounds','models','source_model'])

    def test_22_r2_engine_equals_original_source(self):
        rng=np.random.default_rng(712);st=np.arange(600,dtype=np.int64)*1000000000;lt=st[::5];n=9
        inp=dict(time_ns=lt,z=rng.normal(1.,2.,(n,len(lt))),quality=rng.random((n,len(lt))),
            available=rng.random((n,len(lt)))>.1)
        bins=rng.integers(0,3,(n,len(lt))).astype(float);bins[:,8]=np.nan
        lp=rng.random((n,len(lt)))*4;sp=rng.random((n,len(st)))*4;sp[:,70:78]=np.nan
        model=dict(long_guard=2.,short_guard=2.,global_guard=.3,moving_guard=.15,support_cutoff=.4,
                   accumulation=dict(tau_s=30.,kappa=.25,eta=.5))
        a=tr.replay(inp,bins,st,lp,sp,model)
        b=reference_r2.replay(dict(inputs=inp,bins=bins,short_time=st,long_normalized=lp/2.,short_normalized=sp/2.),model,2)
        for key in ('time_ns','alarm','available'):np.testing.assert_array_equal(a[key],b[key])

    def test_23_context_training_span_and_labels(self):
        a=tr.load_npz(HERE/'assets/medium_context_training_inputs.npz')
        meta=json.loads((HERE/'assets/medium_context_training.json').read_text());b=meta['fit_bounds']
        self.assertTrue(np.all(a['time_ns']<=b['fit_end_ns']));self.assertEqual(a['features'].shape[1],80)
        np.testing.assert_array_equal(a['label_low_motion'],a['reference_speed_mps']<.15)

    def test_24_python38_syntax(self):
        for p in HERE.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8'),feature_version=(3,8))

    def test_25_projector_removes_declared_response(self):
        rng=np.random.default_rng(712);A=rng.normal(size=(30,4));B=rng.normal(size=(30,2));K=rng.normal(size=(4,2))
        Q=pme.orthogonal_basis(A);res=lambda x:x-Q@(Q.T@x)
        np.testing.assert_allclose(res(B),res(B+A@K),atol=1e-12)

    def test_26_normal_readout_history_is_causal(self):
        rng=np.random.default_rng(17);n=80;t=np.arange(n,dtype=np.int64)*5000000000
        inp=dict(time_ns=t,z=rng.normal(size=(1,n)),quality=rng.random((1,n)),available=np.ones((1,n),bool))
        a,ok=readouts.windows(inp);pre={k:v[:45] if k=='time_ns' else v[:,:45] for k,v in inp.items()}
        b,bok=readouts.windows(pre);np.testing.assert_array_equal(a[:,:45],b)

if __name__=='__main__':unittest.main(verbosity=2)
