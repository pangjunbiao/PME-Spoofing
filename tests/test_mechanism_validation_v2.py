import importlib.util
import unittest
from pathlib import Path
import numpy as np
from src.detection import gsd
from src.evidence import pme
from src.evaluation.metrics import case_metrics
from src.experiments.mechanism_validation_v2 import equality

def sample():
    st=np.arange(181,dtype=np.int64)*10**9;lt=st[::5];rng=np.random.default_rng(901);shape=(3,len(lt))
    inp=dict(time_ns=lt,z=rng.normal(1.5,1.,shape),available=np.ones(shape,bool),quality=rng.uniform(.2,.9,shape))
    inp['available'][0,10:14]=False;inp['z'][0,10:14]=np.nan
    ln=np.full(shape,1.4);sn=np.full((3,len(st)),.7);sn[1,30:40]=2.;sn[2,60:70]=3.;bins=np.zeros(shape);bins[1]=1
    model=dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5),long_guard=1.,short_guard=1.,global_guard=.65,moving_guard=.55,support_cutoff=.4,anchors=dict(long=.01,short=.1))
    return st,lt,inp,ln,sn,bins,model

def physical():
    t=np.arange(91,dtype=np.int64)*10**9;n=len(t)
    c=dict(time_ns=t,R=np.broadcast_to(np.eye(3),(n,3,3)).copy(),segment=np.zeros(n,dtype=int),ready=np.ones(n,bool),low_motion_score=np.zeros(n),up=np.broadcast_to([0.,0.,1.],(n,3)).copy(),gravity_context_time_ns=t.copy())
    geom=pme.add_noise_geometry(pme.make_geometry(t,np.ones(n,bool),np.full(n,.2),c));age=np.arange(n,dtype=float)
    pos=np.stack([np.c_[np.sin(age/5.),5.*age],np.c_[np.sin(age/5.)+.003*age**2,5.*age]])
    return t,pos,geom,dict(by_motion_bin=[.35,.25,.03])

class MechanismTests(unittest.TestCase):
    def test_gsd_logging_is_observational(self):
        for count in (2,3):equality(gsd.run(*sample(),persistence_count=count),gsd.run(*sample(),persistence_count=count,diagnostics=True))

    def test_legacy_default_matches_original(self):
        root=Path(__file__).resolve().parents[1];source=root/'outputs/LEARNING_BASELINES_AND_MATCHED_CONTROLS_20261201T153746567402Z_43bf36/code_snapshot/src/detection/gsd.py'
        spec=importlib.util.spec_from_file_location('_original_gsd',str(source));original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
        equality(original.run(*sample()),gsd.run(*sample()))

    def test_pme_logging_is_observational(self):
        t,p,g,m=physical();equality(pme.score_positions(p,t,g,m),pme.score_positions(p,t,g,m,diagnostics=True))

    def test_common_numerator_and_floor_identities(self):
        t,p,g,m=physical();a=pme.score_positions(p,t,g,m,diagnostics=True);n=np.sqrt(np.maximum(a['diag_J0']-a['diag_J1_heading'],0.))
        np.testing.assert_allclose(n,a['heading_first_raw_v2'],atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(a['bank_error_scale']**2,a['diag_J_perp']/a['diag_projection_divisor'],atol=1e-12,rtol=1e-12)
        for scale in (a['null_scale'],a['protected_scale'],a['diag_floor']):np.testing.assert_allclose(n/scale*scale,n,atol=1e-12,rtol=1e-12)
        mask=a['diag_protected_floor_active'];np.testing.assert_array_equal(a['protected_scale'][mask],a['diag_floor'][mask])

    def test_actual_events_and_waiting(self):
        st,lt,inp,ln,sn,bins,m=sample();a=gsd.run(st,lt,inp,ln,sn,bins,m,persistence_count=2,diagnostics=True)
        np.testing.assert_array_equal(a['emitted_source']!=0,a['alarm']);np.testing.assert_array_equal(a['long_candidate'],a['long_candidate_reset'])
        self.assertTrue(a['long_waiting'].any());self.assertTrue(np.isnan(a['long_D'][a['long_waiting']]).all())
        ix=np.searchsorted(st,lt);permit=(bins==0)&np.isfinite(a['short_persistent'][:,ix])&(a['short_persistent'][:,ix]>m['support_cutoff'])
        np.testing.assert_array_equal(permit,a['corroboration'])
        for i in range(len(ln)):self.assertTrue(np.all(np.diff(st[a['alarm'][i]])>=60_000_000_000))

    def test_future_changes_cannot_change_past(self):
        st,lt,inp,ln,sn,bins,m=sample();a=gsd.run(st,lt,inp,ln,sn,bins,m,persistence_count=2,diagnostics=True)
        changed={k:v.copy() for k,v in inp.items()};changed['z'][:,lt>90e9]=100.;sn=sn.copy();sn[:,st>90e9]=10.
        b=gsd.run(st,lt,changed,ln,sn,bins,m,persistence_count=2,diagnostics=True)
        for k in ('alarm','available','emitted_source'):np.testing.assert_array_equal(a[k][:,st<=90e9],b[k][:,st<=90e9])
        np.testing.assert_array_equal(a['long_D'][:,lt<=90e9],b['long_D'][:,lt<=90e9])

    def test_unknown_motion_cannot_lower_B_guard(self):
        st,lt,inp,ln,sn,bins,m=sample();bins[:,4]=np.nan;a=gsd.run(st,lt,inp,ln,sn,bins,m,persistence_count=2,diagnostics=True)
        self.assertFalse(a['corroboration'][:,4].any());np.testing.assert_array_equal(a['long_guard'][:,4],np.full(3,m['global_guard']))

    def test_evaluator_keeps_strict_post_onset_rule(self):
        t=np.arange(301,dtype=np.int64)*10**9;alarm=np.zeros(len(t),bool);alarm[[20,80]]=True
        c=dict(case_id='test',role_id='test',role='DEVELOPMENT_VALIDATION',onset_group_id='onset',family='LINEAR_RAMP_CONTROL',nominal_plateau_rate_mps=.1,direction='EAST',protocol_onset_ns=int(t[20]))
        deadlines={('test',5):int(t[70]),('test',10):int(t[120])};available=np.ones(len(t),bool)
        a=case_metrics(t,alarm,available,c,deadlines);b=case_metrics(t,alarm,available,c,deadlines,event_source=np.where(alarm,2,0))
        self.assertEqual(a,{k:b[k] for k in a});self.assertEqual(b['full_followup_delay_s'],60.);self.assertEqual(b['first_emitting_path'],'LONG');self.assertFalse(b['before5m']);self.assertTrue(b['before10m'])

if __name__=='__main__':unittest.main()
