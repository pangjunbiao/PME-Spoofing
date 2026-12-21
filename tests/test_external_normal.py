"""Fit/held isolation, explicit DGNSS scope, exposure and attack registration."""
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.config import read_config
from src.contracts import ConfigurationError
from src.experiments.external_normal import (receiver_adapter, fit_floors, prefix_inputs,
    fit_decision_model, register_onsets, attack_recipes, exposure_hours, normal_rows, verify_physical_parent)
from src.data.attack_profiles import distance, smooth_distance, crossing_delay_s
from src.models import readouts

ROOT = Path(__file__).resolve().parents[1]


class ExternalNormalTests(unittest.TestCase):
    def setUp(self):
        self.config=read_config(ROOT/'configs/data/external_normal.yaml')
        self.recipe=read_config(ROOT/'configs/attacks/existing_v1.yaml')

    def receiver(self):
        return dict(time_ns=np.arange(5,dtype=np.int64)*1000000000,
            position_EN_m=np.zeros((5,2)),receiver_quality_code=np.full(5,2))

    def test_quality_two_is_explicit_DGNSS_not_RTK(self):
        policy=self.config['receiver_protocol'];r=receiver_adapter(self.receiver(),policy)
        self.assertTrue(r['usable'].all());self.assertFalse(policy['rtk_claim'])
        np.testing.assert_array_equal(r['position_scale_m'],np.ones(5))

    def test_RTK_or_reference_substitution_rejected(self):
        for key in ('rtk_claim','reference_positions_as_receiver'):
            p=copy.deepcopy(self.config['receiver_protocol']);p[key]=True
            with self.assertRaises(ConfigurationError):receiver_adapter(self.receiver(),p)

    def test_receiver_mode_and_weight_not_silently_changed(self):
        r=self.receiver();r['receiver_quality_code'][2]=4
        with self.assertRaises(ConfigurationError):receiver_adapter(r,self.config['receiver_protocol'])
        p=copy.deepcopy(self.config['receiver_protocol']);p['nominal_position_weight_scale_m']=float('nan')
        with self.assertRaises(ConfigurationError):receiver_adapter(self.receiver(),p)

    def test_floor_fitting_ignores_check_values_and_reports_sparse_bins(self):
        x=np.arange(100,dtype=float)/10+.01;b=np.zeros(100,int);b[:20]=1;m=np.arange(100)<70
        first=fit_floors(x,b,m,self.config['calibration']);x[~m]=1e8
        self.assertEqual(first,fit_floors(x,b,m,self.config['calibration']))
        self.assertEqual(first['global_fallback_by_bin'],[False,True,True])

    def test_floor_fitting_cannot_relax_insufficient_support(self):
        with self.assertRaises(ConfigurationError):
            fit_floors(np.ones(10),np.zeros(10,int),np.ones(10,bool),self.config['calibration'])

    def synthetic_decision(self):
        st=np.arange(600,dtype=np.int64)*1000000000;lt=st[::5]
        z=(1.2*np.sin(np.arange(len(lt))*.37))[None]
        inp=dict(time_ns=lt,z=z,available=np.ones(z.shape,bool),quality=np.ones(z.shape)*.8)
        bins=np.zeros(z.shape,int);ln=(1.2+.1*np.cos(np.arange(len(lt))*.23))[None]
        sn=(1.1+.1*np.sin(np.arange(len(st))*.13))[None]
        return inp,bins,st,ln,sn,400000000000,dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5),anchors=dict(long=.01,short=.1))

    def test_guards_cannot_depend_on_check_values(self):
        args=self.synthetic_decision();model,cal=fit_decision_model(*args)
        inp,b,st,ln,sn,cut,original=copy.deepcopy(args)
        inp['z'][:,inp['time_ns']>=cut]=1e8;inp['quality'][:,inp['time_ns']>=cut]=0.
        ln[:,inp['time_ns']>=cut]=1e12;sn[:,st>=cut]=1e12
        changed,changed_cal=fit_decision_model(inp,b,st,ln,sn,cut,original)
        self.assertEqual(model,changed);self.assertEqual(cal,changed_cal)

    def test_all_zero_state_fit_restarts_respect_calibrated_guard(self):
        from src.detection.gsd import assisted
        inp,bins,st,ln,sn,cut,original=self.synthetic_decision()
        model,_=fit_decision_model(inp,bins,st,ln,sn,cut,original)
        x=prefix_inputs(inp,cut);nn=ln[:,inp['time_ns']<cut]
        for start in range(len(x['time_ns'])):
            tail={k:v[start:] if k=='time_ns' else v[:,start:] for k,v in x.items()}
            out=assisted(tail,nn[:,start:],model['global_guard'],model['long_guard'],model['accumulation'])
            self.assertFalse(out['alarm'].any())

    def test_short_support_cutoff_uses_only_paired_moving_context(self):
        from src.experiments import policies
        inp,bins,st,ln,sn,cut,original=self.synthetic_decision()
        bins[:]=1;bins[:,:20]=0
        model,cal=fit_decision_model(inp,bins,st,ln,sn,cut,original)
        sm=st<cut;lt=inp['time_ns'][inp['time_ns']<cut];ix=np.searchsorted(st[sm],lt)
        p=policies.persistence(st[sm],sn[:,sm]/model['short_guard'],3)[0,ix]
        mask=(bins[0,:len(lt)]==0)&np.isfinite(p)
        self.assertEqual(cal['persistence_3']['paired_rows'],int(mask.sum()))
        self.assertFalse(cal['persistence_3']['other_context_fallback'])
        self.assertAlmostEqual(model['support_cutoff'],float(np.quantile(p[mask],.9)))

    def test_prefix_slicing_preserves_diagnostics_and_exact_cut(self):
        args=self.synthetic_decision();inp=args[0];out=prefix_inputs(inp,args[5])
        self.assertTrue(np.all(out['time_ns']<args[5]));self.assertEqual(out['z'].shape[1],len(out['time_ns']))

    def test_time_only_onsets_keep_the_unready_prefix(self):
        t=1621000000000000000+np.arange(1509,dtype=np.int64)*1000000000
        onsets=register_onsets(t,self.config['attack_registration'])
        self.assertEqual(len(onsets),8);self.assertEqual(onsets[0]['seconds_from_first_receiver'],120.)
        self.assertTrue(any(x['seconds_from_first_receiver']<578 for x in onsets))
        self.assertTrue(all(x['seconds_from_first_receiver']<=1298 for x in onsets))

    def test_no_onsets_when_full_followup_is_missing(self):
        with self.assertRaises(ConfigurationError):
            register_onsets(np.arange(200,dtype=np.int64)*1000000000,self.config['attack_registration'])

    def test_registration_is_384_not_384_independent_drives(self):
        t=np.arange(1509,dtype=np.int64)*1000000000
        rows=attack_recipes(register_onsets(t,self.config['attack_registration']),self.recipe,self.config['attack_registration'])
        self.assertEqual(len(rows),384);self.assertEqual(len({x['onset_group_id'] for x in rows}),8)
        self.assertTrue(all(not x['generated'] and not x['scored'] for x in rows))
        self.assertEqual(self.config['attack_registration']['independent_drives'],1)

    def test_smoothstep_matches_existing_attack_primitive(self):
        self.assertAlmostEqual(float(smooth_distance(5.,10.)),.9375)
        self.assertAlmostEqual(float(smooth_distance(10.,10.)),5.)
        self.assertAlmostEqual(float(smooth_distance(205.,10.)),200.)
        np.testing.assert_array_equal(smooth_distance([-5.,0.],10.),[0.,0.])

    def test_continuous_deadline_exceeds_180s_for_weak_10m_case(self):
        p=self.recipe['protocol'];delay=crossing_delay_s(10.,'SMOOTH_RAMP',.05,p)
        self.assertAlmostEqual(delay,205.);self.assertGreater(delay,180.)
        self.assertAlmostEqual(float(distance(delay,'SMOOTH_RAMP',.05,p)),10.)

    def test_full_followup_covers_all_declared_families_rates(self):
        p=self.recipe['protocol']
        for family in p['families']:
            for rate in p['plateau_rates_mps']:
                self.assertLessEqual(crossing_delay_s(10.,family,rate,p),210.)

    def test_force_weight_sensitivity_is_registered_not_selected(self):
        p=self.config['receiver_protocol']
        self.assertEqual(p['future_weight_sensitivity_scales_m'],[.5,1.,2.])
        self.assertEqual(p['nominal_position_weight_scale_m'],1.)

    def test_unique_exposure_includes_missing_evidence(self):
        t=np.arange(11,dtype=np.int64)*1000000000;support=np.zeros(11,bool);support[6:]=True
        self.assertAlmostEqual(exposure_hours(t,0,10000000000),10./3600)
        self.assertAlmostEqual(exposure_hours(t,0,10000000000,support),5./3600)

    def test_normal_check_does_not_count_fit_events(self):
        t=np.arange(11,dtype=np.int64)*1000000000;a=np.zeros((1,11),bool);a[0,[2,7]]=True
        r=dict(time_ns=t,alarm=a,available=np.ones(a.shape,bool));rows=normal_rows(r,5500000000)
        self.assertEqual([x['normal_alarms'] for x in rows],[1,1])
        self.assertAlmostEqual(sum(x['unique_full_span_hours'] for x in rows),10./3600)

    def test_MLP_window_features_are_causal(self):
        args=self.synthetic_decision();inp=args[0];x,ok=readouts.windows(inp)
        partial={k:v[:50] if k=='time_ns' else v[:,:50] for k,v in inp.items()}
        xp,_=readouts.windows(partial);np.testing.assert_array_equal(xp,x[:,:50])

    def test_missing_parent_cannot_be_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ConfigurationError):verify_physical_parent(Path(temp),self.config['accepted_physical_parent'],lambda *x:None)


if __name__=='__main__': unittest.main()
