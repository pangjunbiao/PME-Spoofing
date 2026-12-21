import json
from pathlib import Path
import unittest
import numpy as np

from attack_profiles import smooth_distance,distance,crossing_delay_s
from build_attacks import (NS,RTK_FIELDS,runtime_gnss,check_recipe,required_followup_s,
    supported_blocks,eligible_onsets,select_onsets,inject_positions,deadline_ns)

HERE=Path(__file__).parent
RECIPE=json.loads((HERE/'texcup_source_recipe.json').read_text())
P=RECIPE['protocol']
CFG=json.loads((HERE/'settings.json').read_text())


def fixture(seconds=1000,origin=1_620_000_000_000_000_017):
    t=origin+np.arange(seconds+1,dtype=np.int64)*NS;n=len(t)
    g=dict(time_ns=t,position_EN_m=np.c_[np.arange(n)*.1,np.zeros(n)],
           usable=np.ones(n,bool),position_scale_m=np.full(n,4.),receiver_mode=np.full(n,2,np.int16))
    f=dict(time_ns=t.copy(),start_ns=np.r_[t[0],t[:-1]],valid=np.r_[False,np.ones(n-1,bool)],
           segment_id=np.r_[-1,np.zeros(n-1,dtype=int)])
    return g,f


class ProfileTests(unittest.TestCase):
    def test_all_profiles_have_zero_offset_before_and_at_onset(self):
        for family in P['families']:
            np.testing.assert_array_equal(distance([-100,-1,0],family,.05,P),[0,0,0])

    def test_linear_ramp_has_declared_rate(self):
        np.testing.assert_allclose(distance([1,20,200],'LINEAR_RAMP_CONTROL',.05,P),[.05,1,10])

    def test_smooth_distance_matches_independent_polynomial(self):
        u=np.array([1.,3.,7.,9.]);T=10.
        expected=u**3/T**2-.5*u**4/T**3
        np.testing.assert_allclose(smooth_distance(u,T),expected,rtol=1e-14)

    def test_smooth_displacement_and_slope_continuity(self):
        eps=1e-5
        self.assertAlmostEqual(float(smooth_distance(10,10)),5.)
        self.assertAlmostEqual((float(smooth_distance(10,10))-float(smooth_distance(10-eps,10)))/eps,1.,places=6)
        self.assertLess(float(smooth_distance(eps,10))/eps,1e-8)

    def test_rate_change_reaches_twice_nominal_rate(self):
        a=distance([80,90,100],'SMOOTH_RATE_CHANGE',.1,P)
        np.testing.assert_allclose(np.diff(a)/10,[.2,.2],atol=1e-14)

    def test_rate_change_is_not_a_sudden_position_jump(self):
        left=float(distance(60-1e-6,'SMOOTH_RATE_CHANGE',.1,P))
        right=float(distance(60+1e-6,'SMOOTH_RATE_CHANGE',.1,P))
        self.assertLess(abs(right-left),3e-7)

    def test_continuous_crossing_is_first_crossing(self):
        for family in P['families']:
            for rate in P['plateau_rates_mps']:
                for budget in [5.,10.]:
                    t=crossing_delay_s(budget,family,rate,P)
                    self.assertLess(float(distance(t-1e-6,family,rate,P)),budget)
                    self.assertAlmostEqual(float(distance(t,family,rate,P)),budget,places=10)

    def test_slowest_profile_needs_205_seconds(self):
        self.assertEqual(required_followup_s(RECIPE),205.)

    def test_crossing_inside_smooth_rise(self):
        t=crossing_delay_s(.01,'SMOOTH_RAMP',.5,P)
        self.assertTrue(0<t<10)
        self.assertAlmostEqual(float(distance(t,'SMOOTH_RAMP',.5,P)),.01,places=12)

    def test_profiles_continue_after_scoring_horizon(self):
        for family in P['families']:
            self.assertGreater(float(distance(250,family,.05,P)),float(distance(180,family,.05,P)))

    def test_nonpositive_rate_is_rejected(self):
        with self.assertRaises(ValueError):distance(10,'SMOOTH_RAMP',0,P)

    def test_directions_have_unit_added_displacement(self):
        for direction in P['directions_EN'].values():self.assertAlmostEqual(float(np.linalg.norm(direction)),1.)

    def test_changed_registered_recipe_is_rejected(self):
        r=json.loads(json.dumps(RECIPE));r['protocol']['ramp_up_s']=5
        with self.assertRaises(ValueError):check_recipe(r)


class SupportAndSelectionTests(unittest.TestCase):
    def test_required_history_and_followup(self):
        g,f=fixture();e=eligible_onsets(g,f,CFG,205.)
        self.assertEqual(int(e.time_ns.iloc[0]),int(g['time_ns'][120]))
        self.assertEqual(int(e.time_ns.iloc[-1]),int(g['time_ns'][795]))
        self.assertTrue((e.supported_history_s>=120).all());self.assertTrue((e.supported_followup_s>=205).all())

    def test_unsupported_factor_splits_selection(self):
        g,f=fixture();f['valid'][500]=False
        e=eligible_onsets(g,f,CFG,205.)
        for row in e.to_dict('records'):
            self.assertFalse(int(row['time_ns'])-120*NS<int(g['time_ns'][500])<int(row['time_ns'])+205*NS)

    def test_segment_change_cannot_be_crossed(self):
        g,f=fixture();f['segment_id'][500:]=1
        blocks=supported_blocks(g,f,2.5)
        self.assertEqual(len(blocks),2)
        e=eligible_onsets(g,f,CFG,205.)
        self.assertTrue(all((e.time_ns-e.supported_start_ns)>=120*NS))

    def test_oversized_gnss_gap_breaks_support(self):
        g,f=fixture();g['time_ns'][500:]+=3*NS;f['time_ns']=g['time_ns'].copy();f['start_ns']=np.r_[g['time_ns'][0],g['time_ns'][:-1]]
        self.assertEqual(len(supported_blocks(g,f,2.5)),2)

    def test_two_second_interval_is_permitted(self):
        g,f=fixture();g['time_ns'][500:]+=NS;f['time_ns']=g['time_ns'].copy();f['start_ns']=np.r_[g['time_ns'][0],g['time_ns'][:-1]]
        self.assertEqual(len(supported_blocks(g,f,2.5)),1)

    def test_eight_fixed_onsets_are_unique_and_ordered(self):
        g,f=fixture();e=eligible_onsets(g,f,CFG,205.);o=select_onsets(e,8)
        self.assertEqual(len(o),8);self.assertEqual(len(np.unique(o.time_ns)),8)
        self.assertTrue(np.all(np.diff(o.time_ns)>0));self.assertEqual(o.eligible_rank_zero_based.iloc[0],0)
        self.assertEqual(o.eligible_rank_zero_based.iloc[-1],len(e)-1)

    def test_subnanosecond_float_rounding_is_not_introduced(self):
        g,f=fixture();o=select_onsets(eligible_onsets(g,f,CFG,205.),8)
        # Large epoch plus 17 ns is not representable as float64 nanoseconds.
        for row in o.to_dict('records'):
            self.assertEqual(int(row['time_ns']),int(g['time_ns'][int(row['gnss_index'])]))
            self.assertEqual(int(row['time_ns'])%NS,17)

    def test_positions_do_not_select_onsets(self):
        g,f=fixture();a=select_onsets(eligible_onsets(g,f,CFG,205.),8)
        g['position_EN_m']+=np.array([1e9,-1e9]);g['position_scale_m']*=1000
        b=select_onsets(eligible_onsets(g,f,CFG,205.),8)
        np.testing.assert_array_equal(a.time_ns,b.time_ns)

    def test_insufficient_support_fails_without_relaxation(self):
        g,f=fixture(320);e=eligible_onsets(g,f,CFG,205.)
        with self.assertRaises(ValueError):select_onsets(e,8)

    def test_nonconsecutive_factor_anchors_are_rejected(self):
        g,f=fixture();f['start_ns'][10]-=NS
        with self.assertRaises(ValueError):supported_blocks(g,f,2.5)


class InjectionTests(unittest.TestCase):
    def test_full_history_and_original_inputs_preserved(self):
        g,_=fixture();original=g['position_EN_m'].copy();on=int(g['time_ns'][200])
        a,d,v=inject_positions(g,on,'SMOOTH_RAMP',.05,[1,0],P)
        self.assertEqual(len(a['time_ns']),len(g['time_ns']))
        np.testing.assert_array_equal(g['position_EN_m'],original)
        np.testing.assert_array_equal(a['position_EN_m'][:201],g['position_EN_m'][:201])

    def test_only_gnss_positions_change(self):
        g,_=fixture();on=int(g['time_ns'][200])
        a,d,v=inject_positions(g,on,'SMOOTH_RATE_CHANGE',.2,[0,-1],P)
        for k in RTK_FIELDS-{'position_EN_m'}:np.testing.assert_array_equal(a[k],g[k])
        np.testing.assert_allclose(a['position_EN_m']-g['position_EN_m'],d,atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(d,axis=1),v,atol=1e-12)

    def test_future_onset_cannot_change_current_inputs(self):
        g,_=fixture();a,_,_=inject_positions(g,int(g['time_ns'][400]),'SMOOTH_RAMP',.05,[1,0],P)
        b,_,_=inject_positions(g,int(g['time_ns'][500]),'LINEAR_RAMP_CONTROL',.5,[0,1],P)
        np.testing.assert_array_equal(a['position_EN_m'][:401],b['position_EN_m'][:401])

    def test_deadline_is_not_rounded_to_gnss_sample(self):
        onset=1_620_000_000_000_000_017
        t,d=deadline_ns(onset,5,'SMOOTH_RATE_CHANGE',.05,P)
        self.assertAlmostEqual(d,87.5);self.assertEqual(t,onset+87_500_000_000)

    def test_budget_requires_strictly_earlier_timestamp(self):
        onset=17;deadline,_=deadline_ns(onset,5,'LINEAR_RAMP_CONTROL',.5,P)
        t=np.array([onset,onset+NS,deadline-1,deadline],np.int64)
        np.testing.assert_array_equal((t>onset)&(t<deadline),[False,True,True,False])

    def test_runtime_contract_strips_metadata(self):
        g,_=fixture();g['attack_onset_ns']=np.array([1]);g['hdop']=np.ones(len(g['time_ns']))
        self.assertEqual(set(runtime_gnss(g)),RTK_FIELDS)

    def test_bad_metric_scale_is_rejected(self):
        g,_=fixture();g['position_scale_m'][10]=np.nan
        with self.assertRaises(ValueError):runtime_gnss(g)


if __name__=='__main__':unittest.main()
