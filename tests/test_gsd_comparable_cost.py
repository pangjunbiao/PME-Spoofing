import copy
import unittest
import numpy as np
from src.detection import gsd
from src.experiments import gsd_cost_policies as engine
from src.experiments import policies
from src.experiments.gsd_comparable_cost import select_points,ROLES


def sample():
    st=np.arange(241,dtype=np.int64)*10**9;lt=st[::5];rng=np.random.default_rng(901);shape=(3,len(lt))
    inp=dict(time_ns=lt,z=rng.normal(1.5,1.,shape),available=np.ones(shape,bool),quality=rng.uniform(.2,.9,shape))
    inp['available'][0,10:14]=False;inp['z'][0,10:14]=np.nan
    ln=np.full(shape,1.4);sn=np.full((3,len(st)),.7);sn[1,30:40]=2.;sn[2,60:70]=3.
    bins=np.zeros(shape);bins[1]=1;bins[:,4]=np.nan
    model=dict(accumulation=dict(tau_s=30.,kappa=.25,eta=.5),long_guard=1.,short_guard=1.,global_guard=.65,moving_guard=.55,support_cutoff=.4,anchors=dict(long=.01,short=.1))
    return dict(inputs=inp,bins=bins,ids=np.array(['n','a','b']),short_time=st,long_readout=ln,short_readout=sn),model


class ComparableCostTests(unittest.TestCase):
    def test_unity_corroborated_equals_actual_official_r2_engine(self):
        p,m=sample()
        old=gsd.run(p['short_time'],p['inputs']['time_ns'],p['inputs'],p['long_readout'],p['short_readout'],p['bins'],m,persistence_count=2)
        new=engine.replay(p,m,'CORROBORATED',1.)
        for key in ('alarm','available','time_ns'):np.testing.assert_array_equal(old[key],new[key])

    def test_short_candidates_and_thresholds_stay_fixed_in_ABC(self):
        p,m=sample();reference=None
        for rule in engine.RULES[:3]:
            for mult in (.125,.7,1.,8.):
                result=engine.replay(p,m,rule,mult,diagnostics=True)
                if reference is None:reference=result['short_candidate']
                np.testing.assert_array_equal(result['short_candidate'],reference)

    def test_modes_unknown_context_and_common_guard_ratio(self):
        p,m=sample();st=p['short_time'];lt=p['inputs']['time_ns']
        short=gsd.persist_count(st,p['short_readout']/m['short_guard'],2)
        a,pa=engine.guard_matrix(p['bins'],short,st,lt,m,'GLOBAL',.7)
        b,pb=engine.guard_matrix(p['bins'],short,st,lt,m,'CONTEXT_ONLY',.7)
        c,pc=engine.guard_matrix(p['bins'],short,st,lt,m,'CORROBORATED',.7)
        np.testing.assert_array_equal(a,np.full(a.shape,m['global_guard']*.7))
        self.assertFalse(pa.any());self.assertTrue(np.all(pc<=pb));self.assertFalse(pb[:,4].any());self.assertFalse(pc[:,4].any())
        np.testing.assert_array_equal(c,np.where(pc,m['moving_guard']*.7,m['global_guard']*.7))

    def test_corroboration_cannot_use_a_nonmatching_timestamp(self):
        p,m=sample();p['short_time']=p['short_time']+1
        with self.assertRaises(ValueError):engine.replay(p,m,'CORROBORATED',1.)

    def test_direct_unity_equals_existing_without_gsd_policy(self):
        p,m=sample();cal=dict(default=m,persistence_3=dict(support_cutoff=m['support_cutoff']))
        old=policies.run(p['inputs'],p['bins'],p['short_time'],p['long_readout']/m['long_guard'],p['short_readout']/m['short_guard'],cal,'STANDARD')
        new=engine.replay(p,m,'DIRECT',1.)
        for key in ('alarm','available','time_ns'):np.testing.assert_array_equal(old[key],new[key])

    def test_future_inputs_do_not_change_past_or_mutate_frozen_model(self):
        p,m=sample();unchanged=copy.deepcopy(m);a=engine.replay(p,m,'CORROBORATED',.7)
        modified=copy.deepcopy(p);modified['inputs']['z'][:,modified['inputs']['time_ns']>90e9]=100.
        modified['short_readout'][:,modified['short_time']>90e9]=100.
        b=engine.replay(modified,m,'CORROBORATED',.7)
        for key in ('alarm','available'):np.testing.assert_array_equal(a[key][:,a['time_ns']<=90e9],b[key][:,b['time_ns']<=90e9])
        self.assertEqual(m,unchanged)

    def test_stateful_replay_is_not_thresholding_default_trajectory(self):
        p,m=sample();p['inputs']['z'][:]=2.;p['inputs']['available'][:]=True;p['inputs']['quality'][:]=1.
        p['short_readout'][:]=0.;p['long_readout'][:]=1.;p['bins'][:]=1.
        base=engine.replay(p,m,'GLOBAL',1.,diagnostics=True)
        changed=engine.replay(p,m,'GLOBAL',.5,diagnostics=True)
        naive=gsd.alarm_rule(p['inputs']['time_ns'],base['long_score']/.5)['alarm']
        self.assertFalse(np.array_equal(naive,changed['long_candidate']))

    def test_selection_uses_budget_and_delay_before_other_tie_breakers(self):
        rows=[]
        for rule in engine.RULES:
            for point,m,n,det,delay in [('T0',.5,2,200,50.),('T1',1.,0,150,60.),('T2',2.,0,160,70.),('T3',4.,0,160,65.)]:
                rows.append(dict(role=ROLES[0],rule=rule,setting_id=point,multiplier=m,normal_alarms=n,
                                 before5m=det,capped_mean_delay_180s=delay,FA_per_hour=float(n)))
        budgets,selected=select_points(rows,[.5,1.,2.,4.])
        self.assertEqual(budgets,[0,2])
        self.assertTrue(all(r['setting_id']=='T3' for r in selected if r['budget_normal_alarms']==0))
        self.assertTrue(all(r['setting_id']=='T0' for r in selected if r['budget_normal_alarms']==2))
        rows[0]['role']=ROLES[1]
        with self.assertRaises(ValueError):select_points(rows,[.5,1.,2.,4.])

    def test_shared_suppression_preserved_for_all_policies(self):
        p,m=sample()
        for rule in engine.RULES:
            result=engine.replay(p,m,rule,.5)
            for i in range(3):self.assertTrue(np.all(np.diff(result['time_ns'][result['alarm'][i]])>=60e9))


if __name__=='__main__':unittest.main()
