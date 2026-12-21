from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'runtime'),str(HERE/'runtime/proposed')]
import unittest
import numpy as np
import torch
from paired import training_cases,paired_examples
from build_attacks import eligible_onsets,select_onsets


class Checks(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(800,dtype=np.int64)*1_000_000_000
        self.g=dict(time_ns=self.t,position_EN_m=np.zeros((800,2)),usable=np.ones(800,bool),
                    position_scale_m=np.ones(800),receiver_mode=np.ones(800,int))
        self.f=dict(time_ns=self.t,start_ns=np.r_[0,self.t[:-1]],valid=np.r_[False,np.ones(799,bool)],segment_id=np.zeros(800,int))

    def test_training_coverage_expands_without_changing_recipe_count(self):
        b=dict(fit_start_ns=10_000_000_000,fit_end_ns=350_000_000_000)
        cases,pos,onsets=training_cases(self.g,self.f,b,HERE/'runtime/texcup_source_recipe.json')
        self.assertEqual(len(cases),384);self.assertEqual(pos.shape,(385,800,2))
        self.assertGreater((onsets.time_ns.max()-onsets.time_ns.min())/1e9,150.)
        self.assertTrue((onsets.time_ns<=b['fit_end_ns']-30_000_000_000).all())

    def test_positions_before_onset_are_unchanged(self):
        cases,pos,_=training_cases(self.g,self.f,dict(fit_start_ns=10_000_000_000,fit_end_ns=775_000_000_000),HERE/'runtime/texcup_source_recipe.json')
        for i,c in enumerate(cases,1):np.testing.assert_array_equal(pos[i,self.t<=c['protocol_onset_ns']],pos[0,self.t<=c['protocol_onset_ns']])

    def test_matched_clean_histories_and_censoring(self):
        t=np.arange(80,dtype=np.int64)*1_000_000_000;h=np.zeros((3,80,2,2),np.float32)
        for i in range(80):h[:,i]=i
        h[1]+=1;h[2]+=2
        cases=[dict(protocol_onset_ns=20_000_000_000,deadline5m_ns=50_000_000_000),
               dict(protocol_onset_ns=65_000_000_000,deadline5m_ns=200_000_000_000)]
        data,meta=paired_examples(h,np.ones((3,80),bool),t,cases,dict(fit_start_ns=0,fit_end_ns=70_000_000_000))
        indices=data['positive_time_ns']//1_000_000_000
        np.testing.assert_array_equal(data['matched_clean_x'],h[0,indices])
        self.assertTrue((data['positive_time_ns']<70_000_000_000).all())
        for case in (1,2):self.assertAlmostEqual(data['positive_p'][data['case_index']==case].sum(),.5)
        self.assertTrue(meta['right_censoring']);self.assertFalse(meta['clean_pair_used_at_runtime'])

    def test_ranking_penalizes_reversed_pair_order(self):
        loss=torch.nn.functional.softplus
        self.assertLess(float(loss(torch.tensor(-2.))),float(loss(torch.tensor(2.))))
        a=torch.tensor(0.,requires_grad=True);c=torch.tensor(0.,requires_grad=True)
        loss(-(a-c)).backward();self.assertLess(float(a.grad),0.);self.assertGreater(float(c.grad),0.)


if __name__=='__main__':unittest.main()
