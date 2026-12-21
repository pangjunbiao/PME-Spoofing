"""Boundary/state checks that can expose causal and alarm-policy defects."""
import unittest
import numpy as np
from src.detection.gsd import QBAState,persist_three,relay

class AlarmStateTests(unittest.TestCase):
    def test_quality_bounds(self):
        p=dict(tau_s=30.,kappa=.25,eta=.5)
        state=QBAState(3,p);s,a,ready=state.update(0.,np.ones(3)*3,np.ones(3,bool),np.array([0.,.4,1.]))
        self.assertTrue(np.all(s>=.5*state.A));self.assertTrue(np.all(s<=state.A));self.assertFalse(a.any())
    def test_missing_does_not_add(self):
        state=QBAState(1,dict(tau_s=30.,kappa=.25,eta=.5));state.update(0.,np.array([3.]),np.array([True]),np.array([1.]))
        before=state.A.copy();s,_,_=state.update(5.,np.array([100.]),np.array([False]),np.array([1.]))
        self.assertTrue(np.isnan(s).all());self.assertLess(float(state.A[0]),float(before[0]))
    def test_support_gap_clears(self):
        state=QBAState(1,dict(tau_s=30.,kappa=.25,eta=.5));state.update(0.,np.array([3.]),np.array([True]),np.array([1.]))
        state.update(16.,np.array([0.]),np.array([True]),np.array([1.]));self.assertEqual(float(state.A[0]),0.)
    def test_short_persistence_requires_three_finite_contiguous(self):
        t=np.array([0,1,2,4,5,6],dtype=np.int64)*1000000000
        s=np.array([[2.,2.,2.,2.,2.,np.nan]])
        p=persist_three(t,s);self.assertEqual(p[0,2],2.);self.assertTrue(np.isnan(p[0,[0,1,3,4,5]]).all())
    def test_relay_suppression_and_exact_boundary(self):
        t=np.array([0,1000000000,60000000000,61000000000],np.int64)
        et=np.array([[2.,2.,2.,2.]]);lt=t;la=np.array([[False,True,False,False]])
        _,r=relay(t,et,lt,np.zeros_like(et),la)
        np.testing.assert_array_equal(r['alarm'],[[True,False,True,False]])
    def test_guard_addition_is_only_pointwise(self):
        D=np.array([.4,.6,.8,1.]);H=1.;Hm=.5;cor=np.array([True,True,False,True])
        new=D>np.where(cor,Hm,H);old=D>H
        np.testing.assert_array_equal(new&~old,cor&(D>Hm)&(D<=H))
