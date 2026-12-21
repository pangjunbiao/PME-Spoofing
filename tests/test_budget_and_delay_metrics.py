import unittest
import numpy as np
from src.evaluation.metrics import case_metrics,auroc

class BudgetTests(unittest.TestCase):
    def make(self,t,alarms):
        c=dict(case_id='a',role_id='r',role='r',onset_group_id='o',family='SMOOTH_RAMP',nominal_plateau_rate_mps='.05',direction='EAST',protocol_onset_ns='0')
        return case_metrics(np.array(t,np.int64)*1000000000,np.array(alarms,bool),np.ones(len(t),bool),c,{('a',5):100000000000,('a',10):205000000000})
    def test_deadline_equality_is_late(self):
        r=self.make([0,100,205],[False,True,False]);self.assertFalse(r['before5m']);self.assertTrue(r['before10m'])
    def test_10m_can_be_after_180s(self):
        r=self.make([0,180,200,205],[False,False,True,False]);self.assertTrue(r['before10m']);self.assertFalse(r['detected_180s']);self.assertEqual(r['capped_delay_180s'],180.)
    def test_missed_cases_remain_in_delay(self):
        r=self.make([0,50,100],[False,False,False]);self.assertEqual(r['capped_delay_180s'],180.);self.assertFalse(r['before5m'])
    def test_preonset_alarm_distinguished(self):
        r=self.make([0,50,100],[True,True,False]);self.assertTrue(r['before5m']);self.assertFalse(r['strict_before5m'])
    def test_tied_auc(self):self.assertEqual(auroc([1.,1.],[1.,1.]),.5)
