"""Check metrics, complete paired populations, cluster intervals and record safety."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.experiments import reliability_statistics as s
from src.experiments import reliability_io as io

def fixture(delay=20.,pre=False):
    c=dict(case_id='c',role='DEVELOPMENT_VALIDATION',role_id='r',onset_group_id='g',family='LINEAR_RAMP_CONTROL',
           direction='EAST',nominal_plateau_rate_mps=.05,protocol_onset_ns='10000000000')
    first=None if delay is None else 10_000_000_000+int(delay*1e9)
    r=dict(c,first_post_onset_alarm_ns='' if first is None else str(first),full_followup_delay_s='' if delay is None else str(delay),
           pre_onset_alarm=str(pre),detected_180s=str(delay is not None and delay<=180.),capped_delay_180s=str(min(delay,180.) if delay is not None else 180.))
    dd={('c',5):110_000_000_000,('c',10):210_000_000_000}
    for b in (5,10):
        good=first is not None and first<dd['c',b]
        r.update({'deadline%dm_ns'%b:str(dd['c',b]),'before%dm'%b:str(good),'strict_before%dm'%b:str(good and not pre)})
    return c,r,dd

def grid():
    rows=[]
    for g in range(8):
        for k in range(48):
            rows.append(dict(case_id='g%dk%02d'%(g,k),role='DEVELOPMENT_VALIDATION',onset_group_id=str(g),
                before5m=g==0,before10m=g<2,detected_180s=g<4,capped_delay_180s=20. if g<4 else 180.,
                strict_before5m=g==0,strict_before10m=g<2,pre_onset_alarm=False))
    return rows

class ReliabilityChecks(unittest.TestCase):
    def test_complete_followup_is_separate_from_180_seconds(self):
        c,r,d=fixture(190.);r=s.clean_case(r,{'c':c},d)
        self.assertTrue(r['before10m']);self.assertFalse(r['detected_180s']);self.assertEqual(r['capped_delay_180s'],180.)
    def test_alarm_on_displacement_deadline_is_not_timely(self):
        c,r,d=fixture(100.);r=s.clean_case(r,{'c':c},d)
        self.assertFalse(r['before5m']);self.assertTrue(r['before10m'])
    def test_miss_remains_in_denominator(self):
        c,r,d=fixture(None);r=s.clean_case(r,{'c':c},d);v=s.summary([r],0,1.)
        self.assertEqual(v['cases'],1);self.assertEqual(v['mean_delay_s'],180.)
    def test_pre_onset_alarm_changes_strict_count_only(self):
        c,r,d=fixture(20.,True);r=s.clean_case(r,{'c':c},d)
        self.assertTrue(r['before5m']);self.assertFalse(r['strict_before5m'])
    def test_changed_deadline_rejected(self):
        c,r,d=fixture();r['deadline5m_ns']='100000000000'
        with self.assertRaises(ValueError):s.clean_case(r,{'c':c},d)
    def test_changed_case_role_rejected(self):
        c,r,d=fixture();r['role']='INSPECTED_CROSS_DAY_CHECK'
        with self.assertRaises(ValueError):s.clean_case(r,{'c':c},d)
    def test_complete_onset_groups_are_required(self):
        with self.assertRaises(ValueError):s.group_values(grid()[:-1])
    def test_duplicate_case_rejected(self):
        a=grid();a[-1]=a[0]
        with self.assertRaises(ValueError):s.group_values(a)
    def test_cluster_draws_keep_48_variants_together(self):
        _,v=s.group_values(grid());draws=np.tile(np.arange(8),(20,1));point,lo,hi=s.bootstrap(v,draws)
        self.assertEqual(point[0],48.);self.assertEqual(point[2],192.);self.assertEqual(point[3],100.)
        self.assertTrue(np.array_equal(point,lo));self.assertTrue(np.array_equal(lo,hi))
        all_first=np.zeros((20,8),int);point,lo,hi=s.bootstrap(v,all_first)
        self.assertEqual(lo[0],384.);self.assertEqual(hi[0],384.)
    def test_paired_identical_models_have_zero_intervals(self):
        a=grid();_,v=s.paired_values(a,list(reversed(a)));draws=np.random.RandomState(17).randint(0,8,(500,8))
        for r in s.bootstrap(v,draws):self.assertTrue(np.all(r==0))
    def test_paired_case_mismatch_rejected(self):
        a=grid();b=[dict(x) for x in a];b[-1]['case_id']='other'
        with self.assertRaises(ValueError):s.paired_values(a,b)
    def test_resampling_reproducible_with_fixed_seed(self):
        _,v=s.group_values(grid())
        a=np.random.RandomState(19).randint(0,8,(1000,8));b=np.random.RandomState(19).randint(0,8,(1000,8))
        for x,y in zip(s.bootstrap(v,a),s.bootstrap(v,b)):self.assertTrue(np.array_equal(x,y))
    def test_packed_decisions_keep_partial_bytes_in_order(self):
        alarm=np.zeros((2,13),bool);alarm[1,[0,12]]=True
        a=dict(shape=np.array([2,13]),time_ns=np.arange(13),stream_ids=np.array(['n','a']),
               alarm_bits=np.packbits(alarm,axis=1,bitorder='little'),available_bits=np.packbits(np.ones_like(alarm),axis=1,bitorder='little'))
        self.assertTrue(np.array_equal(io.unpack(a)['alarm'],alarm))
    def test_atomic_json_retries_a_temporary_windows_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'record.json';original=io.os.replace;count=[0]
            def temporary(a,b):
                count[0]+=1
                if count[0]==1:raise PermissionError('temporary scanner lock')
                return original(a,b)
            with patch.object(io.os,'replace',side_effect=temporary):io.write_json(p,dict(passed=True))
            self.assertEqual(count[0],2);self.assertIn('true',p.read_text());self.assertEqual(len(list(Path(folder).glob('*.tmp'))),0)
    def test_unique_normal_exposure_is_not_attack_multiplied(self):
        v=s.summary(grid(),2,1.25)
        self.assertAlmostEqual(v['FA_per_hour'],1.6);self.assertEqual(v['cases'],384)

if __name__=='__main__':unittest.main()
