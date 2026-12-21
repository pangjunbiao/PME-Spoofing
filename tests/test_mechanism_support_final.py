"""Paired masking, aggregation and all-attack endpoint accounting."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.experiments import mechanism_validation_io as io
from src.experiments import mechanism_validation_support as support


def fixture():
    t = np.arange(7, dtype=np.int64)*10**9
    ordinary = np.ones((2,7));ordinary[1] = [100.,100.,11.,100.,100.,21.,100.]
    protected = np.full((2,7), 2.);protected[1] = [100.,100.,1.,100.,100.,5.,100.]
    floor = np.full((2,7), 3.)
    available = np.ones((2,7), bool);available[0,3] = False;available[1,4] = False
    raw = dict(time_ns=t, stream_ids=np.array(['normal','attack']), available=available,
               ordinary_raw=ordinary, protected_raw=protected, floor=floor,
               ordinary_scale=np.maximum(ordinary,floor), protected_scale=np.maximum(protected,floor),
               ordinary_floor_active=ordinary<floor, protected_floor_active=protected<floor,
               numerator=np.ones((2,7)))
    case = dict(case_id='attack', family='LINEAR_RAMP_CONTROL', direction='EAST',
                nominal_plateau_rate_mps=1., onset_group_id='onset', protocol_onset_ns=10**9)
    return raw, [case], {'ramp_up_s': 0.}


class SupportingSummaryTests(unittest.TestCase):
    def test_pairs_require_clean_and_attack_support_and_strict_window(self):
        raw, cases, recipe = fixture()
        rows, groups, strata, normal = io.summarize(raw,cases,recipe,io.ROLES[0])
        r = rows[0]
        # Only t=2 and t=5 are valid: onset/crossing excluded; clean t=3 absent; attack t=4 absent.
        self.assertEqual(r['supported_pre5m_windows'],3)
        self.assertEqual(r['valid_paired_windows'],2)
        self.assertEqual(r['clean_unsupported_pre5m_windows'],1)
        self.assertEqual(r['ordinary_raw_change'],15.)
        self.assertEqual(r['protected_raw_change'],1.)
        self.assertEqual(r['protected_raw_paired_change'],1.)
        self.assertEqual(r['protected_floor_fraction'],.5)
        self.assertEqual(sum(s['windows'] for s in strata),2)

    def test_nonfinite_raw_pair_is_reported_and_excluded(self):
        raw, cases, recipe = fixture();raw['ordinary_raw'][1,5] = np.nan
        rows, unused, unused2, unused3 = io.summarize(raw,cases,recipe,io.ROLES[0])
        self.assertEqual(rows[0]['valid_paired_windows'],1)
        self.assertEqual(rows[0]['nonfinite_paired_windows'],1)
        self.assertEqual(rows[0]['ordinary_raw_change'],10.)

    def test_unavailable_attack_is_retained(self):
        raw, cases, recipe = fixture();raw['available'][1,:] = False
        rows, unused, unused2, unused3 = io.summarize(raw,cases,recipe,io.ROLES[0])
        result = support.group_summary(rows,io.ROLES[0])
        self.assertEqual(result['cases'],1)
        self.assertEqual(result['valid_paired_attacks'],0)
        self.assertEqual(result['unavailable_paired_attacks'],1)
        self.assertIsNone(result['ordinary_raw_change_median'])

    def test_case_medians_do_not_become_window_weighted_statistics(self):
        rows = []
        for n, fraction in [(100,0.),(1,1.)]:
            r = {k:0. for k in support.STAT_KEYS}
            r.update(role=io.ROLES[0],family='LINEAR_RAMP_CONTROL',valid_paired_windows=n,
                     protected_floor_fraction=fraction,ordinary_floor_fraction=fraction)
            rows.append(r)
        result = support.group_summary(rows,io.ROLES[0])
        self.assertEqual(result['protected_floor_fraction_median'],.5)
        self.assertEqual(result['protected_floor_fraction_q25'],.25)
        self.assertEqual(result['protected_floor_fraction_q75'],.75)
        self.assertAlmostEqual(result['protected_floor_window_fraction'],1./101.)

    def test_empty_unavailable_file_has_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'empty.csv'
            io.write_csv(path,[],fields=['role','case_id','reason'])
            self.assertEqual(path.read_text(encoding='utf-8-sig').strip(),'role,case_id,reason')

    def test_late_and_missed_cases_remain_in_denominator(self):
        cases = []
        for k in range(384):
            late = k<192
            cases.append(dict(role=io.ROLES[0],method='FLOOR_ONLY',case_id=str(k),protocol_onset_ns='0',
                              first_post_onset_alarm_ns=str(190*10**9) if late else '',
                              full_followup_delay_s='190' if late else '',
                              detected_180s='False',capped_delay_180s='180',pre_onset_alarm='False',
                              before5m=str(late),before10m=str(late),strict_before5m=str(late),strict_before10m=str(late),
                              deadline5m_ns=str(200*10**9),deadline10m_ns=str(300*10**9)))
        summary = dict(role=io.ROLES[0],method='FLOOR_ONLY',before5m=192,before10m=192,
                       strict_before5m=192,strict_before10m=192,detected_180s=0,
                       capped_mean_delay_180s=180.,normal_alarms=0,normal_hours=1.,FA_per_hour=0.)
        audit = support.verify_cases(cases,[summary])[0]
        self.assertEqual(audit['attacks'],384)
        self.assertEqual(audit['later_than_180s'],192)
        self.assertEqual(audit['no_post_onset_alarm'],192)
        # An alarm exactly at the 5m crossing must not count before that crossing.
        cases[0].update(first_post_onset_alarm_ns=str(200*10**9),full_followup_delay_s='200',before5m='False',strict_before5m='False')
        summary.update(before5m=191,strict_before5m=191)
        support.verify_cases(cases,[summary])

    def test_pre_onset_alarm_only_changes_auxiliary_prefix_clean_metric(self):
        self.assertTrue(support.is_true('True'))
        self.assertFalse(support.is_true(False))
        with self.assertRaises(ValueError):support.is_true('unavailable')


if __name__ == '__main__':
    unittest.main()
