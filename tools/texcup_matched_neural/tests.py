"""Focused checks for label eligibility, weighting and continuous evaluation."""
import importlib.util
import io
import unittest
import numpy as np
from .reference import networks, statistics
from .reference.metrics import case_metrics, summarize
from .selection import guard_candidates, architecture_key


def fixture():
    t = np.arange(250, dtype=np.int64) * 1_000_000_000
    rep = dict(time_ns=t, features=np.ones((3, 250, 56), np.float32),
               available=np.ones((3, 250), bool),
               history_supported=np.ones((3, 250), bool))
    cases = [dict(case_id='case' + str(i), role_id='fixture', role='TEST',
                  onset_group_id='onset' + str(i), family='SMOOTH_RAMP',
                  nominal_plateau_rate_mps=0.1, direction='EAST',
                  protocol_onset_ns=30_000_000_000,
                  deadline5m_ns=stop * 1_000_000_000)
             for i, stop in enumerate((50, 100))]
    return rep, cases


class MatchingTests(unittest.TestCase):
    def test_strict_early_boundaries(self):
        rep, cases = fixture()
        ix, y, w, _, pop = networks.training_examples(rep, cases, 13, 8, 'early5m')
        for i, c in enumerate(cases, 1):
            times = rep['time_ns'][ix[(y == 1) & (ix[:, 0] == i), 1]]
            self.assertTrue(np.all(times > c['protocol_onset_ns']))
            self.assertTrue(np.all(times < c['deadline5m_ns']))
        self.assertEqual(pop['early_positive_rows'], 19 + 69)

    def test_equal_class_and_case_masses(self):
        rep, cases = fixture()
        ix, y, w, _, _ = networks.training_examples(rep, cases, 13, 8, 'early5m')
        self.assertAlmostEqual(float(w[y == 0].sum()), float(w[y == 1].sum()), places=4)
        self.assertAlmostEqual(float(w[ix[:, 0] == 1].sum()),
                               float(w[ix[:, 0] == 2].sum()), places=4)

    def test_normal_rows_are_unique_original_stream(self):
        rep, cases = fixture()
        ix, y, _, _, _ = networks.training_examples(rep, cases, 13, 8, 'early5m')
        normal = ix[y == 0]
        self.assertTrue(np.all(normal[:, 0] == 0))
        self.assertEqual(len(normal), len(set(map(tuple, normal.tolist()))))

    def test_late_positives_excluded_not_relabelled(self):
        rep, cases = fixture()
        ix, y, _, _, _ = networks.training_examples(rep, cases, 13, 8, 'early5m')
        self.assertNotIn((1, 80), set(map(tuple, ix.tolist())))
        self.assertTrue(np.all(ix[y == 0, 0] == 0))

    def test_180_second_cap_even_if_5m_later(self):
        rep, cases = fixture()
        cases[0]['deadline5m_ns'] = 240_000_000_000
        ix, y, _, _, _ = networks.training_examples(rep, cases, 13, 8, 'early5m')
        self.assertEqual(int(ix[(y == 1) & (ix[:, 0] == 1), 1].max()), 209)

    def test_original_label_policy_has_later_examples(self):
        rep, cases = fixture()
        early = networks.training_examples(rep, cases, 13, 8, 'early5m')
        late = networks.training_examples(rep, cases, 13, 8, '180s')
        self.assertGreater(late[-1]['early_positive_rows'], early[-1]['early_positive_rows'])

    def test_unavailable_attack_retained_as_training_unavailable(self):
        rep, cases = fixture()
        rep['available'][1] = False
        population = networks.training_examples(rep, cases, 13, 8, 'early5m')[-1]
        self.assertEqual(population['total_cases'], 2)
        self.assertEqual(population['eligible_attack_cases'], 1)

    def test_scaler_excludes_late_attack_features(self):
        rep, cases = fixture()
        first = networks.fit_scaler(rep, cases, 8, 'early5m')
        rep['features'][1, 50:] = 9999
        rep['features'][2, 100:] = -9999
        second = networks.fit_scaler(rep, cases, 8, 'early5m')
        self.assertEqual(first, second)

    def test_history_does_not_bridge_large_gap(self):
        rep, _ = fixture()
        rep['time_ns'][20:] += 3_000_000_000
        starts, good = networks.history_bounds(rep, 13, 8)
        self.assertEqual(starts[20], 20)
        self.assertFalse(good[0, 20])
        self.assertTrue(good[0, 27])

    def test_shared_suppression_uses_preonset_history(self):
        t = np.arange(120, dtype=np.int64) * 1_000_000_000
        score = np.zeros((1, 120))
        score[0, [20, 40, 80]] = 2
        emitted = statistics.trace(t, score, 1.)['alarm'][0]
        self.assertEqual(np.flatnonzero(emitted).tolist(), [20, 80])

    def test_first_alarm_strictly_after_onset_and_before_budget(self):
        rep, cases = fixture()
        alarm = np.zeros(250, bool)
        alarm[[30, 50, 150]] = True
        c = cases[0]
        deadlines = {(c['case_id'], 5): 50_000_000_000,
                     (c['case_id'], 10): 90_000_000_000}
        row = case_metrics(rep['time_ns'], alarm, rep['available'][0], c, deadlines)
        self.assertEqual(row['full_followup_delay_s'], 20.)
        self.assertFalse(row['before5m'])
        self.assertTrue(row['before10m'])

    def test_unavailable_missed_case_stays_in_detection_denominator(self):
        rep, cases = fixture()
        rows = []
        for c in cases:
            d = {(c['case_id'], 5): 60_000_000_000, (c['case_id'], 10): 90_000_000_000}
            rows.append(case_metrics(rep['time_ns'], np.zeros(250, bool),
                                     np.zeros(250, bool), c, d))
        m = next(r for r in summarize(rows, {'TEST': 0}, {'TEST': 1.}) if r['cohort'] == 'ALL')
        self.assertEqual(m['cases'], 2)
        self.assertEqual(m['capped_mean_delay_180s'], 180.)

    def test_normal_guard_envelope_has_zero_observed_events(self):
        t = np.arange(200, dtype=np.int64) * 1_000_000_000
        normal = np.linspace(0, 2, 200)
        candidates = guard_candidates(t, normal, t, normal + 1,
                                      dict(normal_quantiles=[0.9, 1.0], development_normal_budget_per_hour=5.))
        envelope = next(r for r in candidates if r['rule'] == 'NORMAL_ENVELOPE')
        self.assertEqual(envelope['FIT_normal_alarms'], 0)
        self.assertEqual(envelope['validation_normal_alarms'], 0)

    def test_architecture_selection_does_not_compare_raw_guard_magnitude(self):
        checkpoint = dict(validation_loss=0.2, parameters=100, epoch=5)
        self.assertEqual(architecture_key((-10, -20, -30, 40., 0, -1.), checkpoint),
                         architecture_key((-10, -20, -30, 40., 0, -100.), checkpoint))


NEURAL_AVAILABLE = (importlib.util.find_spec('torch') is not None and
                    importlib.util.find_spec('ncps') is not None)


@unittest.skipUnless(NEURAL_AVAILABLE, 'Original PyTorch/ncps environment not present')
class NeuralForwardTests(unittest.TestCase):
    def test_actual_mlp_and_cfc_batched_elapsed_forward(self):
        import torch
        for kind in ('MLP', 'CFC'):
            with self.subTest(kind=kind):
                torch.manual_seed(17)
                model = networks.make_model(kind, 56, 16, history=13).eval()
                output = model(torch.zeros(3, 13, 56), torch.ones(3, 13))
                self.assertEqual(tuple(output.shape), (3,))
                self.assertTrue(torch.isfinite(output).all().item())


def run_tests():
    suite = unittest.TestSuite([
        unittest.defaultTestLoader.loadTestsFromTestCase(MatchingTests),
        unittest.defaultTestLoader.loadTestsFromTestCase(NeuralForwardTests)])
    stream = io.StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    return dict(passed=result.wasSuccessful(), tests_run=result.testsRun,
                failures=len(result.failures), errors=len(result.errors),
                skipped=len(result.skipped), neural_forward_tests_skipped=not NEURAL_AVAILABLE,
                log=stream.getvalue(), full_data_training_tested=False)
