"""Failure-mode and information-boundary tests for the comparison repair."""
import unittest
import numpy as np
from tests.test_published_texcup import fixture, settings, model, histogram
from src.published_texcup import pads, mm_vidc, forest


class RepairTests(unittest.TestCase):
    def test_current_observed_imu_interval_removes_acceleration_lag(self):
        g, ph = fixture(100)
        a = np.full(100, .2); a[25:45] = .7; a[45:65] = -.3
        p = np.zeros(100); v = 2.
        for k in range(1, 100):
            p[k] = p[k-1]+v+.5*a[k]
            v += a[k]
        g['position_EN_m'] = np.c_[p, np.zeros(100)]
        ph['acceleration_local_mps2'] = np.c_[a, np.zeros(100)]
        r, _ = pads.run(g, ph, dict(settings(), screening_feedback=False))
        np.testing.assert_allclose(r['innovation'][3:], 0., atol=1e-10)

    def test_rejected_anchor_expires_without_silent_reacceptance(self):
        g, ph = fixture(100)
        r, _ = pads.run(g, ph, settings(), model(1.), histogram())
        first = np.flatnonzero(r['candidate'])[0]
        expired = np.flatnonzero(r['anchor_expired'])
        self.assertGreater(len(expired), 40)
        self.assertTrue(np.all(r['last_accepted_index'][first:] == first-1))
        self.assertFalse(r['available'][expired].any())
        self.assertFalse(r['alarm'][expired].any())
        self.assertTrue(np.isnan(r['score'][expired]).all())

    def test_rolling_monitor_does_not_claim_screening(self):
        g, ph = fixture(100)
        s = dict(settings(), screening_feedback=False)
        r, _ = pads.run(g, ph, s, model(1.), histogram())
        self.assertGreater(r['candidate'].sum(), 50)
        self.assertFalse(r['anchor_expired'].any())
        np.testing.assert_array_equal(r['last_accepted_index'][1:], np.arange(1, 100))

    def test_real_support_segment_restart_clears_expired_anchor(self):
        g, ph = fixture(100); ph['available'][60] = False
        r, _ = pads.run(g, ph, settings(), model(1.), histogram())
        self.assertTrue(r['anchor_expired'][59])
        self.assertEqual(r['last_accepted_index'][61], 61)
        self.assertFalse(r['anchor_expired'][61])

    def test_rolling_monitor_exact_prefix_resume(self):
        g, ph = fixture(100); s = dict(settings(), screening_feedback=False)
        n, states = pads.run(g, ph, s, model(1.), histogram(), checkpoint_indices=(40,))
        p = g['position_EN_m'].copy(); p[40:, 1] += np.arange(60)*.1
        full, _ = pads.run(dict(g, position_EN_m=p), ph, s, model(1.), histogram())
        resumed, _ = pads.run(dict(g, position_EN_m=p), ph, s, model(1.), histogram(),
            start=40, initial_state=states[40], prefix=n)
        for key in ('score', 'available', 'alarm', 'anchor_expired', 'last_accepted_index'):
            np.testing.assert_allclose(full[key], resumed[key], equal_nan=True, atol=0)

    def test_linear_position_drift_has_no_late_increment_signal(self):
        g, ph = fixture(110); t = (g['time_ns']-g['time_ns'][0])/1e9
        g['position_EN_m'] = np.c_[2*t, np.zeros(len(t))]
        ph['acceleration_local_mps2'][:] = 0.; ph['body_acceleration_mps2'][:] = 0.
        p = g['position_EN_m'].copy(); p[:, 0] += .2*np.maximum(t-25., 0.)
        a = mm_vidc.windows(g, ph, g['position_EN_m'][None])
        b = mm_vidc.windows(g, ph, p[None])
        self.assertGreater(np.nanmax(np.abs(b-a)), .1)
        np.testing.assert_allclose(a[:, 45:], b[:, 45:], atol=1e-10)

    @staticmethod
    def rep(n=100, b=3):
        rng = np.random.RandomState(107)
        return dict(time_ns=np.arange(n, dtype=np.int64)*1_000_000_000,
            features=rng.normal(size=(b, n, 4)).astype(np.float32),
            history_supported=np.ones((b, n), bool), available=np.ones((b, n), bool))

    def test_temporal_features_match_trailing_values(self):
        r = self.rep(); x, available = forest.features(r, 13)
        self.assertFalse(available[:, :12].any()); self.assertTrue(available[:, 12:].all())
        np.testing.assert_allclose(x[:, 45, :4], r['features'][:, 45], atol=1e-6)
        np.testing.assert_allclose(x[:, 45, 4:8], r['features'][:, 33:46].mean(1), atol=1e-6)
        np.testing.assert_allclose(x[:, 45, 8:], r['features'][:, 33:46].std(1), atol=1e-6)

    def test_forest_features_ignore_future_values(self):
        r = self.rep(); x, ok = forest.features(r)
        r['features'][:, 75:] += 10000.
        xx, oo = forest.features(r)
        np.testing.assert_array_equal(x[:, :75], xx[:, :75])
        np.testing.assert_array_equal(ok[:, :75], oo[:, :75])

    def test_forest_feature_support_break_is_not_zero_evidence(self):
        r = self.rep(); r['history_supported'][:, 50] = False
        _, ok = forest.features(r, 13)
        self.assertFalse(ok[:, 50:63].any()); self.assertTrue(ok[:, 63:].all())

    def test_forest_feature_clock_gap_invalidates_history(self):
        r = self.rep(); r['time_ns'][50:] += 10_000_000_000
        _, ok = forest.features(r, 13)
        self.assertFalse(ok[:, 50:62].any()); self.assertTrue(ok[:, 62:].all())

    def test_training_rows_are_strictly_early_and_normals_unique(self):
        r = self.rep(n=240); cases = [dict(case_id='A', protocol_onset_ns=30_000_000_000),
            dict(case_id='B', protocol_onset_ns=40_000_000_000)]
        deadlines = {('A', 5):80_000_000_000, ('B', 5):230_000_000_000}
        s = dict(history_rows=13, maximum_positive_rows_per_case=64)
        _, y, w, ix, _ = forest.training_rows(r, cases, deadlines, s)
        self.assertEqual((y == 0).sum(), 228)
        self.assertEqual(len(np.unique(ix[y == 0], axis=0)), 228)
        for i, end in [(1, 80_000_000_000), (2, 220_000_000_000)]:
            t = r['time_ns'][ix[(y == 1) & (ix[:, 0] == i), 1]]
            self.assertTrue(np.all(t > cases[i-1]['protocol_onset_ns']))
            self.assertTrue(np.all(t < end)); self.assertLessEqual(len(t), 64)
        self.assertAlmostEqual(w[y == 0].sum(), .5)
        self.assertAlmostEqual(w[y == 1].sum(), .5)
        self.assertAlmostEqual(w[ix[:, 0] == 1].sum(), .25)
        self.assertAlmostEqual(w[ix[:, 0] == 2].sum(), .25)

    def test_exported_forest_matches_sklearn(self):
        r = self.rep(n=240)
        r['features'][1:, 50:, 0] += 3.
        c = [dict(case_id='A', protocol_onset_ns=50_000_000_000), dict(case_id='B', protocol_onset_ns=50_000_000_000)]
        d = {('A', 5):220_000_000_000, ('B', 5):220_000_000_000}
        s = dict(history_rows=13, maximum_positive_rows_per_case=64, trees=12,
            maximum_depth=5, minimum_leaf_rows=4, seed=17029, jobs=1, prediction_batch_rows=300)
        estimator, a, rec, _ = forest.fit(r, c, d, s)
        x, ok = forest.features(r, 13)
        np.testing.assert_allclose(forest.array_predict(a, x[ok]), estimator.predict_proba(x[ok])[:, 1], atol=1e-14)
        self.assertAlmostEqual(rec['normal_mass'], .5); self.assertAlmostEqual(rec['attack_mass'], .5)
        scores = forest.predict(r, estimator, s)
        self.assertTrue(np.isnan(scores[~ok]).all())
        np.testing.assert_allclose(scores[ok], estimator.predict_proba(x[ok])[:, 1], atol=1e-14)

    def test_guarded_detector_keeps_failed_geometry_visible(self):
        g, ph = fixture(100); g['position_EN_m'][:] = 0.
        ph['acceleration_local_mps2'][:] = 0.
        r, _ = pads.run(g, ph, settings(), model(1.), histogram())
        self.assertFalse(r['available'].any()); self.assertFalse(r['alarm'].any())


if __name__ == '__main__':
    unittest.main()
