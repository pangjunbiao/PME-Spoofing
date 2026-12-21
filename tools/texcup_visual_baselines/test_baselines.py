import unittest
import numpy as np
from baselines import (_alignment, velocity_innovations, fit_whitener, whiten,
                       fit_cusum_guard, cusum_trace, ptc_trace, fit_ptc)


def fixture(n=100):
    t = np.arange(n, dtype=np.int64) * 1_000_000_000
    p = np.column_stack((np.arange(n) * .8, 3. * np.sin(np.arange(n) / 7.)))
    a = .4
    q = np.array([[np.cos(a), 0., np.sin(a)], [0., 1., 0.]])
    v = p @ q + np.array([2., -3., 1.])
    g = dict(time_ns=t, position_EN_m=p, usable=np.ones(n, bool), position_scale_m=np.full(n, .02))
    velocity = np.full((n, 3), np.nan); velocity[1:] = np.diff(v, axis=0)
    camera = dict(time_ns=t, available_ns=t + 200_000_000, position=v,
                  supported=np.ones(n, bool), interval_supported=np.r_[False, np.ones(n-1, bool)],
                  segment=np.zeros(n, int), velocity=velocity)
    camera['supported'][-1] = False
    camera['available_ns'][-1] = t[-1]
    return g, camera


class BaselineChecks(unittest.TestCase):
    def test_metric_alignment_without_synthetic_altitude(self):
        g, v = fixture()
        q, gm, vm = _alignment(g['position_EN_m'][None, :30], v['position'][None, :30])
        np.testing.assert_allclose(q @ np.swapaxes(q, 1, 2), np.eye(2)[None], atol=1e-12)
        predicted = (v['position'] - vm[0]) @ q[0].T + gm[0]
        np.testing.assert_allclose(predicted, g['position_EN_m'], atol=1e-11)

    def test_velocity_rotation_excludes_current_gnss(self):
        g, v = fixture(); normal = velocity_innovations(g, v, g['position_EN_m'], 5)
        altered = g['position_EN_m'].copy(); altered[40:] += np.array([.2, -.1])
        changed = velocity_innovations(g, v, altered, 5)
        np.testing.assert_allclose(changed['residual'][:, :40], normal['residual'][:, :40],
                                   atol=0, rtol=0, equal_nan=True)
        np.testing.assert_allclose(changed['residual'][0, 40] - normal['residual'][0, 40],
                                   np.array([.2, -.1]) / .03, atol=1e-9)

    def test_current_ptc_rejection_does_not_fit_current_fix(self):
        g, v = fixture(); x = g['position_EN_m'].copy(); x[40] += np.array([20., 0.])
        m = dict(alignment_rows=10, cumulative_rows=5, instant_threshold_m=.1, sum_threshold_m=.5)
        r = ptc_trace(g, v, x, m)
        self.assertTrue(r['instant_hit'][0, 40])
        self.assertFalse(r['accepted_for_alignment'][0, 40])
        self.assertGreater(r['instant_error_m'][0, 40], 19.9)
        np.testing.assert_allclose(r['previous_alignment_prediction_EN_m'][0, 41],
                                   g['position_EN_m'][41], atol=1e-9)

    def test_cumulative_branch_can_alarm_below_instant_threshold(self):
        g, v = fixture(); x = g['position_EN_m'].copy(); x[40:] += np.array([.4, 0.])
        m = dict(alignment_rows=20, cumulative_rows=3, instant_threshold_m=10., sum_threshold_m=.1)
        r = ptc_trace(g, v, x, m)
        self.assertFalse(r['instant_hit'].any())
        self.assertTrue(r['cumulative_hit'][0, 40])
        self.assertTrue(r['alarm'][0, 40])
        self.assertEqual(r['time_ns'][40], 40_200_000_000)

    def test_ptc_future_inputs_do_not_change_past_and_reports_are_suppressed(self):
        g, v = fixture(180); x = g['position_EN_m'].copy(); x[40:] += np.array([10., 0.])
        m = dict(alignment_rows=10, cumulative_rows=5, instant_threshold_m=.1, sum_threshold_m=.5)
        a = ptc_trace(g, v, x, m); x[100:] += np.array([80., -40.])
        b = ptc_trace(g, v, x, m)
        for key in ['alarm','available','accepted_for_alignment','instant_error_m','cumulative_error_m']:
            np.testing.assert_allclose(a[key][:, :100], b[key][:, :100], rtol=0, atol=0, equal_nan=True)
        events = a['time_ns'][a['alarm'][0]]
        self.assertTrue(np.all(np.diff(events) >= 60_000_000_000))

    def test_gaps_do_not_fill_windows_and_new_segments_reinitialize(self):
        g, v = fixture(); v['supported'][30:35] = False; v['segment'][60:] = 1
        m = dict(alignment_rows=10, cumulative_rows=5, instant_threshold_m=1., sum_threshold_m=5.)
        r = ptc_trace(g, v, g['position_EN_m'], m)
        self.assertFalse(r['available'][0, 30:35].any())
        self.assertTrue(np.isnan(r['cumulative_error_m'][0, 35:39]).all())
        self.assertFalse(r['available'][0, 60:70].any())
        self.assertTrue(r['available'][0, 70])
        rep = velocity_innovations(g, v, g['position_EN_m'], 5)
        self.assertFalse(rep['available'][0, 60:66].any())

    def test_normal_calibration_and_cusum_receipt_timing(self):
        g, v = fixture(); rng = np.random.default_rng(517)
        noisy = g['position_EN_m'] + rng.normal(0, .02, (100, 2))
        rep = velocity_innovations(g, v, noisy, 5)
        norm = fit_whitener(rep['residual'][0], rep['available'][0])
        guard = fit_cusum_guard(whiten(rep, norm), 1., 3)
        m = dict(horizon=5, mean_shift=1., confirmation=3, normalization=norm, guard=guard)
        trace = cusum_trace(g, v, noisy, m)
        self.assertFalse(trace['alarm'].any())
        np.testing.assert_array_equal(trace['time_ns'], v['available_ns'])
        gn = dict(g, position_EN_m=noisy)
        pm = fit_ptc(gn, v, 10, 5)
        self.assertFalse(ptc_trace(gn, v, noisy, pm)['raw_candidate'].any())


if __name__ == '__main__':
    unittest.main()
