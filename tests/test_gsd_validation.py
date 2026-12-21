"""GSD replay, guard isolation, calibration boundaries and packed traces."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.config import read_config, load_configuration
from src.detection import gsd
from src.experiments import policies
from src.experiments.gsd_controls import (run_gsd, run_direct, choose_guards,
    path_candidates, save_decisions, load_decisions, select_fit_budget_points)
from src.experiments.gsd_controls import operating_grid
from src.experiments.gsd_validation import validate_registration

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    st = np.arange(200, dtype=np.int64) * 1000000000; lt = st[::5]
    inputs = dict(time_ns=lt, z=np.full((2, len(lt)), 1.5),
                  quality=np.full((2, len(lt)), .7), available=np.ones((2, len(lt)), bool))
    bins = np.zeros(inputs['z'].shape)
    ln = np.full(inputs['z'].shape, 1.2); sn = np.full((2, len(st)), .6)
    sn[:, 18:30] = 1.5
    model = dict(long_guard=2., short_guard=3., global_guard=.6, moving_guard=.3,
                 support_cutoff=.5, accumulation=policies.PARAMS,
                 anchors=dict(long=.01, short=.1))
    return st, inputs, bins, ln, sn, model


class GSDValidationTests(unittest.TestCase):
    def test_operating_grid_retains_broad_range_and_uniform_primary_resolution(self):
        grid = operating_grid()
        self.assertEqual(len(grid), 26)
        self.assertEqual((grid[0], grid[-1]), (.125, 8.))
        self.assertTrue(set(round(.5 + .1 * k, 1) for k in range(16)).issubset(grid))

    def test_default_activity_is_gsd_followup(self):
        config = load_configuration(ROOT, ROOT / 'configs/project.yaml', stage_override='texcup_gsd_tradeoff_and_guard_mechanisms')
        self.assertEqual(config['project']['stage'], 'texcup_gsd_tradeoff_and_guard_mechanisms')
        validate_registration(read_config(ROOT / 'configs/experiments/gsd_validation.yaml'))

    def test_registration_rejects_unplanned_levels_or_training(self):
        original = read_config(ROOT / 'configs/experiments/gsd_validation.yaml')
        for key, value in [('dataset', 'URBANNAV'), ('neural_training', True),
                           ('backbone_experiment', True), ('operating_multipliers', [1., 2.])]:
            config = copy.deepcopy(original); config[key] = value
            with self.assertRaises(ValueError): validate_registration(config)

    def test_primary_gsd_matches_original_alarm_and_support(self):
        st, inputs, bins, ln, sn, model = fixture()
        inputs['available'][0, 10:15] = False; sn[1, 80:83] = np.nan
        actual = run_gsd(inputs, bins, st, ln, sn, model)
        original = gsd.run(st, inputs['time_ns'], inputs, ln * model['long_guard'],
                           sn * model['short_guard'], bins, model)
        for field in ('time_ns', 'alarm', 'available'):
            np.testing.assert_array_equal(actual[field], original[field])

    def test_direct_primary_matches_original_control(self):
        st, inputs, bins, ln, sn, model = fixture()
        cal = dict(default=dict(global_guard=.6, moving_guard=.3),
                   persistence_3=dict(support_cutoff=.5))
        original = policies.run(inputs, bins, st, ln, sn, cal, 'STANDARD')
        actual = run_direct(inputs['time_ns'], st, ln, sn)
        for field in ('time_ns', 'alarm', 'available'):
            np.testing.assert_array_equal(actual[field], original[field])

    def test_multiplier_does_not_rescale_short_corroboration(self):
        st, inputs, bins, ln, sn, model = fixture()
        a = run_gsd(inputs, bins, st, ln, sn, model, .5, diagnostic=True)
        b = run_gsd(inputs, bins, st, ln, sn, model, 2., diagnostic=True)
        np.testing.assert_allclose(a['short_persistent'], b['short_persistent'], equal_nan=True)
        np.testing.assert_array_equal(a['corroboration'], b['corroboration'])
        np.testing.assert_array_equal(a['long_guard'], b['long_guard'])

    def test_multiplier_applies_to_short_emissions_too(self):
        st, inputs, bins, ln, sn, model = fixture()
        inputs['z'][:] = -1.; sn[:] = 1.5
        a = run_gsd(inputs, bins, st, ln, sn, model, 1.)
        b = run_gsd(inputs, bins, st, ln, sn, model, 2.)
        self.assertTrue(a['alarm'].any()); self.assertFalse(b['alarm'].any())

    def test_guard_interventions_leave_persistence_unchanged(self):
        st, inputs, bins, ln, sn, model = fixture(); values = []
        for mode in ('CORROBORATED', 'ALWAYS_GLOBAL', 'CONTEXT_ONLY'):
            values.append(run_gsd(inputs, bins, st, ln, sn, model, guard_mode=mode, diagnostic=True))
        for result in values[1:]:
            np.testing.assert_allclose(result['short_persistent'], values[0]['short_persistent'], equal_nan=True)
        self.assertTrue((values[1]['long_guard'] == model['global_guard']).all())
        self.assertTrue((values[2]['long_guard'] == model['moving_guard']).all())

    def test_guard_order_is_pointwise_not_a_history_guarantee(self):
        p = np.array([[np.nan, .4, .6, 2.]])
        bins = np.array([[0., 0., 0., 1.]])
        model = dict(global_guard=.6, moving_guard=.3, support_cutoff=.5)
        global_guard, unused = choose_guards(bins, p, np.arange(4), model, 'ALWAYS_GLOBAL')
        full_guard, permit = choose_guards(bins, p, np.arange(4), model, 'CORROBORATED')
        context_guard, unused = choose_guards(bins, p, np.arange(4), model, 'CONTEXT_ONLY')
        self.assertTrue(np.all(context_guard <= full_guard)); self.assertTrue(np.all(full_guard <= global_guard))
        np.testing.assert_array_equal(permit, [[False, False, True, False]])

    def test_shared_suppression_still_clears_long_candidate(self):
        st, inputs, bins, ln, sn, model = fixture()
        inputs['z'][:] = -1.; inputs['z'][:, 5:] = 3.; sn[:] = 0.; sn[:, 18:21] = 2.
        model['global_guard'] = model['moving_guard'] = .01
        result = run_gsd(inputs, bins, st, ln, sn, model, diagnostic=True)
        self.assertTrue(result['alarm'][0, 20]); self.assertTrue(result['long_candidate'][0, 5])
        self.assertFalse(result['alarm'][0, 25])
        self.assertTrue(np.isnan(result['long_assisted_score'][0, 6:17]).all())

    def test_future_input_change_preserves_prefix(self):
        st, inputs, bins, ln, sn, model = fixture()
        a = run_gsd(inputs, bins, st, ln, sn, model)
        changed = copy.deepcopy(inputs); changed['z'][:, 21:] = 100.; sn2 = sn.copy(); sn2[:, 101:] = 20.
        b = run_gsd(changed, bins, st, ln, sn2, model)
        for key in ('alarm', 'available'):
            np.testing.assert_array_equal(a[key][:, :101], b[key][:, :101])

    def test_own_wait_boundary_and_strict_threshold(self):
        t = np.array([0, 1, 59, 60], np.int64) * 1000000000
        values = np.array([[2., 2., 2., 2.], [1., 1., 1., 1.]])
        np.testing.assert_array_equal(path_candidates(t, values, 1.),
                                      [[True, False, False, True], [False, False, False, False]])

    def test_invalid_multiplier_rejected(self):
        st, inputs, bins, ln, sn, model = fixture()
        for value in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError): run_gsd(inputs, bins, st, ln, sn, model, value)

    def test_decision_bits_roundtrip_nonbyte_length(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'bits.npz'; rng = np.random.default_rng(2)
            available = rng.random((3, 67)) > .2
            result = dict(time_ns=np.arange(67, dtype=np.int64), available=available,
                          alarm=(rng.random((3, 67)) > .7) & available)
            save_decisions(path, result, ['normal', 'a', 'b']); ids, read = load_decisions(path)
            np.testing.assert_array_equal(ids, ['normal', 'a', 'b'])
            for field in result: np.testing.assert_array_equal(read[field], result[field])

    def test_calibration_selection_uses_only_normal_grid(self):
        grid = [.5, 1., 2.]
        rows = [dict(method=m, multiplier=v, normal_alarms=n, normal_hours=1.)
                for m in ('GSD', 'DIRECT') for v, n in zip(grid, (2, 0, 0))]
        result = select_fit_budget_points(rows, grid, [0, 2])
        self.assertEqual([r['multiplier'] for r in result], [1., .5, 1., .5])
        self.assertTrue(all(r['held_results_used'] is False and r['future_false_alarm_guarantee'] is False for r in result))

    def test_calibration_grid_missing_method_rejected(self):
        rows = [dict(method='GSD', multiplier=1., normal_alarms=0, normal_hours=1.)]
        with self.assertRaises(ValueError): select_fit_budget_points(rows, [1.], [0])


if __name__ == '__main__': unittest.main()
