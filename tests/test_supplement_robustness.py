"""Stress/injection/metric boundaries; no labels enter the monitoring function."""
import ast
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.experiments import robustness_protocol as p
from src.experiments import supplement_robustness as run


def gnss(n=1001):
    return dict(time_ns=np.arange(n, dtype=np.int64) * 10**9, position_EN_m=np.zeros((n, 2)),
                usable=np.ones(n, bool), position_scale_m=np.ones(n), receiver_mode=np.ones(n, np.int8))


RECIPE = dict(ramp_up_s=10., rate_change_start_s=60., rate_change_transition_s=20., rate_change_multiplier=2.,
              directions_EN={'EAST': [1., 0.], 'WEST': [-1., 0.], 'NORTH': [0., 1.], 'SOUTH': [0., -1.]})


class RobustnessChecks(unittest.TestCase):
    def test_nominal_stress_does_not_change_native_data(self):
        g = gnss(11)
        t = np.arange(-100, 1101, dtype=np.int64) * 10_000_000
        imu = dict(time_ns=t, force_mps2=np.ones((len(t), 3)), gyro_radps=np.zeros((len(t), 3)), row_flags=np.zeros(len(t), np.uint8))
        changed, _ = p.stress(imu, g, p.CONDITIONS[0], .02)
        for k in imu:
            self.assertTrue(np.array_equal(changed[k], imu[k]))

    def test_bias_endpoint_and_startup_preservation(self):
        g = gnss(11)
        t = np.arange(-100, 1101, dtype=np.int64) * 10_000_000
        imu = dict(time_ns=t, force_mps2=np.zeros((len(t), 3)), gyro_radps=np.zeros((len(t), 3)), row_flags=np.zeros(len(t), np.uint8))
        changed, spec = p.stress(imu, g, p.CONDITIONS[2], .02)
        self.assertAlmostEqual(float(np.linalg.norm(changed['force_mps2'][t == g['time_ns'][-1]][0])), .02)
        self.assertTrue(np.all(changed['force_mps2'][t < 0] == 0))
        self.assertTrue(np.array_equal(changed['gyro_radps'], imu['gyro_radps']))
        self.assertEqual(len(spec['gap_intervals']), 0)

    def test_gap_flags_preserve_samples_and_clock(self):
        g = gnss(11)
        t = np.arange(1001, dtype=np.int64) * 10_000_000
        imu = dict(time_ns=t, force_mps2=np.ones((len(t), 3)), gyro_radps=np.zeros((len(t), 3)), row_flags=np.zeros(len(t), np.uint8))
        changed, spec = p.stress(imu, g, p.CONDITIONS[4], .02)
        self.assertEqual(len(spec['gap_intervals']), 3)
        self.assertEqual(int(np.count_nonzero(changed['row_flags'])), 150)
        self.assertTrue(np.array_equal(changed['time_ns'], t))
        self.assertTrue(np.array_equal(changed['force_mps2'], imu['force_mps2']))

    def test_reference_sigma_uses_frozen_residual_covariance(self):
        model = {'CALIBRATED_FACTOR': {'cov': np.diag([1., 4., 7.]).tolist()}}
        self.assertEqual(p.force_reference(model), 2.)
        with self.assertRaises(ValueError):
            p.force_reference({'CALIBRATED_FACTOR': {'cov': (-np.eye(3)).tolist()}})

    def test_smooth_attack_keeps_pre_onset_positions_exact(self):
        g = gnss(61)
        c = dict(protocol_onset_ns=10_000_000_000, family='SMOOTH_RAMP', nominal_plateau_rate_mps=.15,
                 rise_duration_s=15., direction_E=1., direction_N=0.)
        positions = p.positions(g, [c], RECIPE, normal=True)
        self.assertTrue(np.array_equal(positions[1, :11], positions[0, :11]))
        self.assertGreater(positions[1, -1, 0], 0.)

    def test_unseen_recipe_generation_is_time_support_only_and_repeatable(self):
        g = gnss()
        factor = {'available': np.ones(len(g['time_ns']), bool)}
        old = [dict(protocol_onset_ns=150_000_000_000), dict(protocol_onset_ns=650_000_000_000)]
        role = dict(role='DEVELOPMENT_VALIDATION', role_id='fixture_role')
        reg = dict(seed=202612017, new_plateau_rates_mps=[.075, .15, .3], new_rise_durations_s=[15., 30.],
                   direction_angles_EN_degrees=[22.5, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5])
        a, dd, _ = p.unseen_cases(g, factor, old, role, reg, RECIPE, 0)
        b, _, _ = p.unseen_cases(g, factor, old, role, reg, RECIPE, 0)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 192)
        onsets = sorted({c['protocol_onset_ns'] for c in a})
        self.assertTrue(np.all(np.diff(onsets) >= 60e9))
        for c in a:
            self.assertTrue(all(abs(c['protocol_onset_ns'] - v['protocol_onset_ns']) >= 30e9 for v in old))
            self.assertLessEqual(dd[(c['case_id'], 10)], int(g['time_ns'][-1]))

    def test_displacement_deadline_does_not_use_180_second_cap(self):
        g = gnss(301)
        case = dict(case_id='c', role_id='r', role='DEVELOPMENT_VALIDATION', onset_group_id='g',
                    family='LINEAR_RAMP_CONTROL', nominal_plateau_rate_mps=.05, direction='EAST',
                    direction_E=1., direction_N=0., rise_duration_s=10., protocol_onset_ns=10_000_000_000)
        trace = dict(alarm=np.zeros((2, 301), bool), available=np.ones((2, 301), bool), physical_available=np.ones((2, 301), bool))
        trace['alarm'][1, 200] = True
        dd = {('c', 5): 110_000_000_000, ('c', 10): 210_000_000_000}
        row = p.metrics(g['time_ns'], trace, [case], dd, RECIPE, 'fixture')[0]
        self.assertTrue(row['before10m'])
        self.assertFalse(row['detected_180s'])
        self.assertEqual(row['capped_delay_180s'], 180.)

    def test_alarm_exactly_on_deadline_is_not_strict_success(self):
        g = gnss(301)
        c = dict(case_id='c', role_id='r', role='DEVELOPMENT_VALIDATION', onset_group_id='g',
                 family='LINEAR_RAMP_CONTROL', nominal_plateau_rate_mps=.5, direction='EAST',
                 direction_E=1., direction_N=0., rise_duration_s=10., protocol_onset_ns=10_000_000_000)
        tr = dict(alarm=np.zeros((2, 301), bool), available=np.ones((2, 301), bool), physical_available=np.ones((2, 301), bool))
        tr['alarm'][1, 20] = True
        row = p.metrics(g['time_ns'], tr, [c], {('c', 5): 20_000_000_000, ('c', 10): 30_000_000_000}, RECIPE, 'fixture')[0]
        self.assertFalse(row['before5m'])
        self.assertTrue(row['before10m'])

    def test_unsupported_attack_is_retained_as_a_miss(self):
        g = gnss(301)
        c = dict(case_id='c', role_id='r', role='DEVELOPMENT_VALIDATION', onset_group_id='g',
                 family='LINEAR_RAMP_CONTROL', nominal_plateau_rate_mps=.05, direction='EAST',
                 direction_E=1., direction_N=0., rise_duration_s=10., protocol_onset_ns=10_000_000_000)
        tr = dict(alarm=np.zeros((2, 301), bool), available=np.zeros((2, 301), bool), physical_available=np.zeros((2, 301), bool))
        row = p.metrics(g['time_ns'], tr, [c], {('c', 5): 110_000_000_000, ('c', 10): 210_000_000_000}, RECIPE, 'fixture')[0]
        self.assertTrue(row['unsupported_entire_180s'])
        self.assertEqual(row['capped_delay_180s'], 180.)
        summary = p.summary([row], tr, g['time_ns'], c['role'], 'fixture')
        self.assertEqual(summary['cases'], 1)
        self.assertEqual(summary['normal_physical_epoch_coverage_pct'], 0.)
        self.assertAlmostEqual(summary['unique_normal_hours'], 300 / 3600.)

    def test_cache_roundtrip_and_changed_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = run.Cache(folder, 'fixture')
            cache.put('task', {'value': np.arange(5)})
            self.assertTrue(np.array_equal(cache.get('task')['value'], np.arange(5)))
            (cache.folder / 'task.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                cache.get('task')

    def test_monitor_cannot_receive_clean_pair_or_labels(self):
        g = gnss(10)
        with self.assertRaises(ValueError):
            run.infer_batch(g, {}, {}, [], np.zeros((1, 10, 2)), {}, {})
        self.assertNotIn('position_EN_m', run.receiver_context(g))
        tree = ast.parse(Path(run.__file__).read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'infer_batch')
        arguments = {a.arg for a in function.args.args}
        self.assertFalse(arguments & {'cases', 'onset', 'labels', 'deadlines', 'clean_positions'})

    def test_gap_recovery_is_missing_when_support_never_returns(self):
        from src.experiments.robustness_plots import recovery_delay
        t = np.arange(101, dtype=np.int64) * 10**9
        self.assertEqual(recovery_delay(t, t >= 55e9, 50_500_000_000), 4.5)
        self.assertIsNone(recovery_delay(t, np.zeros(101, bool), 50_500_000_000))

    def test_short_path_remains_available_without_long_geometry(self):
        g = gnss(41)
        n = len(g['time_ns'])
        factor = dict(time_ns=g['time_ns'], anchor_index=np.maximum(np.arange(n)-1, 0),
                      actual_duration_s=np.ones(n), beta_corrected_mps=np.tile([0., 0., 9.80665], (n, 1)),
                      available=np.r_[False, np.ones(n-1, bool)],
                      uncertainty_region_shape_m2ps2=np.tile(np.eye(3)[None] * .001, (n, 1, 1)))
        context = dict(time_ns=g['time_ns'], R=np.tile(np.eye(3)[None], (n, 1, 1)),
                       up=np.tile([0., 0., 1.], (n, 1)), ready=np.ones(n, bool),
                       segment=np.zeros(n, int), low_motion_score=np.ones(n), gravity_context_time_ns=g['time_ns'])
        def net(width, hidden):
            return dict(W1=np.zeros((width, hidden)), b1=np.zeros(hidden),
                        W2=np.zeros((hidden, hidden)), b2=np.zeros(hidden),
                        W3=np.zeros((hidden, 1)), b3=np.zeros(1))
        model = dict(normal_transform=dict(centers=[0., 0., 0.], scales=[1., 1., 1.], gain_scale=1., remaining_scale=1.),
                     long_guard=1., short_guard=1., global_guard=1., moving_guard=1., support_cutoff=.9,
                     accumulation=dict(tau_s=30., eta=.5, kappa=.25), anchors=dict(long=0., short=0.))
        result = run.infer_batch(run.receiver_context(g), factor, context, [], g['position_EN_m'][None],
                                 model, dict(long=[net(91, 4)]*3, short=[net(169, 16)]*3))
        self.assertTrue(result['short_supported'].any())
        self.assertTrue(np.isnan(result['long_readout']).all())
        self.assertFalse(result['alarm'].any())


if __name__ == '__main__':
    unittest.main()
