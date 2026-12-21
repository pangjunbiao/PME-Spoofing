"""Selection separation, dominance, complete grid and durable checkpoint tests."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from src.experiments import gsd_joint_search as j

ROOT = Path(__file__).resolve().parents[1]


def metric(setting, **extra):
    r = dict(setting=setting, role=j.DEV, cohort='ALL', cases=384,
             before5m=154, before10m=269, detected_180s=345,
             normal_alarms=0, FA_per_hour=0., capped_mean_delay_180s=59.25)
    r.update(extra)
    return r


class GridTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / 'configs/experiments/gsd_joint_search.json').read_text())
        self.settings = j.grid(self.config)

    def test_cartesian_grid_is_625_unique_complete_combinations(self):
        self.assertEqual(len(self.settings), 625)
        self.assertEqual(len({tuple(s['values'][k] for k in j.PARAMS) for s in self.settings}), 625)
        self.assertEqual(sum(s['is_original_default'] for s in self.settings), 1)
        self.assertEqual(sum(s['changed_parameters'] == 4 for s in self.settings), 4 ** 4)

    def test_grid_preserves_default_and_r2_alternative(self):
        self.assertEqual(next(s['id'] for s in self.settings if s['is_original_default']), 'G0312')
        self.assertEqual(self.settings[311]['values'], dict(j.ref.DEFAULTS, persistence_rows=2))

    def test_modified_grid_is_rejected(self):
        self.config['grids']['tau_s'][0] = 5
        with self.assertRaises(ValueError): j.grid(self.config)

    def test_posthoc_changed_ranking_is_rejected(self):
        self.config['selection_rule']['maximize_in_order'].reverse()
        with self.assertRaises(ValueError): j.grid(self.config)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.settings = [dict(id='A', changed_parameters=1), dict(id='B', changed_parameters=0)]

    def test_false_alarm_constraint_precedes_detection_counts(self):
        a = metric('A', before5m=380, before10m=384, normal_alarms=1, FA_per_hour=1.)
        selected, _ = j.select_development([a, metric('B')], self.settings)
        self.assertEqual(selected, 'B')

    def test_declared_primary_budget_precedes_secondary_budget(self):
        selected, _ = j.select_development([metric('A', before5m=158, before10m=266), metric('B')], self.settings)
        self.assertEqual(selected, 'A')

    def test_exact_metric_ties_prefer_fewer_parameter_changes(self):
        self.assertEqual(j.select_development([metric('A'), metric('B')], self.settings)[0], 'B')

    def test_unrounded_delay_breaks_metric_ties(self):
        self.assertEqual(j.select_development([metric('A', capped_mean_delay_180s=59.249999), metric('B')], self.settings)[0], 'A')

    def test_cross_day_cannot_enter_selection(self):
        with self.assertRaises(ValueError):
            j.select_development([metric('A'), metric('B', role=j.CROSS)], self.settings)

    def test_dropped_cases_or_wrong_cohorts_cannot_enter_selection(self):
        for extra in [dict(cases=383), dict(cohort='weak')]:
            with self.assertRaises(ValueError):
                j.select_development([metric('A'), metric('B', **extra)], self.settings)

    def test_incomplete_or_duplicate_setting_population_is_rejected(self):
        with self.assertRaises(ValueError):
            j.select_development([metric('A'), metric('A')], self.settings)

    def test_no_feasible_candidate_does_not_relax_false_alarm_rule(self):
        with self.assertRaises(ValueError):
            j.select_development([metric('A', normal_alarms=1), metric('B', normal_alarms=1)], self.settings)


class TradeoffTests(unittest.TestCase):
    def test_more_primary_detections_does_not_imply_pareto_dominance(self):
        a, b = metric('A', before5m=158, before10m=266), metric('B')
        self.assertFalse(j.dominates(j.cost_vector(a), j.cost_vector(b)))
        self.assertFalse(j.dominates(j.cost_vector(b), j.cost_vector(a)))

    def test_identical_points_do_not_dominate(self):
        v = j.cost_vector(metric('A'))
        self.assertFalse(j.dominates(v, v))

    def test_genuine_all_metric_improvement_dominates(self):
        a, b = metric('A', before5m=155), metric('B')
        self.assertTrue(j.dominates(j.cost_vector(a), j.cost_vector(b)))

    def test_two_role_dominance_requires_no_loss_on_either_day(self):
        settings = [dict(id='A', is_original_default=False), dict(id='B', is_original_default=True)]
        rows = {j.DEV: {'A': metric('A', before5m=160), 'B': metric('B')},
                j.CROSS: {'A': metric('A', role=j.CROSS, before5m=150), 'B': metric('B', role=j.CROSS)}}
        _, dominators = j.pareto_ids(rows, settings, (j.DEV, j.CROSS))
        self.assertEqual(dominators, [])


class DurabilityTests(unittest.TestCase):
    def test_read_only_mmap_cache_preserves_clocks_ids_and_support(self):
        with tempfile.TemporaryDirectory() as d:
            obj = dict(ids=np.asarray(['normal', 'attack']), time_ns=np.arange(12, dtype=np.int64),
                       nested=dict(available=np.asarray([[True, False]])))
            desc = j.pack_tree(Path(d), obj, 'identity')
            loaded = j.unpack_tree(desc)
            self.assertTrue(np.array_equal(loaded['ids'], obj['ids']))
            self.assertTrue(np.array_equal(loaded['nested']['available'], obj['nested']['available']))
            with self.assertRaises(ValueError): loaded['time_ns'][0] = 99
            with self.assertRaises(ValueError): j.pack_tree(Path(d), obj, 'different')

    def test_windows_style_transient_replace_denial_is_retried(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'record.json'
            real = j.os.replace
            calls = [0]
            def flaky(a, b):
                calls[0] += 1
                if calls[0] < 3: raise PermissionError(13, 'temporary scanner lock')
                return real(a, b)
            with mock.patch.object(j.os, 'replace', side_effect=flaky), mock.patch.object(j.time, 'sleep'):
                j.write_json(p, {'complete': True})
            self.assertEqual(j.read_json(p), {'complete': True})
            self.assertEqual(calls[0], 3)

    def test_resume_rejects_changed_completed_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); p = root / 'data.txt'; p.write_text('complete')
            j.write_receipt(root, 'phase', 'A', 'signature', [p])
            self.assertTrue(j.completed(root, 'phase', 'A', 'signature'))
            p.write_text('changed')
            with self.assertRaises(ValueError): j.completed(root, 'phase', 'A', 'signature')

    def test_partial_or_wrong_signature_checkpoint_is_not_reused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); self.assertFalse(j.completed(root, 'phase', 'A', 'sig'))
            p = root / 'data.txt'; p.write_text('complete')
            j.write_receipt(root, 'phase', 'A', 'sig', [p])
            with self.assertRaises(ValueError): j.completed(root, 'phase', 'A', 'wrong')

    def test_review_archive_contains_results_but_omits_large_cache(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / 'run'; (root / '_cache').mkdir(parents=True)
            (root / '_cache/large.npy').write_bytes(b'private input cache')
            (root / 'result.txt').write_text('complete')
            archive = j.review_zip(root)
            with j.zipfile.ZipFile(archive) as z:
                self.assertIn('result.txt', z.namelist())
                self.assertFalse(any(x.startswith('_cache/') for x in z.namelist()))
                self.assertIsNone(z.testzip())


if __name__ == '__main__':
    unittest.main()
