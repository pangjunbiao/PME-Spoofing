"""Checks for exact displacement-budget curves and the accepted cohort table."""
import copy
import json
import os
import unittest
from pathlib import Path

import numpy as np
from src.experiments import paper_mechanism_conditions as presentation


class CurveChecks(unittest.TestCase):
    def test_strict_budget_boundary(self):
        values = [1., 5., 10., np.inf]
        self.assertEqual(presentation.budget_count(values, 5.), 1)
        self.assertEqual(presentation.budget_count(values, 10.), 2)

    def test_step_jumps_only_after_an_alarm_displacement(self):
        x, y = presentation.staircase([1., 3., 3., np.inf])
        self.assertEqual(int(y[x == 1.][0]), 0)
        self.assertEqual(int(y[x == np.nextafter(1., np.inf)][0]), 1)
        self.assertEqual(int(y[x == 3.][0]), 1)
        self.assertEqual(int(y[x == np.nextafter(3., np.inf)][0]), 3)
        self.assertEqual(int(y[-1]), 3)

    def test_invalid_displacement_is_rejected(self):
        with self.assertRaises(ValueError):
            presentation.staircase([1., np.nan])


class AcceptedRecordChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        folder = Path(os.environ.get('TEXCUP_PRESENTATION_TEST_SOURCE', str(root / 'outputs' / presentation.SOURCE_RUN)))
        cls.cases = presentation.read_csv(folder / 'results/CASE_METRICS.csv')
        cls.summaries = presentation.read_csv(folder / 'results/ROLE_COHORT_METRICS.csv')
        cls.protocol = json.loads((folder / 'code_snapshot/configs/attacks/existing_v1.yaml').read_text())['protocol']

    def test_all_accepted_records_and_curve_endpoints_reconcile(self):
        groups, _ = presentation.verify_cases(self.cases, self.summaries)
        for role in presentation.ROLES:
            for index, method in enumerate(presentation.PLOT_METHODS):
                values = [presentation.displacement(r) for r in groups[(role, method)]]
                x, y = presentation.staircase(values)
                self.assertEqual(len(values), 384)
                self.assertEqual((int(y[x == 5.][0]), int(y[x == 10.][0])), presentation.EXPECTED[role][index])

    def test_registered_cohorts_reproduce_locked_counts(self):
        groups, _ = presentation.verify_cases(self.cases, self.summaries)
        rows = presentation.cohort_table(groups)
        self.assertEqual([(r['before5m'], r['before10m'], r['detected_180s']) for r in rows],
                         [(11, 23, 17), (11, 18, 32), (18, 18, 18), (10, 19, 31)])

    def test_continuous_recipe_verifies_all_alarm_displacements(self):
        self.assertLessEqual(presentation.verify_recipe(self.cases, self.protocol), 1e-8)

    def test_missing_cases_are_not_removed_from_the_population(self):
        with self.assertRaises(ValueError):
            presentation.verify_cases(self.cases[:-1], self.summaries)

    def test_fresh_checkpoint_is_rejected(self):
        cases = copy.deepcopy(self.cases)
        cases[0]['repetition'] = 'REPETITION_1'
        with self.assertRaises(ValueError):
            presentation.verify_cases(cases, self.summaries)

    def test_clean_prefix_is_distinct_from_strict_crossing(self):
        # Original direct-decision results include pre-onset false alarms.
        # They must remain in the audit with their original metric definition.
        self.assertTrue(any(r['before5m'] == 'True' and r['strict_before5m'] == 'False' for r in self.cases))
        presentation.verify_cases(self.cases, self.summaries)

    def test_recipe_perturbation_cannot_silently_change_the_curve(self):
        cases = copy.deepcopy(self.cases)
        row = next(r for r in cases if r['first_post_onset_alarm_ns'])
        row['added_displacement_at_alarm_m'] = str(float(row['added_displacement_at_alarm_m']) + .01)
        with self.assertRaises(ValueError):
            presentation.verify_recipe(cases, self.protocol)


if __name__ == '__main__':
    unittest.main()
