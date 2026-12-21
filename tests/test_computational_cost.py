"""Accounting and replay-contract checks; no training or external data needed."""
import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from src.experiments import computational_cost as cost


class CostChecks(unittest.TestCase):
    def test_replay_signature_detects_changed_score(self):
        actual = dict(time_ns=np.array([1, 2], np.int64), score=np.array([[np.nan, .2]]),
                      alarm=np.array([[False, False]]), available=np.array([[False, True]]))
        other = {k: v.copy() for k, v in actual.items()}
        self.assertEqual(cost.trace_signature(actual), cost.trace_signature(other))
        other['score'][0, 1] += .001
        self.assertNotEqual(cost.trace_signature(actual), cost.trace_signature(other))

    def test_changed_alarm_is_rejected(self):
        actual = dict(time_ns=np.array([1, 2], np.int64), score=np.array([[.1, .2]]),
                      alarm=np.array([[False, True]]), available=np.array([[True, True]]))
        expected = dict(actual, alarm=np.array([[False, False]]))
        with self.assertRaises(ValueError):
            cost.check_trace(actual, expected)

    def test_changed_support_is_rejected(self):
        actual = dict(time_ns=np.array([1, 2], np.int64), score=np.array([[.1, .2]]),
                      alarm=np.array([[False, False]]), available=np.array([[True, False]]))
        expected = dict(actual, available=np.array([[True, True]]))
        with self.assertRaises(ValueError):
            cost.check_trace(actual, expected)

    def test_nonfinite_mask_change_is_rejected(self):
        actual = {'x': np.array([np.nan, 1.])}
        self.assertFalse(cost.check_arrays(actual, {'x': np.array([0., 1.])}, ['x'])[0]['passed'])

    def test_shape_change_is_rejected(self):
        self.assertFalse(cost.check_arrays({'x': np.zeros(2)}, {'x': np.zeros(3)}, ['x'])[0]['passed'])

    def test_complete_ensemble_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for branch in ('long', 'short'):
                for seed in (17, 29, 43):
                    p = Path(folder) / ('%s_%d.npz' % (branch, seed))
                    np.savez_compressed(p, W=np.ones((3, 2), np.float64), b=np.ones(2, np.float64))
                    paths.append(p)
            rows, count = cost.asset_rows('PME_GSD', [('Replica', p) for p in paths], paths)
            self.assertEqual(count, 48)
            self.assertEqual(sum(r['array_bytes'] for r in rows), 48 * 8)
            self.assertEqual(sum(r['stored_bytes'] for r in rows), sum(p.stat().st_size for p in paths))

    def test_forest_is_not_neural_parameter_count(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'forest.npz'
            np.savez_compressed(p, left=np.array([[-1, -1]], np.int32))
            rows, count = cost.asset_rows('PME_GSD', [('Forest', p)])
            self.assertEqual(count, 0)
            self.assertEqual(rows[0]['array_bytes'], 8)

    def test_expected_arrays_are_excluded_from_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'expected' / 'reference.npz'
            p.parent.mkdir()
            np.savez_compressed(p, score=np.ones(2))
            with self.assertRaises(ValueError):
                cost.asset_rows('PME_GSD', [('Reference', p)])

    def test_atomic_write_retries_closed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'checkpoint.json'
            original = cost.os.replace
            calls = []
            def transient(source, destination):
                calls.append(source)
                if len(calls) == 1:
                    raise PermissionError('transient scanner lock')
                return original(source, destination)
            with patch.object(cost.os, 'replace', side_effect=transient), patch.object(cost.time, 'sleep'):
                cost.write_json(p, {'ok': True})
            self.assertTrue(json.loads(p.read_text())['ok'])
            self.assertEqual(len(list(Path(folder).glob('*.tmp'))), 0)

    def test_archive_verifies_every_output(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / 'record.txt').write_text('unchanged evidence')
            z = cost.package(p)
            self.assertTrue(z.is_file())
            self.assertEqual(cost.read_json(p / 'review/package_manifest.json')['files'][0]['sha256'], hashlib.sha256(b'unchanged evidence').hexdigest())

    def test_timing_scope_is_explicit(self):
        self.assertIn('not online-update latency', cost.SCOPE)
        self.assertIn('not bounded streaming-state RAM', cost.SCOPE)

    def test_paper_table_preserves_both_roles_and_all_methods(self):
        # Small accounting fixture; these are not experimental runtime values.
        records = []
        for method in cost.METHODS:
            for role in cost.ROLES:
                summary = dict(method=method, detector=cost.LABELS[method], role=role,
                               neural_parameters=0, deployed_payload_stored_bytes=1024,
                               median_amortized_ms_per_epoch=2., process_peak_MiB=10., regression_passed=True)
                records.append(dict(summary=summary, timing=[{'repetition': 1}],
                                    components=[{'component': 'fixture'}], assets=[{'component': 'fixture'}]))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cost.report(out, records)
            text = (out / 'results/MAIN_COST_TABLE.md').read_text()
            self.assertIn('9 May (ms/epoch)', text)
            self.assertIn('12 May (ms/epoch)', text)
            self.assertIn('not per-update online latency', text)
            self.assertTrue(all(cost.LABELS[m] in text for m in cost.METHODS))
            tex = (out / 'results/MAIN_COST_TABLE.tex').read_text()
            self.assertIn('\\begin{table*}', tex)
            self.assertEqual(tex.count('\\begin{'), tex.count('\\end{'))

    def test_cfc_rounding_budget_keeps_decisions_exact(self):
        ref_score = np.full((1, 1000), .2)
        actual_score = ref_score.copy()
        actual_score[0, 133] += 1.1e-4
        expected = dict(time_ns=np.arange(1000, dtype=np.int64), score=ref_score,
                        alarm=np.zeros((1, 1000), bool), available=np.ones((1, 1000), bool),
                        raw_candidate=np.zeros((1, 1000), bool))
        actual = dict(expected, score=actual_score)
        records = cost.check_trace(actual, expected, 'CFC')
        self.assertTrue(all(r['passed'] for r in records))
        self.assertEqual(next(r for r in records if r['field'] == 'score')['worst_output_index'], 133)
        with self.assertRaises(ValueError):
            cost.check_trace(actual, expected, 'MLP')

    def test_cfc_budget_cannot_hide_changed_candidate_during_holdoff(self):
        score = np.full((1, 1000), .2)
        score[0, 500] = .99999
        expected = dict(time_ns=np.arange(1000, dtype=np.int64), score=score,
                        alarm=np.zeros((1, 1000), bool), available=np.ones((1, 1000), bool),
                        raw_candidate=np.zeros((1, 1000), bool))
        actual = dict(expected, score=score.copy())
        actual['score'][0, 500] = 1.00001
        with self.assertRaises(ValueError):
            cost.check_trace(actual, expected, 'CFC')

    def test_cfc_budget_rejects_systematic_score_drift(self):
        score = np.full((1, 1000), .2)
        expected = dict(time_ns=np.arange(1000, dtype=np.int64), score=score,
                        alarm=np.zeros((1, 1000), bool), available=np.ones((1, 1000), bool))
        actual = dict(expected, score=score + 1.1e-4)
        with self.assertRaises(ValueError):
            cost.check_trace(actual, expected, 'CFC')

    def _resume_fixture(self, root):
        env = dict(CPU='fixture CPU', logical_CPUs=2, platform='fixture OS', versions={'numpy': 'fixture'},
                   device='CPU', torch_threads=1, BLAS_threads=1)
        previous = root / 'outputs' / 'previous-cost'
        cost.write_json(previous / 'audit/ENVIRONMENT.json', env)
        name = 'audit/workers/DIRECT__' + cost.ROLES[0] + '.json'
        cost.write_json(previous / name, dict(summary=dict(method='DIRECT', role=cost.ROLES[0], regression_passed=True, repetitions=3),
                                            regression=[dict(passed=True)], fitting_run=False, expected_arrays_used_in_inference=False))
        files = [previous / 'audit/ENVIRONMENT.json', previous / name]
        package = previous / 'review/package_manifest.json'
        cost.write_json(package, dict(files=[dict(path=p.relative_to(previous).as_posix(), size_bytes=p.stat().st_size, sha256=cost.sha(p)) for p in files]))
        return env, previous, cost.sha(package)

    def test_resume_reuses_only_verified_completed_workers(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env, previous, digest = self._resume_fixture(root)
            with patch.object(cost, 'RESUME_RUN', 'previous-cost'), patch.object(cost, 'RESUME_PACKAGE_SHA', digest):
                result = cost.resume_records(root, env, 3, root / 'new', lambda *args: None)
            self.assertEqual(len(result), 1)
            self.assertTrue((root / 'new/audit/workers' / ('DIRECT__' + cost.ROLES[0] + '.json')).is_file())

    def test_resume_rejects_changed_environment(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env, previous, digest = self._resume_fixture(root)
            env['CPU'] = 'another CPU'
            with patch.object(cost, 'RESUME_RUN', 'previous-cost'), patch.object(cost, 'RESUME_PACKAGE_SHA', digest):
                with self.assertRaises(ValueError):
                    cost.resume_records(root, env, 3, root / 'new', lambda *args: None)

    def test_resume_rejects_modified_worker_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            env, previous, digest = self._resume_fixture(root)
            (previous / 'audit/workers' / ('DIRECT__' + cost.ROLES[0] + '.json')).write_text('{}')
            with patch.object(cost, 'RESUME_RUN', 'previous-cost'), patch.object(cost, 'RESUME_PACKAGE_SHA', digest):
                with self.assertRaises(ValueError):
                    cost.resume_records(root, env, 3, root / 'new', lambda *args: None)

    def test_incomplete_regression_does_not_export_final_paper_table(self):
        records = []
        for method in cost.METHODS:
            for role in cost.ROLES:
                summary = dict(method=method, detector=cost.LABELS[method], role=role,
                               neural_parameters=0, deployed_payload_stored_bytes=1024,
                               median_amortized_ms_per_epoch=2., process_peak_MiB=10.,
                               regression_passed=(method != 'CFC'))
                records.append(dict(summary=summary, timing=[{'repetition': 1}],
                                    components=[{'component': 'fixture'}], assets=[{'component': 'fixture'}]))
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            cost.report(out, records)
            self.assertFalse((out / 'results/MAIN_COST_TABLE.tex').exists())
            self.assertFalse((out / 'results/MAIN_COST_TABLE.md').exists())
            self.assertIn('not a final paper table', (out / 'results/INCOMPLETE_COST_TABLE.md').read_text())

    def test_changed_core_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(cost, 'CORE_HASHES', {'changed.py': '0' * 64}):
                with self.assertRaises(ValueError):
                    cost.checked_core(folder)

    def test_independent_compute_uses_no_proposed_module(self):
        tree = ast.parse(Path(cost.__file__).read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'independent_compute')
        modules = [n.module for n in ast.walk(function) if isinstance(n, ast.ImportFrom)]
        self.assertTrue(modules)
        self.assertTrue(all(m.startswith('src.independent') for m in modules))

    def test_native_imu_is_recomputed_in_proposed_compute(self):
        tree = ast.parse(Path(cost.__file__).read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'proposed_compute')
        calls = [n.func.id for n in ast.walk(function) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        self.assertIn('causal_prefix', calls)
        self.assertIn('interval_factors', calls)
        self.assertIn('motion_context', calls)


if __name__ == '__main__':
    unittest.main()
