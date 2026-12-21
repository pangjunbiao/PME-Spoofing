"""The status annotation must describe the already completed checks."""
import ast
import json
from pathlib import Path
import tempfile
import unittest


class F5StatusTests(unittest.TestCase):
    def test_success_annotation_records_measurements_without_training(self):
        source = Path(__file__).resolve().parents[1] / 'src/experiments/runner.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        function = next(n for n in tree.body
                        if isinstance(n, ast.FunctionDef) and n.name == 'run_learning')
        candidates = [n for n in function.body if isinstance(n, ast.Expr)
                      and isinstance(n.value, ast.Call)
                      and isinstance(n.value.func, ast.Name)
                      and n.value.func.id == 'write_json'
                      and 'F5_mechanism_registration.json' in ast.dump(n)]
        self.assertEqual(len(candidates), 1)
        selected = candidates[0]
        previous = function.body[function.body.index(selected)-1]
        self.assertIsInstance(previous, ast.Expr)
        self.assertIn('Required experiment coverage/F5 incomplete', ast.dump(previous))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            captured = []
            def write_json(path, content):
                captured.append((path, content))
            environment = dict(out=root, f5=[{'passed': True}] * 81, reuse=None,
                               bundle={'suite': {'experiment_contract': {
                                   'F5_declared_span_scale_check': {'fixed_design': True}}}},
                               write_json=write_json)
            isolated = ast.fix_missing_locations(ast.Module(body=[selected], type_ignores=[]))
            exec(compile(isolated, str(source), 'exec'), environment)
            path, report = captured[0]
            self.assertEqual(path, root / 'audit/F5_mechanism_registration.json')
            self.assertEqual(report['status'], 'EXECUTED_PASSED')
            self.assertEqual(report['checks'], 81)
            self.assertTrue(report['passed'])
            self.assertEqual(report['measurements'], 'audit/F5_declared_span_scale.csv')
            json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
