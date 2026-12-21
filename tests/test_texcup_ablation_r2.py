"""Policy isolation, causality, strict budgets and atomic replacement checks."""
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.experiments import texcup_ablation_r2 as ab
from src.experiments import policies
from src.experiments import ablation_r2_reference as ref
from src.experiments.ablation_r2_io import write_json, read_json


def population():
    st = np.arange(240, dtype=np.int64) * 1_000_000_000
    lt = st[15::5]
    rng = np.random.RandomState(9)
    z = rng.uniform(.1, 1., (2, len(lt)))
    sn = rng.uniform(.1, 1.8, (2, len(st)))
    sn[:, 40:42] = np.nan
    inp = dict(time_ns=lt, z=z, quality=np.full(z.shape, .7),
               available=np.ones(z.shape, bool))
    return dict(inputs=inp, bins=np.zeros(z.shape), ids=np.asarray(['normal', 'case']),
        short_time=st, long_normalized=rng.uniform(.3, 2.2, z.shape), short_normalized=sn)


def model():
    return dict(accumulation=dict(tau_s=30., kappa=.25, eta=.5),
                global_guard=.12, moving_guard=.08, support_cutoff=.5)


class PolicyChecks(unittest.TestCase):
    def assert_trace(self, actual, expected):
        for k in ('time_ns', 'alarm', 'available'):
            np.testing.assert_array_equal(actual[k], expected[k])

    def test_original_three_output_policies_match(self):
        p, m = population(), model()
        cal = dict(default=m, persistence_3=dict(support_cutoff=m['support_cutoff']))
        old = dict(zip(ab.ORDER, ('GSD', 'GSD', 'NO_SHORT', 'NO_LONG', 'STANDARD')))
        for method, policy in old.items():
            with self.subTest(method=method):
                expected = policies.run(p['inputs'], p['bins'], p['short_time'],
                    p['long_normalized'], p['short_normalized'], cal, policy)
                self.assert_trace(ab.replay_variant(p, m, 3, method), expected)

    def test_full_two_output_policy_matches_accepted_grid_engine(self):
        p, m = population(), model()
        self.assert_trace(ab.replay_variant(p, m, 2, 'PME_GSD_FULL'), ref.replay(p, m, 2))

    def test_long_only_independent_of_all_short_scores(self):
        p, m = population(), model()
        before = ab.replay_variant(p, m, 2, 'LONG_ONLY')
        changed = copy.deepcopy(p); changed['short_normalized'][:] = 1e9
        self.assert_trace(before, ab.replay_variant(changed, m, 2, 'LONG_ONLY'))

    def test_direct_has_no_gsd_persistence_or_guard_dependency(self):
        p, m = population(), model()
        before = ab.replay_variant(p, m, 2, 'DIRECT_READOUT_DECISIONS')
        changed = copy.deepcopy(m); changed.update(global_guard=1e6, moving_guard=1e3)
        changed['accumulation']['kappa'] = 1e4
        self.assert_trace(before, ab.replay_variant(p, changed, 5, 'DIRECT_READOUT_DECISIONS'))

    def test_short_only_uses_the_requested_count(self):
        p, m = population(), model()
        p['short_normalized'][:] = .1
        p['short_normalized'][:, 30:32] = 2.
        two = ab.replay_variant(p, m, 2, 'SHORT_ONLY')
        three = ab.replay_variant(p, m, 3, 'SHORT_ONLY')
        self.assertTrue(two['alarm'][:, 31].all())
        self.assertFalse(three['alarm'].any())

    def test_all_policies_leave_earlier_outputs_unchanged(self):
        p, m = population(), model(); cut = 120_000_000_000
        changed = copy.deepcopy(p)
        changed['inputs']['z'][:, p['inputs']['time_ns'] > cut] += 10.
        changed['long_normalized'][:, p['inputs']['time_ns'] > cut] += 10.
        changed['short_normalized'][:, p['short_time'] > cut] += 10.
        for method in ab.ORDER:
            before = ab.replay_variant(p, m, 2, method)
            after = ab.replay_variant(changed, m, 2, method)
            mask = before['time_ns'] <= cut
            for field in ('alarm', 'available'):
                np.testing.assert_array_equal(before[field][:, mask], after[field][:, mask])

    def test_strict_curve_keeps_misses_and_boundary_events(self):
        values = [5., 10., 4.9] + [np.inf] * 381
        x, y = ab.strict_curve(values)
        self.assertEqual(int(y[x == 5.][0]), 1)
        self.assertEqual(int(y[x == 10.][0]), 2)
        self.assertEqual(int(y[x == np.nextafter(5., np.inf)][0]), 2)

    def test_unique_temporary_names_retry_windows_permission_error(self):
        from src.experiments import ablation_r2_io as output
        original = output.os.replace; attempts = []

        def locked_once(source, target):
            attempts.append(source)
            if len(attempts) == 1:
                raise PermissionError(13, 'simulated transient scanner lock')
            return original(source, target)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'record.json'
            with patch.object(output.os, 'replace', side_effect=locked_once):
                write_json(p, dict(ok=True))
            self.assertEqual(read_json(p), dict(ok=True))
            self.assertFalse(list(Path(d).glob('*.tmp')))


if __name__ == '__main__':
    unittest.main()
