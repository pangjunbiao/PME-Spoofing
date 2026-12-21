"""Checks on the B replay boundary: persistence, per-readout calibration and FIT-only input."""
import copy
import unittest
import numpy as np

from src.experiments.backbone_r2 import replay, reference_values
from src.experiments import backbone_r2_reference as reference


def normal_inputs(rows=1):
    t = np.arange(180, dtype=np.int64) * 1_000_000_000
    z = np.broadcast_to(np.linspace(.1, .5, len(t)), (rows, len(t))).copy()
    short = np.broadcast_to(np.linspace(.1, .7, len(t)), z.shape).copy()
    return dict(inputs=dict(time_ns=t, z=z, available=np.ones(z.shape, bool),
        quality=np.full(z.shape, .8)), bins=np.zeros(z.shape),
        ids=np.asarray(['normal'] * rows), short_time=t,
        long_normalized=np.full(z.shape, .4), short_normalized=short)


def model():
    return dict(accumulation=dict(tau_s=30., kappa=.25, eta=.5),
                global_guard=1e8, moving_guard=1e8, support_cutoff=.4)


class ProtocolChecks(unittest.TestCase):
    def test_direct_decisions_do_not_use_r_or_gsd_guards(self):
        p = normal_inputs(); p['short_normalized'][:, 50:52] = 1.5
        a = replay(p, model(), 2, 'DIRECT')
        changed = model(); changed.update(global_guard=.001, moving_guard=.001)
        changed['accumulation']['kappa'] = 50.
        b = replay(p, changed, 5, 'DIRECT')
        for field in ('time_ns', 'alarm', 'available'):
            np.testing.assert_array_equal(a[field], b[field])

    def test_gsd_applies_r_to_any_readout_scores(self):
        p = normal_inputs(); p['short_normalized'][:] = .1
        p['short_normalized'][:, 50:52] = 1.5
        two = replay(p, model(), 2, 'GSD')
        three = replay(p, model(), 3, 'GSD')
        self.assertTrue(two['alarm'][0, 51])
        self.assertFalse(three['alarm'].any())

    def test_calibration_rejects_multiple_or_attack_streams(self):
        with self.assertRaises(ValueError):
            reference.calibrate(normal_inputs(2), model(), reference_values())

    def test_each_readout_has_its_own_normal_support_cutoff(self):
        first = normal_inputs(); second = copy.deepcopy(first)
        second['short_normalized'] *= .5
        a, unused = reference.calibrate(first, model(), reference_values())
        b, unused = reference.calibrate(second, model(), reference_values())
        self.assertAlmostEqual(a['support_cutoff'] / 2., b['support_cutoff'])
        self.assertEqual(a['global_guard'], b['global_guard'])
        self.assertEqual(a['moving_guard'], b['moving_guard'])


if __name__ == '__main__':
    unittest.main()
