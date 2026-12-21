"""Verify the published equation core without claiming a full detector reproduction."""
import unittest
import numpy as np
from src.baselines.published.pads_core import (motion_prediction, constrained_polynomial,
    residual_prediction, fuse_gaussians, projection_log_score)


class SourceCoreTests(unittest.TestCase):
    def test_constant_acceleration_motion_prediction(self):
        np.testing.assert_allclose(motion_prediction([1., 2.], [2., 0., 0.],
            [1., 0., 0.], np.eye(3), 2.), [7., 2.])

    def test_reference_rotation_cannot_be_replaced_by_invalid_matrix(self):
        with self.assertRaises(ValueError):
            motion_prediction([0., 0.], [1., 0., 0.], [0., 0., 0.], np.zeros((3, 3)), 1.)

    def test_exact_polynomial_with_inactive_constraint(self):
        t = np.arange(10.)
        y = np.c_[1. + 2*t + .3*t*t, 5. - .4*t]
        result = constrained_polynomial(t, y, np.ones(10), y[-1], np.ones(2), 2)
        np.testing.assert_allclose(result['fitted'], y, atol=1e-12)

    def test_active_constraint_satisfies_stationarity_and_feasibility(self):
        t = np.arange(8.); y = np.c_[t, -t]; target = np.array([2., -2.]); eps = np.array([.2, .3])
        w = np.linspace(.2, 1., 8)
        result = constrained_polynomial(t, y, w, target, eps, 2)
        self.assertTrue(np.all(result['endpoint'] >= target-eps-1e-12))
        self.assertTrue(np.all(result['endpoint'] <= target+eps+1e-12))
        X = np.vander((t-t[-1])/(t[-1]-t[0]), 3, increasing=True)
        gradient = X.T @ (w[:, None] * (result['fitted']-y))
        np.testing.assert_allclose(gradient[1:], 0., atol=1e-11)
        self.assertLess(gradient[0, 0], 0.)
        self.assertGreater(gradient[0, 1], 0.)

    def test_unit_sum_residual_prediction_reproduces_constant(self):
        result = residual_prediction(np.eye(3), np.zeros(3), 1., np.full((3, 2), 4.))
        np.testing.assert_allclose(result['weights'], np.ones(3)/3)
        np.testing.assert_allclose(result['mean'], [4., 4.])
        self.assertAlmostEqual(result['variance'], 4./3)

    def test_invalid_covariance_is_rejected(self):
        with self.assertRaises(ValueError):
            residual_prediction(np.zeros((2, 2)), np.zeros(2), 1., np.ones((2, 2)))

    def test_single_source_temporal_fusion(self):
        result = fuse_gaussians(np.array([[[1., 2.], [3., 4.]]]),
            np.full((1, 2, 2), 4.), np.array([[.5, .5]]))
        np.testing.assert_allclose(result['mean'], [2., 3.])
        np.testing.assert_allclose(result['diagonal_variance'], [2., 2.])

    def test_multiple_source_precision_fusion(self):
        result = fuse_gaussians(np.array([[[0., 0.]], [[10., 10.]]]),
            np.array([[[1., 1.]], [[4., 4.]]]), np.ones((2, 1)))
        np.testing.assert_allclose(result['mean'], [2., 2.])
        np.testing.assert_allclose(result['diagonal_variance'], [.8, .8])

    def test_projection_log_score_is_not_a_probability(self):
        self.assertAlmostEqual(float(projection_log_score([.1, .01])), -np.log(.001)/2)
        with self.assertRaises(ValueError):
            projection_log_score([0., .2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
