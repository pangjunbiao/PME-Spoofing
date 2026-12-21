"""PADS equation helpers; not an end-to-end PADS-O reproduction.

Source: Liu and Papadimitratos, IEEE IoT Journal 2025, equations 5--17.
World-frame motion, GP/kernel selection, LODA fitting and feedback adapters
must be independently verified before this core can be used as a competitor.
"""
import numpy as np


def motion_prediction(position, velocity_body, acceleration_body, rotation, dt):
    """Equation 7, given an independently supplied proper body-to-world rotation."""
    p, v, a, R = [np.asarray(x, dtype=float) for x in
                   (position, velocity_body, acceleration_body, rotation)]
    if p.shape != (2,) or v.shape != (3,) or a.shape != (3,) or R.shape != (3, 3):
        raise ValueError('Expected horizontal position, 3D motion and a 3x3 rotation')
    if not all(np.isfinite(x).all() for x in (p, v, a, R)) or not np.isfinite(dt) or dt <= 0:
        raise ValueError('Motion inputs and positive duration must be finite')
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(R), 1., atol=1e-8):
        raise ValueError('A proper body-to-world rotation is required')
    return p + (R @ v)[:2] * dt + .5 * (R @ a)[:2] * dt ** 2


def constrained_polynomial(times, positions, weights, predicted_endpoint, tolerance, degree=2):
    """Solve equations 5--6 with their coordinatewise endpoint constraint.

    The endpoint is at normalized time zero. The two coordinates separate;
    the Hessian response gives the exact constrained weighted-LS solution.
    This function does not choose the polynomial degree or motion tolerance.
    """
    t, y, w, target, eps = [np.asarray(x, dtype=float) for x in
                             (times, positions, weights, predicted_endpoint, tolerance)]
    if degree not in (1, 2, 3) or t.ndim != 1 or len(t) < degree + 1:
        raise ValueError('Insufficient support for the declared polynomial degree')
    if y.shape != (len(t), 2) or w.shape != t.shape or target.shape != (2,) or eps.shape != (2,):
        raise ValueError('Polynomial input dimensions differ')
    if not all(np.isfinite(x).all() for x in (t, y, w, target, eps)):
        raise ValueError('Nonfinite polynomial input')
    if not np.all(np.diff(t) > 0) or not np.all(w > 0) or not np.all(eps >= 0):
        raise ValueError('Ordered support, positive weights and nonnegative tolerance required')
    relative = (t - t[-1]) / (t[-1] - t[0])
    X = np.vander(relative, degree + 1, increasing=True)
    H, rhs = X.T @ (w[:, None] * X), X.T @ (w[:, None] * y)
    if np.linalg.matrix_rank(H) < degree + 1:
        raise ValueError('Polynomial geometry is rank deficient')
    coefficients = np.linalg.solve(H, rhs)
    response = np.linalg.solve(H, np.eye(degree + 1)[:, 0])
    endpoint = np.clip(coefficients[0], target - eps, target + eps)
    coefficients += response[:, None] * ((endpoint - coefficients[0]) / response[0])[None, :]
    return dict(endpoint=coefficients[0], fitted=X @ coefficients,
                coefficients=coefficients, time_origin=float(t[-1]), time_scale=float(t[-1] - t[0]))


def residual_prediction(covariance, cross_covariance, target_variance, residuals):
    """Equation 10's unit-sum minimum-variance linear prediction, for a supplied covariance."""
    K, c, x = [np.asarray(v, dtype=float) for v in (covariance, cross_covariance, residuals)]
    if K.ndim != 2 or K.shape[0] != K.shape[1] or c.shape != (len(K),) or x.shape[0] != len(K):
        raise ValueError('Residual covariance dimensions differ')
    if not all(np.isfinite(v).all() for v in (K, c, x)) or not np.isfinite(target_variance):
        raise ValueError('Nonfinite covariance inputs')
    if not np.allclose(K, K.T, atol=1e-10) or np.linalg.eigvalsh(K).min() <= 0:
        raise ValueError('A positive-definite covariance is required')
    block = np.block([[K, np.ones((len(K), 1))], [np.ones((1, len(K))), np.zeros((1, 1))]])
    solution = np.linalg.solve(block, np.r_[c, 1.])
    weights = solution[:-1]
    variance = float(weights @ K @ weights - 2 * weights @ c + target_variance)
    if variance < -1e-9 * max(1., abs(float(target_variance))):
        raise ValueError('Joint covariance yields a negative prediction variance')
    return dict(mean=weights @ x, variance=max(0., variance), weights=weights)


def fuse_gaussians(means, diagonal_variances, temporal_weights):
    """Equations 12, 15 and 16, conditional on the paper's temporal covariance simplification."""
    mu, var, w = [np.asarray(x, dtype=float) for x in (means, diagonal_variances, temporal_weights)]
    if mu.ndim != 3 or mu.shape[-1] != 2 or var.shape != mu.shape or w.shape != mu.shape[:2]:
        raise ValueError('Expected source x time x horizontal-coordinate arrays')
    if not all(np.isfinite(x).all() for x in (mu, var, w)) or np.any(var <= 0) or np.any(w < 0):
        raise ValueError('Finite positive variances and nonnegative weights required')
    if not np.allclose(w.sum(axis=1), 1., atol=1e-10):
        raise ValueError('Temporal weights must sum to one per source')
    temporal_mean = np.sum(w[:, :, None] * mu, axis=1)
    temporal_variance = np.sum(w[:, :, None] ** 2 * var, axis=1)
    fused_variance = 1. / np.sum(1. / temporal_variance, axis=0)
    fused_mean = fused_variance * np.sum(temporal_mean / temporal_variance, axis=0)
    return dict(mean=fused_mean, diagonal_variance=fused_variance)


def projection_log_score(probability_estimates):
    """Equation 17 only. Histogram/projection fitting is intentionally not impersonated."""
    p = np.asarray(probability_estimates, dtype=float)
    if p.ndim < 1 or not p.size or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError('Finite positive fitted projection probabilities/densities required')
    return -np.mean(np.log(p), axis=-1)
