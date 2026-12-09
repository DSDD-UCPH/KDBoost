"""Experimental two-output scale-correlation covariance with shrinkage."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .multivariate_gaussian import (
    MultivariateGaussianBoostRegressor,
    MultivariateGaussianState,
    covariance_from_parameters,
    covariance_parameters,
)


def scale_correlation_covariance(parameters):
    """Construct B and its derivatives from ``[log(s1), log(s2), zeta]``.

    The correlation is ``tanh(zeta)``. Floating-point saturation is moved to
    the nearest representable value strictly inside ``(-1, 1)``.
    """
    parameters = np.asarray(parameters, float)
    if parameters.shape != (3,) or not np.all(np.isfinite(parameters)):
        raise ValueError("parameters must be finite [log_s1, log_s2, zeta]")
    scales = np.exp(parameters[:2])
    if not np.all(np.isfinite(scales)):
        raise ValueError("log scales are outside the finite floating-point range")
    rho = float(np.tanh(parameters[2]))
    if rho <= -1.0:
        rho = float(np.nextafter(-1.0, 0.0))
    elif rho >= 1.0:
        rho = float(np.nextafter(1.0, 0.0))
    s1, s2 = scales
    cross_covariance = s1 * s2 * rho
    b = np.array([[s1 * s1, cross_covariance], [cross_covariance, s2 * s2]])
    correlation_derivative = s1 * s2 * (1.0 - rho * rho)
    derivatives = np.array(
        [
            [[2.0 * s1 * s1, cross_covariance], [cross_covariance, 0.0]],
            [[0.0, cross_covariance], [cross_covariance, 2.0 * s2 * s2]],
            [[0.0, correlation_derivative], [correlation_derivative, 0.0]],
        ]
    )
    return b, derivatives, scales, rho


def correlation_barrier(rho, strength):
    """Return -lambda*log(1-rho^2), strictly finite for |rho|<1."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("correlation shrinkage must be finite and nonnegative")
    if not np.isfinite(rho) or not abs(rho) < 1:
        raise ValueError("rho must be strictly inside (-1,1)")
    return float(-strength * np.log1p(-rho * rho))


@dataclass
class ScaleCorrelationFit:
    b: np.ndarray
    r: np.ndarray
    scales: np.ndarray
    rho: float
    state: MultivariateGaussianState
    optimizer: object


def fit_scale_correlation_covariance(engine, y, mean, b, r, *, lambda_rho=0.0, max_iterations=100):
    """Exact q=2 ML fit with diagonal R and optional correlation barrier."""
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    b, r = np.asarray(b, float), np.asarray(r, float)
    if y.ndim != 2 or y.shape[1] != 2 or mean.shape != y.shape:
        raise ValueError("scale-correlation fitting requires y and mean shaped (n,2)")
    if b.shape != (2, 2) or r.shape != (2, 2) or not np.allclose(r, np.diag(np.diag(r))):
        raise ValueError("B must be 2x2 and R must be diagonal 2x2")
    if np.any(np.diag(b) <= 0):
        raise ValueError("B must have positive marginal variances")
    rho0 = b[0, 1] / np.sqrt(b[0, 0] * b[1, 1])
    if not abs(rho0) < 1:
        rho0 = np.clip(rho0, -1 + 1e-10, 1 - 1e-10)
    start_b = np.array([0.5 * np.log(b[0, 0]), 0.5 * np.log(b[1, 1]), np.arctanh(rho0)])
    start_r = covariance_parameters(r, diagonal=True)
    start = np.concatenate([start_b, start_r])
    engine.condition(y, mean, b, r)

    def evaluate(parameters):
        candidate_b, db, _, rho = scale_correlation_covariance(parameters[:3])
        candidate_r, dr = covariance_from_parameters(parameters[3:], 2, diagonal=True)
        try:
            state = engine.condition(y, mean, candidate_b, candidate_r)
        except (ValueError, np.linalg.LinAlgError):
            return float("inf"), np.zeros_like(parameters)
        gradient = state.covariance_gradient(db, dr)
        penalty = correlation_barrier(rho, lambda_rho)
        # rho=tanh(zeta): d[-lambda log(1-rho^2)]/dzeta = 2 lambda rho.
        gradient[2] += 2.0 * lambda_rho * rho
        return state.negative_log_marginal_likelihood + penalty, gradient

    optimization = minimize(
        evaluate,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-10.0, 5.0), (-10.0, 5.0), (-8.0, 8.0), (-10.0, 5.0), (-10.0, 5.0)],
        options={"maxiter": max_iterations, "ftol": 1e-11, "gtol": 1e-7},
    )
    chosen = (
        optimization.x
        if np.isfinite(optimization.fun) and (optimization.fun <= evaluate(start)[0])
        else start
    )
    fitted_b, _, scales, rho = scale_correlation_covariance(chosen[:3])
    fitted_r, _ = covariance_from_parameters(chosen[3:], 2, diagonal=True)
    state = engine.condition(y, mean, fitted_b, fitted_r)
    return ScaleCorrelationFit(fitted_b, fitted_r, scales, rho, state, optimization)


class ShrunkCorrelationGaussianBoostRegressor(MultivariateGaussianBoostRegressor):
    """Existing joint tree projection with scale-correlation covariance updates."""

    def __init__(self, *, lambda_rho=0.0, **kwargs):
        if kwargs.get("diagonal_covariances", False):
            raise ValueError("scale-correlation B is not diagonal")
        if kwargs.get("diagonal_residual", True) is False:
            raise ValueError("scale-correlation model requires diagonal residual covariance")
        kwargs["diagonal_residual"] = True
        kwargs["fit_covariances"] = True
        super().__init__(**kwargs)
        if not np.isfinite(lambda_rho) or lambda_rho < 0:
            raise ValueError("lambda_rho must be finite and nonnegative")
        self.lambda_rho = float(lambda_rho)

    def _fit_covariance_step(self, y, mean, state):
        fitted = fit_scale_correlation_covariance(
            self.engine_,
            y,
            mean,
            state.b,
            state.r,
            lambda_rho=self.lambda_rho,
            max_iterations=self.covariance_max_iterations,
        )
        self.scale_correlation_fit_ = fitted
        return fitted

    def _covariance_penalty(self, b):
        scales = np.sqrt(np.diag(b))
        rho = float(b[0, 1] / np.prod(scales))
        return correlation_barrier(rho, self.lambda_rho)

    def fit(self, x, y, kernel, b=None, r=None):
        if np.asarray(y).ndim != 2 or np.asarray(y).shape[1] != 2:
            raise ValueError("scale-correlation model requires exactly two outputs")
        if b is None:
            b = 0.5 * np.eye(2)
        if r is None:
            r = 0.5 * np.eye(2)
        super().fit(x, y, kernel, b, r)
        self.scales_ = np.sqrt(np.diag(self.b_))
        self.rho_ = float(self.b_[0, 1] / np.prod(self.scales_))
        return self
