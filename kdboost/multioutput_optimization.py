"""Likelihood optimization for low-rank multi-output Gaussian covariance."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .multioutput_gaussian import LowRankCoregionalization, LowRankCovariance
from .multivariate_gaussian import (
    MultivariateGaussianEngine,
    MultivariateGaussianState,
    covariance_from_parameters,
)


@dataclass
class LowRankCovarianceFit:
    """Result of fitting ``B = D + A A.T`` and diagonal residual covariance."""

    b: np.ndarray
    r: np.ndarray
    covariance: LowRankCovariance
    state: MultivariateGaussianState
    optimizer: object


def fit_low_rank_covariance(
    engine: MultivariateGaussianEngine,
    y,
    mean,
    *,
    rank: int,
    initial: LowRankCovariance | None = None,
    initial_r=None,
    loading_penalty: float = 0.0,
    minimum_variance: float = 1e-12,
    max_iterations: int = 100,
) -> LowRankCovarianceFit:
    """Fit low-rank-plus-diagonal ``B`` with strictly diagonal ``R``.

    The optional penalty is ``loading_penalty * ||A||_F**2``. Rank is fixed;
    held-out rank selection is intentionally kept outside this optimizer.
    """
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    if y.ndim != 2 or mean.shape != y.shape or len(y) != len(engine.kernel):
        raise ValueError("y and mean must have shape (n_samples, n_outputs)")
    if loading_penalty < 0.0 or not np.isfinite(loading_penalty):
        raise ValueError("loading_penalty must be finite and nonnegative")
    if not np.isfinite(minimum_variance) or minimum_variance <= 0.0:
        raise ValueError("minimum_variance must be finite and positive")
    q = y.shape[1]
    parameterization = LowRankCoregionalization(q, rank, minimum_variance)
    if initial is None:
        initial = parameterization.initialize(y - mean)
    if initial_r is None:
        initial_r = np.maximum(0.5 * np.var(y - mean, axis=0), minimum_variance)
    initial_r = np.asarray(initial_r, float)
    initial_r = np.maximum(initial_r, minimum_variance)
    if initial_r.shape != (q,) or not np.all(np.isfinite(initial_r)):
        raise ValueError("initial_r must contain q finite variances")
    initial_parameters = np.concatenate(
        [
            parameterization.encode(initial),
            0.5 * np.log(initial_r),
        ]
    )
    covariance_size = parameterization.n_parameters

    def evaluate(parameters):
        covariance, b_derivatives = parameterization.decode(parameters[:covariance_size])
        r, r_derivatives = covariance_from_parameters(
            parameters[covariance_size:], q, diagonal=True
        )
        try:
            state = engine.condition(y, mean, covariance.matrix, r)
        except (ValueError, np.linalg.LinAlgError):
            return float("inf"), np.zeros_like(parameters)
        gradient = state.covariance_gradient(b_derivatives, r_derivatives)
        loadings = covariance.loadings
        penalty = loading_penalty * np.sum(loadings**2)
        gradient[q:covariance_size] += 2.0 * loading_penalty * loadings.ravel()
        return state.negative_log_marginal_likelihood + penalty, gradient

    minimum_log_sd = 0.5 * np.log(minimum_variance)
    bounds = [(minimum_log_sd, 5.0)] * q + [(None, None)] * (q * rank) + [(minimum_log_sd, 5.0)] * q
    optimization = minimize(
        evaluate,
        initial_parameters,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iterations, "ftol": 1e-9, "gtol": 1e-6},
    )
    initial_objective = evaluate(initial_parameters)[0]
    chosen = (
        optimization.x
        if np.isfinite(optimization.fun) and optimization.fun <= initial_objective
        else initial_parameters
    )
    covariance, _ = parameterization.decode(chosen[:covariance_size])
    r, _ = covariance_from_parameters(chosen[covariance_size:], q, diagonal=True)
    state = engine.condition(y, mean, covariance.matrix, r)
    return LowRankCovarianceFit(covariance.matrix, r, covariance, state, optimization)
