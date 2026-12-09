"""Exact rank-one coregionalization with diagonal residual covariance.

Kernel-agnostic: callers supply a validated unit-diagonal PSD Gram matrix.
Rank one is a structural assumption, NOT shrinkage of structured correlations:
two nonzero loadings imply structured correlation +1 or -1.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, OptimizeResult

from .multivariate_gaussian import (
    MultivariateGaussianBoostRegressor,
    MultivariateGaussianState,
)


def canonical_loadings(loadings):
    """Fix the global sign by making the largest-magnitude loading positive."""
    a = np.asarray(loadings, float).copy()
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a)):
        raise ValueError("loadings must be a finite nonempty vector")
    if a[np.argmax(np.abs(a))] < 0:
        a = -a
    return a


def rank_one_covariance(loadings, log_residual_variances):
    """B, diagonal R and analytic derivatives wrt a_j and log r_j.

    dB/da_j = e_j a.T + a e_j.T; dR/dlog(r_j) = r_j e_j e_j.T.
    """
    a = np.asarray(loadings, float)
    eta = np.asarray(log_residual_variances, float)
    if (
        a.ndim != 1
        or not a.size
        or eta.shape != a.shape
        or not (np.all(np.isfinite(a)) and np.all(np.isfinite(eta)))
    ):
        raise ValueError("loadings and log residual variances must be matching finite vectors")
    q = len(a)
    identity = np.eye(q)
    db = np.stack([np.outer(e, a) + np.outer(a, e) for e in identity])
    r = np.exp(eta)
    dr = np.stack([rj * np.outer(e, e) for rj, e in zip(r, identity)])
    return np.outer(a, a), np.diag(r), db, dr


@dataclass
class RankOneCovarianceFit:
    loadings: np.ndarray
    b: np.ndarray
    r: np.ndarray
    state: MultivariateGaussianState
    optimizer: object
    attempts: list


def fit_rank_one_covariance(
    engine, y, mean, loadings, residual_variances, *, max_iterations=100, multistart=True
):
    """Exact ML with explicit null candidate and deterministic nonzero starts.

    a=0 is a stationary point even when a shared factor is useful. Always
    escape that initial point with a residual spectral start. Initial fits can
    also try axis-aligned starts to check competing factor directions.
    """
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    a = canonical_loadings(loadings)
    noise = np.asarray(residual_variances, float)
    if y.ndim != 2 or mean.shape != y.shape or y.shape[1] != len(a):
        raise ValueError("y and mean must have shape (n, number_of_loadings)")
    if noise.shape != a.shape or not np.all(np.isfinite(noise) & (noise > 0)):
        raise ValueError("residual variances must be finite and positive")
    engine.condition(y, mean, np.outer(a, a), np.diag(noise))
    q = len(a)
    residual = y - mean
    sample = residual.T @ residual / len(y)
    eigenvalues, eigenvectors = np.linalg.eigh(sample)
    spectral = canonical_loadings(eigenvectors[:, -1] * np.sqrt(max(eigenvalues[-1] * 0.5, 1e-6)))
    starts = [a]
    if multistart or np.linalg.norm(a) < 1e-6:
        starts.append(spectral)
    if multistart:
        starts.extend(np.eye(q) * np.sqrt(np.maximum(np.diag(sample) * 0.5, 1e-6)))

    def evaluate(parameters):
        b, r, db, dr = rank_one_covariance(parameters[:q], parameters[q:])
        try:
            state = engine.condition(y, mean, b, r)
        except (ValueError, np.linalg.LinAlgError):
            return float("inf"), np.zeros_like(parameters)
        return state.negative_log_marginal_likelihood, state.covariance_gradient(db, dr)

    # Include the unchanged state so a failed optimizer cannot worsen the fit.
    initial = np.concatenate([a, np.log(noise)])
    candidates = [(evaluate(initial)[0], initial, None)]
    attempts = []
    for start in starts:
        optimum = minimize(
            evaluate,
            np.concatenate([start, np.log(noise)]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None)] * q + [(-20.0, 10.0)] * q,
            options={"maxiter": max_iterations, "ftol": 1e-11, "gtol": 1e-7},
        )
        attempts.append(
            dict(success=bool(optimum.success), nll=float(optimum.fun), iterations=int(optimum.nit))
        )
        if np.isfinite(optimum.fun):
            candidates.append((float(optimum.fun), optimum.x, optimum))
    null_noise = np.clip(np.mean(residual**2, axis=0) - engine.jitter, np.exp(-20.0), np.exp(10.0))
    null_parameters = np.concatenate([np.zeros(q), np.log(null_noise)])
    null_nll = evaluate(null_parameters)[0]
    candidates.append(
        (
            null_nll,
            null_parameters,
            OptimizeResult(
                success=True,
                x=null_parameters,
                fun=null_nll,
                nit=0,
                message="exact zero-factor diagonal-noise candidate",
            ),
        )
    )
    value, parameters, optimum = min(candidates, key=lambda candidate: candidate[0])
    if optimum is None:
        optimum = OptimizeResult(
            success=False, x=parameters, fun=value, nit=0, message="retained initial covariance"
        )
    fitted_a = canonical_loadings(parameters[:q])
    b, r, _, _ = rank_one_covariance(fitted_a, parameters[q:])
    return RankOneCovarianceFit(fitted_a, b, r, engine.condition(y, mean, b, r), optimum, attempts)


class RankOneGaussianBoostRegressor(MultivariateGaussianBoostRegressor):
    """Joint mean-tree projection and rank-one GP, standardized on training Y.

    Public predictions, loadings_, b_, r_ are in original output units.
    state_ and *_standardized_ are in training-standardized units. The exact
    engine's state remains available for direct reference comparisons.
    """

    def __init__(self, *, standardize=True, **kwargs):
        if kwargs.get("correlation_ridge", 0.0) != 0:
            raise ValueError("rank-one structured correlations cannot use a Fisher-z penalty")
        if (
            kwargs.get("diagonal_covariances", False)
            or kwargs.get("diagonal_residual", True) is False
        ):
            raise ValueError("rank-one model requires shared B and diagonal residual covariance")
        kwargs.setdefault("fit_covariances", True)
        kwargs["diagonal_residual"] = True
        super().__init__(**kwargs)
        self.standardize = bool(standardize)

    def _fit_covariance_step(self, y, mean, state):
        fitted = fit_rank_one_covariance(
            self.engine_,
            y,
            mean,
            self._current_loadings,
            np.diag(state.r),
            max_iterations=self.covariance_max_iterations,
            multistart=self._covariance_fits == 0,
        )
        self._current_loadings = fitted.loadings
        self._covariance_fits += 1
        self.covariance_diagnostics_.append(fitted.attempts)
        return fitted

    def fit(self, x, y, kernel, *, loadings=None, residual_variances=None):
        y = np.asarray(y, float)
        if y.ndim != 2 or not np.all(np.isfinite(y)) or len(y) < 2:
            raise ValueError("y must be a finite (n,q) matrix with at least two rows")
        self.output_center_ = np.mean(y, axis=0) if self.standardize else np.zeros(y.shape[1])
        self.output_scale_ = np.std(y, axis=0) if self.standardize else np.ones(y.shape[1])
        self.output_scale_ = np.where(self.output_scale_ > 1e-12, self.output_scale_, 1.0)
        standardized = (y - self.output_center_) / self.output_scale_
        if loadings is None:
            covariance = np.atleast_2d(np.cov(standardized, rowvar=False, bias=True))
            values, vectors = np.linalg.eigh(covariance)
            a = vectors[:, -1] * np.sqrt(max(values[-1] * 0.5, 1e-6))
        else:
            a = np.asarray(loadings, float) / self.output_scale_
        if residual_variances is None:
            noise = np.maximum(0.5 * np.var(standardized, axis=0), 1e-6)
        else:
            noise = np.asarray(residual_variances, float) / self.output_scale_**2
        if noise.shape != (y.shape[1],) or not np.all(np.isfinite(noise) & (noise > 0)):
            raise ValueError("residual variances must be positive with one entry per output")
        b, r, _, _ = rank_one_covariance(a, np.log(noise))
        self._current_loadings = canonical_loadings(a)
        self._covariance_fits = 0
        self.covariance_diagnostics_ = []
        super().fit(x, standardized, kernel, b, r)
        self.loadings_standardized_ = self._current_loadings.copy()
        self.loadings_ = self.loadings_standardized_ * self.output_scale_
        self.b_standardized_, self.r_standardized_ = self.state_.b, self.state_.r
        scale = self.output_scale_
        self.b_ = self.b_standardized_ * scale[:, None] * scale[None, :]
        self.r_ = self.r_standardized_ * scale[:, None] * scale[None, :]
        return self

    def tabular_mean(self, x):
        return self.output_center_ + super().tabular_mean(x) * self.output_scale_

    def predict(self, x, cross_kernel, test_kernel, *, include_noise=True):
        mean, covariance = self.state_.predict(
            super().tabular_mean(x), cross_kernel, test_kernel, include_noise=include_noise
        )
        scale = np.tile(self.output_scale_, len(mean))
        return self.output_center_ + mean * self.output_scale_, covariance * scale[:, None] * scale[
            None, :
        ]
