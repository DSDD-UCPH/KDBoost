"""Exact arbitrary-output Gaussian covariance models and Kronecker solver.

Arrays use observation-major ordering: flattening an ``(n, q)`` array places
all ``q`` outputs for observation 0 first.  The covariance is therefore
``kron(K, B) + kron(I_n, R)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .multivariate_gaussian import (
    MultivariateGaussianBoostRegressor,
    MultivariateGaussianState,
    checked_psd,
    covariance_from_parameters,
    covariance_parameters,
)


MINIMUM_STANDARD_DEVIATION = 1e-6


@dataclass(frozen=True)
class LowRankCovariance:
    """Invariant covariance representation ``B = diag(delta**2) + A A.T``."""

    delta: np.ndarray
    loadings: np.ndarray

    @property
    def matrix(self) -> np.ndarray:
        return np.diag(self.delta**2) + self.loadings @ self.loadings.T

    @property
    def rank(self) -> int:
        return self.loadings.shape[1]


class LowRankCoregionalization:
    """Unconstrained parameterization of low-rank-plus-diagonal ``B``.

    The first ``q`` parameters are log standard deviations ``delta`` and the
    remaining parameters contain row-major entries of the ``q by rank``
    loading matrix. Only the resulting covariance is scientifically
    identifiable; loading columns must not be interpreted individually.
    """

    def __init__(
        self,
        n_outputs: int,
        rank: int,
        minimum_variance: float = MINIMUM_STANDARD_DEVIATION**2,
    ):
        if n_outputs < 1 or not 0 <= rank <= n_outputs:
            raise ValueError("rank must lie between zero and n_outputs")
        if not np.isfinite(minimum_variance) or minimum_variance <= 0.0:
            raise ValueError("minimum_variance must be finite and positive")
        self.n_outputs = int(n_outputs)
        self.rank = int(rank)
        self.minimum_variance = float(minimum_variance)

    @property
    def n_parameters(self) -> int:
        return self.n_outputs * (self.rank + 1)

    def encode(self, covariance: LowRankCovariance) -> np.ndarray:
        """Encode positive specific scales and loadings as one vector."""
        delta = np.asarray(covariance.delta, float)
        loadings = np.asarray(covariance.loadings, float)
        if delta.shape != (self.n_outputs,) or loadings.shape != (self.n_outputs, self.rank):
            raise ValueError("low-rank covariance dimensions do not match")
        if np.any(delta < np.sqrt(self.minimum_variance)) or not np.all(np.isfinite(delta)):
            raise ValueError("delta variances must satisfy minimum_variance")
        if not np.all(np.isfinite(loadings)):
            raise ValueError("loadings must be finite")
        return np.concatenate([np.log(delta), loadings.ravel()])

    def decode(self, parameters) -> tuple[LowRankCovariance, np.ndarray]:
        """Return the covariance representation and analytic ``dB/dtheta``."""
        parameters = np.asarray(parameters, float)
        if parameters.shape != (self.n_parameters,) or not np.all(np.isfinite(parameters)):
            raise ValueError("invalid low-rank covariance parameters")
        delta = np.exp(parameters[: self.n_outputs])
        loadings = parameters[self.n_outputs :].reshape(self.n_outputs, self.rank)
        covariance = LowRankCovariance(delta, loadings)
        derivatives = []
        for output in range(self.n_outputs):
            derivative = np.zeros((self.n_outputs, self.n_outputs))
            derivative[output, output] = 2.0 * delta[output] ** 2
            derivatives.append(derivative)
        for output in range(self.n_outputs):
            for factor in range(self.rank):
                basis = np.zeros(self.n_outputs)
                basis[output] = 1.0
                column = loadings[:, factor]
                derivatives.append(np.outer(basis, column) + np.outer(column, basis))
        return covariance, np.asarray(derivatives)

    def initialize(self, residuals, shared_fraction: float = 0.5) -> LowRankCovariance:
        """Initialize from a regularized empirical residual covariance."""
        residuals = np.asarray(residuals, float)
        if residuals.ndim != 2 or residuals.shape[1] != self.n_outputs:
            raise ValueError("residuals must have shape (n_samples, n_outputs)")
        if len(residuals) < 2 or not np.all(np.isfinite(residuals)):
            raise ValueError("at least two finite residual observations are required")
        if not 0.0 <= shared_fraction <= 1.0:
            raise ValueError("shared_fraction must lie in [0, 1]")
        empirical = np.atleast_2d(np.cov(residuals, rowvar=False, ddof=1))
        empirical = (empirical + empirical.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(empirical)
        order = np.argsort(eigenvalues)[::-1][: self.rank]
        retained = np.maximum(eigenvalues[order], 0.0) * shared_fraction
        loadings = (
            eigenvectors[:, order] * np.sqrt(retained)
            if self.rank
            else np.zeros((self.n_outputs, 0))
        )
        specific_variance = np.diag(empirical) - np.diag(loadings @ loadings.T)
        floor = self.minimum_variance
        delta = np.sqrt(np.maximum(specific_variance, floor))
        return LowRankCovariance(delta, loadings)


class DiagonalCoregionalization(LowRankCoregionalization):
    """Diagonal output covariance, equivalent to shared rank zero."""

    def __init__(self, n_outputs: int):
        super().__init__(n_outputs, rank=0)


class FullCoregionalization:
    """Unrestricted Cholesky parameterization for small-output references."""

    def __init__(self, n_outputs: int):
        if n_outputs < 1:
            raise ValueError("n_outputs must be positive")
        self.n_outputs = int(n_outputs)

    @property
    def n_parameters(self) -> int:
        return self.n_outputs * (self.n_outputs + 1) // 2

    def encode(self, b) -> np.ndarray:
        """Encode a positive-definite output covariance."""
        if np.asarray(b).shape != (self.n_outputs, self.n_outputs):
            raise ValueError("B dimensions do not match n_outputs")
        return covariance_parameters(b)

    def decode(self, parameters) -> tuple[np.ndarray, np.ndarray]:
        """Return unrestricted ``B`` and analytic parameter derivatives."""
        return covariance_from_parameters(parameters, self.n_outputs)


class StructuredKroneckerGaussianSolver:
    """Exact solver for ``K kron B + I kron diag(r)`` without an ``nq`` matrix."""

    def __init__(self, kernel, b, residual_variance, *, jitter: float = 1e-8):
        self.kernel = checked_psd(kernel, "observation Gram matrix")
        self.b = checked_psd(b, "B")
        residual_variance = np.asarray(residual_variance, float)
        q = self.b.shape[0]
        if residual_variance.shape != (q,) or np.any(residual_variance <= 0.0):
            raise ValueError("residual_variance must contain q positive values")
        if not np.all(np.isfinite(residual_variance)) or jitter < 0.0:
            raise ValueError("residual variance and jitter must be finite")
        self.n, self.q = len(self.kernel), q
        self.residual_variance = residual_variance
        self.effective_residual_variance = residual_variance + float(jitter)
        self.residual_sd = np.sqrt(self.effective_residual_variance)
        whitened_b = self.b / np.outer(self.residual_sd, self.residual_sd)
        self.output_eigenvalues, self.output_eigenvectors = np.linalg.eigh(whitened_b)
        self.kernel_eigenvalues, self.kernel_eigenvectors = np.linalg.eigh(self.kernel)
        self.denominator = 1.0 + np.outer(self.kernel_eigenvalues, self.output_eigenvalues)
        if np.any(self.denominator <= 0.0):
            raise np.linalg.LinAlgError("transformed covariance is not positive definite")

    def solve(self, rhs):
        """Apply the exact precision to one vector or a matrix of vectors."""
        rhs = np.asarray(rhs, float)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.n * self.q:
            raise ValueError("rhs must have leading dimension n*q")
        values = rhs.reshape(self.n, self.q, -1) / self.residual_sd[None, :, None]
        transformed = np.einsum(
            "ni,nqk,qj->ijk",
            self.kernel_eigenvectors,
            values,
            self.output_eigenvectors,
        )
        transformed /= self.denominator[:, :, None]
        solved = np.einsum(
            "ni,ijk,qj->nqk",
            self.kernel_eigenvectors,
            transformed,
            self.output_eigenvectors,
        )
        solved /= self.residual_sd[None, :, None]
        return solved.reshape(rhs.shape)

    apply_precision = solve

    def quadratic_form(self, vector) -> float:
        """Return ``vector.T @ V^-1 @ vector``."""
        vector = np.asarray(vector, float).ravel()
        return float(vector @ self.solve(vector))

    def log_determinant(self) -> float:
        """Return the exact covariance log determinant."""
        return float(
            self.n * np.log(self.effective_residual_variance).sum() + np.log(self.denominator).sum()
        )

    def gaussian_nll(self, residual) -> float:
        """Return the exact Gaussian negative log likelihood."""
        residual = np.asarray(residual, float).ravel()
        if residual.shape != (self.n * self.q,):
            raise ValueError("residual must contain n*q entries")
        return float(
            0.5
            * (
                self.quadratic_form(residual)
                + self.log_determinant()
                + self.n * self.q * np.log(2.0 * np.pi)
            )
        )


class DenseMultiOutputGaussianSolver:
    """Dense ``nq`` Cholesky reference for validating structured solvers."""

    def __init__(self, kernel, b, residual_variance, *, jitter: float = 1e-8):
        kernel = checked_psd(kernel, "observation Gram matrix")
        b = checked_psd(b, "B")
        residual_variance = np.asarray(residual_variance, float)
        if residual_variance.shape != (len(b),) or np.any(residual_variance <= 0.0):
            raise ValueError("residual_variance must contain q positive values")
        self.n, self.q = len(kernel), len(b)
        self.covariance = np.kron(kernel, b) + np.kron(np.eye(self.n), np.diag(residual_variance))
        self.covariance += float(jitter) * np.eye(self.n * self.q)
        self.factor = cho_factor(self.covariance, lower=True)

    def solve(self, rhs):
        """Apply the dense reference precision."""
        return cho_solve(self.factor, np.asarray(rhs, float))

    apply_precision = solve

    def quadratic_form(self, vector) -> float:
        vector = np.asarray(vector, float).ravel()
        return float(vector @ self.solve(vector))

    def log_determinant(self) -> float:
        return float(2.0 * np.log(np.diag(self.factor[0])).sum())

    def gaussian_nll(self, residual) -> float:
        residual = np.asarray(residual, float).ravel()
        return float(
            0.5
            * (
                self.quadratic_form(residual)
                + self.log_determinant()
                + residual.size * np.log(2.0 * np.pi)
            )
        )


def covariance_correlation(b) -> np.ndarray:
    """Return the correlation matrix implied by a positive covariance matrix."""
    b = checked_psd(b, "B", positive=True)
    scale = np.sqrt(np.diag(b))
    return b / np.outer(scale, scale)


def effective_rank(matrix) -> float:
    """Return entropy effective rank, ``exp(-sum p log p)``."""
    eigenvalues = np.maximum(np.linalg.eigvalsh(checked_psd(matrix)), 0.0)
    if eigenvalues.sum() == 0.0:
        return 0.0
    probabilities = eigenvalues / eigenvalues.sum()
    positive = probabilities > 0.0
    return float(np.exp(-np.sum(probabilities[positive] * np.log(probabilities[positive]))))


def predictive_blocks(
    state: MultivariateGaussianState, mean, cross_kernel, test_kernel, *, include_noise: bool = True
):
    """Predict means and per-observation covariance blocks without full allocation."""
    mean = np.asarray(mean, float)
    cross_kernel = np.asarray(cross_kernel, float)
    test_kernel = np.asarray(test_kernel, float)
    n_test, q = mean.shape
    if q != state.q or cross_kernel.shape != (n_test, state.n):
        raise ValueError("predictive dimensions do not match training state")
    if test_kernel.shape != (n_test, n_test):
        raise ValueError("test kernel must have shape (n_test, n_test)")
    covariance_cross = np.kron(cross_kernel, state.b)
    predicted_mean = mean + (covariance_cross @ state.alpha).reshape(mean.shape)
    blocks = np.empty((n_test, q, q))
    for observation in range(n_test):
        cross = np.kron(cross_kernel[observation : observation + 1], state.b)
        block = test_kernel[observation, observation] * state.b
        block -= cross @ state.solve(cross.T)
        if include_noise:
            block += state.r
        blocks[observation] = (block + block.T) / 2.0
    return predicted_mean, np.diagonal(blocks, axis1=1, axis2=2), blocks


class LowRankGaussianBoostRegressor(MultivariateGaussianBoostRegressor):
    """Arbitrary-output Gaussian boosting with ``B = D + A A.T`` and diagonal R."""

    def __init__(
        self,
        *,
        rank: int = 1,
        loading_penalty: float = 0.0,
        minimum_variance: float = MINIMUM_STANDARD_DEVIATION**2,
        **kwargs,
    ):
        if rank < 0 or loading_penalty < 0.0:
            raise ValueError("rank and loading_penalty must be nonnegative")
        if not np.isfinite(minimum_variance) or minimum_variance <= 0.0:
            raise ValueError("minimum_variance must be finite and positive")
        kwargs["diagonal_residual"] = True
        kwargs["fit_covariances"] = True
        super().__init__(**kwargs)
        self.rank = int(rank)
        self.loading_penalty = float(loading_penalty)
        self.minimum_variance = float(minimum_variance)

    def _fit_covariance_step(self, y, mean, state):
        from .multioutput_optimization import fit_low_rank_covariance

        fitted = fit_low_rank_covariance(
            self.engine_,
            y,
            mean,
            rank=self.rank,
            initial=getattr(self, "low_rank_covariance_", None),
            initial_r=np.diag(state.r),
            loading_penalty=self.loading_penalty,
            minimum_variance=self.minimum_variance,
            max_iterations=self.covariance_max_iterations,
        )
        self.low_rank_covariance_ = fitted.covariance
        return fitted

    def _covariance_penalty(self, b):
        del b
        return self.loading_penalty * np.sum(self.low_rank_covariance_.loadings**2)

    def fit(self, x, y, kernel, b=None, r=None):
        y = np.asarray(y, float)
        if y.ndim != 2 or self.rank > y.shape[1]:
            raise ValueError("rank cannot exceed the number of outputs")
        model = LowRankCoregionalization(y.shape[1], self.rank, self.minimum_variance)
        initial = model.initialize(y - np.mean(y, axis=0), shared_fraction=0.5)
        self.low_rank_covariance_ = initial
        if b is None:
            b = initial.matrix
        if r is None:
            r = np.diag(np.maximum(0.5 * np.var(y, axis=0), 1e-6))
        super().fit(x, y, kernel, b, r)
        self.delta_ = self.low_rank_covariance_.delta
        self.loadings_ = self.low_rank_covariance_.loadings
        self.covariance_diagnostics_ = {
            "B": self.b_.copy(),
            "correlation": covariance_correlation(self.b_),
            "eigenvalues": np.linalg.eigvalsh(self.b_),
            "effective_rank": effective_rank(self.b_),
            "R_diagonal": np.diag(self.r_).copy(),
            "configured_shared_rank": self.rank,
        }
        return self

    def predict_blocks(self, x, cross_kernel, test_kernel, *, include_noise=True):
        """Return mean, marginal variance, and ``(n_test,q,q)`` covariance blocks."""
        return predictive_blocks(
            self.state_,
            self.tabular_mean(x),
            cross_kernel,
            test_kernel,
            include_noise=include_noise,
        )

    def predict_distribution(
        self, x, cross_kernel, test_kernel, *, include_noise=True, full_covariance=False
    ):
        """Predict compact covariance blocks, or the full joint covariance.

        ``full_covariance=False`` avoids allocating an ``(n_test*q)^2`` array.
        The inherited ``predict`` method retains its historical full-covariance
        behavior for backward compatibility.
        """
        if full_covariance:
            mean, covariance = self.predict(
                x, cross_kernel, test_kernel, include_noise=include_noise
            )
            marginal = np.diag(covariance).reshape(len(mean), -1)
            blocks = np.stack(
                [
                    covariance[
                        i * mean.shape[1] : (i + 1) * mean.shape[1],
                        i * mean.shape[1] : (i + 1) * mean.shape[1],
                    ]
                    for i in range(len(mean))
                ]
            )
            return mean, marginal, blocks, covariance
        mean, marginal, blocks = self.predict_blocks(
            x, cross_kernel, test_kernel, include_noise=include_noise
        )
        return mean, marginal, blocks


@dataclass
class RankSelectionResult:
    """Models and validation joint NLPDs from fixed candidate ranks."""

    selected_rank: int
    best_rank: int
    selection_tolerance: float
    scores: dict[int, float]
    models: dict[int, LowRankGaussianBoostRegressor]


def select_rank_by_joint_nlpd(
    x_train,
    y_train,
    kernel_train,
    x_validation,
    y_validation,
    kernel_cross,
    kernel_validation,
    *,
    candidate_ranks=(0, 1, 2, 3),
    selection_tolerance=0.0,
    model_kwargs=None,
) -> RankSelectionResult:
    """Select a fixed shared rank using validation joint predictive density.

    Inputs must already be transformed using training-only preprocessing. The
    validation responses are used only for scoring, never for fitting.
    """
    y_train = np.asarray(y_train, float)
    y_validation = np.asarray(y_validation, float)
    if y_train.ndim != 2 or y_validation.ndim != 2:
        raise ValueError("responses must be two-dimensional")
    if y_train.shape[1] != y_validation.shape[1]:
        raise ValueError("training and validation outputs must match")
    ranks = sorted(set(int(rank) for rank in candidate_ranks))
    if not ranks or ranks[0] < 0 or ranks[-1] > y_train.shape[1]:
        raise ValueError("candidate ranks must lie between zero and n_outputs")
    if selection_tolerance < 0.0 or not np.isfinite(selection_tolerance):
        raise ValueError("selection_tolerance must be finite and nonnegative")
    settings = {} if model_kwargs is None else dict(model_kwargs)
    scores, models = {}, {}
    for rank in ranks:
        model = LowRankGaussianBoostRegressor(rank=rank, **settings).fit(
            x_train, y_train, kernel_train
        )
        mean, covariance = model.predict(x_validation, kernel_cross, kernel_validation)
        residual = (y_validation - mean).ravel()
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0.0:
            raise np.linalg.LinAlgError("validation covariance is not positive definite")
        scores[rank] = float(
            0.5
            * (
                residual @ np.linalg.solve(covariance, residual)
                + logdet
                + residual.size * np.log(2.0 * np.pi)
            )
            / len(y_validation)
        )
        models[rank] = model
    best_rank = min(ranks, key=scores.get)
    threshold = scores[best_rank] + selection_tolerance
    selected_rank = min(rank for rank in ranks if scores[rank] <= threshold)
    return RankSelectionResult(selected_rank, best_rank, float(selection_tolerance), scores, models)
