"""Exact Gaussian and fixed-predictor Fisher-Laplace inference engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .response_families import ResponseFamily


LOG_2PI = float(np.log(2.0 * np.pi))


def _vector(value, name: str) -> np.ndarray:
    output = np.asarray(value, dtype=float).ravel()
    if not np.all(np.isfinite(output)):
        raise ValueError(f"{name} must be finite")
    return output


def _kernel(value, size: int, jitter: float):
    kernel = np.asarray(value, dtype=float)
    if kernel.shape != (size, size):
        raise ValueError("kernel must be square with one row per observation")
    kernel = 0.5 * (kernel + kernel.T)
    factor = cho_factor(kernel + jitter * np.eye(size), lower=True, check_finite=False)
    stabilized = kernel + jitter * np.eye(size)
    precision = cho_solve(factor, np.eye(size), check_finite=False)
    log_determinant = float(2.0 * np.log(np.diag(factor[0])).sum())
    return stabilized, precision, log_determinant


@dataclass(frozen=True)
class LatentInferenceResult:
    negative_log_marginal_likelihood: float
    latent_mode: np.ndarray
    latent_covariance: np.ndarray
    kernel: np.ndarray
    kernel_precision: np.ndarray
    converged: bool
    n_iterations: int
    posterior_objective: float = float("nan")
    gradient_norm: float = float("nan")
    initialization: str = "unspecified"

    def latent_predictive(
        self, cross_kernel: np.ndarray, test_kernel: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        cross = np.asarray(cross_kernel, float)
        test = np.asarray(test_kernel, float)
        if cross.ndim != 2 or cross.shape[1] != self.latent_mode.size:
            raise ValueError("cross_kernel has incompatible shape")
        if test.shape != (cross.shape[0], cross.shape[0]):
            raise ValueError("test_kernel has incompatible shape")
        projection = cross @ self.kernel_precision
        mean = projection @ self.latent_mode
        covariance = (
            test - projection @ cross.T + projection @ self.latent_covariance @ projection.T
        )
        return mean, 0.5 * (covariance + covariance.T)


class LatentInference(ABC):
    @abstractmethod
    def fit(
        self,
        family: ResponseFamily,
        y,
        location,
        log_variance,
        kernel,
        initial_latent=None,
    ):
        """Fit the latent approximation for fixed response predictors."""


class ExactGaussianInference(LatentInference):
    """Analytic latent-Gaussian inference for Gaussian observations."""

    def __init__(self, jitter: float = 1e-8):
        self.jitter = float(jitter)

    def fit(self, family, y, location, log_variance, kernel, initial_latent=None):
        if getattr(family, "name", None) != "gaussian":
            raise TypeError("ExactGaussianInference requires GaussianResponseFamily")
        y = _vector(y, "y")
        location = _vector(location, "location")
        log_variance = _vector(log_variance, "log_variance")
        if not (y.size == location.size == log_variance.size):
            raise ValueError("response vectors must have equal lengths")
        stabilized, kernel_precision, _ = _kernel(kernel, y.size, self.jitter)
        covariance = stabilized + np.diag(np.exp(log_variance))
        factor = cho_factor(covariance, lower=True, check_finite=False)
        residual = y - location
        alpha = cho_solve(factor, residual, check_finite=False)
        covariance_precision_kernel = cho_solve(factor, stabilized, check_finite=False)
        latent_mode = stabilized @ alpha
        latent_covariance = stabilized - stabilized @ covariance_precision_kernel
        log_determinant = float(2.0 * np.log(np.diag(factor[0])).sum())
        nll = 0.5 * (residual @ alpha + log_determinant + y.size * LOG_2PI)
        return LatentInferenceResult(
            float(nll),
            latent_mode,
            0.5 * (latent_covariance + latent_covariance.T),
            stabilized,
            kernel_precision,
            True,
            0,
            posterior_objective=float("nan"),
            gradient_norm=0.0,
            initialization="analytic",
        )


class FisherLaplaceInference(LatentInference):
    """Fisher-stabilized Laplace approximation for fixed predictors.

    The posterior mode maximizes the true conditional likelihood plus Gaussian
    prior.  The approximation metric uses the positive expected Fisher
    information rather than a potentially indefinite observed Hessian.
    """

    def __init__(self, jitter: float = 1e-8, max_iterations: int = 200, tolerance: float = 1e-9):
        self.jitter = float(jitter)
        self.max_iterations = int(max_iterations)
        self.tolerance = float(tolerance)

    def fit(self, family, y, location, log_variance, kernel, initial_latent=None):
        y = _vector(y, "y")
        location = _vector(location, "location")
        log_variance = _vector(log_variance, "log_variance")
        if not (y.size == location.size == log_variance.size):
            raise ValueError("response vectors must have equal lengths")
        stabilized, kernel_precision, log_kernel_determinant = _kernel(kernel, y.size, self.jitter)
        kernel_cholesky = np.linalg.cholesky(stabilized)

        def objective(white_latent):
            latent = kernel_cholesky @ white_latent
            conditional_location = location + latent
            return float(
                -np.sum(family.log_likelihood(y, conditional_location, log_variance))
                + 0.5 * white_latent @ white_latent
            )

        def gradient(white_latent):
            latent = kernel_cholesky @ white_latent
            conditional_location = location + latent
            score = family.score(y, conditional_location, log_variance).location
            return white_latent - kernel_cholesky.T @ score

        # Gaussian working posterior is a useful comparator, not a privileged mode.
        working_covariance = stabilized + np.diag(np.exp(log_variance))
        working_factor = cho_factor(working_covariance, lower=True, check_finite=False)
        initial = stabilized @ cho_solve(working_factor, y - location, check_finite=False)
        initial_white = np.linalg.solve(kernel_cholesky, initial)

        def fisher_score(start):
            white = np.asarray(start, float).copy()
            converged = False
            iteration = 0
            for iteration in range(1, self.max_iterations + 1):
                latent = kernel_cholesky @ white
                conditional_location = location + latent
                fisher = family.expected_fisher(
                    conditional_location, log_variance
                ).location_location
                metric = np.eye(y.size) + (
                    kernel_cholesky.T @ (np.maximum(fisher, 1e-12)[:, None] * kernel_cholesky)
                )
                metric_factor = cho_factor(metric, lower=True, check_finite=False)
                current_gradient = gradient(white)
                gradient_norm = float(np.linalg.norm(current_gradient, ord=np.inf))
                if gradient_norm <= self.tolerance:
                    converged = True
                    break
                direction = -cho_solve(metric_factor, current_gradient, check_finite=False)
                directional_derivative = float(current_gradient @ direction)
                current_objective = objective(white)
                step = 1.0
                accepted = False
                for _ in range(40):
                    candidate = white + step * direction
                    if objective(candidate) <= (
                        current_objective + 1e-4 * step * directional_derivative
                    ):
                        white = candidate
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    break
                if float(np.linalg.norm(step * direction, ord=np.inf)) <= max(
                    1e-12, self.tolerance * 1e-3
                ):
                    break
            final_gradient_norm = float(np.linalg.norm(gradient(white), ord=np.inf))
            converged = bool(converged or final_gradient_norm <= max(self.tolerance, 1e-7))
            return {
                "white": white,
                "objective": objective(white),
                "gradient_norm": final_gradient_norm,
                "converged": converged,
                "iterations": iteration,
            }

        if initial_latent is None:
            starts = (
                ("zero", np.zeros(y.size)),
                ("gaussian_working", initial_white),
            )
        else:
            supplied = _vector(initial_latent, "initial_latent")
            if supplied.size != y.size:
                raise ValueError("initial_latent has incompatible length")
            starts = (
                (
                    "user",
                    np.linalg.solve(kernel_cholesky, supplied),
                ),
            )
        solutions = [(name, fisher_score(start)) for name, start in starts]
        initialization, optimum = min(solutions, key=lambda item: float(item[1]["objective"]))
        latent_mode = kernel_cholesky @ optimum["white"]
        conditional_location = location + latent_mode
        fisher = family.expected_fisher(conditional_location, log_variance).location_location
        metric = kernel_precision + np.diag(np.maximum(fisher, 1e-12))
        metric_factor = cho_factor(metric, lower=True, check_finite=False)
        latent_covariance = cho_solve(metric_factor, np.eye(y.size), check_finite=False)
        log_metric_determinant = float(2.0 * np.log(np.diag(metric_factor[0])).sum())
        approximate_nll = (
            float(optimum["objective"])
            + 0.5 * log_kernel_determinant
            + 0.5 * log_metric_determinant
        )
        return LatentInferenceResult(
            float(approximate_nll),
            latent_mode,
            0.5 * (latent_covariance + latent_covariance.T),
            stabilized,
            kernel_precision,
            bool(optimum["converged"]),
            int(optimum["iterations"]),
            posterior_objective=float(optimum["objective"]),
            gradient_norm=float(optimum["gradient_norm"]),
            initialization=initialization,
        )
