"""Exact Gaussian post-selection refit for frozen boosted-tree leaf bases."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from .kernels import Kernel
from .multivariate_gaussian import checked_psd


def leaf_basis(updates, x):
    """Concatenate one-hot leaf memberships; tree structures are untouched."""
    x = np.asarray(x, float)
    blocks = []
    for update in updates:
        leaves = update.tree.apply(x)
        positions = np.searchsorted(update.leaf_ids, leaves)
        if np.any(positions >= len(update.leaf_ids)) or np.any(
            update.leaf_ids[positions] != leaves
        ):
            raise ValueError("tree produced a leaf absent from its frozen training structure")
        block = np.zeros((len(x), len(update.leaf_ids)))
        block[np.arange(len(x)), positions] = 1.0
        blocks.append(block)
    return np.concatenate(blocks, axis=1) if blocks else np.empty((len(x), 0))


@dataclass
class ProbabilisticLeafState:
    nll: float
    covariance: np.ndarray
    factor: tuple
    alpha: np.ndarray
    log_leaf_variance: float
    kernel_parameters: np.ndarray
    log_noise_multiplier: float


class ProbabilisticLeafGaussianRefit:
    """Conditional-on-structure exact Gaussian refit.

    y-base = Z beta + u + noise, beta~N(0,tau^2 I), u~N(0,K).
    Hyperparameters are fitted jointly by exact marginal likelihood. The base
    mean and learned shape of diagonal noise are fixed; a global noise
    multiplier is learned. This is not full tree-selection uncertainty.
    """

    def __init__(
        self, *, optimize_kernel=True, optimize_noise=True, max_iterations=100, jitter=1e-8
    ):
        self.optimize_kernel = bool(optimize_kernel)
        self.optimize_noise = bool(optimize_noise)
        self.max_iterations = int(max_iterations)
        self.jitter = float(jitter)

    def fit(
        self,
        y,
        base_mean,
        z,
        structured,
        kernel,
        kernel_parameters,
        noise_variances,
        *,
        initial_log_leaf_variance=-2.0,
    ):
        y = np.asarray(y, float).ravel()
        z = np.asarray(z, float)
        structured = np.asarray(structured, float)
        noise = np.asarray(noise_variances, float).ravel()
        if z.ndim != 2 or z.shape[0] != len(y) or z.shape[1] == 0:
            raise ValueError("z must be a nonempty leaf basis with one row per response")
        if structured.ndim != 2 or len(structured) != len(y):
            raise ValueError("structured representation has incompatible shape")
        if noise.shape != y.shape or not np.all(np.isfinite(noise) & (noise > 0)):
            raise ValueError("noise variances must be finite and positive")
        if not isinstance(kernel, Kernel):
            raise TypeError("kernel must implement the Kernel interface")
        parameters = kernel.validate_parameters(kernel_parameters)
        base_value = float(np.asarray(base_mean, float))
        base = np.full(len(y), base_value)
        if not np.all(np.isfinite(y)) or not np.isfinite(base_value):
            raise ValueError("y and base mean must be finite")
        self.y_train_, self.base_train_, self.z_train_ = y, base, z
        self.base_mean_ = base_value
        self.structured_train_, self.kernel_, self.noise_train_ = structured, kernel, noise
        start = [float(initial_log_leaf_variance)]
        bounds = [(-15.0, 5.0)]
        if self.optimize_kernel:
            start.extend(parameters)
            bounds.extend(kernel.parameter_bounds)
        if self.optimize_noise:
            start.append(0.0)
            bounds.append((-6.0, 6.0))
        start = np.asarray(start, float)

        def unpack(values):
            offset = 1
            kp = values[offset : offset + len(parameters)] if self.optimize_kernel else parameters
            offset += len(parameters) if self.optimize_kernel else 0
            log_noise = float(values[offset]) if self.optimize_noise else 0.0
            return float(values[0]), np.asarray(kp), log_noise

        def evaluate(values, keep=False):
            log_tau, kp, log_noise = unpack(values)
            leaf_cov = np.exp(log_tau) * (z @ z.T)
            kernel_cov = kernel.matrix(structured, structured, kp)
            noise_cov = np.exp(log_noise) * noise
            covariance = kernel_cov + leaf_cov + np.diag(noise_cov + self.jitter)
            factor = cho_factor((covariance + covariance.T) / 2, lower=True, check_finite=False)
            residual = y - base
            alpha = cho_solve(factor, residual, check_finite=False)
            logdet = 2 * np.log(np.diag(factor[0])).sum()
            nll = 0.5 * (residual @ alpha + logdet + len(y) * np.log(2 * np.pi)) + kernel.penalty(
                kp
            )
            precision = cho_solve(factor, np.eye(len(y)), check_finite=False)
            score = 0.5 * (precision - np.outer(alpha, alpha))
            derivatives = [leaf_cov]
            if self.optimize_kernel:
                derivatives.extend(kernel.derivatives(structured, kp))
            if self.optimize_noise:
                derivatives.append(np.diag(noise_cov))
            gradient = np.array([np.sum(score * derivative.T) for derivative in derivatives])
            # Kernel penalties are uncommon and may not expose derivatives.
            if self.optimize_kernel and kernel.penalty(kp) != 0:
                for index in range(len(kp)):
                    step = 1e-5 * max(1.0, abs(kp[index]))
                    left = kp.copy()
                    right = kp.copy()
                    left[index] -= step
                    right[index] += step
                    gradient[1 + index] += (kernel.penalty(right) - kernel.penalty(left)) / (
                        2 * step
                    )
            state = ProbabilisticLeafState(
                float(nll), covariance, factor, alpha, log_tau, kp, log_noise
            )
            return (float(nll), gradient, state) if keep else (float(nll), gradient)

        optimization = minimize(
            lambda value: evaluate(value),
            start,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": self.max_iterations, "ftol": 1e-11, "gtol": 1e-7},
        )
        initial = evaluate(start, keep=True)
        chosen = (
            optimization.x
            if np.isfinite(optimization.fun) and optimization.fun <= initial[0]
            else start
        )
        _, _, self.state_ = evaluate(chosen, keep=True)
        self.optimizer_ = optimization
        self.leaf_variance_ = float(np.exp(self.state_.log_leaf_variance))
        self.noise_multiplier_ = float(np.exp(self.state_.log_noise_multiplier))
        self.kernel_parameters_ = self.state_.kernel_parameters.copy()
        self.objective_and_gradient_ = lambda values: evaluate(np.asarray(values, float))
        return self

    @classmethod
    def from_estimator(cls, estimator, **kwargs):
        refit = cls(**kwargs)
        z = leaf_basis(estimator.mu_updates_, estimator.x_train_)
        _, eta = estimator.tabular_parameters(estimator.x_train_)
        return refit.fit(
            estimator.y_train_,
            estimator.base_mu_,
            z,
            estimator.spatial_train_,
            estimator.kernel,
            estimator.kernel_parameters_,
            np.exp(eta),
        )

    def posterior_leaf_coefficients(self):
        variance = self.leaf_variance_
        mean = variance * self.z_train_.T @ self.state_.alpha
        covariance = variance * np.eye(self.z_train_.shape[1]) - variance**2 * (
            self.z_train_.T @ cho_solve(self.state_.factor, self.z_train_, check_finite=False)
        )
        return mean, (covariance + covariance.T) / 2

    def predict_joint(self, z, structured, noise_variances, *, include_leaf_uncertainty=True):
        z = np.asarray(z, float)
        structured = np.asarray(structured, float)
        noise = np.asarray(noise_variances, float).ravel()
        if z.ndim != 2 or z.shape[1] != self.z_train_.shape[1] or len(z) != len(structured):
            raise ValueError("test basis or structured representation has incompatible shape")
        if noise.shape != (len(z),) or not np.all(np.isfinite(noise) & (noise > 0)):
            raise ValueError("test noise variances must be finite and positive")
        gp_cross = self.kernel_.matrix(structured, self.structured_train_, self.kernel_parameters_)
        leaf_cross = self.leaf_variance_ * z @ self.z_train_.T
        mean = np.full(len(z), self.base_mean_) + (gp_cross + leaf_cross) @ self.state_.alpha
        if include_leaf_uncertainty:
            cross = gp_cross + leaf_cross
            test = self.kernel_.matrix(structured, structured, self.kernel_parameters_)
            test += self.leaf_variance_ * z @ z.T
            mean = np.full(len(z), self.base_mean_) + cross @ self.state_.alpha
            covariance = test - cross @ cho_solve(self.state_.factor, cross.T, check_finite=False)
        else:
            # Hold beta at its joint posterior mean, then condition the GP
            # coherently under V0=K+D. Normal equations make this predictive
            # mean equal to the full joint posterior mean; only covariance differs.
            beta, _ = self.posterior_leaf_coefficients()
            train_kernel = self.kernel_.matrix(
                self.structured_train_, self.structured_train_, self.kernel_parameters_
            )
            train_kernel += np.diag(self.noise_multiplier_ * self.noise_train_ + self.jitter)
            base_factor = cho_factor(train_kernel, lower=True, check_finite=False)
            residual = self.y_train_ - self.base_train_ - self.z_train_ @ beta
            gp_alpha = cho_solve(base_factor, residual, check_finite=False)
            test = self.kernel_.matrix(structured, structured, self.kernel_parameters_)
            mean = np.full(len(z), self.base_mean_) + z @ beta + gp_cross @ gp_alpha
            covariance = test - gp_cross @ cho_solve(base_factor, gp_cross.T, check_finite=False)
        covariance += np.diag(self.noise_multiplier_ * noise)
        covariance = (covariance + covariance.T) / 2
        checked_psd(covariance, "probabilistic-leaf predictive covariance")
        return mean, covariance

    def predict_from_estimator(self, estimator, x, structured, *, include_leaf_uncertainty=True):
        z = leaf_basis(estimator.mu_updates_, x)
        _, eta = estimator.tabular_parameters(x)
        return self.predict_joint(
            z, structured, np.exp(eta), include_leaf_uncertainty=include_leaf_uncertainty
        )

    def predictive_variance_decomposition(self, z, structured, noise_variances):
        """Exact posterior variance pieces under the joint beta/u model.

        `cross` is twice Cov(z* beta, u*) and may be negative. The four
        returned vectors sum to the full predictive marginal variance.
        """
        z = np.asarray(z, float)
        structured = np.asarray(structured, float)
        noise = np.asarray(noise_variances, float).ravel()
        if z.ndim != 2 or z.shape[1] != self.z_train_.shape[1] or noise.shape != (len(z),):
            raise ValueError("test basis or noise has incompatible shape")
        k_cross = self.kernel_.matrix(structured, self.structured_train_, self.kernel_parameters_)
        k_test = self.kernel_.matrix(structured, structured, self.kernel_parameters_)
        solved_z = cho_solve(self.state_.factor, self.z_train_, check_finite=False)
        beta_cov = (
            self.leaf_variance_ * np.eye(z.shape[1])
            - self.leaf_variance_**2 * self.z_train_.T @ solved_z
        )
        beta_u_cov = (
            -self.leaf_variance_
            * self.z_train_.T
            @ cho_solve(self.state_.factor, k_cross.T, check_finite=False)
        )
        gp = np.diag(
            k_test - k_cross @ cho_solve(self.state_.factor, k_cross.T, check_finite=False)
        )
        leaf = np.einsum("ij,jk,ik->i", z, beta_cov, z)
        cross = 2 * np.einsum("ij,ji->i", z, beta_u_cov)
        residual = self.noise_multiplier_ * noise
        return dict(
            gp=gp, leaf=leaf, cross=cross, residual=residual, total=gp + leaf + cross + residual
        )
