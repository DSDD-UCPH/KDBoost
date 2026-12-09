"""Experimental fixed-scale, fixed-kernel Fisher-Laplace mean boosting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.tree import DecisionTreeRegressor

from .correlated_fisher_spatial import (
    TreeUpdate,
    covariance_aware_tree,
    fisher_project,
    membership_matrix,
)
from .latent_inference import FisherLaplaceInference, LatentInferenceResult
from .kernels import Kernel
from .response_families import ResponseFamily, StudentTResponseFamily


@dataclass(frozen=True)
class MarginalMeanGeometry:
    """Fisher-Laplace gradient and approximate marginal Fisher metric."""

    gradient: np.ndarray
    metric: np.ndarray
    conditional_fisher: np.ndarray


@dataclass(frozen=True)
class MarginalScaleGeometry:
    """Fisher-Laplace scale gradient and moment-matched marginal metric."""

    gradient: np.ndarray
    metric: np.ndarray
    conditional_fisher: np.ndarray


@dataclass(frozen=True)
class FisherLaplaceKernelGeometry:
    """Kernel score, Fisher metric, and scale--kernel cross-information."""

    gradient: np.ndarray
    metric: np.ndarray
    scale_cross: np.ndarray


def _variance_multiplier(family: ResponseFamily) -> float:
    if family.name == "gaussian":
        return 1.0
    if family.name == "student_t":
        nu = float(getattr(family, "degrees_of_freedom"))
        return nu / (nu - 2.0)
    raise NotImplementedError(
        "marginal covariance geometry is implemented only for Gaussian and Student-t"
    )


def fisher_laplace_kernel_geometry(
    family: ResponseFamily,
    result: LatentInferenceResult,
    log_variance: np.ndarray,
    kernel_derivatives: np.ndarray,
) -> FisherLaplaceKernelGeometry:
    """Differentiate the Fisher-Laplace objective with respect to a kernel.

    The score is the analytic derivative of the complete approximation.  The
    Fisher and scale cross-block use the same moment-matched marginal
    covariance as the Stage-5 scale metric.  For a Gaussian response all three
    quantities reduce to the exact marginal Gaussian expressions.
    """
    eta = np.asarray(log_variance, float).ravel()
    derivatives = np.asarray(kernel_derivatives, float)
    if derivatives.ndim != 3 or derivatives.shape[1:] != result.kernel.shape:
        raise ValueError("kernel_derivatives have incompatible shape")
    kernel_precision = result.kernel_precision
    alpha = kernel_precision @ result.latent_mode
    objective_precision = (
        kernel_precision - kernel_precision @ result.latent_covariance @ kernel_precision
    )
    score_matrix = 0.5 * (objective_precision - np.outer(alpha, alpha))
    gradient = np.einsum("ij,kji->k", score_matrix, derivatives)

    marginal_noise = _variance_multiplier(family) * np.exp(eta)
    covariance = result.kernel + np.diag(marginal_noise)
    precision = np.linalg.inv(0.5 * (covariance + covariance.T))
    precision_derivatives = np.einsum("ij,kjl,lm->kim", precision, derivatives, precision)
    metric = 0.5 * np.einsum("kij,lji->kl", derivatives, precision_derivatives)
    scale_cross = (
        0.5
        * marginal_noise[:, None]
        * np.stack([np.diag(value) for value in precision_derivatives], axis=1)
    )
    return FisherLaplaceKernelGeometry(gradient, 0.5 * (metric + metric.T), scale_cross)


def profile_fisher_laplace_scale_geometry(
    scale: MarginalScaleGeometry,
    kernel: FisherLaplaceKernelGeometry,
    ridge: float = 1e-4,
) -> MarginalScaleGeometry:
    """Profile the scale score and metric against kernel parameters."""
    stabilized = kernel.metric + float(ridge) * np.eye(kernel.metric.shape[0])
    score_correction = np.linalg.solve(stabilized, kernel.gradient)
    cross_correction = np.linalg.solve(stabilized, kernel.scale_cross.T)
    gradient = scale.gradient - kernel.scale_cross @ score_correction
    metric = scale.metric - kernel.scale_cross @ cross_correction
    metric = 0.5 * (metric + metric.T)
    minimum = float(np.linalg.eigvalsh(metric)[0])
    if minimum < 1e-10:
        metric += (1e-10 - minimum) * np.eye(metric.shape[0])
    return MarginalScaleGeometry(gradient, metric, scale.conditional_fisher)


def optimize_fisher_laplace_kernel(
    family: ResponseFamily,
    inference: FisherLaplaceInference,
    y: np.ndarray,
    mean: np.ndarray,
    log_variance: np.ndarray,
    structured: np.ndarray,
    kernel: Kernel,
    parameters: np.ndarray,
    *,
    max_iterations: int = 25,
):
    """Optimize differentiable kernel parameters for fixed predictors."""
    values = kernel.validate_parameters(parameters)
    cache = {}

    def evaluate(candidate):
        key = np.asarray(candidate, float).tobytes()
        if key not in cache:
            covariance = kernel.matrix(structured, structured, candidate)
            state = inference.fit(family, y, mean, log_variance, covariance)
            geometry = fisher_laplace_kernel_geometry(
                family,
                state,
                log_variance,
                kernel.derivatives(structured, candidate),
            )
            cache[key] = (state, geometry)
        return cache[key]

    def penalty_gradient(candidate):
        candidate = np.asarray(candidate, float)
        output = np.empty(candidate.size)
        for index in range(candidate.size):
            step = 1e-5 * max(1.0, abs(candidate[index]))
            left = candidate.copy()
            left[index] -= step
            right = candidate.copy()
            right[index] += step
            output[index] = (kernel.penalty(right) - kernel.penalty(left)) / (2.0 * step)
        return output

    result = minimize(
        lambda candidate: (
            evaluate(candidate)[0].negative_log_marginal_likelihood + kernel.penalty(candidate)
        ),
        values,
        jac=lambda candidate: evaluate(candidate)[1].gradient + penalty_gradient(candidate),
        method="L-BFGS-B",
        bounds=kernel.parameter_bounds,
        options={"maxiter": int(max_iterations), "ftol": 1e-9},
    )
    state, _ = evaluate(result.x)
    return np.asarray(result.x, float), state, result


def fisher_laplace_mean_geometry(
    family: ResponseFamily,
    result: LatentInferenceResult,
    y: np.ndarray,
    mean: np.ndarray,
    log_variance: np.ndarray,
) -> MarginalMeanGeometry:
    """Return Laplace gradient and posterior-adjusted location geometry.

    For Gaussian and Student-t families, expected location Fisher information
    is independent of the location predictor.  The determinant then has no
    direct mean derivative.  For Bernoulli responses the information
    ``W = p(1-p)`` depends on the conditional logit, so the gradient also
    differentiates the Laplace log-determinant, including the implicit change
    in the fitted latent mode.

    Integrating the latent direction gives the positive Schur-complement
    metric

        W - W (K^-1 + W)^-1 W.

    This metric deliberately remains a Fisher/Gauss-Newton approximation: the
    higher-order curvature of the Bernoulli determinant need not be positive.
    """
    y = np.asarray(y, float).ravel()
    mean = np.asarray(mean, float).ravel()
    log_variance = np.asarray(log_variance, float).ravel()
    conditional_location = mean + result.latent_mode
    score = family.score(y, conditional_location, log_variance).location
    fisher = family.expected_fisher(conditional_location, log_variance).location_location
    metric = np.diag(fisher) - fisher[:, None] * result.latent_covariance * fisher[None, :]
    metric = 0.5 * (metric + metric.T)
    gradient = -score
    if family.name == "bernoulli":
        probability = expit(conditional_location)
        information_derivative = fisher * (1.0 - 2.0 * probability)
        determinant_score = information_derivative * np.diag(result.latent_covariance)
        # d(m + u_hat) / dm = I - Sigma W.  Its transpose maps the
        # determinant score from conditional logits back to tree logits.
        gradient = gradient + 0.5 * (
            determinant_score - fisher * (result.latent_covariance @ determinant_score)
        )
    return MarginalMeanGeometry(gradient, metric, fisher)


def fisher_laplace_scale_geometry(
    family: ResponseFamily,
    result: LatentInferenceResult,
    y: np.ndarray,
    mean: np.ndarray,
    log_variance: np.ndarray,
) -> MarginalScaleGeometry:
    """Scale derivative and a Gaussian-limit-compatible dense metric.

    The gradient differentiates the complete Fisher-Laplace objective.  The
    metric approximates the marginal response by matching its observation
    variance; it is not claimed to be exact Student-t Fisher information.
    """
    y = np.asarray(y, float).ravel()
    mean = np.asarray(mean, float).ravel()
    log_variance = np.asarray(log_variance, float).ravel()
    conditional_location = mean + result.latent_mode
    score = family.score(y, conditional_location, log_variance).log_variance
    location_fisher = family.expected_fisher(conditional_location, log_variance).location_location
    gradient = -score - 0.5 * location_fisher * np.diag(result.latent_covariance)
    variance_multiplier = _variance_multiplier(family)
    marginal_noise = variance_multiplier * np.exp(log_variance)
    covariance = result.kernel + np.diag(marginal_noise)
    precision = np.linalg.inv(0.5 * (covariance + covariance.T))
    metric = 0.5 * (marginal_noise[:, None] * marginal_noise[None, :] * precision**2)
    return MarginalScaleGeometry(
        gradient,
        0.5 * (metric + metric.T),
        family.expected_fisher(conditional_location, log_variance).log_variance_log_variance,
    )


class FisherLaplaceMeanBoostRegressor:
    """Mean-only boosting with fixed scale, kernel, and response family.

    This is an experimental Stage-4 estimator.  It intentionally does not
    optimize scale, kernel parameters, or Student-t degrees of freedom.
    """

    def __init__(
        self,
        family: ResponseFamily | None = None,
        *,
        n_estimators: int = 12,
        learning_rate: float = 0.05,
        max_depth: int = 2,
        min_samples_leaf: int = 8,
        reg_lambda: float = 1e-3,
        split_search: str = "proposal",
        inference: FisherLaplaceInference | None = None,
        random_state: int = 0,
    ):
        if split_search not in {"proposal", "covariance_aware"}:
            raise ValueError("split_search must be 'proposal' or 'covariance_aware'")
        self.family = family or StudentTResponseFamily(4.0)
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.reg_lambda = float(reg_lambda)
        self.split_search = split_search
        self.inference = inference or FisherLaplaceInference(max_iterations=200, tolerance=1e-7)
        self.random_state = int(random_state)

    @staticmethod
    def _valid(result: LatentInferenceResult) -> bool:
        return bool(
            result.converged
            and np.isfinite(result.posterior_objective)
            and np.isfinite(result.gradient_norm)
            and np.all(np.isfinite(result.latent_mode))
        )

    def _initial_location(self, y):
        return float(np.mean(y))

    def _infer(
        self,
        mean: np.ndarray,
        initial_latent=None,
        log_variance: np.ndarray | None = None,
    ):
        eta = self.log_variance_ if log_variance is None else log_variance
        attempts = 1
        if initial_latent is None:
            result = self.inference.fit(
                self.family,
                self.y_train_,
                mean,
                eta,
                self.kernel_train_,
            )
            return result, attempts, False
        warm = self.inference.fit(
            self.family,
            self.y_train_,
            mean,
            eta,
            self.kernel_train_,
            initial_latent=initial_latent,
        )
        if self._valid(warm):
            return warm, attempts, False
        backup = self.inference.fit(
            self.family,
            self.y_train_,
            mean,
            eta,
            self.kernel_train_,
        )
        attempts += 1
        valid = [item for item in (warm, backup) if self._valid(item)]
        if valid:
            return min(valid, key=lambda item: item.posterior_objective), attempts, True
        return min((warm, backup), key=lambda item: item.posterior_objective), attempts, True

    def _tree(self, x, geometry, iteration, reg_lambda=None):
        ridge = self.reg_lambda if reg_lambda is None else float(reg_lambda)
        if self.split_search == "covariance_aware":
            tree, leaf_ids, leaf_values, gain = covariance_aware_tree(
                x,
                geometry.gradient,
                geometry.metric,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=ridge,
            )
            return TreeUpdate(tree, leaf_ids, leaf_values, 0.0), gain
        stabilized = geometry.metric + 1e-9 * np.eye(x.shape[0])
        target = np.linalg.solve(stabilized, -geometry.gradient)
        tree = DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state + iteration,
        ).fit(x, target)
        z, leaf_ids = membership_matrix(tree.apply(x))
        _, leaf_values, gain = fisher_project(geometry.gradient, geometry.metric, z, ridge)
        return TreeUpdate(tree, leaf_ids, leaf_values, 0.0), gain

    def fit(self, x, y, kernel, log_variance):
        self.x_train_ = np.asarray(x, float)
        self.y_train_ = np.asarray(y, float).ravel()
        self.kernel_train_ = np.asarray(kernel, float)
        if self.kernel_train_.shape != (self.y_train_.size, self.y_train_.size):
            raise ValueError("kernel has incompatible shape")
        supplied_eta = np.asarray(log_variance, float)
        self.log_variance_ = (
            np.full(self.y_train_.size, float(supplied_eta))
            if supplied_eta.ndim == 0
            else supplied_eta.ravel().copy()
        )
        if self.log_variance_.size != self.y_train_.size:
            raise ValueError("log_variance has incompatible length")
        self.base_mean_ = self._initial_location(self.y_train_)
        self.updates_: list[TreeUpdate] = []
        self.history_: list[dict[str, float | int | bool]] = []
        mean = np.full(self.y_train_.size, self.base_mean_)
        state, attempts, fallback = self._infer(mean)
        total_attempts = attempts
        for iteration in range(self.n_estimators):
            geometry = fisher_laplace_mean_geometry(
                self.family,
                state,
                self.y_train_,
                mean,
                self.log_variance_,
            )
            update, gain = self._tree(self.x_train_, geometry, iteration)
            raw = update.predict_raw(self.x_train_)
            accepted = False
            chosen_state = state
            chosen_step = 0.0
            round_attempts = 0
            round_fallback = False
            for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                step = self.learning_rate * factor
                candidate_mean = mean + step * raw
                candidate, used, used_fallback = self._infer(candidate_mean, state.latent_mode)
                total_attempts += used
                round_attempts += used
                round_fallback = round_fallback or used_fallback
                if (
                    self._valid(candidate)
                    and candidate.negative_log_marginal_likelihood
                    < state.negative_log_marginal_likelihood - 1e-12
                ):
                    accepted = True
                    chosen_state = candidate
                    chosen_step = step
                    mean = candidate_mean
                    break
            self.history_.append(
                {
                    "iteration": iteration + 1,
                    "accepted": accepted,
                    "step_size": chosen_step,
                    "predicted_gain": gain,
                    "negative_log_marginal_likelihood": (
                        chosen_state.negative_log_marginal_likelihood
                    ),
                    "latent_iterations": chosen_state.n_iterations,
                    "latent_gradient_norm": chosen_state.gradient_norm,
                    "latent_attempts": round_attempts,
                    "used_fallback": round_fallback,
                }
            )
            if not accepted:
                break
            update.step_size = chosen_step
            self.updates_.append(update)
            state = chosen_state
        self.train_mean_ = mean
        self.latent_state_ = state
        self.total_latent_attempts_ = total_attempts
        return self

    def tabular_mean(self, x):
        x = np.asarray(x, float)
        mean = np.full(x.shape[0], self.base_mean_)
        for update in self.updates_:
            mean += update.predict(x)
        return mean

    def predict_moments(self, x, cross_kernel, test_kernel, log_variance):
        mean = self.tabular_mean(x)
        latent_mean, latent_covariance = self.latent_state_.latent_predictive(
            cross_kernel, test_kernel
        )
        supplied_eta = np.asarray(log_variance, float)
        eta = (
            np.full(mean.size, float(supplied_eta))
            if supplied_eta.ndim == 0
            else supplied_eta.ravel()
        )
        return self.family.predictive_moments(mean, eta, latent_mean, np.diag(latent_covariance))


class FisherLaplaceDistributionalBoostRegressor(FisherLaplaceMeanBoostRegressor):
    """Experimental mean/scale boosting with optional kernel fitting."""

    def __init__(
        self,
        family: ResponseFamily | None = None,
        *,
        scale_learning_rate: float = 0.02,
        scale_reg_lambda: float = 0.05,
        max_abs_eta_update: float = 0.05,
        max_scale_updates: int | None = None,
        kernel_model: Kernel | None = None,
        fit_kernel: bool = False,
        kernel_update_interval: int = 4,
        kernel_max_iterations: int = 25,
        scale_geometry: str = "fixed",
        profile_ridge: float = 1e-4,
        **kwargs,
    ):
        super().__init__(family, **kwargs)
        self.scale_learning_rate = float(scale_learning_rate)
        self.scale_reg_lambda = float(scale_reg_lambda)
        self.max_abs_eta_update = float(max_abs_eta_update)
        self.max_scale_updates = max_scale_updates
        if scale_geometry not in {"fixed", "profiled"}:
            raise ValueError("scale_geometry must be 'fixed' or 'profiled'")
        if fit_kernel and kernel_model is None:
            raise ValueError("fit_kernel requires kernel_model")
        self.kernel_model = kernel_model
        self.fit_kernel = bool(fit_kernel)
        self.kernel_update_interval = int(kernel_update_interval)
        self.kernel_max_iterations = int(kernel_max_iterations)
        self.scale_geometry = scale_geometry
        self.profile_ridge = float(profile_ridge)

    def _candidate(
        self,
        mean,
        eta,
        state,
        raw,
        learning_rate,
        parameter,
    ):
        attempts = 0
        fallback = False
        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
            step = learning_rate * factor
            if parameter == "eta":
                maximum = float(np.max(np.abs(raw)))
                if maximum > 0.0:
                    step = min(step, self.max_abs_eta_update / maximum)
                candidate_mean = mean
                candidate_eta = np.clip(eta + step * raw, -8.0, 5.0)
            else:
                candidate_mean = mean + step * raw
                candidate_eta = eta
            candidate, used, used_fallback = self._infer(
                candidate_mean, state.latent_mode, candidate_eta
            )
            attempts += used
            fallback = fallback or used_fallback
            if (
                self._valid(candidate)
                and candidate.negative_log_marginal_likelihood
                < state.negative_log_marginal_likelihood - 1e-12
            ):
                return {
                    "state": candidate,
                    "mean": candidate_mean,
                    "eta": candidate_eta,
                    "step": step,
                    "attempts": attempts,
                    "fallback": fallback,
                }
        return None

    def fit(
        self,
        x,
        y,
        kernel,
        log_variance,
        *,
        structured=None,
        kernel_parameters=None,
    ):
        supplied_eta = np.asarray(log_variance, float)
        if supplied_eta.ndim != 0:
            raise ValueError(
                "distributional boosting currently requires scalar initial log_variance"
            )
        self.x_train_ = np.asarray(x, float)
        self.y_train_ = np.asarray(y, float).ravel()
        self.structured_train_ = None if structured is None else np.asarray(structured, float)
        if self.kernel_model is None:
            self.kernel_train_ = np.asarray(kernel, float)
            self.kernel_parameters_ = None
        else:
            if self.structured_train_ is None:
                raise ValueError("structured is required with kernel_model")
            if kernel_parameters is None:
                raise ValueError("kernel_parameters are required with kernel_model")
            self.kernel_parameters_ = self.kernel_model.validate_parameters(
                kernel_parameters
            ).copy()
            self.kernel_train_ = self.kernel_model.matrix(
                self.structured_train_,
                self.structured_train_,
                self.kernel_parameters_,
            )
        if self.kernel_train_.shape != (self.y_train_.size, self.y_train_.size):
            raise ValueError("kernel has incompatible shape")
        self.base_mean_ = float(np.mean(self.y_train_))
        self.base_log_variance_ = float(supplied_eta)
        mean = np.full(self.y_train_.size, self.base_mean_)
        eta = np.full(self.y_train_.size, self.base_log_variance_)
        self.log_variance_ = eta.copy()
        self.updates_ = []
        self.scale_updates_: list[TreeUpdate] = []
        self.history_ = []
        state, attempts, _ = self._infer(mean, log_variance=eta)
        total_attempts = attempts
        for iteration in range(self.n_estimators):
            mean_geometry = fisher_laplace_mean_geometry(
                self.family, state, self.y_train_, mean, eta
            )
            mean_update, mean_gain = self._tree(self.x_train_, mean_geometry, 2 * iteration)
            mean_candidate = self._candidate(
                mean,
                eta,
                state,
                mean_update.predict_raw(self.x_train_),
                self.learning_rate,
                "mu",
            )
            scale_candidate = None
            scale_update = None
            scale_gain = float("nan")
            scale_available = (
                self.max_scale_updates is None or len(self.scale_updates_) < self.max_scale_updates
            )
            if scale_available:
                scale_geometry = fisher_laplace_scale_geometry(
                    self.family, state, self.y_train_, mean, eta
                )
                if self.scale_geometry == "profiled":
                    if self.kernel_model is None:
                        raise ValueError("profiled scale geometry requires kernel_model")
                    kernel_geometry = fisher_laplace_kernel_geometry(
                        self.family,
                        state,
                        eta,
                        self.kernel_model.derivatives(
                            self.structured_train_, self.kernel_parameters_
                        ),
                    )
                    scale_geometry = profile_fisher_laplace_scale_geometry(
                        scale_geometry, kernel_geometry, self.profile_ridge
                    )
                scale_update, scale_gain = self._tree(
                    self.x_train_,
                    scale_geometry,
                    2 * iteration + 1,
                    self.scale_reg_lambda,
                )
                scale_candidate = self._candidate(
                    mean,
                    eta,
                    state,
                    scale_update.predict_raw(self.x_train_),
                    self.scale_learning_rate,
                    "eta",
                )
            candidates = [("mu", mean_candidate), ("eta", scale_candidate)]
            candidates = [item for item in candidates if item[1] is not None]
            if not candidates:
                break
            selected, chosen = min(
                candidates,
                key=lambda item: item[1]["state"].negative_log_marginal_likelihood,
            )
            total_attempts += int(chosen["attempts"])
            mean, eta, state = chosen["mean"], chosen["eta"], chosen["state"]
            if selected == "mu":
                mean_update.step_size = float(chosen["step"])
                self.updates_.append(mean_update)
            else:
                assert scale_update is not None
                scale_update.step_size = float(chosen["step"])
                self.scale_updates_.append(scale_update)
            self.history_.append(
                {
                    "iteration": iteration + 1,
                    "selected_block": selected,
                    "step_size": float(chosen["step"]),
                    "negative_log_marginal_likelihood": state.negative_log_marginal_likelihood,
                    "mean_predicted_gain": mean_gain,
                    "scale_predicted_gain": scale_gain,
                    "latent_attempts": int(chosen["attempts"]),
                    "used_fallback": bool(chosen["fallback"]),
                    "kernel_updated": False,
                }
            )
            if self.fit_kernel and (iteration + 1) % self.kernel_update_interval == 0:
                parameters, kernel_state, optimization = optimize_fisher_laplace_kernel(
                    self.family,
                    self.inference,
                    self.y_train_,
                    mean,
                    eta,
                    self.structured_train_,
                    self.kernel_model,
                    self.kernel_parameters_,
                    max_iterations=self.kernel_max_iterations,
                )
                if (
                    self._valid(kernel_state)
                    and kernel_state.negative_log_marginal_likelihood
                    <= state.negative_log_marginal_likelihood + 1e-10
                ):
                    self.kernel_parameters_ = parameters
                    self.kernel_train_ = self.kernel_model.matrix(
                        self.structured_train_,
                        self.structured_train_,
                        parameters,
                    )
                    state = kernel_state
                    self.history_[-1]["negative_log_marginal_likelihood"] = (
                        state.negative_log_marginal_likelihood
                    )
                    self.history_[-1]["kernel_updated"] = True
                    self.history_[-1]["kernel_optimizer_success"] = bool(optimization.success)
        self.train_mean_ = mean
        self.log_variance_ = eta
        self.latent_state_ = state
        self.total_latent_attempts_ = total_attempts
        return self

    def tabular_log_variance(self, x):
        x = np.asarray(x, float)
        eta = np.full(x.shape[0], self.base_log_variance_)
        for update in self.scale_updates_:
            eta += update.predict(x)
        return np.clip(eta, -8.0, 5.0)

    def predict_moments(self, x, cross_kernel, test_kernel, log_variance=None):
        eta = self.tabular_log_variance(x) if log_variance is None else log_variance
        return super().predict_moments(x, cross_kernel, test_kernel, eta)
