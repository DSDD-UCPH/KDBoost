"""Bounded scale-correlation covariance learning around an independent fit."""

import numpy as np
from scipy.optimize import minimize

from .multivariate_gaussian import MultivariateGaussianBoostRegressor, OutputCovarianceFit


def scale_correlation_parameters(parameters, q, correlation_floor=0.05):
    """B/R and analytic derivatives; parameters are log variances and free L.

    Normalize L L.T to correlation, then mix with identity. Its minimum
    eigenvalue is at least correlation_floor; diagonal variances are separate.
    R remains diagonal. The lower-triangular L has a unit diagonal.
    """
    parameters = np.asarray(parameters, float)
    n_corr = q * (q - 1) // 2
    if parameters.shape != (2 * q + n_corr,) or not np.all(np.isfinite(parameters)):
        raise ValueError("invalid scale-correlation parameters")
    if not 0 < correlation_floor <= 1:
        raise ValueError("correlation_floor must lie in (0,1]")
    lower = np.tril_indices(q, -1)
    l = np.eye(q)
    l[lower] = parameters[2 * q :]
    a = l @ l.T
    sd = np.sqrt(np.diag(a))
    normalized = a / sd[:, None] / sd[None, :]
    corr = (1 - correlation_floor) * normalized + correlation_floor * np.eye(q)
    variances = np.exp(parameters[:q])
    scales = np.sqrt(variances)
    b = scales[:, None] * corr * scales[None, :]
    r = np.diag(np.exp(parameters[q : 2 * q]))
    db, dr, dc = [], [], []
    for i in range(q):
        derivative = np.zeros_like(b)
        derivative[i, :] += 0.5 * b[i, :]
        derivative[:, i] += 0.5 * b[:, i]
        db.append(derivative)
    for i, j in zip(*lower):
        dl = np.zeros_like(l)
        dl[i, j] = 1.0
        da = dl @ l.T + l @ dl.T
        relative = np.diag(da) / np.diag(a)
        derivative = da / sd[:, None] / sd[None, :] - 0.5 * normalized * (
            relative[:, None] + relative[None, :]
        )
        derivative *= 1 - correlation_floor
        dc.append(derivative)
        db.append(scales[:, None] * derivative * scales[None, :])
    for i in range(q):
        derivative = np.zeros_like(r)
        derivative[i, i] = r[i, i]
        dr.append(derivative)
    return b, r, corr, np.asarray(db), np.asarray(dr), np.asarray(dc).reshape(n_corr, q, q)


def structured_residual_parameters(parameters, q, correlation_floor=0.05, correlation_mode="b"):
    """Decode separately correlated B/R; order: B scales, R scales, B/R free L."""
    if correlation_mode not in {"none", "b", "r", "both"}:
        raise ValueError("correlation_mode must be none, b, r or both")
    n = q * (q - 1) // 2
    nb = n if correlation_mode in {"b", "both"} else 0
    nr = n if correlation_mode in {"r", "both"} else 0
    parameters = np.asarray(parameters, float)
    if parameters.shape != (2 * q + nb + nr,) or not np.all(np.isfinite(parameters)):
        raise ValueError("invalid structured/residual parameters")
    bf = parameters[2 * q : 2 * q + nb] if nb else np.zeros(n)
    rf = parameters[2 * q + nb :] if nr else np.zeros(n)
    b, _, cb, db, _, dcb = scale_correlation_parameters(
        np.r_[parameters[: 2 * q], bf], q, correlation_floor
    )
    r, _, cr, dr, _, dcr = scale_correlation_parameters(
        np.r_[parameters[q : 2 * q], parameters[:q], rf], q, correlation_floor
    )
    return b, r, cb, cr, db[: q + nb], dr[: q + nr], dcb[:nb], dcr[:nr]


def covariance_objective(
    parameters,
    engine,
    y,
    mean,
    reference_log_variances,
    scale_penalty,
    correlation_penalty,
    correlation_floor,
    *,
    correlation_mode="b",
    residual_correlation_penalty=None,
):
    """Average Gaussian NLL plus penalties, with exact analytic gradient."""
    q = y.shape[1]
    b, r, cb, cr, db, dr, dcb, dcr = structured_residual_parameters(
        parameters, q, correlation_floor, correlation_mode
    )
    state = engine.condition(y, mean, b, r)
    raw = state.covariance_gradient(db, dr) / len(y)
    # State concatenates B derivatives, then R derivatives; each starts with scales.
    size_b = len(db)
    gradient = np.r_[raw[:q], raw[size_b : size_b + q], raw[q:size_b], raw[size_b + q :]]
    difference = parameters[: 2 * q] - reference_log_variances
    penalty = scale_penalty * np.mean(difference**2)
    gradient[: 2 * q] += scale_penalty * difference / q
    residual_strength = (
        correlation_penalty
        if residual_correlation_penalty is None
        else residual_correlation_penalty
    )
    for corr, dc, strength, offset in [
        (cb, dcb, correlation_penalty, 2 * q),
        (cr, dcr, residual_strength, 2 * q + len(dcb)),
    ]:
        penalty -= strength * np.linalg.slogdet(corr)[1] / q
        if len(dc):
            gradient[offset : offset + len(dc)] -= (
                strength * np.einsum("ij,kji->k", np.linalg.inv(corr), dc) / q
            )
    return state.negative_log_marginal_likelihood / len(y) + penalty, gradient


class RegularizedMultiOutputGaussianBoostRegressor(MultivariateGaussianBoostRegressor):
    """Joint Fisher trees with covariance shrunk toward independent scales.

    Targets should be standardized using training-only statistics. Bounds apply
    to standardized marginal variances and ratios to independent references.
    Correlation is shrunk to identity with -logdet(C), normalized per output.
    Scale penalty is mean squared log-variance displacement across B and R.
    Penalties accompany average (per observation) Gaussian NLL.
    correlation_mode selects dependence in B ('b', default), R ('r'), both,
    or neither ('none'). R has its own correlation penalty and eigenvalue floor.
    """

    def __init__(
        self,
        *,
        scale_penalty=0.1,
        correlation_penalty=0.1,
        minimum_variance=1e-3,
        maximum_variance=10.0,
        maximum_variance_ratio=100.0,
        correlation_floor=0.05,
        correlation_mode="b",
        residual_correlation_penalty=None,
        **kwargs,
    ):
        if correlation_mode not in {"none", "b", "r", "both"}:
            raise ValueError("correlation_mode must be none, b, r or both")
        residual_strength = (
            correlation_penalty
            if residual_correlation_penalty is None
            else residual_correlation_penalty
        )
        for value in (scale_penalty, correlation_penalty, residual_strength):
            if not np.isfinite(value) or value < 0:
                raise ValueError("penalties must be finite and nonnegative")
        if not 0 < minimum_variance <= maximum_variance < np.inf:
            raise ValueError("invalid variance bounds")
        if not np.isfinite(maximum_variance_ratio) or maximum_variance_ratio < 1:
            raise ValueError("maximum_variance_ratio must be finite and at least one")
        if not np.isfinite(correlation_floor) or not 0 < correlation_floor <= 1:
            raise ValueError("correlation_floor must lie in (0,1]")
        kwargs.update(fit_covariances=True, diagonal_residual=correlation_mode in {"none", "b"})
        super().__init__(**kwargs)
        self.scale_penalty = scale_penalty
        self.output_correlation_penalty = correlation_penalty
        self.minimum_variance = minimum_variance
        self.maximum_variance = maximum_variance
        self.maximum_variance_ratio = maximum_variance_ratio
        self.correlation_floor = correlation_floor
        self.correlation_mode = correlation_mode
        self.residual_correlation_penalty = residual_strength

    def _covariance_penalty(self, b):
        del b
        p = self.covariance_parameters_
        q = len(self.reference_log_variances_) // 2
        _, _, cb, cr, _, _, _, _ = structured_residual_parameters(
            p, q, self.correlation_floor, self.correlation_mode
        )
        # Base history uses total rather than average NLL.
        return self.n_training_ * (
            self.scale_penalty * np.mean((p[: 2 * q] - self.reference_log_variances_) ** 2)
            - self.output_correlation_penalty * np.linalg.slogdet(cb)[1] / q
            - self.residual_correlation_penalty * np.linalg.slogdet(cr)[1] / q
        )

    def _fit_covariance_step(self, y, mean, state):
        initial = self.covariance_parameters_.copy()

        def evaluate(parameters):
            return covariance_objective(
                parameters,
                self.engine_,
                y,
                mean,
                self.reference_log_variances_,
                self.scale_penalty,
                self.output_correlation_penalty,
                self.correlation_floor,
                correlation_mode=self.correlation_mode,
                residual_correlation_penalty=self.residual_correlation_penalty,
            )

        optimization = minimize(
            evaluate,
            initial,
            jac=True,
            method="L-BFGS-B",
            bounds=self.covariance_bounds_,
            options=dict(maxiter=self.covariance_max_iterations, ftol=1e-10, gtol=1e-6),
        )
        initial_objective = evaluate(initial)[0]
        accepted = bool(
            optimization.success
            and np.isfinite(optimization.fun)
            and optimization.fun <= initial_objective + 1e-12
        )
        chosen = optimization.x if accepted else initial
        self.covariance_parameters_ = chosen.copy()
        b, r, cb, cr, _, _, _, _ = structured_residual_parameters(
            chosen, y.shape[1], self.correlation_floor, self.correlation_mode
        )
        gradient = evaluate(chosen)[1]
        projected = gradient.copy()
        for i, (lower, upper) in enumerate(self.covariance_bounds_):
            if (chosen[i] <= lower + 1e-8 and gradient[i] > 0) or (
                chosen[i] >= upper - 1e-8 and gradient[i] < 0
            ):
                projected[i] = 0.0
        self.covariance_optimizer_history_.append(
            dict(
                update=len(self.covariance_optimizer_history_) + 1,
                success=bool(optimization.success),
                accepted=accepted,
                message=str(optimization.message),
                iterations=int(optimization.nit),
                evaluations=int(optimization.nfev),
                objective_before=float(initial_objective),
                objective_after=float(evaluate(chosen)[0]),
                projected_gradient_max=float(np.max(np.abs(projected))),
                B_max_eigenvalue=float(np.linalg.eigvalsh(b)[-1]),
                correlation_min_eigenvalue=float(np.linalg.eigvalsh(cb)[0]),
                residual_correlation_min_eigenvalue=float(np.linalg.eigvalsh(cr)[0]),
                R_max_eigenvalue=float(np.linalg.eigvalsh(r)[-1]),
                minimum_B_variance=float(np.min(np.diag(b))),
                maximum_B_variance=float(np.max(np.diag(b))),
                minimum_R_variance=float(np.min(np.diag(r))),
                maximum_R_variance=float(np.max(np.diag(r))),
            )
        )
        return OutputCovarianceFit(b, r, self.engine_.condition(y, mean, b, r), optimization)

    def fit(self, x, y, kernel, b=None, r=None):
        y = np.asarray(y, float)
        if y.ndim != 2:
            raise ValueError("y must be a two-dimensional output matrix")
        q = y.shape[1]
        if (b is None) != (r is None):
            raise ValueError("provide both independent reference B and R or neither")
        if b is None:
            baseline = MultivariateGaussianBoostRegressor(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=self.reg_lambda,
                fit_covariances=True,
                diagonal_covariances=True,
                diagonal_residual=True,
                covariance_update_interval=self.covariance_update_interval,
                covariance_max_iterations=self.covariance_max_iterations,
                random_state=self.random_state,
            ).fit(x, y, kernel, 0.5 * np.eye(q), 0.5 * np.eye(q))
            attempts = [
                row["covariance_optimizer_success"]
                for row in baseline.history_
                if row["covariance_optimizer_success"] is not None
            ]
            if not attempts or not all(attempts):
                raise RuntimeError("independent reference fit did not converge")
            b, r = baseline.b_, baseline.r_
            self.independent_reference_model_ = baseline
        b, r = np.asarray(b, float), np.asarray(r, float)
        if (
            b.shape != (q, q)
            or r.shape != (q, q)
            or not all(np.all(np.isfinite(v)) for v in (b, r))
        ):
            raise ValueError("reference covariances must be finite q-by-q matrices")
        if (
            not np.allclose(b, np.diag(np.diag(b)))
            or not np.allclose(r, np.diag(np.diag(r)))
            or np.any(np.diag(b) < 0)
            or np.any(np.diag(r) <= 0)
        ):
            raise ValueError("reference covariances must be diagonal with valid variances")
        reference = np.clip(
            np.r_[np.diag(b), np.diag(r)], self.minimum_variance, self.maximum_variance
        )
        self.reference_log_variances_ = np.log(reference)
        blocks = int(self.correlation_mode in {"b", "both"}) + int(
            self.correlation_mode in {"r", "both"}
        )
        n_free = blocks * q * (q - 1) // 2
        self.covariance_parameters_ = np.r_[self.reference_log_variances_, np.zeros(n_free)]
        ratio = np.log(self.maximum_variance_ratio)
        lower = np.maximum(np.log(self.minimum_variance), self.reference_log_variances_ - ratio)
        upper = np.minimum(np.log(self.maximum_variance), self.reference_log_variances_ + ratio)
        self.covariance_bounds_ = list(zip(lower, upper)) + [(-10.0, 10.0)] * n_free
        self.covariance_optimizer_history_ = []
        self.n_training_ = len(y)
        initial_b, initial_r, _, _, _, _, _, _ = structured_residual_parameters(
            self.covariance_parameters_, q, self.correlation_floor, self.correlation_mode
        )
        super().fit(x, y, kernel, initial_b, initial_r)
        _, _, self.output_correlation_, self.residual_correlation_, _, _, _, _ = (
            structured_residual_parameters(
                self.covariance_parameters_, q, self.correlation_floor, self.correlation_mode
            )
        )
        return self
