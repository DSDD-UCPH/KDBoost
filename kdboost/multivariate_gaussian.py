"""Independent exact Gaussian prototype: K (x) B + I (x) R.

All vectorization is observation-major (NumPy C order): each observation's
q outputs are contiguous. Kernel amplitude is fixed by diag(K)=1. Numerical
jitter is added to the observation covariance, never to B or the latent GP.
The production univariate estimator is deliberately not used or modified.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor

from .correlated_fisher_spatial import TreeUpdate, fisher_project, membership_matrix


def checked_psd(matrix, name="matrix", *, unit_diagonal=False, positive=False):
    matrix = np.asarray(matrix, float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.size:
        raise ValueError(f"{name} must be a nonempty square matrix")
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.T, atol=1e-10):
        raise ValueError(f"{name} must be finite and symmetric")
    matrix = (matrix + matrix.T) / 2
    eigenvalues = np.linalg.eigvalsh(matrix)
    tolerance = 1e-9 * max(1.0, float(np.max(np.abs(eigenvalues))))
    if eigenvalues[0] < -tolerance or (positive and eigenvalues[0] <= 0):
        raise ValueError(f"{name} must be {'positive definite' if positive else 'PSD'}")
    if unit_diagonal and not np.allclose(np.diag(matrix), 1.0, atol=1e-10, rtol=1e-10):
        raise ValueError(f"{name} must have unit diagonal; put amplitude in B")
    return matrix


def covariance_parameters(matrix, *, diagonal=False):
    """Pack a PD covariance as lower-Cholesky entries with log diagonals."""
    matrix = checked_psd(matrix, "initial covariance", positive=True)
    if diagonal and not np.allclose(matrix, np.diag(np.diag(matrix))):
        raise ValueError("diagonal covariance fitting requires diagonal initialization")
    factor = np.linalg.cholesky(matrix)
    indices = [(i, j) for i in range(len(matrix)) for j in range(i + 1) if not diagonal or i == j]
    return np.array([np.log(factor[i, j]) if i == j else factor[i, j] for i, j in indices])


def covariance_from_parameters(parameters, q, *, diagonal=False):
    """Return covariance and every analytic Cholesky-parameter derivative."""
    indices = [(i, j) for i in range(q) for j in range(i + 1) if not diagonal or i == j]
    parameters = np.asarray(parameters, float)
    if parameters.shape != (len(indices),) or not np.all(np.isfinite(parameters)):
        raise ValueError("invalid covariance parameters")
    factor = np.zeros((q, q))
    for value, (i, j) in zip(parameters, indices):
        factor[i, j] = np.exp(value) if i == j else value
    derivatives = []
    for i, j in indices:
        derivative = np.zeros_like(factor)
        derivative[i, j] = factor[i, j] if i == j else 1.0
        derivatives.append(derivative @ factor.T + factor @ derivative.T)
    return factor @ factor.T, np.stack(derivatives)


class MultivariateGaussianEngine:
    """Exact dense reference or K-eigenbasis solver, with a fixed unit-diag K.

    The structured solver factors n matrices of size q rather than one nq
    matrix. It stores O(n^2+nq^2) entries. Dense posterior/predictive covariance
    is allocated only when explicitly requested.
    """

    def __init__(self, kernel, *, solver="structured", jitter=1e-8):
        if solver not in {"structured", "dense"}:
            raise ValueError("solver must be 'structured' or 'dense'")
        if not np.isfinite(jitter) or jitter < 0:
            raise ValueError("jitter must be finite and nonnegative")
        self.kernel = checked_psd(kernel, "observation Gram matrix", unit_diagonal=True)
        self.eigenvalues, self.eigenvectors = np.linalg.eigh(self.kernel)
        self.solver = solver
        self.jitter = float(jitter)

    def condition(self, y, mean, b, r):
        y, mean = np.asarray(y, float), np.asarray(mean, float)
        if y.ndim != 2 or mean.shape != y.shape or y.shape[0] != len(self.kernel):
            raise ValueError("y and mean must have shape (n, q)")
        if not np.all(np.isfinite(y)) or not np.all(np.isfinite(mean)):
            raise ValueError("y and mean must be finite")
        b = checked_psd(b, "B")
        r = checked_psd(r, "R", positive=True)
        if b.shape != (y.shape[1], y.shape[1]) or r.shape != b.shape:
            raise ValueError("B and R must have shape (q, q)")
        return MultivariateGaussianState(self, y, mean, b, r)


class MultivariateGaussianState:
    def __init__(self, engine, y, mean, b, r):
        self.engine = engine
        self.y, self.mean, self.b, self.r = y.copy(), mean.copy(), b.copy(), r.copy()
        self.n, self.q = y.shape
        self.block_factors = [
            cho_factor(value * b + r + engine.jitter * np.eye(self.q), lower=True)
            for value in engine.eigenvalues
        ]
        self.dense_factor = None
        self.kronecker_solver = None
        if engine.solver == "dense":
            covariance = np.kron(engine.kernel, b) + np.kron(np.eye(self.n), r)
            covariance += engine.jitter * np.eye(self.n * self.q)
            self.dense_factor = cho_factor(covariance, lower=True)
            self.log_determinant = float(2 * np.log(np.diag(self.dense_factor[0])).sum())
        else:
            if np.allclose(r, np.diag(np.diag(r)), atol=0.0, rtol=0.0):
                # Import lazily to avoid a module cycle: the general solver's
                # public state type is defined in this module.
                from .multioutput_gaussian import StructuredKroneckerGaussianSolver

                self.kronecker_solver = StructuredKroneckerGaussianSolver(
                    engine.kernel, b, np.diag(r), jitter=engine.jitter
                )
                self.log_determinant = self.kronecker_solver.log_determinant()
            else:
                self.log_determinant = float(
                    sum(2 * np.log(np.diag(factor[0])).sum() for factor in self.block_factors)
                )
        residual = (y - mean).ravel()
        self.alpha = self.solve(residual)
        self.negative_log_marginal_likelihood = float(
            0.5
            * (residual @ self.alpha + self.log_determinant + self.n * self.q * np.log(2 * np.pi))
        )

    def solve(self, rhs):
        rhs = np.asarray(rhs, float)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.n * self.q:
            raise ValueError("rhs must have leading dimension n*q")
        if self.dense_factor is not None:
            return cho_solve(self.dense_factor, rhs)
        if self.kronecker_solver is not None:
            return self.kronecker_solver.solve(rhs)
        values = rhs.reshape(self.n, self.q, -1)
        rotated = np.einsum("ni,nqk->iqk", self.engine.eigenvectors, values)
        solved = np.stack(
            [cho_solve(factor, value) for factor, value in zip(self.block_factors, rotated)]
        )
        return np.einsum("ni,iqk->nqk", self.engine.eigenvectors, solved).reshape(rhs.shape)

    @property
    def mean_gradient(self):
        return -self.alpha.reshape(self.n, self.q)

    def latent_posterior(self):
        covariance = np.kron(self.engine.kernel, self.b)
        mean = (covariance @ self.alpha).reshape(self.n, self.q)
        posterior = covariance - covariance @ self.solve(covariance)
        return mean, (posterior + posterior.T) / 2

    def predict(self, mean, cross_kernel, test_kernel, *, include_noise=True):
        mean = np.asarray(mean, float)
        if mean.ndim != 2 or mean.shape[1] != self.q or not np.all(np.isfinite(mean)):
            raise ValueError("test mean must be finite with shape (n_test, q)")
        cross = np.asarray(cross_kernel, float)
        test = checked_psd(test_kernel, "test observation Gram matrix", unit_diagonal=True)
        if cross.shape != (len(mean), self.n) or test.shape != (len(mean), len(mean)):
            raise ValueError("predictive kernel dimensions do not match")
        checked_psd(
            np.block([[self.engine.kernel, cross.T], [cross, test]]),
            "joint train/test observation Gram matrix",
            unit_diagonal=True,
        )
        covariance_cross = np.kron(cross, self.b)
        predicted_mean = mean + (covariance_cross @ self.alpha).reshape(mean.shape)
        covariance = np.kron(test, self.b) - covariance_cross @ self.solve(covariance_cross.T)
        if include_noise:
            covariance += np.kron(np.eye(len(mean)), self.r)
        covariance = (covariance + covariance.T) / 2
        checked_psd(covariance, "predictive covariance")
        return predicted_mean, covariance

    def covariance_gradient(self, b_derivatives, r_derivatives):
        """Exact likelihood derivatives, evaluated in the K eigenbasis."""
        residual = self.engine.eigenvectors.T @ (self.y - self.mean)
        score_blocks = []
        for factor, value in zip(self.block_factors, residual):
            alpha = cho_solve(factor, value)
            score_blocks.append(0.5 * (cho_solve(factor, np.eye(self.q)) - np.outer(alpha, alpha)))
        score_blocks = np.stack(score_blocks)
        grad_b = np.einsum("n,nij,kji->k", self.engine.eigenvalues, score_blocks, b_derivatives)
        grad_r = np.einsum("nij,kji->k", score_blocks, r_derivatives)
        return np.concatenate([grad_b, grad_r])


@dataclass
class OutputCovarianceFit:
    b: np.ndarray
    r: np.ndarray
    state: MultivariateGaussianState
    optimizer: object


def correlation_penalty(b, derivatives, strength=0.0):
    """Sum strength*atanh(correlation)^2; invariant to marginal rescaling.

    Cholesky still enforces positive definiteness. For q=2 this is exactly
    ridge on Fisher z; for q>2 it penalizes each pairwise correlation.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("correlation penalty strength must be finite and nonnegative")
    gradient = np.zeros(len(derivatives))
    value = 0.0
    if strength == 0:
        return value, gradient
    for i in range(len(b)):
        for j in range(i):
            denominator = np.sqrt(b[i, i] * b[j, j])
            raw = b[i, j] / denominator
            rho = np.clip(raw, -1.0 + 1e-12, 1.0 - 1e-12)
            z = np.arctanh(rho)
            value += strength * z * z
            if abs(raw) < 1.0 - 1e-12:
                drho = derivatives[:, i, j] / denominator - 0.5 * rho * (
                    derivatives[:, i, i] / b[i, i] + derivatives[:, j, j] / b[j, j]
                )
                gradient += 2 * strength * z / (1 - rho * rho) * drho
    return float(value), gradient


def _bivariate_scale_correlation(parameters):
    """Well-scaled coordinates for penalized q=2 fits, including tiny B."""
    log_s1, log_s2, z = parameters
    s1, s2, rho = np.exp(log_s1), np.exp(log_s2), np.tanh(z)
    cross = s1 * s2 * rho
    b = np.array([[s1 * s1, cross], [cross, s2 * s2]])
    dz = s1 * s2 * (1 - rho * rho)
    derivatives = np.array(
        [
            [[2 * s1 * s1, cross], [cross, 0.0]],
            [[0.0, cross], [cross, 2 * s2 * s2]],
            [[0.0, dz], [dz, 0.0]],
        ]
    )
    return b, derivatives


def fit_output_covariances(
    engine,
    y,
    mean,
    b,
    r,
    *,
    diagonal=False,
    diagonal_b=None,
    diagonal_r=None,
    correlation_ridge=0.0,
    max_iterations=100,
):
    """Exact ML output covariances for fixed predictors and waveform geometry."""
    q = np.asarray(y).shape[1]
    diagonal_b = diagonal if diagonal_b is None else diagonal_b
    diagonal_r = diagonal if diagonal_r is None else diagonal_r
    if not np.isfinite(correlation_ridge) or correlation_ridge < 0:
        raise ValueError("correlation_ridge must be finite and nonnegative")
    b_parameters = covariance_parameters(b, diagonal=diagonal_b)
    r_parameters = covariance_parameters(r, diagonal=diagonal_r)
    # For q=2 this is a complete parameterization of an unrestricted positive
    # definite B.  Use it consistently so penalized and unpenalized fits differ
    # only by their objective, not by optimizer coordinates.
    direct_correlation = q == 2 and not diagonal_b
    if direct_correlation:
        rho = b[0, 1] / np.sqrt(b[0, 0] * b[1, 1])
        b_parameters = np.array(
            [
                0.5 * np.log(b[0, 0]),
                0.5 * np.log(b[1, 1]),
                np.arctanh(np.clip(rho, -np.tanh(8.0), np.tanh(8.0))),
            ]
        )
    size = len(b_parameters)
    initial = np.concatenate([b_parameters, r_parameters])
    # Validate user inputs once; only numerically invalid optimizer trials
    # should be rejected below (not malformed data or initial covariances).
    engine.condition(y, mean, b, r)
    invalid_trials = 0

    def decode_b(parameters):
        if direct_correlation:
            return _bivariate_scale_correlation(parameters)
        return covariance_from_parameters(parameters, q, diagonal=diagonal_b)

    def evaluate(parameters):
        nonlocal invalid_trials
        candidate_b, db = decode_b(parameters[:size])
        candidate_r, dr = covariance_from_parameters(parameters[size:], q, diagonal=diagonal_r)
        try:
            state = engine.condition(y, mean, candidate_b, candidate_r)
        except (ValueError, np.linalg.LinAlgError):
            # A Cholesky parameterization is PD mathematically but extreme
            # factors can lose definiteness numerically. Reject, do not clip R.
            invalid_trials += 1
            return float("inf"), np.zeros_like(parameters)
        penalty, penalty_gradient = correlation_penalty(candidate_b, db, correlation_ridge)
        gradient = state.covariance_gradient(db, dr)
        gradient[:size] += penalty_gradient
        return state.negative_log_marginal_likelihood + penalty, gradient

    bounds = [
        (-10.0, 5.0) if i == j else (None, None)
        for restriction in (diagonal_b, diagonal_r)
        for i in range(q)
        for j in range(i + 1)
        if not restriction or i == j
    ]
    if direct_correlation:
        bounds[:size] = [(-10.0, 5.0), (-10.0, 5.0), (-8.0, 8.0)]
    optimization = minimize(
        evaluate,
        initial,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iterations, "ftol": 1e-11, "gtol": 1e-7},
    )
    optimization.invalid_covariance_evaluations = invalid_trials
    parameters = (
        optimization.x
        if np.isfinite(optimization.fun) and (optimization.fun <= evaluate(initial)[0])
        else initial
    )
    fitted_b, _ = decode_b(parameters[:size])
    fitted_r, _ = covariance_from_parameters(parameters[size:], q, diagonal=diagonal_r)
    return OutputCovarianceFit(
        fitted_b, fitted_r, engine.condition(y, mean, fitted_b, fitted_r), optimization
    )


class MultivariateGaussianBoostRegressor:
    """Separate or shared tree partitions with jointly projected leaf values.

    Constant B and R can be fixed or learned. No scale trees, waveform kernel
    fitting, or non-Gaussian inference is included in this prototype.
    mean_structure='shared' uses one multi-target residual-SSE tree per round;
    its vector leaves are fitted under the exact joint covariance geometry.
    """

    def __init__(
        self,
        *,
        n_estimators=24,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=8,
        reg_lambda=1e-3,
        fit_covariances=False,
        covariance_update_interval=4,
        covariance_max_iterations=100,
        diagonal_covariances=False,
        diagonal_residual=None,
        correlation_ridge=0.0,
        random_state=2026,
        mean_structure="separate",
    ):
        if mean_structure not in {"separate", "shared"}:
            raise ValueError("mean_structure must be separate or shared")
        self.mean_structure = mean_structure
        if n_estimators < 0 or not 0 < learning_rate <= 1 or reg_lambda < 0:
            raise ValueError("invalid boosting settings")
        if covariance_update_interval < 1:
            raise ValueError("covariance_update_interval must be positive")
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf
        self.reg_lambda, self.fit_covariances = reg_lambda, fit_covariances
        self.covariance_update_interval = covariance_update_interval
        self.covariance_max_iterations = covariance_max_iterations
        self.diagonal_covariances, self.random_state = diagonal_covariances, random_state
        if not np.isfinite(correlation_ridge) or correlation_ridge < 0:
            raise ValueError("correlation_ridge must be finite and nonnegative")
        self.diagonal_residual = diagonal_residual
        self.correlation_ridge = correlation_ridge

    def _fit_covariance_step(self, y, mean, state):
        """Covariance-parameterization hook; the exact mean projection is shared."""
        return fit_output_covariances(
            self.engine_,
            y,
            mean,
            state.b,
            state.r,
            diagonal=self.diagonal_covariances,
            diagonal_r=self.diagonal_residual,
            correlation_ridge=self.correlation_ridge,
            max_iterations=self.covariance_max_iterations,
        )

    def _covariance_penalty(self, b):
        """Return the covariance penalty used in diagnostic objectives."""
        return correlation_penalty(b, np.empty((0, len(b), len(b))), self.correlation_ridge)[0]

    def fit(self, x, y, kernel, b, r):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not np.all(np.isfinite(x)):
            raise ValueError("x and y must be finite matrices with matching rows")
        self.engine_ = MultivariateGaussianEngine(kernel)
        self.base_mean_ = np.mean(y, axis=0)
        mean = np.broadcast_to(self.base_mean_, y.shape).copy()
        state = self.engine_.condition(y, mean, b, r)
        self.updates_, self.history_ = [], []
        n, q = y.shape
        for iteration in range(self.n_estimators):
            proposals, designs = [], []
            # Multi-target CART proposes one partition for all outputs. Exact
            # correlated Fisher projection below determines its vector leaves;
            # CART's split criterion itself is a residual-SSE heuristic.
            shared_tree = None
            if self.mean_structure == "shared":
                shared_tree = DecisionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    random_state=self.random_state + iteration,
                ).fit(x, y - mean)
            for output in range(q):
                # Same RNG for each output makes proposals output-permutation equivariant.
                tree = (
                    shared_tree
                    if shared_tree is not None
                    else DecisionTreeRegressor(
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        random_state=self.random_state + iteration,
                    ).fit(x, y[:, output] - mean[:, output])
                )
                membership, leaf_ids = membership_matrix(tree.apply(x))
                design = np.zeros((n * q, membership.shape[1]))
                design[output::q] = membership
                designs.append(design)
                proposals.append((tree, leaf_ids))
            design = np.concatenate(designs, axis=1)
            # Reuse the existing correlated projection in compressed leaf space.
            gradient = -design.T @ state.alpha
            fisher = design.T @ state.solve(design)
            _, values, _ = fisher_project(gradient, fisher, np.eye(len(gradient)), self.reg_lambda)
            candidate_mean = mean + self.learning_rate * (design @ values).reshape(n, q)
            candidate = self.engine_.condition(y, candidate_mean, state.b, state.r)
            if (
                candidate.negative_log_marginal_likelihood
                > state.negative_log_marginal_likelihood + 1e-10
            ):
                break
            updates, offset = [], 0
            for tree, leaf_ids in proposals:
                updates.append(
                    TreeUpdate(
                        tree, leaf_ids, values[offset : offset + len(leaf_ids)], self.learning_rate
                    )
                )
                offset += len(leaf_ids)
            self.updates_.append(updates)
            mean, state = candidate_mean, candidate
            covariance_success = None
            if self.fit_covariances and (iteration + 1) % self.covariance_update_interval == 0:
                fitted = self._fit_covariance_step(y, mean, state)
                state = fitted.state
                covariance_success = bool(fitted.optimizer.success)
            self.history_.append(
                {
                    "iteration": iteration + 1,
                    "negative_log_marginal_likelihood": state.negative_log_marginal_likelihood,
                    "penalized_objective": (
                        state.negative_log_marginal_likelihood + self._covariance_penalty(state.b)
                    ),
                    "covariance_optimizer_success": covariance_success,
                }
            )
        self.state_, self.b_, self.r_ = state, state.b, state.r
        return self

    def tabular_mean(self, x):
        x = np.asarray(x, float)
        mean = np.broadcast_to(self.base_mean_, (len(x), len(self.base_mean_))).copy()
        for updates in self.updates_:
            mean += np.column_stack([update.predict(x) for update in updates])
        return mean

    def predict(self, x, cross_kernel, test_kernel, *, include_noise=True):
        return self.state_.predict(
            self.tabular_mean(x), cross_kernel, test_kernel, include_noise=include_noise
        )
