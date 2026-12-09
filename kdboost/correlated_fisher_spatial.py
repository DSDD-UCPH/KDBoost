"""Small-data reference experiment for correlated natural-gradient boosting.

The model is

    y | X, S ~ Normal(F_mu(X), K_theta(S, S) + diag(exp(F_eta(X)))).

This file intentionally uses dense linear algebra.  It is a mathematical
reference implementation for small n, not a scalable GP implementation.
Regression trees propose partitions; their leaf values are then refitted by
projecting the negative gradient under either the full Fisher metric or its
diagonal approximation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor

from .kernel_diagnostics import (
    kernel_fisher_diagnostics,
    spectral_kernel_diagnostics,
)
from .kernels import Kernel, RBFKernel
from .representation_testing import restricted_representation_score_test


LOG_2PI = np.log(2.0 * np.pi)


def rbf_kernel(
    s1: np.ndarray,
    s2: np.ndarray,
    log_gp_variance: float,
    log_lengthscale: float,
) -> np.ndarray:
    """Backward-compatible functional wrapper around :class:`RBFKernel`."""
    return RBFKernel().matrix(s1, s2, np.array([log_gp_variance, log_lengthscale]))


def rbf_kernel_derivatives(
    spatial: np.ndarray,
    log_gp_variance: float,
    log_lengthscale: float,
) -> np.ndarray:
    """Derivatives of K with respect to log variance and log lengthscale."""
    return RBFKernel().derivatives(spatial, np.array([log_gp_variance, log_lengthscale]))


@dataclass
class MarginalState:
    nll: float
    covariance: np.ndarray
    precision: np.ndarray
    alpha: np.ndarray
    log_determinant: float


@dataclass
class RoundKernelCache:
    """Kernel matrices that remain fixed throughout one boosting round."""

    construction: np.ndarray
    construction_derivatives: np.ndarray
    validation: list[np.ndarray]
    cross: list[np.ndarray]


@dataclass
class GaussianFactor:
    """Reusable factorization of a Gaussian predictive covariance."""

    chol: tuple[np.ndarray, bool]
    log_determinant: float


def _gaussian_nll_from_factor(
    y: np.ndarray,
    mean: np.ndarray,
    factor: GaussianFactor,
) -> float:
    error = y - mean
    alpha = cho_solve(factor.chol, error, check_finite=False)
    return float(0.5 * (error @ alpha + factor.log_determinant + y.size * LOG_2PI) / y.size)


def _factor_gaussian_covariance(covariance: np.ndarray) -> GaussianFactor:
    covariance = 0.5 * (covariance + covariance.T)
    covariance = covariance.astype(np.result_type(covariance, np.float64), copy=False)
    covariance.flat[:: covariance.shape[0] + 1] += 1e-9
    chol = cho_factor(
        covariance,
        lower=True,
        check_finite=False,
    )
    log_determinant = float(2.0 * np.log(np.diag(chol[0])).sum())
    return GaussianFactor(chol, log_determinant)


def marginal_state_from_kernel(
    y: np.ndarray,
    mu: np.ndarray,
    eta: np.ndarray,
    kernel: np.ndarray,
    jitter: float = 1e-8,
) -> MarginalState:
    """Construct a marginal state while reusing a precomputed GP kernel."""
    # Copy the kernel so callers can safely reuse it throughout a round.
    # Updating its diagonal avoids allocating another dense n-by-n matrix.
    diagonal_variance = np.exp(eta) + jitter
    covariance = kernel.astype(np.result_type(kernel, diagonal_variance), copy=True)
    covariance.flat[:: covariance.shape[0] + 1] += diagonal_variance
    chol = cho_factor(covariance, lower=True, check_finite=False)
    residual = y - mu
    alpha = cho_solve(chol, residual, check_finite=False)
    precision = cho_solve(chol, np.eye(y.size), check_finite=False)
    log_det = float(2.0 * np.log(np.diag(chol[0])).sum())
    nll = 0.5 * (residual @ alpha + log_det + y.size * LOG_2PI)
    return MarginalState(nll, covariance, precision, alpha, log_det)


def marginal_state_with_mean(
    state: MarginalState,
    y: np.ndarray,
    mu: np.ndarray,
) -> MarginalState:
    """Update mean-dependent terms while keeping covariance fixed."""
    residual = y - mu
    alpha = state.precision @ residual
    nll = 0.5 * (residual @ alpha + state.log_determinant + y.size * LOG_2PI)
    return MarginalState(
        float(nll),
        state.covariance,
        state.precision,
        alpha,
        state.log_determinant,
    )


def marginal_state(
    y: np.ndarray,
    mu: np.ndarray,
    eta: np.ndarray,
    spatial: np.ndarray,
    log_gp_variance: float,
    log_lengthscale: float,
    jitter: float = 1e-8,
) -> MarginalState:
    kernel = rbf_kernel(spatial, spatial, log_gp_variance, log_lengthscale)
    return marginal_state_from_kernel(y, mu, eta, kernel, jitter)


def gradients_and_fisher(
    y: np.ndarray,
    mu: np.ndarray,
    eta: np.ndarray,
    state: MarginalState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return gradients and Fisher blocks for (mu, log noise variance)."""
    precision = state.precision
    residual = y - mu
    d = np.exp(eta)

    grad_mu = -(precision @ residual)
    fisher_mu = precision

    grad_eta = 0.5 * d * (np.diag(precision) - state.alpha**2)
    fisher_eta = 0.5 * (d[:, None] * d[None, :] * precision**2)
    return grad_mu, fisher_mu, grad_eta, fisher_eta


def kernel_gradient_and_fisher(
    eta: np.ndarray,
    state: MarginalState,
    kernel_derivatives: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kernel score, Fisher block, and scale--kernel Fisher cross-block.

    The scale parameter is the observation-wise log noise variance eta.  The
    kernel parameters can be any differentiable covariance parameters, with
    derivative matrices supplied in ``kernel_derivatives``.
    """
    precision = state.precision
    alpha = state.alpha
    d = np.exp(eta)
    n_kernel_parameters = kernel_derivatives.shape[0]
    grad_kernel = np.empty(n_kernel_parameters)
    fisher_kernel = np.empty((n_kernel_parameters, n_kernel_parameters))
    fisher_eta_kernel = np.empty((eta.size, n_kernel_parameters))

    for index, derivative in enumerate(kernel_derivatives):
        grad_kernel[index] = 0.5 * (np.sum(precision * derivative.T) - alpha @ derivative @ alpha)
        precision_derivative = precision @ derivative @ precision
        fisher_eta_kernel[:, index] = 0.5 * d * np.diag(precision_derivative)
        # Consume each P K_j P immediately rather than retaining one dense
        # matrix per kernel parameter. Each Fisher entry uses the same sum.
        for left, left_derivative in enumerate(kernel_derivatives):
            fisher_kernel[left, index] = 0.5 * np.sum(left_derivative * precision_derivative.T)
    return grad_kernel, fisher_kernel, fisher_eta_kernel


def profile_scale_geometry(
    grad_eta: np.ndarray,
    fisher_eta: np.ndarray,
    grad_kernel: np.ndarray,
    fisher_kernel: np.ndarray,
    fisher_eta_kernel: np.ndarray,
    ridge: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Efficient scale score and Fisher metric after profiling the kernel."""
    stabilized_kernel = fisher_kernel + ridge * np.eye(fisher_kernel.shape[0])
    kernel_score_correction = np.linalg.solve(stabilized_kernel, grad_kernel)
    cross_correction = np.linalg.solve(stabilized_kernel, fisher_eta_kernel.T)
    efficient_gradient = grad_eta - fisher_eta_kernel @ kernel_score_correction
    efficient_fisher = fisher_eta - fisher_eta_kernel @ cross_correction
    efficient_fisher = 0.5 * (efficient_fisher + efficient_fisher.T)
    # The exact Schur complement is positive semidefinite.  A tiny diagonal
    # shift only repairs floating-point violations and singular directions.
    minimum_eigenvalue = np.linalg.eigvalsh(efficient_fisher)[0]
    if minimum_eigenvalue < 1e-10:
        efficient_fisher.flat[:: efficient_fisher.shape[0] + 1] += 1e-10 - minimum_eigenvalue
    return efficient_gradient, efficient_fisher


def spatial_block_split(
    spatial: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a compact spatial neighborhood around a random observed site."""
    spatial = np.asarray(spatial, dtype=float)
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")
    if spatial.shape[0] < 6:
        raise ValueError("at least six observations are required")
    rng = np.random.default_rng(seed)
    anchor = spatial[rng.integers(spatial.shape[0])]
    distances = np.sum((spatial - anchor) ** 2, axis=1)
    n_validation = max(2, int(np.ceil(validation_fraction * spatial.shape[0])))
    validation_indices = np.argsort(distances, kind="mergesort")[:n_validation]
    construction_mask = np.ones(spatial.shape[0], dtype=bool)
    construction_mask[validation_indices] = False
    return np.flatnonzero(construction_mask), validation_indices


def repeated_spatial_block_split(
    spatial: np.ndarray,
    validation_fraction: float,
    n_blocks: int,
    seed: int,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Hold out several disjoint compact blocks with a fixed total size."""
    spatial = np.asarray(spatial, dtype=float)
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be between zero and 0.5")
    if n_blocks < 1:
        raise ValueError("n_blocks must be positive")
    n_validation = max(2 * n_blocks, int(np.ceil(validation_fraction * spatial.shape[0])))
    if spatial.shape[0] - n_validation < 4:
        raise ValueError("too few construction observations for the requested blocks")
    rng = np.random.default_rng(seed)
    available = np.ones(spatial.shape[0], dtype=bool)
    block_sizes = np.full(n_blocks, n_validation // n_blocks, dtype=int)
    block_sizes[: n_validation % n_blocks] += 1
    blocks: list[np.ndarray] = []
    for block_size in block_sizes:
        available_indices = np.flatnonzero(available)
        anchor_index = int(rng.choice(available_indices))
        distances = np.sum(
            (spatial[available_indices] - spatial[anchor_index]) ** 2,
            axis=1,
        )
        block = available_indices[np.argsort(distances, kind="mergesort")[:block_size]]
        available[block] = False
        blocks.append(block)
    return np.flatnonzero(available), blocks


def gaussian_joint_nll(
    y: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
) -> float:
    """Average negative log density under a joint Gaussian distribution."""
    covariance = 0.5 * (covariance + covariance.T)
    covariance = covariance.astype(np.result_type(covariance, np.float64), copy=False)
    covariance.flat[:: covariance.shape[0] + 1] += 1e-9
    chol = cho_factor(
        covariance,
        lower=True,
        check_finite=False,
    )
    error = y - mean
    alpha = cho_solve(chol, error, check_finite=False)
    return float(
        0.5 * (error @ alpha + 2.0 * np.log(np.diag(chol[0])).sum() + y.size * LOG_2PI) / y.size
    )


def membership_matrix(leaf_ids: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    leaf_ids = np.asarray(leaf_ids)
    unique = np.unique(leaf_ids)
    z = (leaf_ids[:, None] == unique[None, :]).astype(float)
    return z, unique


def fisher_project(
    gradient: np.ndarray,
    fisher: np.ndarray,
    z: np.ndarray,
    reg_lambda: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Project a negative natural-gradient step into a fixed tree partition."""
    system = z.T @ fisher @ z + reg_lambda * np.eye(z.shape[1])
    rhs = -(z.T @ gradient)
    leaf_values = np.linalg.solve(system, rhs)
    update = z @ leaf_values
    local_change = (
        gradient @ update
        + 0.5 * update @ fisher @ update
        + 0.5 * reg_lambda * (leaf_values @ leaf_values)
    )
    return update, leaf_values, -float(local_change)


@dataclass
class DenseTreeNode:
    node_id: int
    sample_indices: np.ndarray
    depth: int
    feature: int = -1
    threshold: float = np.nan
    left: "DenseTreeNode | None" = None
    right: "DenseTreeNode | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


class DenseFisherTree:
    """Binary tree whose partitions are selected using a dense Fisher metric."""

    def __init__(self, root: DenseTreeNode) -> None:
        self.root = root

    def apply(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        output = np.empty(x.shape[0], dtype=int)
        for row_index, row in enumerate(x):
            node = self.root
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
                assert node is not None
            output[row_index] = node.node_id
        return output


def _partition_matrix(
    n_samples: int,
    partitions: list[np.ndarray],
) -> np.ndarray:
    z = np.zeros((n_samples, len(partitions)))
    for column, indices in enumerate(partitions):
        z[indices, column] = 1.0
    return z


def covariance_aware_tree(
    x: np.ndarray,
    gradient: np.ndarray,
    fisher: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int,
    reg_lambda: float,
) -> tuple[DenseFisherTree, np.ndarray, np.ndarray, float]:
    """Greedily maximize the exact global dense-Fisher partition gain.

    Every candidate split is evaluated after rebuilding the membership matrix
    for the complete tree.  Consequently, splitting one leaf is allowed to
    change the optimal values of all other leaves.
    """
    x = np.asarray(x, dtype=float)
    n_samples, n_features = x.shape
    next_node_id = 1
    root = DenseTreeNode(0, np.arange(n_samples), 0)
    leaves = [root]
    root_z = np.ones((n_samples, 1))
    _, _, current_gain = fisher_project(gradient, fisher, root_z, reg_lambda)

    while len(leaves) < 2**max_depth:
        best = None
        for leaf_position, leaf in enumerate(leaves):
            indices = leaf.sample_indices
            if leaf.depth >= max_depth or indices.size < 2 * min_samples_leaf:
                continue
            for feature in range(n_features):
                order = np.argsort(x[indices, feature], kind="mergesort")
                ordered_indices = indices[order]
                ordered_values = x[ordered_indices, feature]
                for split_position in range(
                    min_samples_leaf,
                    indices.size - min_samples_leaf + 1,
                ):
                    if ordered_values[split_position - 1] >= ordered_values[split_position]:
                        continue
                    left_indices = ordered_indices[:split_position]
                    right_indices = ordered_indices[split_position:]
                    partitions = [item.sample_indices for item in leaves]
                    partitions = (
                        partitions[:leaf_position]
                        + [left_indices, right_indices]
                        + partitions[leaf_position + 1 :]
                    )
                    z = _partition_matrix(n_samples, partitions)
                    _, _, gain = fisher_project(gradient, fisher, z, reg_lambda)
                    threshold = 0.5 * (
                        ordered_values[split_position - 1] + ordered_values[split_position]
                    )
                    candidate = (
                        gain,
                        leaf_position,
                        feature,
                        threshold,
                        left_indices,
                        right_indices,
                    )
                    if best is None or candidate[0] > best[0]:
                        best = candidate

        if best is None or best[0] <= current_gain + 1e-12:
            break
        (
            current_gain,
            leaf_position,
            feature,
            threshold,
            left_indices,
            right_indices,
        ) = best
        parent = leaves[leaf_position]
        parent.feature = feature
        parent.threshold = threshold
        parent.left = DenseTreeNode(next_node_id, left_indices, parent.depth + 1)
        parent.right = DenseTreeNode(next_node_id + 1, right_indices, parent.depth + 1)
        next_node_id += 2
        leaves = leaves[:leaf_position] + [parent.left, parent.right] + leaves[leaf_position + 1 :]

    leaves = sorted(leaves, key=lambda node: node.node_id)
    z = _partition_matrix(n_samples, [leaf.sample_indices for leaf in leaves])
    _, leaf_values, final_gain = fisher_project(gradient, fisher, z, reg_lambda)
    leaf_ids = np.array([leaf.node_id for leaf in leaves])
    return DenseFisherTree(root), leaf_ids, leaf_values, final_gain


@dataclass
class TreeUpdate:
    tree: object
    leaf_ids: np.ndarray
    leaf_values: np.ndarray
    step_size: float

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        """Predict the unscaled leaf update represented by this tree."""
        leaves = self.tree.apply(x)
        positions = np.searchsorted(self.leaf_ids, leaves)
        return self.leaf_values[positions]

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.step_size * self.predict_raw(x)


class CorrelatedNaturalGradientRegressor:
    """Dense Gaussian reference implementation for structured kernels."""

    def __init__(
        self,
        *,
        n_estimators: int = 12,
        max_depth: int = 2,
        min_samples_leaf: int = 10,
        learning_rate: float = 0.2,
        reg_lambda: float = 1e-3,
        geometry: str = "full",
        mean_fisher_shrinkage: float | None = None,
        scale_fisher_shrinkage: float | None = None,
        split_search: str = "proposal",
        scale_geometry: str = "fixed",
        profile_ridge: float = 1e-8,
        scale_learning_rate: float | None = None,
        scale_reg_lambda: float | None = None,
        max_abs_eta_update: float | None = None,
        update_strategy: str = "cyclic",
        selection_target: str = "training",
        selection_fraction: float = 0.2,
        selection_repeats: int = 3,
        selection_min_improvement: float = 0.0,
        scale_selection_se_multiplier: float = 1.0,
        selection_patience: int | None = None,
        scale_selection_patience: int | None = None,
        max_scale_updates: int | None = None,
        kernel: Kernel | None = None,
        fit_kernel: bool = False,
        kernel_update_interval: int = 3,
        analytic_kernel_grad: bool = True,
        warm_start_kernel: bool = False,
        kernel_maxiter: int = 50,
        weighted_proposals: bool = False,
        max_features: int | float | str | None = None,
        subsample: float = 1.0,
        random_state: int = 0,
    ) -> None:
        if geometry not in {"full", "diagonal"}:
            raise ValueError("geometry must be 'full' or 'diagonal'")
        if split_search not in {"proposal", "covariance_aware", "hybrid"}:
            raise ValueError("split_search must be 'proposal', 'covariance_aware', or 'hybrid'")
        if scale_geometry not in {"fixed", "profiled"}:
            raise ValueError("scale_geometry must be 'fixed' or 'profiled'")
        if update_strategy not in {"cyclic", "noncyclic", "paired"}:
            raise ValueError("update_strategy must be 'cyclic', 'noncyclic', or 'paired'")
        if selection_target not in {
            "training",
            "interpolation",
            "new_latent",
        }:
            raise ValueError(
                "selection_target must be 'training', 'interpolation', or 'new_latent'"
            )
        if selection_target != "training" and update_strategy not in {"noncyclic", "paired"}:
            raise ValueError(
                "prediction-risk selection requires update_strategy='noncyclic' or 'paired'"
            )
        if not 0.0 < selection_fraction < 0.5:
            raise ValueError("selection_fraction must be between zero and 0.5")
        if selection_repeats < 1:
            raise ValueError("selection_repeats must be positive")
        if selection_min_improvement < 0.0:
            raise ValueError("selection_min_improvement must be nonnegative")
        if scale_selection_se_multiplier < 0.0:
            raise ValueError("scale_selection_se_multiplier must be nonnegative")
        if kernel_update_interval < 1:
            raise ValueError("kernel_update_interval must be positive")
        if selection_patience is not None and selection_patience < 1:
            raise ValueError("selection_patience must be positive or None")
        for name, value in (
            ("mean_fisher_shrinkage", mean_fisher_shrinkage),
            ("scale_fisher_shrinkage", scale_fisher_shrinkage),
        ):
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between zero and one")
        if profile_ridge <= 0.0:
            raise ValueError("profile_ridge must be positive")
        if scale_learning_rate is not None and scale_learning_rate <= 0.0:
            raise ValueError("scale_learning_rate must be positive or None")
        if scale_reg_lambda is not None and scale_reg_lambda < 0.0:
            raise ValueError("scale_reg_lambda must be nonnegative or None")
        if max_abs_eta_update is not None and max_abs_eta_update <= 0.0:
            raise ValueError("max_abs_eta_update must be positive or None")
        if scale_selection_patience is not None and scale_selection_patience < 1:
            raise ValueError("scale_selection_patience must be positive or None")
        if max_scale_updates is not None and max_scale_updates < 0:
            raise ValueError("max_scale_updates must be nonnegative or None")
        if kernel is not None and not isinstance(kernel, Kernel):
            raise TypeError("kernel must implement the KDBoost Kernel interface")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.geometry = geometry
        default_shrinkage = 1.0 if geometry == "full" else 0.0
        self.mean_fisher_shrinkage = (
            default_shrinkage if mean_fisher_shrinkage is None else mean_fisher_shrinkage
        )
        self.scale_fisher_shrinkage = (
            default_shrinkage if scale_fisher_shrinkage is None else scale_fisher_shrinkage
        )
        self.split_search = split_search
        self.scale_geometry = scale_geometry
        self.profile_ridge = profile_ridge
        self.scale_learning_rate = scale_learning_rate
        self.scale_reg_lambda = scale_reg_lambda
        self.max_abs_eta_update = max_abs_eta_update
        self.update_strategy = update_strategy
        self.selection_target = selection_target
        self.selection_fraction = selection_fraction
        self.selection_repeats = selection_repeats
        self.selection_min_improvement = selection_min_improvement
        self.scale_selection_se_multiplier = scale_selection_se_multiplier
        self.selection_patience = selection_patience
        self.scale_selection_patience = scale_selection_patience
        self.max_scale_updates = max_scale_updates
        if not 0.0 < subsample <= 1.0:
            raise ValueError("subsample must be in (0, 1]")
        if kernel_maxiter < 1:
            raise ValueError("kernel_maxiter must be positive")
        self.kernel = RBFKernel() if kernel is None else kernel
        self.fit_kernel = fit_kernel
        self.kernel_update_interval = kernel_update_interval
        self.analytic_kernel_grad = bool(analytic_kernel_grad)
        self.warm_start_kernel = bool(warm_start_kernel)
        self.kernel_maxiter = int(kernel_maxiter)
        self.weighted_proposals = bool(weighted_proposals)
        self.max_features = max_features
        self.subsample = float(subsample)
        self.random_state = random_state

    def _set_kernel_parameters(self, parameters: ArrayLike) -> None:
        values = self.kernel.validate_parameters(parameters)
        self.kernel_parameters_ = values.copy()
        # Preserve the fitted attributes used by existing benchmark outputs.
        names = dict(zip(self.kernel.parameter_names, values))
        self.log_gp_variance_ = float(names.get("log_variance", np.nan))
        self.log_lengthscale_ = float(names.get("log_lengthscale", np.nan))

    def fitted_kernel_component_variances(self) -> dict[str, float]:
        """Report fitted additive-component variances, when available."""
        self._ensure_kernel_parameters()
        reporter = getattr(self.kernel, "component_variances", None)
        if reporter is None:
            names = tuple(self.kernel.parameter_names)
            if "log_variance" not in names:
                return {}
            return {
                type(self.kernel).__name__: float(
                    np.exp(self.kernel_parameters_[names.index("log_variance")])
                )
            }
        return reporter(self.kernel_parameters_)

    def kernel_spectral_diagnostics(
        self,
        *,
        center: bool = True,
        eigenspace_ranks: tuple[int, ...] = (1, 2, 5, 10),
    ) -> dict[str, object]:
        """Report outcome-independent spectra and overlap of base components."""
        self._ensure_kernel_parameters()
        reporter = getattr(self.kernel, "base_component_matrices", None)
        if reporter is None:
            raise TypeError(f"{type(self.kernel).__name__} does not expose base components")
        if not hasattr(self, "spatial_train_"):
            raise RuntimeError("the model must be fitted before diagnostics")
        matrices = reporter(self.spatial_train_, self.spatial_train_, self.kernel_parameters_)
        return spectral_kernel_diagnostics(
            matrices, center=center, eigenspace_ranks=eigenspace_ranks
        )

    def kernel_fisher_diagnostics(
        self,
        *,
        ridge: float = 1e-4,
        ridge_sequence: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2),
        direction: str = "base_variance",
    ) -> dict[str, object]:
        """Report representation redundancy in the fitted precision geometry."""
        if direction not in {"base_variance", "fitted_contribution"}:
            raise ValueError("direction must be 'base_variance' or 'fitted_contribution'")
        if not hasattr(self, "train_state_"):
            raise RuntimeError("the model must be fitted before diagnostics")
        reporter = getattr(self.kernel, "base_component_matrices", None)
        if reporter is None:
            raise TypeError(f"{type(self.kernel).__name__} does not expose base components")
        matrices = reporter(self.spatial_train_, self.spatial_train_, self.kernel_parameters_)
        if direction == "fitted_contribution":
            variances = self.fitted_kernel_component_variances()
            matrices = {name: variances[name] * matrix for name, matrix in matrices.items()}
        output = kernel_fisher_diagnostics(
            self.train_state_.precision,
            matrices,
            ridge=ridge,
            ridge_sequence=ridge_sequence,
        )
        output["direction"] = direction
        return output

    def restricted_representation_score_test(
        self,
        omitted_name: str,
        omitted_direction: ArrayLike,
        *,
        ridge: float = 1e-4,
        n_bootstrap: int = 1999,
        random_state: int = 0,
    ) -> dict[str, object]:
        """Test an omitted covariance direction at this restricted fitted model."""
        if not hasattr(self, "train_state_"):
            raise RuntimeError("the restricted model must be fitted before testing")
        nuisance = {
            name: derivative
            for name, derivative in zip(
                self.kernel.parameter_names,
                self._kernel_derivatives(self.spatial_train_),
            )
        }
        return restricted_representation_score_test(
            self.train_state_,
            omitted_name,
            omitted_direction,
            nuisance,
            ridge=ridge,
            n_bootstrap=n_bootstrap,
            random_state=random_state,
        )

    def _initialize_kernel_parameters(
        self,
        init_log_gp_variance: float,
        init_log_lengthscale: float,
        init_kernel_parameters: ArrayLike | None,
    ) -> None:
        parameters = (
            self.kernel.initial_parameters(init_log_gp_variance, init_log_lengthscale)
            if init_kernel_parameters is None
            else init_kernel_parameters
        )
        self._set_kernel_parameters(parameters)

    def _ensure_kernel_parameters(self) -> None:
        """Initialize parameters for legacy internal calls made before fit."""
        if hasattr(self, "kernel_parameters_"):
            return
        self._set_kernel_parameters(
            self.kernel.initial_parameters(
                getattr(self, "log_gp_variance_", 0.0),
                getattr(self, "log_lengthscale_", 0.0),
            )
        )

    def _kernel_matrix(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        self._ensure_kernel_parameters()
        return self.kernel.matrix(first, second, self.kernel_parameters_)

    def _kernel_derivatives(self, structured: np.ndarray) -> np.ndarray:
        self._ensure_kernel_parameters()
        return self.kernel.derivatives(structured, self.kernel_parameters_)

    def _marginal_state(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        structured: np.ndarray,
    ) -> MarginalState:
        return marginal_state_from_kernel(y, mu, eta, self._kernel_matrix(structured, structured))

    @staticmethod
    def _metric(fisher: np.ndarray, shrinkage: float) -> np.ndarray:
        metric = shrinkage * fisher
        # Retain the diagonal exactly without allocating a dense diagonal
        # matrix and two dense intermediate arrays.
        np.fill_diagonal(metric, np.diag(fisher))
        return metric

    def _parameter_metric(self, fisher: np.ndarray, parameter: str) -> np.ndarray:
        shrinkage = self.mean_fisher_shrinkage if parameter == "mu" else self.scale_fisher_shrinkage
        return self._metric(fisher, shrinkage)

    def _parameter_reg_lambda(self, parameter: str) -> float:
        if parameter == "eta" and self.scale_reg_lambda is not None:
            return self.scale_reg_lambda
        return self.reg_lambda

    def _round_kernel_cache(
        self,
        spatial_construction: np.ndarray,
        validation_spatial: list[np.ndarray],
    ) -> RoundKernelCache:
        """Build every GP kernel matrix used repeatedly in one round."""
        construction = self._kernel_matrix(spatial_construction, spatial_construction)
        construction_derivatives = self._kernel_derivatives(spatial_construction)
        validation = [self._kernel_matrix(block, block) for block in validation_spatial]
        cross = [self._kernel_matrix(block, spatial_construction) for block in validation_spatial]
        return RoundKernelCache(construction, construction_derivatives, validation, cross)

    def _make_update_candidates(
        self,
        x: np.ndarray,
        gradient: np.ndarray,
        fisher: np.ndarray,
        seed: int,
        parameter: str,
    ) -> list[tuple[str, object, np.ndarray, np.ndarray, float]]:
        metric = self._parameter_metric(fisher, parameter)
        reg_lambda = self._parameter_reg_lambda(parameter)
        candidates: list[tuple[str, object, np.ndarray, np.ndarray, float]] = []
        if self.split_search in {"covariance_aware", "hybrid"}:
            tree, leaf_ids, leaf_values, gain = covariance_aware_tree(
                x,
                gradient,
                metric,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                reg_lambda=reg_lambda,
            )
            candidates.append(("covariance_aware", tree, leaf_ids, leaf_values, gain))
            if self.split_search == "covariance_aware":
                return candidates
        stabilized = metric + 1e-10 * np.eye(metric.shape[0])
        natural_target = np.linalg.solve(stabilized, -gradient)

        # A standard CART fit cannot optimize a dense Fisher split criterion.
        # Generate a small, deterministic set of plausible partitions, then
        # score and refit every partition under the requested Fisher metric.
        # The diagonal target often proposes useful local splits even when the
        # final projection uses the full metric.
        diagonal_target = -gradient / np.maximum(np.diag(fisher), 1e-10)
        scaled_gradient = -gradient / max(np.std(gradient), 1e-10)
        proposal_targets = (natural_target, diagonal_target, scaled_gradient)
        diag_weights = np.maximum(np.diag(metric), 1e-10) if self.weighted_proposals else None
        if self.subsample < 1.0:
            rng = np.random.default_rng(seed)
            n_sub = max(2 * self.min_samples_leaf, int(round(self.subsample * x.shape[0])))
            n_sub = min(n_sub, x.shape[0])
            sub_idx = rng.choice(x.shape[0], size=n_sub, replace=False)
        else:
            sub_idx = None
        best = None
        for offset, target in enumerate(proposal_targets):
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed + offset,
            )
            if sub_idx is None:
                tree.fit(x, target, sample_weight=diag_weights)
            else:
                sw = None if diag_weights is None else diag_weights[sub_idx]
                tree.fit(x[sub_idx], target[sub_idx], sample_weight=sw)
            z, leaf_ids = membership_matrix(tree.apply(x))
            _, leaf_values, predicted_gain = fisher_project(gradient, metric, z, reg_lambda)
            candidate = (predicted_gain, tree, leaf_ids, leaf_values)
            if best is None or candidate[0] > best[0]:
                best = candidate
        assert best is not None
        predicted_gain, tree, leaf_ids, leaf_values = best
        candidates.append(("proposal", tree, leaf_ids, leaf_values, predicted_gain))
        return candidates

    def _make_update(
        self,
        x: np.ndarray,
        gradient: np.ndarray,
        fisher: np.ndarray,
        seed: int,
        parameter: str = "mu",
        forced_search: str | None = None,
    ) -> tuple[object, np.ndarray, np.ndarray, float]:
        candidates = self._make_update_candidates(x, gradient, fisher, seed, parameter)
        if forced_search is not None:
            candidates = [item for item in candidates if item[0] == forced_search]
            if not candidates:
                raise ValueError(f"split candidate {forced_search!r} is unavailable")
        selected = max(candidates, key=lambda item: item[4])
        _, tree, leaf_ids, leaf_values, predicted_gain = selected
        return tree, leaf_ids, leaf_values, predicted_gain

    def _line_search(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        spatial: np.ndarray,
        update: np.ndarray,
        parameter: str,
        current_nll: float,
    ) -> float:
        step = (
            self.scale_learning_rate
            if parameter == "eta" and self.scale_learning_rate is not None
            else self.learning_rate
        )
        if parameter == "eta" and self.max_abs_eta_update is not None:
            maximum = float(np.max(np.abs(update)))
            if maximum > 0.0:
                step = min(step, self.max_abs_eta_update / maximum)
        base_state = self._marginal_state(y, mu, eta, spatial) if parameter == "mu" else None
        for _ in range(14):
            candidate_mu = mu + step * update if parameter == "mu" else mu
            candidate_eta = eta + step * update if parameter == "eta" else eta
            candidate_eta = np.clip(candidate_eta, -8.0, 5.0)
            if base_state is not None:
                value = marginal_state_with_mean(base_state, y, candidate_mu).nll
            else:
                value = self._marginal_state(y, candidate_mu, candidate_eta, spatial).nll
            if value < current_nll - 1e-10:
                return step
            step *= 0.5
        return 0.0

    def _initial_step(self, update: np.ndarray, parameter: str) -> float:
        """Return the largest configured step before likelihood backtracking."""
        step = (
            self.scale_learning_rate
            if parameter == "eta" and self.scale_learning_rate is not None
            else self.learning_rate
        )
        if parameter == "eta" and self.max_abs_eta_update is not None:
            maximum = float(np.max(np.abs(update)))
            if maximum > 0.0:
                step = min(step, self.max_abs_eta_update / maximum)
        return float(step)

    def _joint_step_candidates(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        spatial: np.ndarray,
        mean_update: np.ndarray | None,
        eta_update: np.ndarray | None,
        current_nll: float,
        *,
        require_mean: bool | None = None,
        require_eta: bool | None = None,
    ) -> list[tuple[float, float, float]]:
        """Feasible two-parameter steps, including the unchanged model.

        The grid is deliberately small. Every returned pair decreases (or is
        exactly equal to) the exact construction likelihood; held-out risk can
        subsequently choose among them. ``require_*`` is used when replaying a
        selected mean/scale activity pattern on all training observations.
        """
        candidates = self._joint_step_candidates_with_states(
            y,
            mu,
            eta,
            spatial,
            mean_update,
            eta_update,
            current_nll,
            require_mean=require_mean,
            require_eta=require_eta,
        )
        return [(mean_step, eta_step, value) for mean_step, eta_step, value, _ in candidates]

    def _joint_step_candidates_with_states(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        spatial: np.ndarray,
        mean_update: np.ndarray | None,
        eta_update: np.ndarray | None,
        current_nll: float,
        *,
        require_mean: bool | None = None,
        require_eta: bool | None = None,
        kernel: np.ndarray | None = None,
        current_state: MarginalState | None = None,
    ) -> list[tuple[float, float, float, MarginalState]]:
        """Feasible joint steps with one factorization per scale step."""
        if kernel is None:
            kernel = self._kernel_matrix(spatial, spatial)
        mean_levels = [0.0]
        if mean_update is not None:
            initial = self._initial_step(mean_update, "mu")
            mean_levels.extend(initial * factor for factor in (1.0, 0.5, 0.25, 0.125))
        eta_levels = [0.0]
        if eta_update is not None:
            initial = self._initial_step(eta_update, "eta")
            eta_levels.extend(initial * factor for factor in (1.0, 0.5, 0.25, 0.125))

        candidates: list[tuple[float, float, float, MarginalState]] = []
        for eta_step in eta_levels:
            if require_eta is not None and (eta_step > 0.0) != require_eta:
                continue
            candidate_eta = (
                eta if eta_update is None else np.clip(eta + eta_step * eta_update, -8.0, 5.0)
            )
            if eta_step == 0.0 and current_state is not None:
                covariance_state = current_state
            else:
                covariance_state = marginal_state_from_kernel(y, mu, candidate_eta, kernel)
            for mean_step in mean_levels:
                if require_mean is not None and (mean_step > 0.0) != require_mean:
                    continue
                candidate_mu = mu if mean_update is None else mu + mean_step * mean_update
                candidate_state = (
                    covariance_state
                    if mean_step == 0.0
                    else marginal_state_with_mean(covariance_state, y, candidate_mu)
                )
                value = candidate_state.nll
                if value <= current_nll + 1e-10:
                    candidates.append(
                        (
                            float(mean_step),
                            float(eta_step),
                            float(value),
                            candidate_state,
                        )
                    )
        if candidates:
            return candidates
        # A replayed activity pattern can occasionally cease to be a descent
        # direction after refitting on all observations. Failing closed keeps
        # the exact training likelihood monotone.
        if current_state is None:
            current_state = marginal_state_from_kernel(y, mu, eta, kernel)
        return [(0.0, 0.0, float(current_nll), current_state)]

    def _best_partition_update(
        self,
        x: np.ndarray,
        gradient: np.ndarray,
        fisher: np.ndarray,
        seed: int,
        parameter: str,
    ) -> tuple[str, TreeUpdate, np.ndarray, float, dict[str, float]]:
        """Choose a partition by construction gain, then return its raw update."""
        candidates = self._make_update_candidates(x, gradient, fisher, seed, parameter)
        search, tree, leaf_ids, leaf_values, gain = max(candidates, key=lambda item: item[4])
        update = TreeUpdate(tree, leaf_ids, leaf_values, 0.0)
        raw = update.predict_raw(x)
        gains = {name: float(value) for name, _, _, _, value in candidates}
        return search, update, raw, float(gain), gains

    def _scale_gradient_and_metric(
        self,
        eta: np.ndarray,
        state: MarginalState,
        grad_eta: np.ndarray,
        fisher_eta: np.ndarray,
        spatial: np.ndarray,
        kernel_derivatives: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.scale_geometry == "fixed":
            return grad_eta, fisher_eta
        derivatives = (
            kernel_derivatives
            if kernel_derivatives is not None
            else self._kernel_derivatives(spatial)
        )
        grad_kernel, fisher_kernel, cross = kernel_gradient_and_fisher(eta, state, derivatives)
        return profile_scale_geometry(
            grad_eta,
            fisher_eta,
            grad_kernel,
            fisher_kernel,
            cross,
            ridge=self.profile_ridge,
        )

    def _propose_update(
        self,
        x: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        spatial: np.ndarray,
        gradient: np.ndarray,
        fisher: np.ndarray,
        parameter: str,
        current_nll: float,
        seed: int,
        forced_search: str | None = None,
    ) -> tuple[TreeUpdate, np.ndarray, float, float]:
        tree, leaf_ids, leaf_values, local_gain = self._make_update(
            x, gradient, fisher, seed, parameter, forced_search
        )
        z, _ = membership_matrix(tree.apply(x))
        raw_update = z @ leaf_values
        step = self._line_search(
            y,
            mu,
            eta,
            spatial,
            raw_update,
            parameter,
            current_nll,
        )
        candidate_mu = mu + step * raw_update if parameter == "mu" else mu
        candidate_eta = np.clip(eta + step * raw_update, -8.0, 5.0) if parameter == "eta" else eta
        candidate_nll = self._marginal_state(y, candidate_mu, candidate_eta, spatial).nll
        return (
            TreeUpdate(tree, leaf_ids, leaf_values, step),
            raw_update,
            local_gain,
            candidate_nll,
        )

    def _prediction_risk(
        self,
        y_construction: np.ndarray,
        mu_construction: np.ndarray,
        eta_construction: np.ndarray,
        spatial_construction: np.ndarray,
        y_validation: np.ndarray,
        mu_validation: np.ndarray,
        eta_validation: np.ndarray,
        spatial_validation: np.ndarray,
        target: str,
    ) -> float:
        """Joint validation risk for a shared or independent latent process."""
        state = self._marginal_state(
            y_construction,
            mu_construction,
            eta_construction,
            spatial_construction,
        )
        validation_kernel = self._kernel_matrix(spatial_validation, spatial_validation)
        if target == "interpolation":
            cross = self._kernel_matrix(spatial_validation, spatial_construction)
            predictive_mean = mu_validation + cross @ state.alpha
            predictive_covariance = (
                validation_kernel
                - cross @ state.precision @ cross.T
                + np.diag(np.exp(eta_validation))
            )
        elif target == "new_latent":
            # The validation observations share a new GP realization with one
            # another, but it is independent of the fitted realization.
            predictive_mean = mu_validation
            predictive_covariance = validation_kernel + np.diag(np.exp(eta_validation))
        else:
            raise ValueError("target must be 'interpolation' or 'new_latent'")
        return gaussian_joint_nll(y_validation, predictive_mean, predictive_covariance)

    def _predictive_factor(
        self,
        state: MarginalState,
        eta_validation: np.ndarray,
        validation_kernel: np.ndarray,
        cross_kernel: np.ndarray,
        target: str,
    ) -> GaussianFactor:
        """Factor a predictive covariance independently of its mean."""
        if target == "interpolation":
            covariance = (
                validation_kernel
                - cross_kernel @ state.precision @ cross_kernel.T
                + np.diag(np.exp(eta_validation))
            )
        elif target == "new_latent":
            covariance = validation_kernel + np.diag(np.exp(eta_validation))
        else:
            raise ValueError("target must be 'interpolation' or 'new_latent'")
        return _factor_gaussian_covariance(covariance)

    def _prediction_risk_cached(
        self,
        state: MarginalState,
        y_validation: np.ndarray,
        mu_validation: np.ndarray,
        cross_kernel: np.ndarray,
        factor: GaussianFactor,
        target: str,
    ) -> float:
        """Evaluate risk while reusing construction and predictive factors."""
        predictive_mean = (
            mu_validation + cross_kernel @ state.alpha
            if target == "interpolation"
            else mu_validation
        )
        return _gaussian_nll_from_factor(y_validation, predictive_mean, factor)

    @staticmethod
    def _mean_and_standard_error(values: np.ndarray) -> tuple[float, float]:
        values = np.asarray(values, dtype=float)
        standard_error = (
            float(np.std(values, ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
        )
        return float(np.mean(values)), standard_error

    def _select_repeated_risk_candidate(
        self,
        evaluated_steps: list[dict[str, object]],
        current_block_risks: np.ndarray,
    ) -> tuple[dict[str, object], dict[str, float | bool]]:
        """Choose a joint step, requiring extra evidence for a scale update."""
        for candidate in evaluated_steps:
            mean_risk, risk_se = self._mean_and_standard_error(
                np.asarray(candidate["block_risks"], dtype=float)
            )
            candidate["mean_risk"] = mean_risk
            candidate["risk_se"] = risk_se
        no_update = next(
            candidate
            for candidate in evaluated_steps
            if candidate["mean_step"] == 0.0 and candidate["eta_step"] == 0.0
        )
        best_without_scale = min(
            (candidate for candidate in evaluated_steps if candidate["eta_step"] == 0.0),
            key=lambda candidate: (
                candidate["mean_risk"],
                int(candidate["mean_step"] > 0.0),
            ),
        )
        best_overall = min(
            evaluated_steps,
            key=lambda candidate: (
                candidate["mean_risk"],
                int(candidate["mean_step"] > 0.0) + int(candidate["eta_step"] > 0.0),
            ),
        )
        selected = best_overall
        scale_accepted = False
        scale_difference = float("nan")
        scale_difference_se = float("nan")
        scale_upper_bound = float("nan")
        if best_overall["eta_step"] > 0.0:
            paired_differences = np.asarray(best_overall["block_risks"], dtype=float) - np.asarray(
                best_without_scale["block_risks"], dtype=float
            )
            scale_difference, scale_difference_se = self._mean_and_standard_error(
                paired_differences
            )
            scale_upper_bound = (
                scale_difference + self.scale_selection_se_multiplier * scale_difference_se
            )
            scale_accepted = bool(scale_upper_bound < -self.selection_min_improvement)
            if not scale_accepted:
                selected = best_without_scale

        improvement = np.asarray(selected["block_risks"], dtype=float) - np.asarray(
            current_block_risks, dtype=float
        )
        mean_improvement, improvement_se = self._mean_and_standard_error(improvement)
        if mean_improvement >= -self.selection_min_improvement:
            selected = no_update
            scale_accepted = False
            mean_improvement = 0.0
            improvement_se = 0.0

        diagnostics: dict[str, float | bool] = {
            "scale_accepted": scale_accepted,
            "scale_risk_difference": scale_difference,
            "scale_risk_difference_se": scale_difference_se,
            "scale_acceptance_upper_bound": scale_upper_bound,
            "selected_risk_difference": mean_improvement,
            "selected_risk_difference_se": improvement_se,
        }
        return selected, diagnostics

    def _select_paired_schedule(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
        y: np.ndarray,
    ) -> tuple[list[str], list[dict[str, object]], np.ndarray, np.ndarray]:
        """Select joint rounds using repeated compact-block risk differences."""
        construction, validation_blocks = repeated_spatial_block_split(
            spatial,
            self.selection_fraction,
            self.selection_repeats,
            self.random_state + 7919,
        )
        validation = np.concatenate(validation_blocks)
        x_fit = x[construction]
        s_fit = spatial[construction]
        y_fit = y[construction]
        x_validation = [x[indices] for indices in validation_blocks]
        s_validation = [spatial[indices] for indices in validation_blocks]
        y_validation = [y[indices] for indices in validation_blocks]
        base_mu = float(np.mean(y_fit))
        base_eta = float(np.log(np.var(y_fit) * 0.4 + 1e-4))
        mu_fit = np.full(y_fit.size, base_mu)
        eta_fit = np.full(y_fit.size, base_eta)
        mu_validation = [np.full(values.size, base_mu) for values in y_validation]
        eta_validation = [np.full(values.size, base_eta) for values in y_validation]
        schedule: list[str] = []
        history: list[dict[str, object]] = []
        kernel_cache = self._round_kernel_cache(s_fit, s_validation)
        state = marginal_state_from_kernel(y_fit, mu_fit, eta_fit, kernel_cache.construction)
        current_factors = [
            self._predictive_factor(
                state,
                eta_block,
                validation_kernel,
                cross_kernel,
                self.selection_target,
            )
            for eta_block, validation_kernel, cross_kernel in zip(
                eta_validation, kernel_cache.validation, kernel_cache.cross
            )
        ]
        current_block_risks = np.array(
            [
                self._prediction_risk_cached(
                    state,
                    y_block,
                    mu_block,
                    cross_kernel,
                    factor,
                    self.selection_target,
                )
                for y_block, mu_block, cross_kernel, factor in zip(
                    y_validation,
                    mu_validation,
                    kernel_cache.cross,
                    current_factors,
                )
            ]
        )
        current_risk = float(np.mean(current_block_risks))
        path_risks = [current_risk]
        scale_enabled = self.max_scale_updates != 0
        n_scale_updates = 0

        for iteration in range(self.n_estimators):
            kernel_cache = self._round_kernel_cache(s_fit, s_validation)
            state = marginal_state_from_kernel(y_fit, mu_fit, eta_fit, kernel_cache.construction)
            grad_mu, fisher_mu, grad_eta, fisher_eta = gradients_and_fisher(
                y_fit, mu_fit, eta_fit, state
            )
            grad_eta, fisher_eta = self._scale_gradient_and_metric(
                eta_fit,
                state,
                grad_eta,
                fisher_eta,
                s_fit,
                kernel_cache.construction_derivatives,
            )
            (
                mean_search,
                mean_tree,
                mean_raw,
                mean_gain,
                mean_family_gains,
            ) = self._best_partition_update(
                x_fit,
                grad_mu,
                fisher_mu,
                self.random_state + 2 * iteration,
                "mu",
            )
            eta_search = "disabled"
            eta_tree = None
            eta_raw = None
            eta_gain = float("nan")
            eta_family_gains: dict[str, float] = {}
            if scale_enabled:
                (
                    eta_search,
                    eta_tree,
                    eta_raw,
                    eta_gain,
                    eta_family_gains,
                ) = self._best_partition_update(
                    x_fit,
                    grad_eta,
                    fisher_eta,
                    self.random_state + 2 * iteration + 1,
                    "eta",
                )

            feasible_steps = self._joint_step_candidates_with_states(
                y_fit,
                mu_fit,
                eta_fit,
                s_fit,
                mean_raw,
                eta_raw,
                state.nll,
                kernel=kernel_cache.construction,
                current_state=state,
            )
            mean_validation_raw = [mean_tree.predict_raw(x_block) for x_block in x_validation]
            eta_validation_raw = (
                None
                if eta_tree is None
                else [eta_tree.predict_raw(x_block) for x_block in x_validation]
            )
            evaluated_steps: list[dict[str, object]] = []
            predictive_factors: dict[tuple[float, int], GaussianFactor] = {}
            for (
                mean_step,
                eta_step,
                construction_nll,
                candidate_state,
            ) in feasible_steps:
                block_risk_values = []
                for index, (
                    y_block,
                    mu_block,
                    eta_block,
                    mean_raw_block,
                ) in enumerate(
                    zip(
                        y_validation,
                        mu_validation,
                        eta_validation,
                        mean_validation_raw,
                    )
                ):
                    factor_key = (eta_step, index)
                    if factor_key not in predictive_factors:
                        candidate_eta_block = (
                            eta_block
                            if eta_validation_raw is None
                            else np.clip(
                                eta_block + eta_step * eta_validation_raw[index],
                                -8.0,
                                5.0,
                            )
                        )
                        predictive_factors[factor_key] = self._predictive_factor(
                            candidate_state,
                            candidate_eta_block,
                            kernel_cache.validation[index],
                            kernel_cache.cross[index],
                            self.selection_target,
                        )
                    block_risk_values.append(
                        self._prediction_risk_cached(
                            candidate_state,
                            y_block,
                            mu_block + mean_step * mean_raw_block,
                            kernel_cache.cross[index],
                            predictive_factors[factor_key],
                            self.selection_target,
                        )
                    )
                block_risks = np.asarray(block_risk_values)
                evaluated_steps.append(
                    {
                        "block_risks": block_risks,
                        "mean_step": mean_step,
                        "eta_step": eta_step,
                        "construction_nll": construction_nll,
                        "state": candidate_state,
                    }
                )

            selected, acceptance = self._select_repeated_risk_candidate(
                evaluated_steps, current_block_risks
            )
            selected_risk = float(selected["mean_risk"])
            mean_step = float(selected["mean_step"])
            eta_step = float(selected["eta_step"])
            selected_nll = float(selected["construction_nll"])
            selected_mean = mean_step > 0.0
            selected_eta = eta_step > 0.0
            if not selected_mean and not selected_eta:
                history.append(
                    {
                        "iteration": iteration + 1,
                        "selected_block": "none",
                        "selected_mean_search": mean_search,
                        "selected_eta_search": eta_search,
                        "selected_validation_risk": selected_risk,
                        "previous_validation_risk": current_risk,
                        "mean_step": 0.0,
                        "eta_step": 0.0,
                        "mean_local_gain": mean_gain,
                        "eta_local_gain": eta_gain,
                        "mean_candidate_construction_gains": mean_family_gains,
                        "eta_candidate_construction_gains": eta_family_gains,
                        "joint_step_risks": [
                            (
                                candidate["mean_risk"],
                                candidate["risk_se"],
                                candidate["mean_step"],
                                candidate["eta_step"],
                            )
                            for candidate in evaluated_steps
                        ],
                        "validation_block_risks": selected["block_risks"],
                        **acceptance,
                        "in_selected_prefix": False,
                    }
                )
                break

            mu_fit += mean_step * mean_raw
            mu_validation = [
                values + mean_step * raw for values, raw in zip(mu_validation, mean_validation_raw)
            ]
            if selected_eta:
                assert eta_raw is not None and eta_validation_raw is not None
                eta_fit = np.clip(eta_fit + eta_step * eta_raw, -8.0, 5.0)
                eta_validation = [
                    np.clip(values + eta_step * raw, -8.0, 5.0)
                    for values, raw in zip(eta_validation, eta_validation_raw)
                ]
                n_scale_updates += 1
                if self.max_scale_updates is not None and n_scale_updates >= self.max_scale_updates:
                    scale_enabled = False
            selected_block = (
                "both" if selected_mean and selected_eta else "mu" if selected_mean else "eta"
            )
            schedule.append(selected_block)
            if self.fit_kernel and (iteration + 1) % self.kernel_update_interval == 0:
                self._optimize_kernel(y_fit, mu_fit, eta_fit, s_fit)
                kernel_cache = self._round_kernel_cache(s_fit, s_validation)
                state = marginal_state_from_kernel(
                    y_fit, mu_fit, eta_fit, kernel_cache.construction
                )
                current_factors = [
                    self._predictive_factor(
                        state,
                        eta_block,
                        validation_kernel,
                        cross_kernel,
                        self.selection_target,
                    )
                    for eta_block, validation_kernel, cross_kernel in zip(
                        eta_validation,
                        kernel_cache.validation,
                        kernel_cache.cross,
                    )
                ]
                current_block_risks = np.array(
                    [
                        self._prediction_risk_cached(
                            state,
                            y_block,
                            mu_block,
                            cross_kernel,
                            factor,
                            self.selection_target,
                        )
                        for y_block, mu_block, cross_kernel, factor in zip(
                            y_validation,
                            mu_validation,
                            kernel_cache.cross,
                            current_factors,
                        )
                    ]
                )
            else:
                current_block_risks = np.asarray(selected["block_risks"], dtype=float)
            current_risk = float(np.mean(current_block_risks))
            path_risks.append(current_risk)
            history.append(
                {
                    "iteration": iteration + 1,
                    "selected_block": selected_block,
                    "selected_mean_search": mean_search,
                    "selected_eta_search": eta_search,
                    "scale_enabled": scale_enabled,
                    "n_scale_updates": n_scale_updates,
                    "selected_validation_risk": current_risk,
                    "pre_kernel_validation_risk": selected_risk,
                    "selected_construction_nll": selected_nll,
                    "mean_step": mean_step,
                    "eta_step": eta_step,
                    "mean_local_gain": mean_gain,
                    "eta_local_gain": eta_gain,
                    "mean_candidate_construction_gains": mean_family_gains,
                    "eta_candidate_construction_gains": eta_family_gains,
                    "joint_step_risks": [
                        (
                            candidate["mean_risk"],
                            candidate["risk_se"],
                            candidate["mean_step"],
                            candidate["eta_step"],
                        )
                        for candidate in evaluated_steps
                    ],
                    "validation_block_risks": current_block_risks,
                    **acceptance,
                }
            )
            if (
                self.selection_patience is not None
                and len(path_risks) - 1 - int(np.argmin(path_risks)) >= self.selection_patience
            ):
                break

        best_prefix_length = int(np.argmin(path_risks))
        for index, item in enumerate(history):
            item["in_selected_prefix"] = bool(index < best_prefix_length)
        return (
            schedule[:best_prefix_length],
            history,
            construction,
            validation,
        )

    def _select_block_schedule(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
        y: np.ndarray,
    ) -> tuple[list[str], list[dict[str, float | str]], np.ndarray, np.ndarray]:
        """Select a boosting block path on an untouched compact spatial block."""
        construction, validation = spatial_block_split(
            spatial, self.selection_fraction, self.random_state + 7919
        )
        x_fit, x_validation = x[construction], x[validation]
        s_fit, s_validation = spatial[construction], spatial[validation]
        y_fit, y_validation = y[construction], y[validation]
        base_mu = float(np.mean(y_fit))
        base_eta = float(np.log(np.var(y_fit) * 0.4 + 1e-4))
        mu_fit = np.full(y_fit.size, base_mu)
        eta_fit = np.full(y_fit.size, base_eta)
        mu_validation = np.full(y_validation.size, base_mu)
        eta_validation = np.full(y_validation.size, base_eta)
        schedule: list[str] = []
        history: list[dict[str, float | str]] = []
        path_risks = [
            self._prediction_risk(
                y_fit,
                mu_fit,
                eta_fit,
                s_fit,
                y_validation,
                mu_validation,
                eta_validation,
                s_validation,
                self.selection_target,
            )
        ]
        scale_failures = 0
        scale_enabled = self.max_scale_updates != 0
        n_scale_updates = 0

        if self.split_search == "hybrid":
            candidate_searches = ("proposal", "covariance_aware")
        else:
            candidate_searches = (self.split_search,)

        for iteration in range(self.n_estimators):
            state = self._marginal_state(y_fit, mu_fit, eta_fit, s_fit)
            grad_mu, fisher_mu, grad_eta, fisher_eta = gradients_and_fisher(
                y_fit, mu_fit, eta_fit, state
            )
            grad_eta, fisher_eta = self._scale_gradient_and_metric(
                eta_fit,
                state,
                grad_eta,
                fisher_eta,
                s_fit,
            )
            mean_candidates = []
            eta_candidates = []
            for search in candidate_searches:
                mean_update, mean_raw, _, mean_fit_nll = self._propose_update(
                    x_fit,
                    y_fit,
                    mu_fit,
                    eta_fit,
                    s_fit,
                    grad_mu,
                    fisher_mu,
                    "mu",
                    state.nll,
                    self.random_state + 2 * iteration,
                    forced_search=search,
                )
                mean_risk = self._prediction_risk(
                    y_fit,
                    mu_fit + mean_update.step_size * mean_raw,
                    eta_fit,
                    s_fit,
                    y_validation,
                    mu_validation + mean_update.predict(x_validation),
                    eta_validation,
                    s_validation,
                    self.selection_target,
                )
                mean_candidates.append((mean_risk, search, mean_update, mean_raw, mean_fit_nll))
                if scale_enabled:
                    eta_update, eta_raw, _, eta_fit_nll = self._propose_update(
                        x_fit,
                        y_fit,
                        mu_fit,
                        eta_fit,
                        s_fit,
                        grad_eta,
                        fisher_eta,
                        "eta",
                        state.nll,
                        self.random_state + 2 * iteration + 1,
                        forced_search=search,
                    )
                    eta_risk = self._prediction_risk(
                        y_fit,
                        mu_fit,
                        np.clip(eta_fit + eta_update.step_size * eta_raw, -8.0, 5.0),
                        s_fit,
                        y_validation,
                        mu_validation,
                        np.clip(eta_validation + eta_update.predict(x_validation), -8.0, 5.0),
                        s_validation,
                        self.selection_target,
                    )
                    eta_candidates.append((eta_risk, search, eta_update, eta_raw, eta_fit_nll))
            mean_risk, mean_search, mean_update, mean_raw, mean_fit_nll = min(
                mean_candidates, key=lambda item: item[0]
            )
            mean_candidate_risks = {
                search: float(risk) for risk, search, _, _, _ in mean_candidates
            }
            if eta_candidates:
                eta_risk, eta_search, eta_update, eta_raw, eta_fit_nll = min(
                    eta_candidates, key=lambda item: item[0]
                )
            else:
                eta_risk = float("inf")
                eta_search = "disabled"
                eta_fit_nll = float("nan")
            eta_candidate_risks = {search: float(risk) for risk, search, _, _, _ in eta_candidates}
            if mean_risk <= eta_risk:
                selected = "mu"
                selected_search = mean_search
                mu_fit += mean_update.step_size * mean_raw
                mu_validation += mean_update.predict(x_validation)
            else:
                selected = "eta"
                selected_search = eta_search
                n_scale_updates += 1
                eta_fit = np.clip(eta_fit + eta_update.step_size * eta_raw, -8.0, 5.0)
                eta_validation = np.clip(
                    eta_validation + eta_update.predict(x_validation),
                    -8.0,
                    5.0,
                )
                if self.max_scale_updates is not None and n_scale_updates >= self.max_scale_updates:
                    scale_enabled = False
            schedule.append(selected)
            if self.fit_kernel and (iteration + 1) % self.kernel_update_interval == 0:
                self._optimize_kernel(y_fit, mu_fit, eta_fit, s_fit)
            selected_risk = self._prediction_risk(
                y_fit,
                mu_fit,
                eta_fit,
                s_fit,
                y_validation,
                mu_validation,
                eta_validation,
                s_validation,
                self.selection_target,
            )
            previous_best_risk = min(path_risks)
            if selected == "eta" and self.scale_selection_patience is not None:
                if selected_risk < previous_best_risk - 1e-10:
                    scale_failures = 0
                else:
                    scale_failures += 1
                    if scale_failures >= self.scale_selection_patience:
                        scale_enabled = False
            path_risks.append(selected_risk)
            history.append(
                {
                    "iteration": iteration + 1,
                    "selected_block": selected,
                    "selected_split_search": selected_search,
                    "scale_enabled": scale_enabled,
                    "n_scale_updates": n_scale_updates,
                    "mean_validation_risk": mean_risk,
                    "eta_validation_risk": eta_risk,
                    "selected_validation_risk": selected_risk,
                    "mean_construction_nll": mean_fit_nll,
                    "eta_construction_nll": eta_fit_nll,
                    "mean_candidate_validation_risks": mean_candidate_risks,
                    "eta_candidate_validation_risks": eta_candidate_risks,
                }
            )
            if (
                self.selection_patience is not None
                and len(path_risks) - 1 - int(np.argmin(path_risks)) >= self.selection_patience
            ):
                break
        best_prefix_length = int(np.argmin(path_risks))
        for item in history:
            item["in_selected_prefix"] = bool(item["iteration"] <= best_prefix_length)
        return (
            schedule[:best_prefix_length],
            history,
            construction,
            validation,
        )

    def _optimize_kernel(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        eta: np.ndarray,
        spatial: np.ndarray,
    ) -> None:
        current = self.kernel_parameters_.copy()
        if not self.analytic_kernel_grad:

            def objective(params: np.ndarray) -> float:
                kernel = self.kernel.matrix(spatial, spatial, params)
                return marginal_state_from_kernel(y, mu, eta, kernel).nll + self.kernel.penalty(
                    params
                )

            result = minimize(
                objective,
                current,
                method="L-BFGS-B",
                bounds=self.kernel.parameter_bounds,
                options={"maxiter": self.kernel_maxiter},
            )
            if result.success or result.fun < objective(current):
                self._set_kernel_parameters(result.x)
            return

        residual = y - mu
        d_diag = np.exp(eta) + 1e-8
        n = y.size

        def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            kernel = self.kernel.matrix(spatial, spatial, params)
            cov = kernel.astype(np.result_type(kernel, d_diag), copy=True)
            cov.flat[:: n + 1] += d_diag
            try:
                chol = cho_factor(cov, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(params, dtype=float)
            alpha = cho_solve(chol, residual, check_finite=False)
            log_det = float(2.0 * np.log(np.diag(chol[0])).sum())
            nll = float(0.5 * (residual @ alpha + log_det + n * LOG_2PI))
            pen = float(self.kernel.penalty(params))
            precision = cho_solve(chol, np.eye(n), check_finite=False)
            sensitivity = precision - np.outer(alpha, alpha)
            derivatives = self.kernel.derivatives(spatial, params)
            grad = np.array(
                [0.5 * float(np.sum(sensitivity * deriv)) for deriv in derivatives], dtype=float
            )
            if pen != 0.0:
                eps = 1e-6
                for idx in range(len(params)):
                    p_plus = params.copy()
                    p_plus[idx] += eps
                    p_minus = params.copy()
                    p_minus[idx] -= eps
                    grad[idx] += (self.kernel.penalty(p_plus) - self.kernel.penalty(p_minus)) / (
                        2.0 * eps
                    )
            return nll + pen, grad

        cur_val, _ = obj_and_grad(current)
        result = minimize(
            obj_and_grad,
            current,
            jac=True,
            method="L-BFGS-B",
            bounds=self.kernel.parameter_bounds,
            options={"maxiter": self.kernel_maxiter},
        )
        if np.isfinite(result.fun) and result.fun < cur_val:
            self._set_kernel_parameters(result.x)

    def _warm_start_kernel_and_eta(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        spatial: np.ndarray,
    ) -> float:
        """Jointly optimize kernel parameters and scalar log-noise variance before boosting."""
        residual = y - mu
        n = y.size
        init_p = np.r_[self.kernel_parameters_, self.base_eta_]
        bounds = tuple(self.kernel.parameter_bounds) + ((-7.0, 3.0),)

        def obj_and_grad(p: np.ndarray) -> tuple[float, np.ndarray]:
            kp, log_sig2 = p[:-1], float(p[-1])
            kernel = self.kernel.matrix(spatial, spatial, kp)
            cov = kernel.astype(np.float64, copy=True)
            cov.flat[:: n + 1] += np.exp(log_sig2) + 1e-8
            try:
                chol = cho_factor(cov, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12, np.zeros_like(p, dtype=float)
            alpha = cho_solve(chol, residual, check_finite=False)
            log_det = float(2.0 * np.log(np.diag(chol[0])).sum())
            nll = float(0.5 * (residual @ alpha + log_det + n * LOG_2PI))
            pen = float(self.kernel.penalty(kp))
            precision = cho_solve(chol, np.eye(n), check_finite=False)
            sensitivity = precision - np.outer(alpha, alpha)
            derivatives = self.kernel.derivatives(spatial, kp)
            grad_k = [0.5 * float(np.sum(sensitivity * deriv)) for deriv in derivatives]
            if pen != 0.0:
                eps = 1e-6
                for idx in range(len(kp)):
                    p_plus = kp.copy()
                    p_plus[idx] += eps
                    p_minus = kp.copy()
                    p_minus[idx] -= eps
                    grad_k[idx] += (self.kernel.penalty(p_plus) - self.kernel.penalty(p_minus)) / (
                        2.0 * eps
                    )
            grad_eta = 0.5 * float(np.trace(sensitivity)) * float(np.exp(log_sig2))
            return nll + pen, np.asarray(grad_k + [grad_eta], dtype=float)

        init_val, _ = obj_and_grad(init_p)
        result = minimize(
            obj_and_grad,
            init_p,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": max(80, self.kernel_maxiter)},
        )
        if np.isfinite(result.fun) and result.fun < init_val:
            self._set_kernel_parameters(result.x[:-1])
            return float(result.x[-1])
        return float(self.base_eta_)

    def fit(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
        y: np.ndarray,
        *,
        init_log_gp_variance: float,
        init_log_lengthscale: float,
        init_kernel_parameters: ArrayLike | None = None,
    ) -> "CorrelatedNaturalGradientRegressor":
        x = np.asarray(x, dtype=float)
        spatial = np.asarray(spatial, dtype=float)
        y = np.asarray(y, dtype=float)
        self._initialize_kernel_parameters(
            init_log_gp_variance,
            init_log_lengthscale,
            init_kernel_parameters,
        )
        initial_kernel_parameters = self.kernel_parameters_.copy()
        self.selection_schedule_: list[str] | None = None
        self.selection_history_: list[dict[str, object]] = []
        self.selection_partition_schedule_: list[str] | None = None
        self.selection_mean_partition_schedule_: list[str] | None = None
        self.selection_eta_partition_schedule_: list[str] | None = None
        self.selection_construction_indices_: np.ndarray | None = None
        self.selection_validation_indices_: np.ndarray | None = None
        if self.selection_target != "training":
            schedule_selector = (
                self._select_paired_schedule
                if self.update_strategy == "paired"
                else self._select_block_schedule
            )
            (
                self.selection_schedule_,
                self.selection_history_,
                self.selection_construction_indices_,
                self.selection_validation_indices_,
            ) = schedule_selector(x, spatial, y)
            selected_history = self.selection_history_[: len(self.selection_schedule_)]
            if self.update_strategy == "paired":
                self.selection_mean_partition_schedule_ = [
                    str(item["selected_mean_search"]) for item in selected_history
                ]
                self.selection_eta_partition_schedule_ = [
                    str(item["selected_eta_search"]) for item in selected_history
                ]
            else:
                self.selection_partition_schedule_ = [
                    str(item["selected_split_search"]) for item in selected_history
                ]
            # Nested path selection must not leak its fitted kernel parameters
            # into the subsequent refit on all observations.
            self._set_kernel_parameters(initial_kernel_parameters)
        self.x_train_ = x
        self.spatial_train_ = spatial
        self.y_train_ = y
        self.base_mu_ = float(np.mean(y))
        self.base_eta_ = float(np.log(np.var(y) * 0.4 + 1e-4))
        if self.warm_start_kernel:
            self.base_eta_ = self._warm_start_kernel_and_eta(
                y, np.full(y.size, self.base_mu_), spatial
            )
        self.mu_updates_: list[TreeUpdate] = []
        self.eta_updates_: list[TreeUpdate] = []

        mu = np.full(y.size, self.base_mu_)
        eta = np.full(y.size, self.base_eta_)
        self.history_ = []

        fit_iterations = (
            len(self.selection_schedule_)
            if self.selection_schedule_ is not None
            else self.n_estimators
        )
        for iteration in range(fit_iterations):
            forced_mean_search = (
                self.selection_mean_partition_schedule_[iteration]
                if self.selection_mean_partition_schedule_ is not None
                else None
            )
            forced_eta_search = (
                self.selection_eta_partition_schedule_[iteration]
                if self.selection_eta_partition_schedule_ is not None
                else None
            )
            forced_search = (
                self.selection_partition_schedule_[iteration]
                if self.selection_partition_schedule_ is not None
                else None
            )
            if self.update_strategy == "paired":
                full_kernel_cache = self._round_kernel_cache(spatial, [])
                state = marginal_state_from_kernel(y, mu, eta, full_kernel_cache.construction)
                grad_mu, fisher_mu, grad_eta, fisher_eta = gradients_and_fisher(y, mu, eta, state)
                grad_eta, fisher_eta = self._scale_gradient_and_metric(
                    eta,
                    state,
                    grad_eta,
                    fisher_eta,
                    spatial,
                    full_kernel_cache.construction_derivatives,
                )
                mean_candidates = self._make_update_candidates(
                    x,
                    grad_mu,
                    fisher_mu,
                    self.random_state + 2 * iteration,
                    "mu",
                )
                if forced_mean_search is not None:
                    mean_candidates = [
                        item for item in mean_candidates if item[0] == forced_mean_search
                    ]
                mean_search, mean_tree, mean_leaf_ids, mean_leaf_values, mean_gain = max(
                    mean_candidates, key=lambda item: item[4]
                )
                mean_update = TreeUpdate(mean_tree, mean_leaf_ids, mean_leaf_values, 0.0)
                mean_raw = mean_update.predict_raw(x)

                selected_by_risk = (
                    self.selection_schedule_[iteration]
                    if self.selection_schedule_ is not None
                    else None
                )
                require_mean = (
                    selected_by_risk in {"mu", "both"} if selected_by_risk is not None else None
                )
                require_eta = (
                    selected_by_risk in {"eta", "both"} if selected_by_risk is not None else None
                )
                scale_available = (
                    self.max_scale_updates is None
                    or len(self.eta_updates_) < self.max_scale_updates
                )
                if selected_by_risk is None and not scale_available:
                    require_eta = False
                eta_update = None
                eta_raw = None
                eta_gain = float("nan")
                eta_search = "disabled"
                if require_eta is not False:
                    eta_candidates = self._make_update_candidates(
                        x,
                        grad_eta,
                        fisher_eta,
                        self.random_state + 2 * iteration + 1,
                        "eta",
                    )
                    if forced_eta_search is not None:
                        eta_candidates = [
                            item for item in eta_candidates if item[0] == forced_eta_search
                        ]
                    (
                        eta_search,
                        eta_tree,
                        eta_leaf_ids,
                        eta_leaf_values,
                        eta_gain,
                    ) = max(eta_candidates, key=lambda item: item[4])
                    eta_update = TreeUpdate(eta_tree, eta_leaf_ids, eta_leaf_values, 0.0)
                    eta_raw = eta_update.predict_raw(x)

                feasible_steps_with_states = self._joint_step_candidates_with_states(
                    y,
                    mu,
                    eta,
                    spatial,
                    mean_raw,
                    eta_raw,
                    state.nll,
                    require_mean=require_mean,
                    require_eta=require_eta,
                    kernel=full_kernel_cache.construction,
                    current_state=state,
                )
                feasible_steps = [
                    (mean_step, eta_step, value)
                    for mean_step, eta_step, value, _ in feasible_steps_with_states
                ]
                mean_step, eta_step, _ = min(
                    feasible_steps,
                    key=lambda item: (
                        item[2],
                        int(item[0] > 0.0) + int(item[1] > 0.0),
                    ),
                )
                selected_mean = mean_step > 0.0
                selected_eta = eta_step > 0.0
                if not selected_mean and not selected_eta:
                    break
                if selected_mean:
                    mean_update.step_size = mean_step
                    mu += mean_step * mean_raw
                    self.mu_updates_.append(mean_update)
                if selected_eta:
                    assert eta_update is not None and eta_raw is not None
                    eta_update.step_size = eta_step
                    eta = np.clip(eta + eta_step * eta_raw, -8.0, 5.0)
                    self.eta_updates_.append(eta_update)
                selected_block = (
                    "both" if selected_mean and selected_eta else "mu" if selected_mean else "eta"
                )
                if self.fit_kernel and (iteration + 1) % self.kernel_update_interval == 0:
                    self._optimize_kernel(y, mu, eta, spatial)
                state = self._marginal_state(y, mu, eta, spatial)
                self.history_.append(
                    {
                        "iteration": iteration + 1,
                        "nll": state.nll,
                        "mean_step": mean_step,
                        "eta_step": eta_step,
                        "mean_local_gain": mean_gain,
                        "eta_local_gain": eta_gain,
                        "selected_block": selected_block,
                        "mean_split_search": mean_search,
                        "eta_split_search": eta_search,
                    }
                )
                continue

            state = self._marginal_state(y, mu, eta, spatial)

            grad_mu, fisher_mu, _, _ = gradients_and_fisher(y, mu, eta, state)
            mean_candidate = self._propose_update(
                x,
                y,
                mu,
                eta,
                spatial,
                grad_mu,
                fisher_mu,
                "mu",
                state.nll,
                self.random_state + 2 * iteration,
                forced_search=forced_search,
            )
            mean_update, mean_raw, mean_gain, mean_candidate_nll = mean_candidate

            if self.update_strategy == "cyclic":
                mean_step = mean_update.step_size
                mu += mean_step * mean_raw
                self.mu_updates_.append(mean_update)
                state = self._marginal_state(y, mu, eta, spatial)
                _, _, grad_eta, fisher_eta = gradients_and_fisher(y, mu, eta, state)
                grad_eta, fisher_eta = self._scale_gradient_and_metric(
                    eta,
                    state,
                    grad_eta,
                    fisher_eta,
                    spatial,
                )
                eta_update, eta_raw, eta_gain, _ = self._propose_update(
                    x,
                    y,
                    mu,
                    eta,
                    spatial,
                    grad_eta,
                    fisher_eta,
                    "eta",
                    state.nll,
                    self.random_state + 2 * iteration + 1,
                    forced_search=forced_search,
                )
                eta_step = eta_update.step_size
                eta = np.clip(eta + eta_step * eta_raw, -8.0, 5.0)
                self.eta_updates_.append(eta_update)
                selected_block = "both"
            else:
                _, _, grad_eta, fisher_eta = gradients_and_fisher(y, mu, eta, state)
                grad_eta, fisher_eta = self._scale_gradient_and_metric(
                    eta,
                    state,
                    grad_eta,
                    fisher_eta,
                    spatial,
                )
                eta_update, eta_raw, eta_gain, eta_candidate_nll = self._propose_update(
                    x,
                    y,
                    mu,
                    eta,
                    spatial,
                    grad_eta,
                    fisher_eta,
                    "eta",
                    state.nll,
                    self.random_state + 2 * iteration + 1,
                    forced_search=forced_search,
                )
                selected_by_risk = (
                    self.selection_schedule_[iteration]
                    if self.selection_schedule_ is not None
                    else None
                )
                choose_mean = (
                    selected_by_risk == "mu"
                    if selected_by_risk is not None
                    else mean_candidate_nll <= eta_candidate_nll
                )
                if choose_mean:
                    mean_step = mean_update.step_size
                    eta_step = 0.0
                    mu += mean_step * mean_raw
                    self.mu_updates_.append(mean_update)
                    selected_block = "mu"
                else:
                    mean_step = 0.0
                    eta_step = eta_update.step_size
                    eta = np.clip(eta + eta_step * eta_raw, -8.0, 5.0)
                    self.eta_updates_.append(eta_update)
                    selected_block = "eta"

            if self.fit_kernel and (iteration + 1) % self.kernel_update_interval == 0:
                self._optimize_kernel(y, mu, eta, spatial)

            state = self._marginal_state(y, mu, eta, spatial)
            self.history_.append(
                {
                    "iteration": iteration + 1,
                    "nll": state.nll,
                    "mean_step": mean_step,
                    "eta_step": eta_step,
                    "mean_local_gain": mean_gain,
                    "eta_local_gain": eta_gain,
                    "selected_block": selected_block,
                }
            )

        self.train_mu_ = mu
        self.train_eta_ = eta
        self.train_state_ = self._marginal_state(y, mu, eta, spatial)
        return self

    def tabular_parameters(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        mu = np.full(x.shape[0], self.base_mu_)
        eta = np.full(x.shape[0], self.base_eta_)
        for update in self.mu_updates_:
            mu += update.predict(x)
        for update in self.eta_updates_:
            eta += update.predict(x)
        return mu, np.clip(eta, -8.0, 5.0)

    def predict(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        predictive_mean, predictive_covariance = self.predict_joint(x, spatial)
        return predictive_mean, np.diag(predictive_covariance)

    def predict_joint(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Joint conditional Gaussian prediction at a set of test points."""
        mu_test, eta_test = self.tabular_parameters(x)
        spatial = np.asarray(spatial)
        cross = self._kernel_matrix(spatial, self.spatial_train_)
        gp_mean = cross @ self.train_state_.alpha
        prior_covariance = self._kernel_matrix(spatial, spatial)
        conditional_gp_covariance = prior_covariance - cross @ self.train_state_.precision @ cross.T
        predictive_covariance = conditional_gp_covariance + np.diag(np.exp(eta_test))
        predictive_covariance = 0.5 * (predictive_covariance + predictive_covariance.T)
        return mu_test + gp_mean, predictive_covariance

    def predict_new_latent_joint(
        self,
        x: np.ndarray,
        spatial: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict observations belonging to a new independent GP realization."""
        mu_test, eta_test = self.tabular_parameters(x)
        spatial = np.asarray(spatial)
        predictive_covariance = self._kernel_matrix(spatial, spatial) + np.diag(np.exp(eta_test))
        return mu_test, predictive_covariance


@dataclass
class SimulatedData:
    x_train: np.ndarray
    s_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    s_test: np.ndarray
    y_test: np.ndarray
    mu_train: np.ndarray
    eta_train: np.ndarray
    mu_test: np.ndarray
    eta_test: np.ndarray
    log_gp_variance: float
    log_lengthscale: float


def simulate_spatial_data(
    n_train: int = 120,
    n_test: int = 100,
    seed: int = 7,
    test_latent_relation: str = "shared",
) -> SimulatedData:
    if test_latent_relation not in {"shared", "independent"}:
        raise ValueError("test_latent_relation must be 'shared' or 'independent'")
    rng = np.random.default_rng(seed)
    x_train = rng.uniform(size=(n_train, 2))
    x_test = rng.uniform(size=(n_test, 2))
    s_train = rng.uniform(size=(n_train, 2))
    s_test = rng.uniform(size=(n_test, 2))

    def mean_fn(x: np.ndarray) -> np.ndarray:
        return np.sin(2.5 * np.pi * x[:, 0]) + 1.2 * (x[:, 1] > 0.55)

    def eta_fn(x: np.ndarray) -> np.ndarray:
        return -2.7 + 1.8 * x[:, 0]

    mu_train, mu_test = mean_fn(x_train), mean_fn(x_test)
    eta_train, eta_test = eta_fn(x_train), eta_fn(x_test)
    log_gp_variance = np.log(0.45)
    log_lengthscale = np.log(0.18)

    if test_latent_relation == "shared":
        spatial_all = np.vstack([s_train, s_test])
        kernel_all = rbf_kernel(
            spatial_all,
            spatial_all,
            log_gp_variance,
            log_lengthscale,
        )
        gp = rng.multivariate_normal(
            np.zeros(n_train + n_test),
            kernel_all + 1e-9 * np.eye(n_train + n_test),
        )
        gp_train, gp_test = gp[:n_train], gp[n_train:]
    else:
        train_kernel = rbf_kernel(
            s_train,
            s_train,
            log_gp_variance,
            log_lengthscale,
        )
        test_kernel = rbf_kernel(
            s_test,
            s_test,
            log_gp_variance,
            log_lengthscale,
        )
        gp_train = rng.multivariate_normal(np.zeros(n_train), train_kernel + 1e-9 * np.eye(n_train))
        gp_test = rng.multivariate_normal(np.zeros(n_test), test_kernel + 1e-9 * np.eye(n_test))
    y_train = mu_train + gp_train + rng.normal(scale=np.exp(0.5 * eta_train))
    y_test = mu_test + gp_test + rng.normal(scale=np.exp(0.5 * eta_test))
    return SimulatedData(
        x_train,
        s_train,
        y_train,
        x_test,
        s_test,
        y_test,
        mu_train,
        eta_train,
        mu_test,
        eta_test,
        log_gp_variance,
        log_lengthscale,
    )


def finite_difference_checks(seed: int = 3) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = 9
    y = rng.normal(size=n)
    mu = rng.normal(scale=0.2, size=n)
    eta = rng.normal(loc=-1.0, scale=0.2, size=n)
    spatial = rng.uniform(size=(n, 2))
    log_v, log_l = np.log(0.6), np.log(0.25)
    state = marginal_state(y, mu, eta, spatial, log_v, log_l)
    grad_mu, _, grad_eta, _ = gradients_and_fisher(y, mu, eta, state)
    direction_mu = rng.normal(size=n)
    direction_eta = rng.normal(size=n)
    direction_kernel = rng.normal(size=2)
    eps = 1e-5

    derivatives = rbf_kernel_derivatives(spatial, log_v, log_l)
    grad_kernel, _, _ = kernel_gradient_and_fisher(eta, state, derivatives)

    def value(mu_: np.ndarray, eta_: np.ndarray) -> float:
        return marginal_state(y, mu_, eta_, spatial, log_v, log_l).nll

    fd_mu = (value(mu + eps * direction_mu, eta) - value(mu - eps * direction_mu, eta)) / (2 * eps)
    fd_eta = (value(mu, eta + eps * direction_eta) - value(mu, eta - eps * direction_eta)) / (
        2 * eps
    )
    fd_kernel = (
        marginal_state(
            y,
            mu,
            eta,
            spatial,
            log_v + eps * direction_kernel[0],
            log_l + eps * direction_kernel[1],
        ).nll
        - marginal_state(
            y,
            mu,
            eta,
            spatial,
            log_v - eps * direction_kernel[0],
            log_l - eps * direction_kernel[1],
        ).nll
    ) / (2 * eps)
    return {
        "mean_directional_relative_error": abs(fd_mu - grad_mu @ direction_mu)
        / max(1.0, abs(fd_mu)),
        "eta_directional_relative_error": abs(fd_eta - grad_eta @ direction_eta)
        / max(1.0, abs(fd_eta)),
        "kernel_directional_relative_error": abs(fd_kernel - grad_kernel @ direction_kernel)
        / max(1.0, abs(fd_kernel)),
    }


def monte_carlo_fisher_checks(
    n_draws: int = 80_000,
    seed: int = 4,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = 7
    spatial = rng.uniform(size=(n, 2))
    eta = rng.normal(loc=-1.2, scale=0.25, size=n)
    mu = rng.normal(scale=0.2, size=n)
    dummy_y = mu.copy()
    state = marginal_state(dummy_y, mu, eta, spatial, np.log(0.5), np.log(0.3))
    _, fisher_mu, _, fisher_eta = gradients_and_fisher(dummy_y, mu, eta, state)
    derivatives = rbf_kernel_derivatives(spatial, np.log(0.5), np.log(0.3))
    _, fisher_kernel, fisher_eta_kernel = kernel_gradient_and_fisher(eta, state, derivatives)
    residuals = rng.multivariate_normal(np.zeros(n), state.covariance, size=n_draws)
    alphas = residuals @ state.precision
    score_mu = -alphas
    d = np.exp(eta)
    score_eta = 0.5 * d * (np.diag(state.precision)[None, :] - alphas**2)
    kernel_traces = np.einsum("ij,kji->k", state.precision, derivatives)
    kernel_quadratics = np.einsum("bi,kij,bj->bk", alphas, derivatives, alphas)
    score_kernel = 0.5 * (kernel_traces[None, :] - kernel_quadratics)
    empirical_mu = score_mu.T @ score_mu / n_draws
    empirical_eta = score_eta.T @ score_eta / n_draws
    empirical_cross = score_mu.T @ score_eta / n_draws
    empirical_kernel = score_kernel.T @ score_kernel / n_draws
    empirical_eta_kernel = score_eta.T @ score_kernel / n_draws
    return {
        "mean_fisher_relative_error": np.linalg.norm(empirical_mu - fisher_mu)
        / np.linalg.norm(fisher_mu),
        "eta_fisher_relative_error": np.linalg.norm(empirical_eta - fisher_eta)
        / np.linalg.norm(fisher_eta),
        "cross_block_relative_size": np.linalg.norm(empirical_cross)
        / np.sqrt(np.linalg.norm(fisher_mu) * np.linalg.norm(fisher_eta)),
        "kernel_fisher_relative_error": np.linalg.norm(empirical_kernel - fisher_kernel)
        / np.linalg.norm(fisher_kernel),
        "eta_kernel_fisher_relative_error": np.linalg.norm(empirical_eta_kernel - fisher_eta_kernel)
        / np.linalg.norm(fisher_eta_kernel),
    }


def evaluate_model(
    model: CorrelatedNaturalGradientRegressor,
    data: SimulatedData,
    prediction_target: str = "interpolation",
) -> dict[str, float]:
    if prediction_target == "interpolation":
        pred_mean, predictive_covariance = model.predict_joint(data.x_test, data.s_test)
    elif prediction_target == "new_latent":
        pred_mean, predictive_covariance = model.predict_new_latent_joint(data.x_test, data.s_test)
    else:
        raise ValueError("prediction_target must be 'interpolation' or 'new_latent'")
    pred_variance = np.diag(predictive_covariance)
    mu_test, eta_test = model.tabular_parameters(data.x_test)
    error = data.y_test - pred_mean
    coverage = np.mean(np.abs(error) <= 1.96 * np.sqrt(pred_variance))
    marginal_nlpd = np.mean(0.5 * (LOG_2PI + np.log(pred_variance) + error**2 / pred_variance))
    joint_nlpd = gaussian_joint_nll(data.y_test, pred_mean, predictive_covariance)
    return {
        "train_nll": model.train_state_.nll,
        "test_rmse": float(np.sqrt(np.mean(error**2))),
        "test_marginal_nlpd": float(marginal_nlpd),
        "test_joint_nlpd": float(joint_nlpd),
        "test_95pct_coverage": float(coverage),
        "tabular_mean_rmse": float(np.sqrt(np.mean((mu_test - data.mu_test) ** 2))),
        "tabular_eta_rmse": float(np.sqrt(np.mean((eta_test - data.eta_test) ** 2))),
    }


def run_experiment(
    fit_kernel: bool = False,
    split_search: str = "proposal",
) -> dict[str, dict[str, float]]:
    data = simulate_spatial_data()
    results: dict[str, dict[str, float]] = {}
    for geometry in ("diagonal", "full"):
        model = CorrelatedNaturalGradientRegressor(
            geometry=geometry,
            split_search=split_search,
            fit_kernel=fit_kernel,
            n_estimators=12,
            random_state=11,
        ).fit(
            data.x_train,
            data.s_train,
            data.y_train,
            init_log_gp_variance=data.log_gp_variance,
            init_log_lengthscale=data.log_lengthscale,
        )
        result = evaluate_model(model, data)
        result["accepted_mean_steps"] = float(sum(item["mean_step"] > 0 for item in model.history_))
        result["accepted_eta_steps"] = float(sum(item["eta_step"] > 0 for item in model.history_))
        result["monotone_training_nll"] = float(
            np.all(np.diff([item["nll"] for item in model.history_]) <= 1e-8)
        )
        results[geometry] = result
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fit-kernel",
        action="store_true",
        help="Also optimize GP variance and length scale every three rounds.",
    )
    parser.add_argument(
        "--split-search",
        choices=("proposal", "covariance_aware", "hybrid"),
        default="hybrid",
        help="How tree partitions are selected before Fisher leaf refitting.",
    )
    args = parser.parse_args()
    print("Finite-difference checks")
    for name, value in finite_difference_checks().items():
        print(f"  {name}: {value:.3e}")
    print("Monte-Carlo Fisher checks")
    for name, value in monte_carlo_fisher_checks().items():
        print(f"  {name}: {value:.3e}")
    print("Spatial simulation")
    for geometry, metrics in run_experiment(args.fit_kernel, args.split_search).items():
        print(f"  {geometry}")
        for name, value in metrics.items():
            print(f"    {name}: {value:.6f}")


if __name__ == "__main__":
    main()
