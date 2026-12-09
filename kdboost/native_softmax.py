"""Exact small-n native softmax latent-Gaussian KDBoost reference model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import softmax
from sklearn.tree import DecisionTreeRegressor

from .correlated_fisher_spatial import TreeUpdate, membership_matrix


def softmax_score_fisher(y, reduced_logits, n_classes):
    """Categorical score and full reduced-logit Fisher blocks."""
    logits = np.column_stack((np.asarray(reduced_logits, float), np.zeros(len(y))))
    probability = softmax(logits, axis=1)
    reduced_probability = probability[:, :-1]
    indicators = np.eye(n_classes)[np.asarray(y, int)][:, :-1]
    score = indicators - reduced_probability
    fisher = np.stack([np.diag(row) - np.outer(row, row) for row in reduced_probability])
    return probability, score, fisher


def _block_diag_matmul(blocks: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Multiply block_diag(*blocks) of shape (n*q, n*q) by matrix (n*q, k) in O(n*q^2*k)."""
    n, q, _ = blocks.shape
    return np.einsum("nij,njk->nik", blocks, matrix.reshape(n, q, -1)).reshape(n * q, -1)


@dataclass(frozen=True)
class SoftmaxLatentState:
    negative_log_marginal_likelihood: float
    latent_mode: np.ndarray
    latent_covariance: np.ndarray
    probability: np.ndarray
    fisher_blocks: np.ndarray
    kernel: np.ndarray
    kernel_precision: np.ndarray
    converged: bool
    n_iterations: int


class ExactSoftmaxLaplaceInference:
    """Dense reference-class Laplace inference with exact cross-class Hessian."""

    def __init__(self, *, jitter=1e-8, tolerance=1e-8, max_iterations=100, max_dimension=3000):
        self.jitter, self.tolerance = float(jitter), float(tolerance)
        self.max_iterations, self.max_dimension = int(max_iterations), int(max_dimension)

    def fit(self, y, mean, kernel, initial_latent=None):
        y, mean = np.asarray(y, int).ravel(), np.asarray(mean, float)
        n, q = mean.shape
        c = q + 1
        if y.size != n or np.any(y < 0) or np.any(y >= c):
            raise ValueError("labels and reduced logits are incompatible")
        if n * q > self.max_dimension:
            raise ValueError("native dense softmax dimension exceeds max_dimension")
        kernel = 0.5 * (np.asarray(kernel, float) + np.asarray(kernel, float).T)
        kernel = kernel + self.jitter * np.eye(n)
        factor = cho_factor(kernel, lower=True, check_finite=False)
        lower_k = np.tril(factor[0])
        precision = cho_solve(factor, np.eye(n), check_finite=False)

        # Optimize whitened coordinates to avoid cancellation when the kernel
        # is nearly singular. Using the Kronecker structure (L_k \otimes I_q)
        # keeps every product O(n^2 q^2) instead of O((n q)^3).
        if initial_latent is None:
            whitened = np.zeros((n, q), dtype=float)
        else:
            whitened = solve_triangular(
                lower_k, np.asarray(initial_latent, float), lower=True, check_finite=False
            )

        def evaluate_objective(value: np.ndarray):
            conditional = mean + lower_k @ value
            probability, score, blocks = softmax_score_fisher(y, conditional, c)
            objective = float(
                -np.sum(np.log(np.clip(probability[np.arange(n), y], 1e-15, 1.0)))
                + 0.5 * np.sum(value * value)
            )
            gradient = (value - lower_k.T @ score).ravel()
            return objective, gradient, probability, blocks

        def build_hessian(blocks: np.ndarray) -> np.ndarray:
            hessian = np.zeros((n, q, n, q), dtype=float)
            for a in range(q):
                for b in range(a, q):
                    block_ab = lower_k.T @ (blocks[:, a, b][:, None] * lower_k)
                    hessian[:, a, :, b] = block_ab
                    if a != b:
                        hessian[:, b, :, a] = block_ab
            hessian = hessian.reshape(n * q, n * q)
            hessian.flat[:: n * q + 1] += 1.0
            return hessian

        converged = False
        for iteration in range(1, self.max_iterations + 1):
            objective, gradient, probability, blocks = evaluate_objective(whitened)
            if np.linalg.norm(gradient, ord=np.inf) <= self.tolerance:
                converged = True
                break
            hessian = build_hessian(blocks)
            hessian_factor = cho_factor(hessian, lower=True, check_finite=False)
            direction = -cho_solve(hessian_factor, gradient, check_finite=False).reshape(n, q)
            derivative = float(gradient @ direction.ravel())
            step = 1.0
            for _ in range(30):
                candidate = whitened + step * direction
                if evaluate_objective(candidate)[0] <= objective + 1e-4 * step * derivative:
                    whitened = candidate
                    break
                step *= 0.5
            else:
                break
        objective, gradient, probability, blocks = evaluate_objective(whitened)
        converged = converged or np.linalg.norm(gradient, ord=np.inf) <= max(self.tolerance, 1e-7)
        hessian = build_hessian(blocks)
        hessian_factor = cho_factor(hessian, lower=True, check_finite=False)
        hessian_inv = cho_solve(hessian_factor, np.eye(n * q), check_finite=False).reshape(
            n, q, n, q
        )
        cov_4d = np.einsum("ia,abjc,kj->ibkc", lower_k, hessian_inv, lower_k, optimize=True)
        covariance = cov_4d.reshape(n * q, n * q)
        latent = lower_k @ whitened
        log_hessian_det = 2.0 * np.log(np.diag(hessian_factor[0])).sum()
        nll = objective + 0.5 * log_hessian_det
        return SoftmaxLatentState(
            float(nll),
            latent,
            0.5 * (covariance + covariance.T),
            probability,
            blocks,
            kernel,
            precision,
            bool(converged),
            int(iteration),
        )


def softmax_marginal_geometry(state, y):
    """Profile latent logits to obtain the full cross-class Fisher geometry."""
    n, q = state.latent_mode.shape
    indicators = np.eye(q + 1)[np.asarray(y, int)][:, :-1]
    gradient = (state.probability[:, :-1] - indicators).ravel()
    w_cov = _block_diag_matmul(state.fisher_blocks, state.latent_covariance)
    w_cov_w = _block_diag_matmul(state.fisher_blocks, w_cov.T).T
    metric = -w_cov_w
    metric_4d = metric.reshape(n, q, n, q)
    diag_idx = np.arange(n)
    metric_4d[diag_idx, :, diag_idx, :] += state.fisher_blocks
    return gradient, 0.5 * (metric + metric.T)


@dataclass
class VectorTreeUpdate:
    tree: DecisionTreeRegressor
    leaf_ids: np.ndarray
    values: np.ndarray
    step_size: float

    def predict(self, x):
        leaves = self.tree.apply(np.asarray(x, float))
        lookup = {leaf: self.values[index] for index, leaf in enumerate(self.leaf_ids)}
        return self.step_size * np.vstack([lookup[leaf] for leaf in leaves])


class NativeSoftmaxKDBoostClassifier:
    """Native categorical KDBoost with shared vector or per-class coupled Fisher trees."""

    def __init__(
        self,
        *,
        n_estimators=12,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=8,
        reg_lambda=1e-3,
        per_class_trees=False,
        weighted_proposals=False,
        max_features=None,
        subsample=1.0,
        mc_samples=0,
        random_state=0,
        inference=None,
    ):
        if not 0.0 < float(subsample) <= 1.0:
            raise ValueError("subsample must be in (0, 1]")
        if int(mc_samples) < 0:
            raise ValueError("mc_samples must be nonnegative")
        self.n_estimators, self.learning_rate = int(n_estimators), float(learning_rate)
        self.max_depth, self.min_samples_leaf = int(max_depth), int(min_samples_leaf)
        self.reg_lambda, self.random_state = float(reg_lambda), int(random_state)
        self.per_class_trees = bool(per_class_trees)
        self.weighted_proposals = bool(weighted_proposals)
        self.max_features = max_features
        self.subsample = float(subsample)
        self.mc_samples = int(mc_samples)
        self.inference = inference or ExactSoftmaxLaplaceInference()

    def fit(self, x, y, kernel):
        x, original_y = np.asarray(x, float), np.asarray(y).ravel()
        self.classes_, encoded = np.unique(original_y, return_inverse=True)
        c, n = len(self.classes_), len(encoded)
        if c < 2:
            raise ValueError("softmax classification requires at least two classes")
        q = c - 1
        counts = np.bincount(encoded, minlength=c) + 0.5
        self.base_logits_ = np.log(counts[:-1] / counts[-1])
        mean = np.broadcast_to(self.base_logits_, (n, q)).copy()
        state = self.inference.fit(encoded, mean, kernel)
        self.updates_, self.per_class_updates_, self.history_ = [], [], []
        rng = np.random.default_rng(self.random_state)
        for iteration in range(self.n_estimators):
            gradient, metric = softmax_marginal_geometry(state, encoded)
            diag_m = np.maximum(np.diag(metric), 1e-8)
            if self.per_class_trees or self.weighted_proposals:
                target = (-gradient / diag_m).reshape(n, q)
            else:
                target = np.linalg.solve(metric + 1e-9 * np.eye(n * q), -gradient).reshape(n, q)
            diag_m_2d = diag_m.reshape(n, q)
            if self.subsample < 1.0:
                n_sub = max(2 * self.min_samples_leaf, int(round(self.subsample * n)))
                sub_idx = rng.choice(n, size=min(n_sub, n), replace=False)
            else:
                sub_idx = None

            if self.per_class_trees:
                designs, proposals = [], []
                for k_cls in range(q):
                    tree = DecisionTreeRegressor(
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        max_features=self.max_features,
                        random_state=self.random_state + iteration * 17 + k_cls,
                    )
                    if sub_idx is None:
                        sw = diag_m_2d[:, k_cls] if self.weighted_proposals else None
                        tree.fit(x, target[:, k_cls], sample_weight=sw)
                    else:
                        sw = diag_m_2d[sub_idx, k_cls] if self.weighted_proposals else None
                        tree.fit(x[sub_idx], target[sub_idx, k_cls], sample_weight=sw)
                    membership, leaf_ids = membership_matrix(tree.apply(x))
                    d_mat = np.zeros((n * q, len(leaf_ids)))
                    d_mat[k_cls::q] = membership
                    designs.append(d_mat)
                    proposals.append((tree, leaf_ids))
                design = np.concatenate(designs, axis=1)
            else:
                tree = DecisionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features,
                    random_state=self.random_state + iteration,
                )
                if sub_idx is None:
                    sw = np.mean(diag_m_2d, axis=1) if self.weighted_proposals else None
                    tree.fit(x, target, sample_weight=sw)
                else:
                    sw = np.mean(diag_m_2d[sub_idx], axis=1) if self.weighted_proposals else None
                    tree.fit(x[sub_idx], target[sub_idx], sample_weight=sw)
                membership, leaf_ids = membership_matrix(tree.apply(x))
                design = np.kron(membership, np.eye(q))

            system = design.T @ metric @ design + self.reg_lambda * np.eye(design.shape[1])
            values = np.linalg.solve(system, -design.T @ gradient)
            raw = (design @ values).reshape(n, q)
            accepted = False
            for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                step = self.learning_rate * factor
                candidate = self.inference.fit(
                    encoded,
                    mean + step * raw,
                    kernel,
                    initial_latent=state.latent_mode,
                )
                if (
                    candidate.converged
                    and candidate.negative_log_marginal_likelihood
                    < state.negative_log_marginal_likelihood - 1e-12
                ):
                    mean, state, accepted = mean + step * raw, candidate, True
                    if self.per_class_trees:
                        round_updates, offset = [], 0
                        for prop_tree, prop_leaves in proposals:
                            n_lf = len(prop_leaves)
                            round_updates.append(
                                TreeUpdate(
                                    prop_tree,
                                    prop_leaves,
                                    values[offset : offset + n_lf],
                                    step,
                                )
                            )
                            offset += n_lf
                        self.per_class_updates_.append(round_updates)
                    else:
                        update = VectorTreeUpdate(
                            tree, leaf_ids, values.reshape(len(leaf_ids), q), step
                        )
                        self.updates_.append(update)
                    break
            self.history_.append(
                {
                    "iteration": iteration + 1,
                    "accepted": accepted,
                    "negative_log_marginal_likelihood": state.negative_log_marginal_likelihood,
                }
            )
            if not accepted:
                break
        self.state_, self.kernel_train_, self.encoded_y_ = state, np.asarray(kernel, float), encoded
        return self

    def tabular_logits(self, x):
        x = np.asarray(x, float)
        values = np.broadcast_to(self.base_logits_, (len(x), len(self.base_logits_))).copy()
        if self.per_class_trees:
            for round_updates in self.per_class_updates_:
                for k_cls, update in enumerate(round_updates):
                    values[:, k_cls] += update.predict(x)
        else:
            for update in self.updates_:
                values += update.predict(x)
        return values

    def predict_proba(self, x, cross_kernel, test_kernel=None):
        cross = np.asarray(cross_kernel, float)
        v = cross @ self.state_.kernel_precision
        latent_mean = v @ self.state_.latent_mode
        mean_logits = self.tabular_logits(x) + latent_mean
        if test_kernel is None or self.mc_samples <= 0:
            logits = np.column_stack((mean_logits, np.zeros(len(x))))
            return softmax(logits, axis=1)

        n_test, n_train = cross.shape
        q = self.state_.latent_mode.shape[1]
        tk = np.asarray(test_kernel, float)
        k_diag = np.diag(tk) if tk.ndim == 2 else tk
        prior_var = np.maximum(k_diag - np.sum(cross * v, axis=1), 0.0)
        cov_4d = self.state_.latent_covariance.reshape(n_train, q, n_train, q).transpose(0, 2, 1, 3)
        tmp = np.tensordot(v, cov_4d, axes=([1], [0]))
        prop_cov = np.einsum("ti,tiab->tab", v, tmp)
        rng = np.random.default_rng(self.random_state)
        z = rng.standard_normal((self.mc_samples, q))
        probs = np.empty((n_test, q + 1), dtype=float)
        eye_q = np.eye(q)
        for i in range(n_test):
            cov_i = 0.5 * (prop_cov[i] + prop_cov[i].T) + (prior_var[i] + 1e-8) * eye_q
            chol_i = np.tril(cho_factor(cov_i, lower=True, check_finite=False)[0])
            samples = mean_logits[i][None, :] + z @ chol_i.T
            probs[i] = np.mean(
                softmax(np.column_stack((samples, np.zeros(self.mc_samples))), axis=1),
                axis=0,
            )
        probs = np.clip(probs, 1e-12, 1.0)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, x, cross_kernel, test_kernel=None):
        return self.classes_[np.argmax(self.predict_proba(x, cross_kernel, test_kernel), axis=1)]
