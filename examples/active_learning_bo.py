"""Active learning and Bayesian optimization with epistemic GP uncertainty.

Shows how ``KDBoostRegressor.predict_uncertainty`` separates epistemic GP
uncertainty from covariate-dependent observation noise, and plugs
``epistemic_std`` directly into Upper Confidence Bound (UCB) and Expected
Improvement (EI) acquisition functions for sequential experimental design.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from kdboost import KDBoostRegressor, RBFKernel


def upper_confidence_bound(
    mean: np.ndarray, epistemic_std: np.ndarray, beta: float = 2.0
) -> np.ndarray:
    """UCB acquisition score for maximization using epistemic uncertainty."""
    return mean + beta * epistemic_std


def expected_improvement(
    mean: np.ndarray,
    epistemic_std: np.ndarray,
    best_y: float,
    xi: float = 0.01,
) -> np.ndarray:
    """Closed-form Gaussian Expected Improvement using epistemic uncertainty."""
    sigma = np.maximum(epistemic_std, 1e-12)
    z = (mean - best_y - xi) / sigma
    ei = (mean - best_y - xi) * norm.cdf(z) + sigma * norm.pdf(z)
    return np.where(epistemic_std > 1e-12, ei, 0.0)


def main() -> None:
    rng = np.random.default_rng(7)
    n_total = 220

    # Measured covariates X and domain representation S
    X = rng.normal(size=(n_total, 4))
    S = rng.uniform(-2.0, 2.0, size=(n_total, 2))
    d2 = np.sum((S[:, None, :] - S[None, :, :]) ** 2, axis=-1)
    K_true = 0.8 * np.exp(-0.5 * d2 / 0.9**2) + 1e-6 * np.eye(n_total)
    f_sim = rng.multivariate_normal(np.zeros(n_total), K_true)

    # Heteroscedastic observation noise: high-noise region should NOT hijack acquisition
    obs_sd = np.where(X[:, 0] > 0.5, 0.45, 0.10)
    true_f = 0.6 * np.sin(X[:, 0]) - 0.3 * X[:, 1] ** 2 + f_sim
    y = true_f + rng.normal(0.0, obs_sd)

    perm = rng.permutation(n_total)
    labeled = perm[:30].copy()
    pool = perm[30:].copy()

    print(f"Global best latent objective in pool: {true_f.max():.3f}\n")
    for round_idx in range(1, 6):
        model = KDBoostRegressor(
            kernel=RBFKernel(),
            n_estimators=25,
            max_depth=3,
            fit_kernel=True,
            warm_start_kernel=True,
            random_state=round_idx,
        ).fit(X[labeled], y[labeled], structured=S[labeled])

        mean_pool = model.predict(X[pool], structured=S[pool])
        unc_pool = model.predict_uncertainty(X[pool], structured=S[pool])

        # Compute both UCB and EI using epistemic_std (ignoring irreducible observation noise)
        ucb_scores = upper_confidence_bound(mean_pool, unc_pool["epistemic_std"], beta=2.0)
        ei_scores = expected_improvement(
            mean_pool, unc_pool["epistemic_std"], best_y=float(y[labeled].max())
        )

        # Select top batch of 5 candidates by EI (swap with ucb_scores for UCB)
        batch_pos = np.argsort(ei_scores)[-5:]
        labeled = np.concatenate([labeled, pool[batch_pos]])
        pool = np.delete(pool, batch_pos)

        print(
            f"Round {round_idx} (n={len(labeled):2d}) | "
            f"Best discovered true f: {true_f[labeled].max():.3f} | "
            f"Top EI={ei_scores[batch_pos].max():.3f} | "
            f"Top UCB={ucb_scores.max():.3f}"
        )


if __name__ == "__main__":
    main()
