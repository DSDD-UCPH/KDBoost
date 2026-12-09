"""Restricted-null score inference for covariance representations."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import solve_triangular


def _validate_direction(matrix: ArrayLike, shape: tuple[int, int], name: str):
    values = np.asarray(matrix, dtype=float)
    if values.shape != shape:
        raise ValueError(f"direction {name!r} has shape {values.shape}; expected {shape}")
    if not np.all(np.isfinite(values)):
        raise ValueError(f"direction {name!r} contains non-finite values")
    if not np.allclose(values, values.T, atol=1e-10):
        raise ValueError(f"direction {name!r} must be symmetric")
    return values


def restricted_representation_score_test(
    state,
    omitted_name: str,
    omitted_direction: ArrayLike,
    nuisance_directions: Mapping[str, ArrayLike],
    *,
    ridge: float = 1e-4,
    n_bootstrap: int = 1999,
    random_state: int = 0,
) -> dict[str, object]:
    """One-sided efficient score test conditional on fitted nuisance state.

    The supplied ``state`` must come from a model fitted without the omitted
    representation. The bootstrap holds fitted mean, scale, tree structures,
    and nuisance covariance parameters fixed while simulating from that null.
    """
    if not omitted_name:
        raise ValueError("omitted_name must be nonempty")
    if ridge < 0.0:
        raise ValueError("ridge must be nonnegative")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    covariance = np.asarray(state.covariance, dtype=float)
    precision = np.asarray(state.precision, dtype=float)
    alpha = np.asarray(state.alpha, dtype=float)
    shape = covariance.shape
    omitted = _validate_direction(omitted_direction, shape, omitted_name)
    nuisance_names = tuple(nuisance_directions)
    nuisance = tuple(
        _validate_direction(nuisance_directions[name], shape, name) for name in nuisance_names
    )
    directions = np.stack((omitted, *nuisance))
    precision_directions = np.einsum("ij,kjl->kil", precision, directions)
    traces = np.einsum("ij,kji->k", precision, directions)
    quadratics = np.einsum("i,kij,j->k", alpha, directions, alpha, optimize=True)
    # Positive score means that adding omitted covariance improves log likelihood.
    scores = 0.5 * (quadratics - traces)
    fisher = 0.5 * np.einsum("kij,lji->kl", precision_directions, precision_directions)
    fisher = 0.5 * (fisher + fisher.T)

    if nuisance:
        stabilized = fisher[1:, 1:] + ridge * np.eye(len(nuisance))
        cross = fisher[1:, 0]
        try:
            projection = np.linalg.solve(stabilized, cross)
            score_projection = np.linalg.solve(stabilized, scores[1:])
        except np.linalg.LinAlgError:
            inverse = np.linalg.pinv(stabilized)
            projection = inverse @ cross
            score_projection = inverse @ scores[1:]
        conditional_score = float(scores[0] - fisher[0, 1:] @ score_projection)
        conditional_information = float(fisher[0, 0] - fisher[0, 1:] @ projection)
    else:
        projection = np.empty(0)
        conditional_score = float(scores[0])
        conditional_information = float(fisher[0, 0])
    conditional_information = max(conditional_information, 0.0)
    statistic = (
        max(conditional_score, 0.0) ** 2 / conditional_information
        if conditional_information > 0.0
        else 0.0
    )

    rng = np.random.default_rng(random_state)
    cholesky = np.linalg.cholesky(0.5 * (covariance + covariance.T))
    standard = rng.normal(size=(shape[0], n_bootstrap))
    bootstrap_alpha = solve_triangular(cholesky.T, standard, lower=False, check_finite=False).T
    bootstrap_quadratics = np.einsum(
        "bi,kij,bj->bk",
        bootstrap_alpha,
        directions,
        bootstrap_alpha,
        optimize=True,
    )
    bootstrap_scores = 0.5 * (bootstrap_quadratics - traces[None, :])
    if nuisance:
        bootstrap_conditional_scores = bootstrap_scores[:, 0] - bootstrap_scores[:, 1:] @ projection
    else:
        bootstrap_conditional_scores = bootstrap_scores[:, 0]
    bootstrap_statistics = (
        np.maximum(bootstrap_conditional_scores, 0.0) ** 2 / conditional_information
        if conditional_information > 0.0
        else np.zeros(n_bootstrap)
    )
    p_value = float((1 + np.sum(bootstrap_statistics >= statistic)) / (n_bootstrap + 1))
    diagonal = np.sqrt(np.maximum(np.diag(fisher), 1e-30))
    correlation = fisher / np.outer(diagonal, diagonal)
    return {
        "omitted_representation": omitted_name,
        "nuisance_parameters": nuisance_names,
        "score": float(scores[0]),
        "conditional_score": conditional_score,
        "marginal_information": float(fisher[0, 0]),
        "conditional_information": conditional_information,
        "retained_information_ratio": (
            conditional_information / fisher[0, 0] if fisher[0, 0] > 0.0 else 0.0
        ),
        "one_sided_statistic": float(statistic),
        "bootstrap_p_value": p_value,
        "n_bootstrap": int(n_bootstrap),
        "bootstrap_kind": "parametric; fixed fitted mean, scale, tree structures, and nuisance covariance parameters",
        "bootstrap_statistic_quantiles": {
            str(quantile): float(np.quantile(bootstrap_statistics, quantile))
            for quantile in (0.5, 0.9, 0.95, 0.99)
        },
        "fisher_information": fisher.tolist(),
        "fisher_correlation": correlation.tolist(),
        "ridge": float(ridge),
        "random_state": int(random_state),
    }
