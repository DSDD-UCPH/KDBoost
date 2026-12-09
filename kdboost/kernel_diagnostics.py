"""Spectral and Fisher-geometry diagnostics for multiple kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike


def _square_matrices(
    matrices: Mapping[str, ArrayLike], name: str
) -> tuple[tuple[str, ...], tuple[np.ndarray, ...]]:
    if not matrices:
        raise ValueError(f"{name} must contain at least one matrix")
    names = tuple(matrices)
    values = tuple(np.asarray(matrices[key], dtype=float) for key in names)
    shape = values[0].shape
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"{name} matrices must be square")
    for matrix in values:
        if matrix.shape != shape:
            raise ValueError(f"{name} matrices must have identical shapes")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} matrices must be finite")
        if not np.allclose(matrix, matrix.T, atol=1e-10):
            raise ValueError(f"{name} matrices must be symmetric")
    return names, values


def center_kernel(matrix: ArrayLike) -> np.ndarray:
    """Double-center a square Gram matrix without constructing ``H``."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("matrix must be square")
    row_mean = values.mean(axis=1, keepdims=True)
    return values - row_mean - row_mean.T + values.mean()


def spectral_kernel_diagnostics(
    matrices: Mapping[str, ArrayLike],
    *,
    center: bool = True,
    eigenspace_ranks: Sequence[int] = (1, 2, 5, 10),
    tolerance: float = 1e-10,
) -> dict[str, object]:
    """Describe component scale, spectrum, alignment, and eigenspace overlap."""
    names, raw = _square_matrices(matrices, "matrices")
    n = raw[0].shape[0]
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    ranks = tuple(sorted({int(rank) for rank in eigenspace_ranks if int(rank) > 0}))
    analyzed = tuple(center_kernel(matrix) if center else matrix.copy() for matrix in raw)
    spectra = []
    eigenvectors = []
    components: dict[str, dict[str, object]] = {}
    for name, original, matrix in zip(names, raw, analyzed):
        eigenvalues, vectors = np.linalg.eigh(0.5 * (matrix + matrix.T))
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[order]
        vectors = vectors[:, order]
        positive = np.clip(eigenvalues, 0.0, None)
        total = positive.sum()
        probabilities = positive / total if total > tolerance else np.zeros_like(positive)
        nonzero = probabilities > 0.0
        entropy_rank = (
            float(np.exp(-np.sum(probabilities[nonzero] * np.log(probabilities[nonzero]))))
            if total > tolerance
            else 0.0
        )
        stable_rank = (
            float(total * total / np.sum(positive * positive))
            if np.sum(positive * positive) > tolerance
            else 0.0
        )
        off_diagonal = original[~np.eye(n, dtype=bool)]
        components[name] = {
            "diagonal_mean": float(np.mean(np.diag(original))),
            "diagonal_min": float(np.min(np.diag(original))),
            "diagonal_max": float(np.max(np.diag(original))),
            "trace": float(np.trace(original)),
            "off_diagonal_mean": float(np.mean(off_diagonal)) if off_diagonal.size else 0.0,
            "off_diagonal_quantiles": {
                str(quantile): float(np.quantile(off_diagonal, quantile))
                if off_diagonal.size
                else 0.0
                for quantile in (0.05, 0.25, 0.5, 0.75, 0.95)
            },
            "frobenius_norm": float(np.linalg.norm(original)),
            "analyzed_frobenius_norm": float(np.linalg.norm(matrix)),
            "eigenvalues": eigenvalues.tolist(),
            "stable_rank": stable_rank,
            "entropy_effective_rank": entropy_rank,
            "leading_eigenvalue_share": float(probabilities[0]) if total > tolerance else 0.0,
            "numerical_rank": int(np.sum(positive > tolerance * max(positive[0], 1.0))),
        }
        spectra.append(eigenvalues)
        eigenvectors.append(vectors)

    alignment = np.empty((len(names), len(names)))
    residual_ratio: dict[str, dict[str, float]] = {name: {} for name in names}
    eigenspace_overlap: dict[str, list[list[float]]] = {}
    for left, left_matrix in enumerate(analyzed):
        left_norm_squared = float(np.sum(left_matrix * left_matrix))
        for right, right_matrix in enumerate(analyzed):
            right_norm_squared = float(np.sum(right_matrix * right_matrix))
            denominator = np.sqrt(left_norm_squared * right_norm_squared)
            alignment[left, right] = (
                float(np.sum(left_matrix * right_matrix) / denominator)
                if denominator > tolerance
                else float("nan")
            )
            coefficient = (
                float(np.sum(left_matrix * right_matrix) / right_norm_squared)
                if right_norm_squared > tolerance
                else 0.0
            )
            residual_ratio[names[left]][names[right]] = (
                float(
                    np.linalg.norm(left_matrix - coefficient * right_matrix)
                    / np.sqrt(left_norm_squared)
                )
                if left_norm_squared > tolerance
                else 0.0
            )
    for rank in ranks:
        effective_rank = min(rank, n)
        overlap = np.empty((len(names), len(names)))
        for left, left_vectors in enumerate(eigenvectors):
            left_basis = left_vectors[:, :effective_rank]
            for right, right_vectors in enumerate(eigenvectors):
                right_basis = right_vectors[:, :effective_rank]
                overlap[left, right] = float(
                    np.sum((left_basis.T @ right_basis) ** 2) / effective_rank
                )
        eigenspace_overlap[str(rank)] = overlap.tolist()
    return {
        "component_names": names,
        "centered": bool(center),
        "components": components,
        "centered_kernel_alignment": alignment.tolist(),
        "operator_residual_ratio": residual_ratio,
        "eigenspace_overlap": eigenspace_overlap,
    }


def kernel_fisher_diagnostics(
    precision: ArrayLike,
    directions: Mapping[str, ArrayLike],
    *,
    ridge: float = 1e-4,
    ridge_sequence: Sequence[float] = (1e-8, 1e-6, 1e-4, 1e-2),
    tolerance: float = 1e-10,
) -> dict[str, object]:
    """Compute base-direction Fisher redundancy and conditional information."""
    if ridge < 0.0 or any(value < 0.0 for value in ridge_sequence):
        raise ValueError("ridge values must be nonnegative")
    names, matrices = _square_matrices(directions, "directions")
    p = np.asarray(precision, dtype=float)
    if p.shape != matrices[0].shape:
        raise ValueError("precision and directions must have the same shape")
    if not np.allclose(p, p.T, atol=1e-10):
        raise ValueError("precision must be symmetric")
    transformed = tuple(p @ matrix for matrix in matrices)
    fisher = np.empty((len(names), len(names)))
    for left in range(len(names)):
        for right in range(len(names)):
            fisher[left, right] = 0.5 * np.trace(transformed[left] @ transformed[right])
    fisher = 0.5 * (fisher + fisher.T)
    diagonal_scale = np.sqrt(np.maximum(np.diag(fisher), tolerance))
    correlation = fisher / np.outer(diagonal_scale, diagonal_scale)
    eigenvalues, eigenvectors = np.linalg.eigh(fisher)

    def conditional_for(current_ridge: float):
        information: dict[str, float] = {}
        ratios: dict[str, float] = {}
        for index, name in enumerate(names):
            nuisance_indices = [other for other in range(len(names)) if other != index]
            if not nuisance_indices:
                conditional = fisher[index, index]
            else:
                nuisance = fisher[np.ix_(nuisance_indices, nuisance_indices)]
                cross = fisher[index, nuisance_indices]
                stabilized = nuisance + current_ridge * np.eye(len(nuisance_indices))
                target = fisher[nuisance_indices, index]
                try:
                    correction = np.linalg.solve(stabilized, target)
                except np.linalg.LinAlgError:
                    correction = np.linalg.pinv(stabilized) @ target
                conditional = fisher[index, index] - cross @ correction
            conditional = max(float(conditional), 0.0)
            information[name] = conditional
            ratios[name] = (
                conditional / fisher[index, index] if fisher[index, index] > tolerance else 0.0
            )
        return information, ratios

    conditional_information, retained_ratios = conditional_for(ridge)
    ridge_sensitivity = {}
    for current_ridge in sorted(set(float(value) for value in ridge_sequence)):
        information, ratios = conditional_for(current_ridge)
        ridge_sensitivity[str(current_ridge)] = {
            "conditional_information": information,
            "retained_information_ratio": ratios,
        }
    weak_directions = []
    for index in range(min(3, len(names))):
        vector = eigenvectors[:, index]
        weak_directions.append(
            {
                "eigenvalue": float(eigenvalues[index]),
                "coefficients": {name: float(value) for name, value in zip(names, vector)},
            }
        )
    return {
        "component_names": names,
        "fisher_information": fisher.tolist(),
        "fisher_correlation": correlation.tolist(),
        "eigenvalues": eigenvalues.tolist(),
        "condition_number": float(np.linalg.cond(fisher)),
        "numerical_rank": int(np.sum(eigenvalues > tolerance * max(eigenvalues[-1], 1.0))),
        "ridge": float(ridge),
        "conditional_information": conditional_information,
        "retained_information_ratio": retained_ratios,
        "ridge_sensitivity": ridge_sensitivity,
        "weak_directions": weak_directions,
    }
