"""Experimental cross-fitted output dependence with frozen joint geometry.

Held-out predictive-error correlation is a diagnostic proxy for latent GP
correlation, not an identified decomposition of B and R. Marginal B/R scales
come from an independent fit; only the correlation of B is replaced.
"""

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from .multivariate_gaussian import MultivariateGaussianBoostRegressor


def independent_model(settings):
    """Construct the existing diagonal-output baseline."""
    options = dict(settings)
    options.update(fit_covariances=True, diagonal_covariances=True, diagonal_residual=True)
    return MultivariateGaussianBoostRegressor(**options)


def out_of_fold_residuals(x, y, kernel, *, settings, n_splits=3, seed=2026):
    """Cross-fit independent predictions with preprocessing within each fold.

    The supplied kernel must already be fixed without target-based tuning.
    Returned residuals use the supplied output units. Each held-out observation
    is predicted exactly once; its target never enters its fold's fit/scaler.
    """
    x, y, kernel = np.asarray(x, float), np.asarray(y, float), np.asarray(kernel, float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y):
        raise ValueError("x and y must be aligned two-dimensional matrices")
    if kernel.shape != (len(y), len(y)) or not np.all(np.isfinite(y)):
        raise ValueError("kernel must be aligned with finite outputs")
    if not 2 <= n_splits <= len(y):
        raise ValueError("n_splits must lie between 2 and n_samples")
    predictions = np.empty_like(y)
    folds, diagnostics = np.empty(len(y), dtype=int), []
    for fold, (train, valid) in enumerate(
        KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(x)
    ):
        scaler = StandardScaler().fit(x[train])
        center, scale = y[train].mean(axis=0), y[train].std(axis=0)
        if np.any(scale <= 0.0):
            raise ValueError("each output must vary within every training fold")
        model = independent_model(settings).fit(
            scaler.transform(x[train]),
            (y[train] - center) / scale,
            kernel[np.ix_(train, train)],
            0.5 * np.eye(y.shape[1]),
            0.5 * np.eye(y.shape[1]),
        )
        # Predictive means need no test covariance and avoid allocating it.
        cross = kernel[np.ix_(valid, train)]
        mean = (
            model.tabular_mean(scaler.transform(x[valid]))
            + cross @ model.state_.alpha.reshape(len(train), -1) @ model.b_
        )
        predictions[valid] = mean * scale + center
        folds[valid] = fold
        attempts = [
            row["covariance_optimizer_success"]
            for row in model.history_
            if row["covariance_optimizer_success"] is not None
        ]
        diagnostics.append(
            dict(
                fold=fold,
                train_indices=train.tolist(),
                validation_indices=valid.tolist(),
                covariance_converged=bool(attempts and all(attempts)),
            )
        )
    return y - predictions, folds, diagnostics


def residual_correlation(residuals):
    """Ledoit-Wolf shrinkage on standardized, centered OOF errors."""
    residuals = np.asarray(residuals, float)
    if residuals.ndim != 2 or len(residuals) < 2 or not np.all(np.isfinite(residuals)):
        raise ValueError("at least two finite residual vectors are required")
    scale = residuals.std(axis=0)
    if np.any(scale <= 0.0):
        raise ValueError("residual outputs must vary")
    estimate = LedoitWolf().fit((residuals - residuals.mean(axis=0)) / scale)
    cov = estimate.covariance_
    sd = np.sqrt(np.diag(cov))
    corr = cov / sd[:, None] / sd[None, :]
    return corr, float(estimate.shrinkage_)


def frozen_covariances(b, r, correlation, *, shrinkage=0.5, minimum_variance=1e-3):
    """Preserve independent scales, shrink B correlation toward identity.

    shrinkage=1 recovers diagonal B (subject to variance floors). No free
    covariance optimization occurs in the subsequent joint fit.
    """
    b, r, correlation = (np.asarray(value, float) for value in (b, r, correlation))
    if (
        b.ndim != 2
        or b.shape[0] != b.shape[1]
        or r.shape != b.shape
        or correlation.shape != b.shape
    ):
        raise ValueError("B, R and correlation must be aligned square matrices")
    if not np.isfinite(shrinkage) or not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage must lie in [0,1]")
    if not np.isfinite(minimum_variance) or minimum_variance <= 0.0:
        raise ValueError("minimum_variance must be finite and positive")
    if not all(np.all(np.isfinite(value)) for value in (b, r, correlation)):
        raise ValueError("covariances must be finite")
    if (
        not np.allclose(correlation, correlation.T)
        or not np.allclose(np.diag(correlation), 1.0)
        or np.linalg.eigvalsh(correlation)[0] < -1e-10
    ):
        raise ValueError("correlation must be a positive semidefinite correlation matrix")
    if np.any(np.diag(b) < 0.0) or np.any(np.diag(r) <= 0.0):
        raise ValueError("B variances must be nonnegative and R variances positive")
    scales = np.sqrt(np.maximum(np.diag(b), minimum_variance))
    corr = (1.0 - shrinkage) * correlation + shrinkage * np.eye(len(b))
    return scales[:, None] * corr * scales[None, :], np.diag(
        np.maximum(np.diag(r), minimum_variance)
    )


def fit_frozen_model(x, y, kernel, b, r, *, settings):
    """Reuse the existing joint Fisher projection with fixed B and R."""
    options = dict(settings)
    options.update(fit_covariances=False, diagonal_covariances=False)
    return MultivariateGaussianBoostRegressor(**options).fit(x, y, kernel, b, r)
