"""Spatial regression with spatial-block cross-validation.

Demonstrates KDBoost as a heteroscedastic drop-in upgrade over kriging / GPBoost
for spatial, ecological, climate, and regional economic data.

If your data live in a GeoPandas GeoDataFrame ``gdf``, extract coordinates via:
    coords = np.column_stack([gdf.geometry.x.to_numpy(), gdf.geometry.y.to_numpy()])
"""

from __future__ import annotations

import numpy as np

from kdboost import KDBoostRegressor, MaternKernel
from kdboost.correlated_fisher_spatial import spatial_block_split


def main() -> None:
    rng = np.random.default_rng(0)
    n = 180

    # Spatial coordinates (e.g. longitude, latitude) and tabular covariates
    coords = rng.uniform(-5.0, 5.0, size=(n, 2))
    X = rng.normal(size=(n, 4))

    # Latent smooth spatial field + nonlinear covariate effect + heteroscedastic noise
    d2 = np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=-1)
    K_true = 0.7 * np.exp(-0.5 * d2 / 2.0**2) + 1e-6 * np.eye(n)
    spatial_field = rng.multivariate_normal(np.zeros(n), K_true)
    noise_sd = 0.12 + 0.22 * (X[:, 0] > 0.0)
    y = 0.8 * np.sin(X[:, 0]) + 0.4 * X[:, 1] + spatial_field + rng.normal(0.0, noise_sd)

    # Spatial-block holdout (evaluates extrapolation to held-out geographic blocks)
    tr, te = spatial_block_split(coords, 0.25, seed=42)

    # Standardize covariates and coordinates using training block only
    x_tr = (X[tr] - X[tr].mean(axis=0)) / np.maximum(X[tr].std(axis=0), 1e-8)
    x_te = (X[te] - X[tr].mean(axis=0)) / np.maximum(X[tr].std(axis=0), 1e-8)
    s_tr = (coords[tr] - coords[tr].mean(axis=0)) / np.maximum(coords[tr].std(axis=0), 1e-8)
    s_te = (coords[te] - coords[tr].mean(axis=0)) / np.maximum(coords[tr].std(axis=0), 1e-8)

    model = KDBoostRegressor(
        kernel=MaternKernel(nu=1.5),
        n_estimators=40,
        max_depth=3,
        learning_rate=0.08,
        mean_fisher_shrinkage=0.5,
        scale_fisher_shrinkage=0.1,
        fit_kernel=True,
        warm_start_kernel=True,
        random_state=0,
    ).fit(x_tr, y[tr], structured=s_tr)

    mean, std = model.predict(x_te, structured=s_te, return_std=True)
    unc = model.predict_uncertainty(x_te, structured=s_te)

    rmse = float(np.sqrt(np.mean((y[te] - mean) ** 2)))
    nlpd = float(np.mean(0.5 * np.log(2.0 * np.pi * std**2) + 0.5 * ((y[te] - mean) / std) ** 2))
    cov90 = float(np.mean(np.abs(y[te] - mean) <= 1.64485 * std))

    print(f"Spatial-block RMSE: {rmse:.3f} | NLPD: {nlpd:.3f} | 90% coverage: {100 * cov90:.1f}%")
    print(
        f"Mean epistemic std: {unc['epistemic_std'].mean():.3f} | "
        f"Mean observation std: {unc['aleatoric_std'].mean():.3f}"
    )


if __name__ == "__main__":
    main()
