"""Held-out diagnostics for probabilistic regression predictions.

This module evaluates predictions only.  It contains no estimator fitting or
calibration correction.  Uncertainty-error correlations are association
diagnostics, not calibration measures; the variance slope is descriptive and
must not be used to correct the same test observations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import ndtr
from scipy.stats import cramervonmises, kurtosis, norm, pearsonr, skew, spearmanr


HEADLINE_COVERAGE = (0.50, 0.80, 0.90, 0.95)
DENSE_COVERAGE = tuple(np.r_[np.arange(0.05, 1.0, 0.05), 0.975, 0.99])
DENSE_QUANTILES = tuple(np.r_[0.01, 0.025, np.arange(0.05, 1.0, 0.05), 0.975, 0.99])


def _inputs(y_true, mu_pred, var_pred):
    y = np.asarray(y_true, float)
    mean = np.asarray(mu_pred, float)
    variance = np.asarray(var_pred, float)
    if y.ndim != 1 or mean.shape != y.shape or variance.shape != y.shape:
        raise ValueError("y_true, mu_pred and var_pred must be matching vectors")
    if not y.size or not np.all(np.isfinite(y)) or not np.all(np.isfinite(mean)):
        raise ValueError("outcomes and predictive means must be finite and nonempty")
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("predictive variances must be finite and strictly positive")
    return y, mean, variance


def bin_indices(values, bins=10, *, strategy="equal_frequency", min_count=20):
    """Return deterministic bins and their realized edges.

    Requested bin counts are reduced until the nominal count per bin is at
    least ``min_count``. Equal-frequency bins use a stable sort and therefore
    remain balanced even when values tie. Equal-width bins may be empty; empty
    bins are omitted and this is explicit in the returned metadata.
    """
    values = np.asarray(values, float)
    if values.ndim != 1 or not values.size or not np.all(np.isfinite(values)):
        raise ValueError("binning values must be a finite nonempty vector")
    requested = int(bins)
    if requested < 1 or min_count < 1:
        raise ValueError("bins and min_count must be positive")
    used = max(1, min(requested, len(values) // min_count))
    groups = []
    if strategy == "equal_frequency":
        order = np.argsort(values, kind="stable")
        groups = [part for part in np.array_split(order, used) if len(part)]
    elif strategy == "equal_width":
        edges = np.linspace(values.min(), values.max(), used + 1)
        if values.min() == values.max():
            groups = [np.arange(len(values))]
        else:
            labels = np.clip(np.digitize(values, edges[1:-1]), 0, used - 1)
            groups = [np.flatnonzero(labels == index) for index in range(used)]
            groups = [group for group in groups if len(group)]
    else:
        raise ValueError("strategy must be 'equal_frequency' or 'equal_width'")
    realized = [
        {
            "bin": index + 1,
            "indices": group,
            "lower": float(np.min(values[group])),
            "upper": float(np.max(values[group])),
            "n": int(len(group)),
            "small_bin_warning": bool(len(group) < min_count),
        }
        for index, group in enumerate(groups)
    ]
    return {
        "strategy": strategy,
        "requested_bins": requested,
        "used_bins": len(realized),
        "min_count_per_bin": int(min_count),
        "reduced": bool(len(realized) < requested),
        "bins": realized,
    }


def binned_uncertainty(
    y_true,
    mu_pred,
    var_pred,
    *,
    bins=10,
    strategy="equal_frequency",
    min_count=20,
    conditioning=None,
):
    """Local z², RMV/RMSE, ENCE, UCE, and descriptive variance slope."""
    y, mean, variance = _inputs(y_true, mu_pred, var_pred)
    error = y - mean
    sd = np.sqrt(variance)
    values = sd if conditioning is None else np.asarray(conditioning, float)
    if values.shape != y.shape or not np.all(np.isfinite(values)):
        raise ValueError("conditioning must be a matching finite vector")
    assignment = bin_indices(values, bins, strategy=strategy, min_count=min_count)
    rows = []
    for definition in assignment["bins"]:
        take = definition["indices"]
        mse = float(np.mean(error[take] ** 2))
        mv = float(np.mean(variance[take]))
        z = error[take] / sd[take]
        rows.append(
            {
                **{key: value for key, value in definition.items() if key != "indices"},
                "mean_conditioning_value": float(np.mean(values[take])),
                "mean_predicted_sd": float(np.mean(sd[take])),
                "mean_predicted_variance": mv,
                "rmv": float(np.sqrt(mv)),
                "rmse": float(np.sqrt(mse)),
                "mse": mse,
                "mae": float(np.mean(np.abs(error[take]))),
                "mean_z": float(np.mean(z)),
                "mean_z2": float(np.mean(z * z)),
                "median_z2": float(np.median(z * z)),
                "relative_sd_error": float(abs(np.sqrt(mse) - np.sqrt(mv)) / np.sqrt(mv)),
                "absolute_variance_error": float(abs(mse - mv)),
            }
        )
    weights = np.asarray([row["n"] for row in rows], float) / len(y)
    relative = np.asarray([row["relative_sd_error"] for row in rows])
    absolute = np.asarray([row["absolute_variance_error"] for row in rows])
    x = np.log(np.maximum([row["mean_predicted_variance"] for row in rows], 1e-300))
    target = np.log(np.maximum([row["mse"] for row in rows], 1e-300))
    if len(rows) >= 2 and np.ptp(x) > 0:
        slope, intercept = np.polyfit(x, target, 1)
    else:
        slope = intercept = np.nan
    return {
        **{key: value for key, value in assignment.items() if key != "bins"},
        "bins": rows,
        "ence": float(np.mean(relative)),
        "ence_weighted": float(np.sum(weights * relative)),
        "uce": float(np.sum(weights * absolute)),
        "normalized_uce": float(np.sum(weights * absolute) / np.mean(error * error)),
        "oracle_descriptive_variance_dispersion": {
            "intercept": float(intercept),
            "slope": float(slope),
            "definition": "OLS log(bin MSE) = intercept + slope * log(bin MV); descriptive only",
        },
    }


def _safe_correlation(function, left, right):
    if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
        return np.nan
    return float(function(left, right).statistic)


def calibration_report(
    y_true,
    mu_pred,
    var_pred,
    *,
    metadata: Mapping | None = None,
    main_bins=10,
    sensitivity_bins=(5, 10, 15, 20),
    min_count=20,
    bin_strategy="equal_frequency",
    coverage_grid: Sequence[float] = DENSE_COVERAGE,
    quantile_grid: Sequence[float] = DENSE_QUANTILES,
):
    """Build a machine-readable report from held-out Gaussian predictions."""
    y, mean, variance = _inputs(y_true, mu_pred, var_pred)
    error, sd = y - mean, np.sqrt(variance)
    z, pit = error / sd, ndtr(error / sd)
    coverage_grid = np.asarray(coverage_grid, float)
    quantile_grid = np.asarray(quantile_grid, float)
    if np.any((coverage_grid <= 0) | (coverage_grid >= 1)):
        raise ValueError("coverage probabilities must lie strictly inside (0,1)")
    if np.any((quantile_grid <= 0) | (quantile_grid >= 1)):
        raise ValueError("quantile probabilities must lie strictly inside (0,1)")

    def coverage(probability):
        return float(np.mean(np.abs(z) <= norm.ppf((1 + probability) / 2)))

    dense_coverage = np.asarray([coverage(probability) for probability in coverage_grid])
    headline = {f"coverage_{int(100 * p)}": coverage(p) for p in HEADLINE_COVERAGE}
    ce = float(np.mean([abs(headline[f"coverage_{int(100 * p)}"] - p) for p in HEADLINE_COVERAGE]))
    empirical_quantiles = np.asarray(
        [np.mean(y <= mean + sd * norm.ppf(alpha)) for alpha in quantile_grid]
    )
    marginal_nlpd = float(np.mean(0.5 * (np.log(2 * np.pi * variance) + error * error / variance)))
    crps = sd * (z * (2 * ndtr(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
    cvm = cramervonmises(pit, "uniform")
    main = binned_uncertainty(
        y, mean, variance, bins=main_bins, strategy=bin_strategy, min_count=min_count
    )
    sensitivity = {}
    for strategy in ("equal_frequency", "equal_width"):
        sensitivity[strategy] = {
            str(count): binned_uncertainty(
                y, mean, variance, bins=count, strategy=strategy, min_count=min_count
            )
            for count in sensitivity_bins
        }
    conditioning = {}
    for name, values in (metadata or {}).items():
        array = np.asarray(values)
        if array.shape != y.shape:
            raise ValueError(f"metadata {name!r} must have shape {y.shape}")
        if np.issubdtype(array.dtype, np.number):
            conditioning[name] = binned_uncertainty(
                y,
                mean,
                variance,
                bins=main_bins,
                strategy=bin_strategy,
                min_count=min_count,
                conditioning=array.astype(float),
            )
        else:
            groups = {}
            for level in np.unique(array.astype(str)):
                take = array.astype(str) == level
                if np.sum(take) < 2:
                    continue
                groups[level] = calibration_report(
                    y[take],
                    mean[take],
                    variance[take],
                    main_bins=main_bins,
                    sensitivity_bins=(),
                    min_count=min_count,
                    coverage_grid=coverage_grid,
                    quantile_grid=quantile_grid,
                )
            conditioning[name] = {"categorical_groups": groups}
    return {
        "n": int(len(y)),
        "proper_scores": {"marginal_nlpd": marginal_nlpd, "crps": float(np.mean(crps))},
        "global_standardized_residuals": {
            "mean_z": float(np.mean(z)),
            "mean_z2": float(np.mean(z * z)),
            "std_z": float(np.std(z, ddof=1)) if len(z) > 1 else np.nan,
            "skewness_z": float(skew(z, bias=False)) if len(z) > 2 else np.nan,
            "excess_kurtosis_z": float(kurtosis(z, fisher=True, bias=False))
            if len(z) > 3
            else np.nan,
            "median_abs_z": float(np.median(np.abs(z))),
            **{
                f"fraction_abs_z_gt_{threshold:g}": float(np.mean(np.abs(z) > threshold))
                for threshold in (1.0, 1.645, 1.96, 2.576)
            },
        },
        "coverage_calibration": {
            **headline,
            "ce_four_level": ce,
            "grid": coverage_grid.tolist(),
            "empirical": dense_coverage.tolist(),
            "absolute_error": np.abs(dense_coverage - coverage_grid).tolist(),
            "ice_dense_mean": float(np.mean(np.abs(dense_coverage - coverage_grid))),
            "ice_dense_trapezoid": float(
                trapezoid(np.abs(dense_coverage - coverage_grid), coverage_grid)
                / (coverage_grid[-1] - coverage_grid[0])
            ),
            "mce": float(np.max(np.abs(dense_coverage - coverage_grid))),
        },
        "quantile_calibration": {
            "grid": quantile_grid.tolist(),
            "empirical": empirical_quantiles.tolist(),
            "absolute_error": np.abs(empirical_quantiles - quantile_grid).tolist(),
            "mean_absolute_error": float(np.mean(np.abs(empirical_quantiles - quantile_grid))),
            "maximum_absolute_error": float(np.max(np.abs(empirical_quantiles - quantile_grid))),
        },
        "pit_calibration": {
            "mean": float(np.mean(pit)),
            "variance": float(np.var(pit)),
            "ks": float(
                max(
                    np.max(np.arange(1, len(pit) + 1) / len(pit) - np.sort(pit)),
                    np.max(np.sort(pit) - np.arange(len(pit)) / len(pit)),
                )
            ),
            "cramer_von_mises": float(cvm.statistic),
            "lower_tail_fraction_lt_0.025": float(np.mean(pit < 0.025)),
            "upper_tail_fraction_gt_0.975": float(np.mean(pit > 0.975)),
            "values": pit.tolist(),
        },
        "conditional_uncertainty_calibration": {
            "main": main,
            "binning_sensitivity": sensitivity,
        },
        "uncertainty_error_association": {
            "pearson_sd_abs_error": _safe_correlation(pearsonr, sd, np.abs(error)),
            "spearman_sd_abs_error": _safe_correlation(spearmanr, sd, np.abs(error)),
            "pearson_variance_squared_error": _safe_correlation(pearsonr, variance, error * error),
            "spearman_variance_squared_error": _safe_correlation(
                spearmanr, variance, error * error
            ),
            "interpretation": "association/ranking diagnostics; not calibration metrics",
        },
        "sharpness": {
            "mean_predicted_sd": float(np.mean(sd)),
            "median_predicted_sd": float(np.median(sd)),
            "sd_predicted_sd": float(np.std(sd, ddof=1)) if len(sd) > 1 else np.nan,
            "iqr_predicted_sd": float(np.subtract(*np.percentile(sd, [75, 25]))),
            **{
                f"mean_interval_width_{int(100 * p)}": float(
                    np.mean(2 * sd * norm.ppf((1 + p) / 2))
                )
                for p in HEADLINE_COVERAGE
            },
        },
        "conditioning_analyses": conditioning,
    }


def summarize_splits(reports):
    """Summarize scalar leaf metrics without pooling split observations."""

    def leaves(value, prefix=""):
        if isinstance(value, Mapping):
            for key, child in value.items():
                yield from leaves(child, f"{prefix}.{key}" if prefix else key)
        elif np.isscalar(value) and not isinstance(value, str):
            yield prefix, float(value)

    collected = {}
    for report in reports:
        for key, value in leaves(report):
            if np.isfinite(value):
                collected.setdefault(key, []).append(value)
    return {
        key: {
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)),
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n_splits": len(values),
        }
        for key, values in collected.items()
    }
