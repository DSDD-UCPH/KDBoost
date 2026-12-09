"""Style-neutral plotting helpers for calibration report source data."""

from __future__ import annotations

import numpy as np


def _axis(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots()[1]


def plot_rmv_rmse(report, ax=None, **style):
    ax = _axis(ax)
    rows = report["conditional_uncertainty_calibration"]["main"]["bins"]
    x, y = [row["rmv"] for row in rows], [row["rmse"] for row in rows]
    ax.plot(x, y, marker="o", **style)
    limit = max(x + y)
    ax.plot([0, limit], [0, limit], linestyle="--", color="0.4")
    ax.set(xlabel="Root mean predicted variance (RMV)", ylabel="RMSE")
    return ax


def plot_local_z2(report, ax=None, **style):
    ax = _axis(ax)
    rows = report["conditional_uncertainty_calibration"]["main"]["bins"]
    ax.plot(
        [row["mean_predicted_sd"] for row in rows],
        [row["mean_z2"] for row in rows],
        marker="o",
        **style,
    )
    ax.axhline(1.0, linestyle="--", color="0.4")
    ax.set(xlabel="Mean predicted SD", ylabel=r"Mean $z^2$")
    return ax


def plot_coverage(report, ax=None, **style):
    ax = _axis(ax)
    section = report["coverage_calibration"]
    grid = section["grid"]
    ax.plot(grid, section["empirical"], marker="o", **style)
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.4")
    ax.set(xlabel="Nominal central coverage", ylabel="Empirical coverage", xlim=(0, 1), ylim=(0, 1))
    return ax


def plot_quantiles(report, ax=None, **style):
    ax = _axis(ax)
    section = report["quantile_calibration"]
    ax.plot(section["grid"], section["empirical"], marker="o", **style)
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.4")
    ax.set(xlabel="Nominal quantile", ylabel="Empirical frequency", xlim=(0, 1), ylim=(0, 1))
    return ax


def plot_pit(report, ax=None, *, kind="histogram", bins=10, **style):
    ax = _axis(ax)
    pit = np.sort(report["pit_calibration"]["values"])
    if kind == "histogram":
        ax.hist(pit, bins=bins, range=(0, 1), density=True, **style)
        ax.axhline(1.0, linestyle="--", color="0.4")
        ax.set_ylabel("Density")
    elif kind == "ecdf":
        ax.step(pit, np.arange(1, len(pit) + 1) / len(pit), where="post", **style)
        ax.plot([0, 1], [0, 1], linestyle="--", color="0.4")
        ax.set_ylabel("ECDF")
    else:
        raise ValueError("kind must be 'histogram' or 'ecdf'")
    ax.set(xlabel="PIT", xlim=(0, 1))
    return ax


def plot_uncertainty_error(y_true, mu_pred, var_pred, ax=None, **style):
    ax = _axis(ax)
    sd = np.sqrt(np.asarray(var_pred, float))
    error = np.abs(np.asarray(y_true, float) - np.asarray(mu_pred, float))
    ax.scatter(sd, error, **style)
    ax.set(xlabel="Predicted SD", ylabel="Absolute error")
    return ax


def plot_split_metric(rows, metric, ax=None, **style):
    """Plot split-level distributions; ``rows`` are tidy metric dictionaries."""
    ax = _axis(ax)
    methods = list(dict.fromkeys(row["model"] for row in rows))
    values = [[row[metric] for row in rows if row["model"] == method] for method in methods]
    ax.boxplot(values, labels=methods, **style)
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30)
    return ax
