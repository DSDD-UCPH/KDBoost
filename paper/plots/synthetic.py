"""Render the original single-row synthetic KDBoost paper figure.

The script is plotting-only: it consumes the saved path
predictions and never refits a model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "paper/results/synthetic"
DEFAULT_OUTPUT = ROOT / "paper/output/synthetic"

COLORS = {
    "Distributional trees": "#009E73",
    "Gaussian process": "#D55E00",
    "KDBoost": "#0072B2",
}


def render(prediction: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.6,
            "axes.labelsize": 8.0,
            "axes.titlesize": 9.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.55,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig = plt.figure(figsize=(7.18, 2.75))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=(1, 0.18),
        left=0.075,
        right=0.985,
        bottom=0.025,
        top=0.88,
        hspace=0.42,
        wspace=0.27,
    )
    training_axes = []
    fit_axes = [fig.add_subplot(grid[0, j]) for j in range(3)]
    legend_axis = fig.add_subplot(grid[1, :])
    legend_axis.set_axis_off()
    single_row = True
    model_specs = (
        ("Distributional Trees", "Distributional trees", "trees"),
        ("Gaussian Process", "Gaussian process", "gp"),
        ("KDBoost", "KDBoost", "kdboost"),
    )

    x = prediction["x"].to_numpy()
    y = prediction["y"].to_numpy()
    oracle_mean = prediction["oracle_mean"].to_numpy()
    oracle_lo = prediction["oracle_lower90"].to_numpy()
    oracle_hi = prediction["oracle_upper90"].to_numpy()
    point_idx = np.linspace(0, len(prediction) - 1, 72, dtype=int)
    all_lows = [oracle_lo.min(), y.min()]
    all_highs = [oracle_hi.max(), y.max()]
    for _, _, key in model_specs:
        all_lows.append(prediction[f"{key}_lower90"].min())
        all_highs.append(prediction[f"{key}_upper90"].max())
    y_min, y_max = min(all_lows), max(all_highs)
    padding = 0.055 * (y_max - y_min)

    for panel, (ax, (title, color_name, key)) in enumerate(zip(fit_axes, model_specs)):
        if single_row:
            ax.set_title(title, fontweight="semibold", pad=5.5)
        color = COLORS[color_name]
        ax.fill_between(x, oracle_lo, oracle_hi, color="#D9D9D9", alpha=0.31, linewidth=0, zorder=0)
        ax.fill_between(
            x,
            prediction[f"{key}_lower90"],
            prediction[f"{key}_upper90"],
            color=color,
            alpha=0.13,
            linewidth=0,
            zorder=1,
        )
        ax.plot(x, oracle_mean, color="#202020", linewidth=0.92, linestyle=(0, (4, 2.6)), zorder=4)
        ax.plot(x, prediction[f"{key}_mean"], color=color, linewidth=1.18, zorder=5)
        ax.scatter(
            x[point_idx],
            y[point_idx],
            s=12.5,
            facecolor="#D0D0D0",
            edgecolor="#595959",
            linewidth=0.32,
            alpha=0.82,
            rasterized=True,
            zorder=3,
        )
        ax.set(
            xlim=(0, 1),
            ylim=(y_min - padding, y_max + padding),
            xlabel=r"Covariate $x$" if single_row else r"Held-Out Covariate $x$",
        )
        if panel == 0:
            ax.set_ylabel(r"Response $y$")
        else:
            ax.tick_params(axis="y", labelleft=False)

    for ax in training_axes + fit_axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)

    legend_axis.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                linestyle="None",
                markersize=4,
                markerfacecolor="#D0D0D0",
                markeredgecolor="#595959",
            ),
            Line2D([], [], color="#202020", linewidth=0.92, linestyle=(0, (4, 2.6))),
            Patch(facecolor="#D9D9D9", alpha=0.31, edgecolor="none"),
            tuple(Line2D([], [], color=COLORS[name], linewidth=1.18) for name in COLORS),
            tuple(Patch(facecolor=COLORS[name], alpha=0.13, edgecolor="none") for name in COLORS),
        ],
        labels=[
            "Holdout Observations" if single_row else "Observations",
            "True Predictive Mean",
            "True 90% Interval",
            "Fitted Predictive Mean",
            "Fitted 90% Interval",
        ],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
        loc="center",
        ncol=5,
        frameon=False,
        fontsize=6.9,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    for axes, letters in ((training_axes, "abc"), (fit_axes, "abc" if single_row else "def")):
        for ax, letter in zip(axes, letters):
            box = ax.get_position()
            fig.text(
                box.x0 - 0.025,
                box.y1 + 0.012,
                letter,
                fontsize=10.5,
                fontweight="bold",
                ha="left",
                va="bottom",
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.025)
    fig.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "synthetic_single_row")
    parser.add_argument(
        "--single-row", action="store_true", help="Compatibility flag; always renders one row"
    )
    args = parser.parse_args()
    render(
        pd.read_csv(args.source / "showcase_path_predictions.csv"),
        args.output,
    )
    print(f"saved={args.output.with_suffix('.pdf').resolve()}")


if __name__ == "__main__":
    main()
