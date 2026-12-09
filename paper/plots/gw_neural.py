"""Combine cached GW and neural rows into a vector six-panel paper figure.

Run the individual row scripts first to generate the verified attribution data.
This script only renders; it does not refit or alter benchmark results.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .gw import render as render_gw

MODELS = [
    ("logistic_regression", "Logistic Regression", "#8C6BB1"),
    ("xgboost", "XGBoost", "#7A7A7A"),
    ("kernel_gp", "Kernel GP", "#D98955"),
    ("kdboost", "KDBoost", "#0072B2"),
]

METRICS = [
    ("auroc", "AUROC"),
    ("accuracy", "Accuracy"),
    ("log_loss", "Log Loss"),
    ("brier", "Brier Score"),
]


ROOT = Path(__file__).resolve().parents[2]


def binary_evidence_network(ax, detail):
    """Exact reference-window contributions to one held-out latent prediction."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    example = detail["raster_example"]
    refs = example["references"]
    maximum = max(abs(r["contribution"]) for r in refs)

    def raster_node(x, y, w, h, record, label, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.008,rounding_size=0.016",
                facecolor="white",
                edgecolor="#C7CDD2",
                linewidth=0.55,
                zorder=3,
            )
        )
        ax.text(
            x + 0.018,
            y + h - 0.024,
            label,
            fontsize=6.2,
            fontweight="semibold",
            color="#333333",
            va="top",
            zorder=4,
        )
        counts = np.asarray(record["counts"])
        px = np.linspace(x + 0.018, x + w - 0.018, len(counts))
        py = y + 0.025 + 0.06 * counts / max(float(counts.max()), 1)
        ax.plot(px, py, color=color, lw=0.45, alpha=0.65, zorder=4)

    right_shift = 0.11
    target = (0.69, 0.41 + right_shift, 0.29, 0.19)
    raster_node(*target, example, f"Held Out · N{example['group']}", "#222222")
    for j, (record, y) in enumerate(zip(refs, [0.77, 0.49, 0.21])):
        value = record["contribution"]
        color = "#0072B2" if value >= 0 else "#D55E00"
        raster_node(0.025, y, 0.32, 0.16, record, f"Reference · N{record['group']}", color)
        ax.add_patch(
            FancyArrowPatch(
                (0.355, y + 0.08),
                (0.675, 0.505 + right_shift),
                connectionstyle=f"arc3,rad={[-0.12, 0, 0.12][j]}",
                arrowstyle="-|>",
                mutation_scale=6.5,
                linewidth=0.55 + 0.65 * abs(value) / maximum,
                color=color,
                alpha=0.70,
                zorder=2,
            )
        )
        label_y = [y + 0.09, y + 0.01, y + 0.015][j]
        ax.text(0.47, label_y, f"{value:+.2f}", fontsize=6.4, color=color, ha="center", zorder=5)
    other = example["other_contribution"]
    color = "#0072B2" if other >= 0 else "#D55E00"
    ax.add_patch(
        FancyBboxPatch(
            (0.685, 0.055 + right_shift),
            0.30,
            0.19,
            boxstyle="round,pad=0.008,rounding_size=0.016",
            facecolor="white",
            edgecolor="#C7CDD2",
            linewidth=0.55,
            zorder=3,
        )
    )
    ax.text(
        0.835,
        0.185 + right_shift,
        f"Other References: {other:+.2f}",
        fontsize=5.8,
        ha="center",
        color=color,
        zorder=4,
    )
    ax.add_patch(
        FancyArrowPatch(
            (0.835, 0.26 + right_shift),
            (0.835, 0.395 + right_shift),
            arrowstyle="-|>",
            mutation_scale=7,
            linewidth=0.8,
            color=color,
            zorder=2,
        )
    )
    ax.text(
        0.835,
        0.66 + right_shift,
        f"P(Class 1)\n{example['tabular_probability']:.2f} → {example['final_probability']:.2f}",
        fontsize=6.8,
        fontweight="semibold",
        ha="center",
        va="bottom",
        linespacing=1.2,
        color="#333333",
    )
    ax.text(
        0.835,
        0.10 + right_shift,
        f"Net Correction\n{example['net_correction']:+.2f} Log-Odds",
        fontsize=5.8,
        ha="center",
        va="center",
        linespacing=1.1,
        zorder=4,
    )


def classification_panel(figure, metrics, task, bounds):
    left, right, bottom, top = bounds
    grid = figure.add_gridspec(
        2, 2, left=left, right=right, bottom=bottom, top=top, wspace=0.40, hspace=0.65
    )
    for j, (key, label) in enumerate(METRICS):
        ax = figure.add_subplot(grid[j // 2, j % 2])
        selected = metrics[metrics.task == task]
        for i, (method, name, color) in enumerate(MODELS):
            values = selected.loc[selected.model == method, key].to_numpy(float)
            ax.scatter(
                values,
                np.full(len(values), i),
                s=6.5,
                color=color,
                alpha=0.30,
                edgecolors="none",
                zorder=2,
            )
            ax.errorbar(
                values.mean(),
                i,
                xerr=values.std(ddof=1),
                fmt="D",
                markersize=3.6,
                color=color,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                elinewidth=1.05,
                capsize=1.8,
                zorder=4,
            )
        ax.set_title(label, fontsize=6.8, fontweight="semibold", pad=3)
        ax.set_ylim(3.5, -0.5)
        ax.set_yticks(range(4), [m[1] for m in MODELS] if j % 2 == 0 else [])
        ax.locator_params(axis="x", nbins=3)
        ax.grid(axis="x", color="#E6E6E6", lw=0.38)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(labelsize=5.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#888888")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gw", type=Path, default=ROOT / "paper/results/gw")
    p.add_argument("--neural", type=Path, default=ROOT / "paper/results/neural")
    p.add_argument("--curves", type=Path, default=ROOT / "paper/results/gw/plot_curves.json")
    p.add_argument(
        "--top-gw", type=Path, help="Optional artwork you have permission to redistribute"
    )
    p.add_argument("--top-neural", type=Path, help="Optional salamander spike-train artwork")
    p.add_argument("--output", type=Path, default=ROOT / "paper/output/gw_neural")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    gwdetail = json.loads((a.gw / "attribution.json").read_text())
    waveform = json.loads((a.gw / "waveform_sensitivity.json").read_text())
    figure = plt.figure(figsize=(7.18, 5.2))
    common = dict(
        nrows=1, ncols=3, width_ratios=[1.04, 1.12, 1.14], left=0.09, right=0.98, wspace=0.26
    )
    top = figure.add_gridspec(**common, bottom=0.54, top=0.87)
    render_gw(
        pd.read_csv(a.gw / "split_metrics.csv"),
        pd.read_csv(a.gw / "reference_contributions.csv"),
        gwdetail,
        a.output,
        "Final spin",
        json.loads(a.curves.read_text()),
        waveform,
        fig=figure,
        outer=top,
        title_y=0.925,
        letters="cde",
    )
    neural_metrics = pd.read_csv(a.neural / "split_metrics.csv")
    classification_panel(figure, neural_metrics, "binary", (0.09, 0.50, 0.07, 0.405))
    figure.text(
        0.09, 0.46, "f  Spike Trains: Binary Classification", fontsize=8.2, fontweight="semibold"
    )
    detail = json.loads((a.neural / "attribution.json").read_text())
    network = figure.add_axes([0.555, 0.025, 0.425, 0.37])
    binary_evidence_network(network, detail)
    figure.text(0.555, 0.46, "g  Reference Neuron Evidence", fontsize=8.2, fontweight="semibold")
    supplement = plt.figure(figsize=(3.6, 3.0))
    classification_panel(supplement, neural_metrics, "multiclass", (0.23, 0.97, 0.12, 0.84))
    supplement.text(
        0.23, 0.93, "Spike Trains: Four-Way Classification", fontsize=8.2, fontweight="semibold"
    )
    supplement.savefig(
        a.output / "spike_trains_multiclass_supplement.pdf", bbox_inches="tight", pad_inches=0.025
    )
    supplement.savefig(
        a.output / "spike_trains_multiclass_supplement.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.025,
    )
    plt.close(supplement)
    # Paper-width typography: concise labels, not large-canvas text shrunk in LaTeX.
    from matplotlib.text import Text

    short = {
        "Multivariate NGBoost": "NGBoost",
        "Multivariate Random Forest": "Random Forest",
        "Multivariate XGBoost": "XGBoost",
        "Multivariate KDBoost": "KDBoost",
        "Logistic Regression": "Logistic",
        "Kernel GP": "Kernel GP",
        "c  Random-Holdout Prediction": "c  Gravitational-Wave Prediction",
        "d  Waveform Evidence: final spin": "d  Waveform Evidence",
        "e  Waveform differences": "e  Waveform Differences",
        "c  Waveform differences": "c  Waveform Differences",
        "d  Binary Classification": "d  Binary classification",
        "e  Four-Way Classification": "e  Four-way classification",
        "f  Similarity and Model Evidence": "f  Similarity / contribution",
        "Time within observed segment": "Fractional time",
        "Effective Spin, $\\chi_{\\rm eff}$": "Effective spin, $\\chi_{\\rm eff}$",
    }
    for artist in figure.findobj(Text):
        artist.set_text(short.get(artist.get_text(), artist.get_text()))
        if artist.get_text():
            artist.set_fontsize(max(artist.get_fontsize(), 5.5))
    metric_directions = {
        "RMSE": "downarrow",
        "MAE": "downarrow",
        "Joint NLPD": "downarrow",
        "Marginal CRPS": "downarrow",
        "AUROC": "uparrow",
        "Accuracy": "uparrow",
        "Log Loss": "downarrow",
        "Brier Score": "downarrow",
    }
    for ax in figure.axes:
        title = ax.get_title()
        if title in metric_directions:
            arrow = chr(92) + metric_directions[title]
            ax.set_title(
                title + r" $\mathbf{(\!" + arrow + r"\!)}$",
                fontsize=6.8,
                fontweight="semibold",
                pad=3,
            )
        tick_labels = [label.get_text() for label in ax.get_yticklabels()]
        if any(label in short for label in tick_labels):
            ax.set_yticks(ax.get_yticks(), [short.get(label, label) for label in tick_labels])
        if ax.get_xlabel().startswith("Mass Ratio"):
            legend = ax.get_legend()
            if legend is not None:
                legend.set_bbox_to_anchor((0.97, 0.77), transform=ax.transAxes)
        ax.tick_params(axis="both", labelsize=5.5)
        if ax.get_xlabel():
            ax.xaxis.label.set_fontsize(6)
        if ax.get_ylabel():
            ax.yaxis.label.set_fontsize(6)
    figure.savefig(a.output / "gw_neural_paper_figure_panels.pdf", bbox_inches=None)
    figure.savefig(a.output / "gw_neural_paper_figure_panels.png", dpi=600, bbox_inches=None)
    plt.close(figure)
    (a.output / "caption.txt").write_text(
        "a–b: supplied gravitational-wave and spike-train schematics, aligned at their lower page boundaries. "
        "c–e: "
        + "Joint GW scores and exact signed reference contributions."
        + "\nf: binary neuron-group-disjoint classification over five folds, with four-way results in the separate supplement. "
        "g: three individual reference spike windows from distinct recording neuron groups contribute to one held-out window. "
        "Arrow colour denotes signed latent log-odds contribution; width denotes absolute contribution. Other References sums all remaining windows. "
        "Neuron-group identifiers are recording labels, not anatomical labels; arrows are predictive contributions, not biological connections. "
        "The example is selected by median absolute latent correction, without using observed labels. "
        "Contributions sum to the latent correction; the displayed final probability integrates approximate posterior uncertainty. "
        "KDBoost uses the event-time kernel; baseline results are the saved benchmark fits on matching holdouts. "
        "Diamonds and whiskers show mean and fold SD, not confidence intervals. Four-way AUROC is macro OVR "
        "and Brier score is the summed multiclass score. GW method labels abbreviate multivariate/joint fits. "
        "Faint points show individual folds behind the binary mean and SD summaries.\n"
    )
    if (a.top_gw is None) != (a.top_neural is None):
        raise ValueError("Supply both --top-gw and --top-neural, or neither")
    if a.top_gw is not None:
        from .compose import compose

        compose(
            a.output / "gw_neural_paper_figure_panels.pdf",
            a.top_gw,
            a.top_neural,
            a.output / "gw_neural_paper_figure.pdf",
        )
    print(a.output.resolve())


if __name__ == "__main__":
    main()
