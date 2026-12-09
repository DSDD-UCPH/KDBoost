"""Macrocycle performance, representation weights and reference evidence figure.

Structure images: --image-1 /path.png --image-2 /path.png --image-3 /path.png.
These must depict the reference IDs exported in reference_molecules.csv.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Circle
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation, Bbox
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
REP = ["morgan_ecfp4", "maccs", "atom_pair", "topological_torsion", "rdkit_path", "chemberta"]
LABEL = ["ECFP4", "MACCS", "Atom pair", "Topological torsion", "RDKit path", "ChemBERTa"]
COL = ["#0072B2"] * 6
MODELS = [
    ("RandomForest", "Random Forest", "#8C6BB1"),
    ("XGBoost", "XGBoost", "#7A7A7A"),
    ("GP_morgan_ecfp4", "GP", "#D55E00"),
    ("NGBoost", "NGBoost", "#009E73"),
    ("KDBoost", "KDBoost", "#0072B2"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "paper/results/macrocycle")
    p.add_argument("--output", type=Path, default=ROOT / "paper/output/macrocycle")
    for j, letter in enumerate("ABC"):
        p.add_argument(
            "--image-" + str(j + 1), "--image-" + letter, dest="image_" + letter, type=Path
        )
    p.add_argument("--panel-c-only", action="store_true", help="Export standalone poster panel")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.4,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 6.4,
            "ytick.labelsize": 6.4,
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    metrics = pd.read_csv(args.results / "split_metrics.csv")
    weights = pd.read_csv(args.results / "representation_weights.csv")[REP]
    fig = plt.figure(figsize=(7.18, 5.15))
    grid = fig.add_gridspec(
        2, 2, left=0.13, right=0.54, bottom=0.60, top=0.92, wspace=0.36, hspace=0.65
    )
    for j, (title, key) in enumerate(
        [("RMSE", "rmse"), ("MAE", "mae"), ("CRPS", "crps"), ("NLPD", "marginal_nll")]
    ):
        ax = fig.add_subplot(grid[j // 2, j % 2])
        displayed = (
            MODELS
            if key in {"rmse", "mae"}
            else [m for m in MODELS if m[0] not in {"RandomForest", "XGBoost"}]
        )
        for i, (model, label, color) in enumerate(displayed):
            v = (
                metrics.loc[(metrics.model == model) & (metrics.source == "all"), key]
                .dropna()
                .to_numpy()
            )
            if len(v) != 5:
                raise ValueError(f"Expected five folds for {model}")
            ax.scatter(
                v,
                i + np.linspace(-0.10, 0.10, len(v)),
                s=6.5,
                color=color,
                alpha=0.30,
                edgecolor="none",
                zorder=3,
            )
            ax.errorbar(
                v.mean(),
                i,
                xerr=v.std(ddof=1),
                fmt="D",
                ms=3.6,
                color=color,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                capsize=1.8,
                lw=1.05,
                zorder=4,
            )
        ax.set_title(
            title + r" $\mathbf{(\!\downarrow\!)}$", pad=2.5, fontsize=6.8, fontweight="semibold"
        )
        ax.set_ylim(len(displayed) - 0.5, -0.5)
        ax.set_yticks(range(len(displayed)))
        ax.set_yticklabels([m[1] for m in displayed] if j % 2 == 0 else [], fontsize=6.4)
        ax.tick_params(axis="y", length=0, pad=2)
        ax.tick_params(axis="x", labelsize=6.4)
        ax.locator_params(axis="x", nbins=3)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.38)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#888888")

    def panel_heading(letter, title, left, right, y):
        fig.text(left, y, letter, weight="bold", fontsize=10.5, va="bottom")
        fig.text(
            (left + right) / 2, y, title, weight="semibold", fontsize=8.2, ha="center", va="bottom"
        )

    panel_heading("a", "Predictive Performance", 0.035, 0.54, 0.96)
    ax = fig.add_axes([0.65, 0.65, 0.33, 0.27])
    order = np.argsort(-weights.mean().to_numpy())
    colors = {
        "rdkit_path": "#73ADD0",
        "chemberta": "#DFA17B",
        "maccs": "#AA91C5",
        "atom_pair": "#83B9A5",
        "topological_torsion": "#A5AFBD",
        "morgan_ecfp4": "#D4D9DE",
    }
    values = np.vstack([weights.to_numpy(), weights.mean().to_numpy()]) * 100
    positions = np.r_[np.arange(len(weights)), len(weights) + 0.55]
    left = np.zeros(len(values))
    handles = []
    for index in order:
        name = REP[index]
        v = values[:, index]
        color = colors[name]
        bars = ax.barh(
            positions, v, left=left, height=0.64, color=color, edgecolor="white", linewidth=0.5
        )
        handles.append(bars[0])
        for row, value in enumerate(v):
            if value >= 8:
                ax.text(
                    left[row] + value / 2,
                    positions[row],
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="#35424B",
                )
        left += v
    assert np.allclose(left, 100)
    ax.set_yticks(positions, [f"Fold {i + 1}" for i in range(len(weights))] + ["Mean"])
    ax.set_ylim(positions[-1] + 0.6, -0.65)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Similarity mixture weight (%)", labelpad=3)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=6.4)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.legend(
        handles,
        [LABEL[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=3,
        frameon=False,
        fontsize=5.6,
        handlelength=0.9,
        columnspacing=0.8,
        handletextpad=0.4,
        labelspacing=0.55,
    )
    panel_heading("b", "Representation Weights", 0.59, 0.98, 0.96)
    metadata = json.loads((args.results / "figure_metadata.json").read_text())
    query = pd.Series(metadata["query"])
    xy = pd.read_csv(args.results / "map_coordinates.csv").to_numpy()
    reference_records = pd.read_csv(args.results / "reference_molecules.csv")
    selected = metadata["selected_reference_rows"]
    terms = np.zeros(len(xy) - 1)
    similarity = np.zeros(len(xy) - 1)
    ids = [""] * (len(xy) - 1)
    for index, record in zip(selected, reference_records.to_dict("records")):
        terms[index] = record["contribution"]
        similarity[index] = record["fitted_cross_covariance"]
        ids[index] = record["sample_id"]
    changes = pd.read_csv(args.results / "representation_corrections.csv")["correction"].to_numpy()
    axmap = fig.add_axes([0.085, 0.10, 0.29, 0.34])
    axmap.scatter(xy[:-1, 0], xy[:-1, 1], s=11, c="#C9CDD1", alpha=0.65, edgecolors="none")
    query_transform = axmap.transData + ScaledTranslation(-4 / 72, 4 / 72, fig.dpi_scale_trans)
    axmap.scatter(
        *xy[-1], s=11, c="#222222", edgecolors="none", transform=query_transform, zorder=10
    )
    axmap.annotate(
        "Query",
        xy[-1],
        xycoords=query_transform,
        xytext=(-16, 27),
        textcoords="offset points",
        fontsize=7.4,
        color="#222222",
        arrowprops=dict(arrowstyle="-", color="#222222", lw=0.6, shrinkB=4),
        zorder=11,
    )
    axmap.set_xlabel("Molecular weight (Da)")
    axmap.set_ylabel(r"Polar surface area ($\mathrm{\AA}^2$)")
    axmap.spines[["top", "right"]].set_visible(False)
    axmap.tick_params(labelsize=6.4)
    axmap.margins(0.18)
    axmap.locator_params(axis="both", nbins=4)
    axmap.spines[["bottom", "left"]].set_color("#888888")
    axmap.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#0072B2",
                label=(
                    "Raises permeability prediction" if args.panel_c_only else "Raises prediction"
                ),
                ms=4,
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="#D55E00",
                label=(
                    "Lowers permeability prediction" if args.panel_c_only else "Lowers prediction"
                ),
                ms=4,
            ),
        ],
        loc="upper left",
        frameon=False,
        fontsize=6.4,
        handletextpad=0.4,
        borderaxespad=0.2,
    )
    refs = []
    structure_axes = []
    for j, index in enumerate(selected):
        letter = "ABC"[j]
        identifier = str(j + 1)
        color = "#0072B2" if terms[index] > 0 else "#D55E00"
        dx, dy = [(-4, -4), (4, -4), (4, 4)][j]
        point_transform = axmap.transData + ScaledTranslation(dx / 72, dy / 72, fig.dpi_scale_trans)
        axmap.scatter(
            *xy[index], s=11, c=color, edgecolors="none", transform=point_transform, zorder=10
        )
        if not args.panel_c_only:
            axmap.annotate(
                identifier,
                xy[index],
                xycoords=point_transform,
                xytext=[(-20, -20), (25, -15), (20, 22)][j],
                textcoords="offset points",
                color=color,
                fontsize=8,
                weight="bold",
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkB=4),
                zorder=11,
            )
        bx, by = [(0.405, 0.30), (0.52, 0.30), (0.465, 0.11)][j]
        box = fig.add_axes([bx, by, 0.105, 0.105 * 7.18 / 5.15])
        structure_axes.append(box)
        box.set_xticks([])
        box.set_yticks([])
        box.spines[:].set_visible(False)
        path = getattr(args, "image_" + letter)
        if path is None:
            saved = (
                args.output / "macrocycle_structures" / "images" / f"{identifier}_{ids[index]}.png"
            )
            if saved.exists():
                path = saved
        if path:
            image = plt.imread(path)
            box.imshow(image, aspect="equal", interpolation="none")
            # Tighten the plotting viewport, leaving the original image file unchanged.
            rgb = image[:, :, :3]
            visible = np.any(rgb < (0.97 if rgb.max() <= 1 else 247), axis=2)
            if image.shape[2] == 4:
                visible &= image[:, :, 3] > (0.05 if image.max() <= 1 else 12)
            yy, xx = np.where(visible)
            if len(xx):
                padding = 0.05 * max(np.ptp(xx), np.ptp(yy))
                box.set_xlim(xx.min() - padding, xx.max() + padding)
                box.set_ylim(yy.max() + padding, yy.min() - padding)
        else:
            box.add_patch(
                Circle(
                    (0.5, 0.5),
                    0.43,
                    transform=box.transAxes,
                    facecolor="#FAFBFC",
                    edgecolor="#DFE3E6",
                    lw=0.7,
                )
            )
            box.text(
                0.5,
                0.5,
                "3D structure\nimage",
                ha="center",
                va="center",
                color="#999999",
                fontsize=7,
            )
        box.set_title(
            identifier, fontsize=8, fontweight="semibold", pad=3, loc="center", color=color
        )
        endpoint = (0.18, 0.18) if j == 1 else (0.06, 0.5)
        fig.add_artist(
            ConnectionPatch(
                xyA=xy[index],
                coordsA=point_transform,
                xyB=endpoint,
                coordsB=box.transAxes,
                arrowstyle="->",
                color=color,
                lw=0.9 if args.panel_c_only else 0.7,
                shrinkA=4 if args.panel_c_only else 8,
                shrinkB=4,
                alpha=1.0 if args.panel_c_only else 0.7,
                mutation_scale=11 if args.panel_c_only else 10,
                zorder=1,
            )
        )
        refs.append(
            dict(
                label=identifier,
                image_argument="--image-" + identifier,
                sample_id=ids[index],
                contribution=float(terms[index]),
                fitted_cross_covariance=float(similarity[index]),
            )
        )
    panel_heading("c", "Reference Macrocycles", 0.035, 0.635, 0.49)
    ax = fig.add_axes([0.79, 0.10, 0.19, 0.34])
    running = float(query.covariate_mean)
    endpoints = np.r_[
        query.covariate_mean, query.covariate_mean + np.cumsum(changes), query.observed
    ]
    span = max(np.ptp(endpoints), 0.1)
    ax.scatter(running, 0, c="#444444", s=30, zorder=5)
    for j, change in enumerate(changes):
        ax.plot([running, running], [j + 0.13, j + 0.87], color="#BFC5CA", lw=0.65, zorder=2)
        color = "#0072B2" if change >= 0 else "#D55E00"
        if abs(change) > 1e-4:
            ax.annotate(
                "",
                xy=(running + change, j + 1),
                xytext=(running, j + 1),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=color,
                    lw=1.5,
                    mutation_scale=min(9, max(2, 150 * abs(change) / span)),
                    shrinkA=0,
                    shrinkB=0,
                ),
                zorder=4,
            )
        else:
            ax.plot(running, j + 1, marker="|", ms=5, color="#AAB1B7", mew=0.8, zorder=4)
        running += change
    ax.scatter(running, 7, c="#0072B2", s=40, zorder=5)
    ax.scatter(query.observed, 7, marker="|", s=160, c="#222222", zorder=6)
    ax.annotate(
        "Observed",
        (query.observed, 7),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color="#444444",
    )
    endpoints = np.r_[
        query.covariate_mean, query.covariate_mean + np.cumsum(changes), query.observed
    ]
    span = max(np.ptp(endpoints), 0.1)
    ax.set_xlim(endpoints.min() - 0.12 * span, endpoints.max() + 0.12 * span)
    ax.set_yticks(range(8), ["Covariates"] + LABEL + ["Final / observed"], fontsize=6.4)
    ax.set_ylim(7.6, -0.6)
    ax.set_xlabel("Log permeability")
    ax.locator_params(axis="x", nbins=3)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=6.4)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.38, zorder=0)
    panel_heading("d", "Prediction Correction", 0.65, 0.98, 0.49)
    if args.panel_c_only:
        for other in list(fig.axes):
            if other not in [axmap, *structure_axes]:
                other.remove()
        for text in list(fig.texts):
            text.remove()
        bounds = Bbox.from_extents(0.015, 0.025, 0.635, 0.49).transformed(
            fig.transFigure - fig.dpi_scale_trans
        )
        fig.savefig(args.output / "macrocycle_panel_c.pdf", bbox_inches=bounds)
        fig.savefig(args.output / "macrocycle_panel_c.png", bbox_inches=bounds, dpi=1200)
        print("Saved standalone panel to", args.output)
        return
    fig.savefig(args.output / "macrocycle_paper_figure.pdf", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(
        args.output / "macrocycle_paper_figure.png", dpi=600, bbox_inches="tight", pad_inches=0.025
    )
    pd.DataFrame(refs).to_csv(args.output / "reference_molecules.csv", index=False)
    pd.DataFrame({"representation": LABEL, "correction": changes}).to_csv(
        args.output / "representation_corrections.csv", index=False
    )
    weights.to_csv(args.output / "representation_weights.csv", index=False)
    (args.output / "figure_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Saved to", args.output, "query", query.sample_id)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
