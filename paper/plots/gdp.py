"""Render the standalone two-row GDP benchmark figure.

The upper row shows split-level RMSE, MAE, NLPD and CRPS using compact
mean-plus-SD dot plots.  The lower row retains the absolute KDBoost NUTS-2
maps.  This is plotting-only and does not refit any model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import load_nuts2_geometry


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "paper/results/gdp"
DEFAULT_OUTPUT = ROOT / "paper/output/gdp"

MODEL_ORDER = ("KDBoost", "NGBoost", "GPBoost", "GP", "XGBoost", "TabICL(v2)")
DISTRIBUTIONAL_MODEL_ORDER = ("KDBoost", "NGBoost", "GPBoost", "GP")
COLORS = {
    "KDBoost": "#0072B2",
    "NGBoost": "#009E73",
    "GPBoost": "#8C6BB1",
    "GP": "#D55E00",
    "XGBoost": "#7A7A7A",
    "TabICL(v2)": "#CC79A7",
}
METRICS = (("RMSE", "rmse"), ("MAE", "mae"), ("NLPD", "nlpd"), ("CRPS", "crps"))
REGIMES = (
    ("Random Holdout", "random"),
    ("Spatial-Block Holdout", "spatial_block"),
    ("Country Holdout", "country"),
)


def metric_limits(data: pd.DataFrame) -> dict[str, tuple[float, float]]:
    limits = {}
    for _, metric in METRICS:
        selected = data
        if metric in {"nlpd", "crps"}:
            selected = data.loc[data["model"].isin(DISTRIBUTIONAL_MODEL_ORDER)]
        values = selected[metric].dropna().to_numpy(float)
        lo, hi = float(values.min()), float(values.max())
        pad = 0.08 * max(hi - lo, 1e-9)
        limits[metric] = (lo - pad, hi + pad)
    return limits


def render(split_metrics, region_metrics, region_catalog, boundaries, output):
    import geopandas as gpd
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from pyproj import Transformer
    from shapely.geometry import LineString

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
    fig = plt.figure(figsize=(7.18, 6.25))
    outer = fig.add_gridspec(
        3,
        1,
        height_ratios=(1.0, 0.16, 1.08),
        left=0.07,
        right=0.99,
        bottom=0.055,
        top=0.915,
        hspace=0.20,
    )
    summary_grid = outer[0].subgridspec(1, 3, wspace=0.18)
    legend_ax = fig.add_subplot(outer[1])
    legend_ax.set_axis_off()
    map_grid = outer[2].subgridspec(1, 3, wspace=0.10)
    hosts = [fig.add_subplot(summary_grid[0, j]) for j in range(3)]
    map_axes = [fig.add_subplot(map_grid[0, j]) for j in range(3)]

    limits = metric_limits(split_metrics)
    summary_axes = []
    for host, (regime_title, regime) in zip(hosts, REGIMES):
        subgrid = host.get_subplotspec().subgridspec(2, 2, hspace=0.62, wspace=0.38)
        host.remove()
        axes = []
        subset = split_metrics.loc[split_metrics["split_type"] == regime]
        for index, (title, metric) in enumerate(METRICS):
            ax = fig.add_subplot(subgrid[index // 2, index % 2])
            axes.append(ax)
            displayed_models = (
                MODEL_ORDER if metric in {"rmse", "mae"} else DISTRIBUTIONAL_MODEL_ORDER
            )
            for y_position, model in enumerate(displayed_models):
                values = subset.loc[subset["model"] == model, metric].dropna().to_numpy(float)
                if not len(values):
                    continue
                color = COLORS[model]
                # Individual folds remain visible behind the mean and SD.
                ax.scatter(
                    values,
                    np.full(len(values), y_position),
                    s=6.5,
                    color=color,
                    alpha=0.30,
                    edgecolor="none",
                    rasterized=True,
                    zorder=2,
                )
                mean = float(values.mean())
                sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
                ax.errorbar(
                    mean,
                    y_position,
                    xerr=sd,
                    fmt="D",
                    markersize=3.6,
                    color=color,
                    markeredgecolor="#222222",
                    markeredgewidth=0.35,
                    elinewidth=1.05,
                    capsize=1.8,
                    zorder=4,
                )
            metric_title = title + r" $\mathbf{(\!\downarrow\!)}$"
            ax.set_title(metric_title, fontsize=6.8, fontweight="semibold", pad=2.5)
            ax.set_xlim(*limits[metric])
            ax.set_ylim(-0.5, len(displayed_models) - 0.5)
            ax.set_yticks(range(len(displayed_models)))
            if index % 2 == 0:
                ax.set_yticklabels(displayed_models, fontsize=5.5)
            else:
                ax.set_yticklabels([])
            ax.locator_params(axis="x", nbins=3)
            ax.grid(axis="x", color="#E6E6E6", linewidth=0.38)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#888888")
            ax.tick_params(axis="y", length=0, pad=1.5)
        summary_axes.append(axes)
        boxes = [axis.get_position() for axis in axes]
        fig.text(
            (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2,
            max(b.y1 for b in boxes) + 0.026,
            regime_title,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="semibold",
        )

    legend_ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="D",
                linestyle="None",
                markersize=4,
                markerfacecolor=COLORS[m],
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                label=m,
            )
            for m in MODEL_ORDER
        ],
        loc="center",
        ncol=6,
        frameon=False,
        fontsize=6.4,
        columnspacing=1.0,
        handletextpad=0.3,
    )

    study_ids = set(region_catalog["FID"].astype(str).str.upper())
    nuts = load_nuts2_geometry(boundaries, study_ids).to_crs("EPSG:3035")
    country_outline = nuts[["country", "geometry"]].dissolve(by="country")
    values_by_region = region_metrics.set_index("FID")
    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)

    lines = []
    for lon in (-10, 0, 10, 20, 30):
        lines.append(LineString([(lon, lat) for lat in np.linspace(31, 73, 180)]))
    for lat in (35, 45, 55, 65):
        lines.append(LineString([(lon, lat) for lon in np.linspace(-14, 38, 220)]))
    graticules = gpd.GeoDataFrame({"geometry": lines}, crs="EPSG:4326").to_crs("EPSG:3035")
    perimeter = []
    for lon in np.linspace(-13, 37, 180):
        perimeter.extend([(lon, 31), (lon, 72.5)])
    for lat in np.linspace(31, 72.5, 160):
        perimeter.extend([(-13, lat), (37, lat)])
    px, py = transformer.transform([p[0] for p in perimeter], [p[1] for p in perimeter])
    xmid, ymid = (min(px) + max(px)) / 2, (min(py) + max(py)) / 2
    xhalf, yhalf = 0.44 * (max(px) - min(px)), 0.44 * (max(py) - min(py))
    xlim, ylim = (xmid - xhalf, xmid + xhalf), (ymid - yhalf, ymid + yhalf)

    cmap = LinearSegmentedColormap.from_list(
        "KDBoostBlue", ["#004B73", "#0072B2", "#73B6D8", "#EDF6FA"]
    )
    for ax, (title, column) in zip(
        map_axes, (("NLPD", "nlpd"), ("CRPS", "crps"), ("RMSE", "rmse"))
    ):
        plot = nuts.copy()
        plot["value"] = plot["NUTS_ID"].map(values_by_region[column])
        values = plot["value"].dropna().to_numpy(float)
        norm = plt.Normalize(float(values.min()), float(values.max()))
        ax.set_facecolor("#F8FAFB")
        graticules.plot(ax=ax, color="#AEBBC2", linewidth=0.35, alpha=0.30, zorder=0)
        plot.plot(ax=ax, color="#EEF1F2", edgecolor="#D5DDE1", linewidth=0.16, zorder=1)
        plot.loc[plot["value"].notna()].plot(
            ax=ax,
            column="value",
            cmap=cmap,
            norm=norm,
            edgecolor="#D3DCE0",
            linewidth=0.18,
            zorder=2,
        )
        country_outline.boundary.plot(ax=ax, color="#707C83", linewidth=0.40, zorder=3)
        ax.set(xlim=xlim, ylim=ylim)
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(title, fontweight="semibold", pad=4)
        box = ax.get_position()
        cax = fig.add_axes(
            [box.x0 + 0.17 * box.width, box.y0 - 0.022, 0.66 * box.width, 0.034 * box.height]
        )
        colorbar = fig.colorbar(
            ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal"
        )
        colorbar.outline.set_linewidth(0.3)
        colorbar.ax.tick_params(labelsize=5.6, width=0.3, length=1.5, pad=1)
        colorbar.set_label(title, fontsize=5.8, labelpad=1.3)

    fig.canvas.draw()
    for axes, letters in ((summary_axes, "abc"), ([map_axes], "def")):
        groups = axes if axes is summary_axes else [[ax] for ax in map_axes]
        for group, letter in zip(groups, letters):
            boxes = [ax.get_position() for ax in group]
            fig.text(
                min(b.x0 for b in boxes) - 0.024,
                max(b.y1 for b in boxes) + 0.012,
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
    parser.add_argument(
        "--nuts2-boundaries",
        type=Path,
        required=True,
        help="Locally obtained official NUTS-2 geometry",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "gdp_performance_and_maps")
    args = parser.parse_args()
    render(
        pd.read_csv(args.source / "split_metrics.csv"),
        pd.read_csv(args.source / "region_metrics.csv"),
        pd.read_csv(args.source / "region_catalog.csv"),
        args.nuts2_boundaries,
        args.output,
    )


if __name__ == "__main__":
    main()
