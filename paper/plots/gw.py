"""GW figure panels, rendered only from curated plot values."""

import numpy as np

MODELS = [
    ("ngb_joint_tabular", "Multivariate NGBoost", "#009E73"),
    ("rf_joint_tabular", "Multivariate Random Forest", "#8C6BB1"),
    ("xgb_joint_tabular", "Multivariate XGBoost", "#7A7A7A"),
    ("bounded_B_and_R", "Multivariate KDBoost", "#0072B2"),
]


def render(
    metrics,
    contributions,
    detail,
    output,
    target_label,
    archive=None,
    evidence=None,
    fig=None,
    outer=None,
    title_y=0.93,
    letters="abc",
):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.collections import LineCollection
    from matplotlib.colors import to_rgb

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
    standalone = fig is None
    if standalone:
        fig = plt.figure(figsize=(10.0, 2.55))
    if outer is None:
        outer = fig.add_gridspec(
            1,
            3,
            width_ratios=[1.45, 1, 1.0],
            left=0.115,
            right=0.985,
            bottom=0.17,
            top=0.84,
            wspace=0.32,
        )
    left = outer[0].subgridspec(2, 2, height_ratios=[2, 1], hspace=0.55, wspace=0.38)
    axes = []
    for j, (title, key) in enumerate(
        [("RMSE", "rmse"), ("MAE", "mae"), ("Joint NLPD", "nlpd"), ("Marginal CRPS", "crps")]
    ):
        ax = fig.add_subplot(left[j // 2, j % 2])
        axes.append(ax)
        displayed = (
            MODELS
            if key in {"rmse", "mae"}
            else [m for m in MODELS if m[0] in {"ngb_joint_tabular", "bounded_B_and_R"}]
        )
        for i, (method, label, color) in enumerate(displayed):
            values = metrics.loc[metrics.method == method, key].dropna().to_numpy(float)
            if not len(values):
                ax.text(
                    0.97,
                    i,
                    "—",
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    color="#777777",
                    fontsize=7,
                )
                continue
            ax.scatter(
                values,
                i + np.linspace(-0.10, 0.10, len(values)),
                s=7,
                color=color,
                alpha=0.35,
                edgecolor="none",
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
        ax.set_title(title, fontsize=6.8, fontweight="semibold", pad=3)
        ax.set_ylim(len(displayed) - 0.5, -0.5)
        ax.set_yticks(range(len(displayed)))
        ax.set_yticklabels([m[1] for m in displayed] if j % 2 == 0 else [], fontsize=5.5)
        ax.locator_params(axis="x", nbins=3)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.38)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#888888")
        ax.tick_params(axis="y", length=0, pad=1.5)
    ax = fig.add_subplot(outer[1])
    contribution = contributions.contribution.to_numpy()
    maximum = max(np.abs(contribution).max(), 1e-15)
    sizes = 95 * np.abs(contribution) / maximum
    ax.scatter(
        contributions.mass_ratio,
        contributions.effective_spin,
        s=5,
        color="#D9D9D9",
        edgecolors="none",
        zorder=1,
    )
    ax.scatter(
        contributions.mass_ratio,
        contributions.effective_spin,
        s=sizes,
        c=np.where(contribution >= 0, "#0072B2", "#D55E00"),
        alpha=0.80,
        edgecolors="white",
        linewidths=0.3,
        zorder=2,
    )
    ax.scatter(
        detail["mass_ratio"],
        detail["effective_spin"],
        marker="*",
        s=65,
        color="#222222",
        edgecolors="white",
        linewidths=0.5,
        zorder=5,
    )
    strongest = np.argsort(np.abs(contribution))[-3:][::-1]
    label_offsets = [(21, 5), (14, 14), (14, -14)]
    for j, i in enumerate(strongest):
        label = "ABC"[j]
        ax.scatter(
            contributions.iloc[i].mass_ratio,
            contributions.iloc[i].effective_spin,
            s=sizes[i] + 15,
            facecolors="none",
            edgecolors="#222222",
            linewidths=0.6,
            zorder=4,
        )
        ax.annotate(
            label,
            (contributions.iloc[i].mass_ratio, contributions.iloc[i].effective_spin),
            xytext=label_offsets[j],
            textcoords="offset points",
            fontsize=6,
            fontweight="bold",
            ha="center",
            va="center",
            bbox=dict(boxstyle="square,pad=0", facecolor="none", edgecolor="none"),
            arrowprops=dict(
                arrowstyle="-",
                color="#666666",
                lw=0.55,
                shrinkA=0.3,
                shrinkB=np.sqrt(sizes[i] + 15) / 2 + 1,
                connectionstyle="arc3,rad=0",
            ),
            zorder=6,
        )
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.minorticks_off()
    ax.set_xlabel("Mass Ratio, q (log scale)", labelpad=2)
    ax.set_ylabel(r"Effective Spin, $\chi_{\rm eff}$", labelpad=2)
    ax.set_ylim(-1.10, 1.15)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#888888")
    ax.grid(color="#ECECEC", linewidth=0.35)
    ax.set_axisbelow(True)
    ax.margins(x=0.07)
    sign_legend = ax.legend(
        handles=[
            Line2D(
                [], [], marker="o", linestyle="", color="#0072B2", label="Positive", markersize=3.5
            ),
            Line2D(
                [], [], marker="o", linestyle="", color="#D55E00", label="Negative", markersize=3.5
            ),
            Line2D(
                [], [], marker="*", linestyle="", color="#222222", label="Held out", markersize=5
            ),
        ],
        loc="upper right",
        frameon=False,
        fontsize=5.2,
        handletextpad=0.3,
        borderpad=0.2,
    )
    ax.add_artist(sign_legend)
    size_values = [25, 100]
    size_handles = [
        ax.scatter(
            [],
            [],
            s=95 * v / maximum,
            facecolor="#999999",
            edgecolor="white",
            linewidth=0.3,
            label=str(v),
        )
        for v in size_values
    ]
    ax.legend(
        handles=size_handles,
        title="",
        loc="upper right",
        bbox_to_anchor=(0.75, 1.0),
        frameon=False,
        fontsize=5.2,
        title_fontsize=5.2,
        labelspacing=0.65,
        handletextpad=0.5,
        borderpad=0.2,
    )
    _leftbox = axes[0].get_position()
    _rightbox = ax.get_position()
    fig.text(
        outer[0].get_position(fig).x0,
        title_y,
        letters[0] + "  Random-Holdout Prediction",
        fontsize=8.2,
        fontweight="semibold",
    )
    fig.text(
        outer[1].get_position(fig).x0,
        title_y,
        letters[1] + "  Waveform Evidence: " + target_label.lower(),
        fontsize=8.2,
        fontweight="semibold",
    )
    if archive is None or evidence is None:
        raise ValueError("waveform evidence required for three-panel plot")
    wavegrid = outer[2].subgridspec(4, 1, hspace=0.38)
    held = np.asarray(archive["heldout"])
    t = np.linspace(0, 1, len(held))
    rows = [("Held out", str(detail["heldout_id"]), held, None, None)]
    for record, difference in zip(evidence["records"], archive["differences"]):
        rows.append(
            (
                record["letter"],
                record["simulation_id"],
                np.asarray(difference),
                record["contribution"],
                record,
            )
        )
    normalized = [held]
    differences = [row[2] for row in rows[1:]]
    difference_limit = max(max(np.max(np.abs(d)) for d in differences) * 1.12, 0.01)
    sensitivity_max = max(max(np.abs(record["masking_changes"])) for record in evidence["records"])
    waveaxes = []
    for i, (letter, simulation, wave, value, record) in enumerate(rows):
        wa = fig.add_subplot(wavegrid[i])
        waveaxes.append(wa)
        display = normalized[0] if i == 0 else differences[i - 1]
        if i > 0:
            wa.axhline(0, color="#CCCCCC", lw=0.45, zorder=0)
        if record is None:
            wa.plot(t, display, color="#222222", lw=0.65)
        else:
            color = "#0072B2" if value >= 0 else "#D55E00"
            centers = (np.asarray(record["starts"]) + (evidence["window"] - 1) / 2) / (
                len(held) - 1
            )
            sensitivity = np.interp(
                (t[:-1] + t[1:]) / 2, centers, np.abs(record["masking_changes"])
            )
            intensity = sensitivity / max(sensitivity_max, 1e-15)
            base = np.asarray(to_rgb(color))
            colors = 1 - (1 - base[None, :]) * (0.12 + 0.88 * intensity[:, None])
            points = np.column_stack([t, display])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            wa.add_collection(LineCollection(segments, colors=colors, linewidths=1.0))
        suffix = simulation.split(":")[-1]
        label = f"{letter} · {suffix}" + (f" ({value:+.1f})" if value is not None else "")
        wa.text(0, 1.07, label, transform=wa.transAxes, fontsize=5.8, color="#333333", va="bottom")
        limit = 1.1 if i == 0 else difference_limit
        wa.set_ylim(-limit, limit)
        wa.set_yticks([])
        wa.set_xlim(0, 1)
        if i > 0:
            wa.set_yticks([-2, 0, 2], ["−2", "0", "2"])
            wa.tick_params(axis="y", length=2, pad=2, labelsize=4.8, color="#999999")
            if i == 2:
                wa.set_ylabel("Δh", fontsize=7, labelpad=7, rotation=90)
        wa.spines[["top", "right", "left"]].set_visible(False)
        wa.spines["bottom"].set_color("#CCCCCC")
        wa.spines["bottom"].set_linewidth(0.4)
        wa.tick_params(axis="x", length=2, pad=2)
        if i < 3:
            wa.set_xticks([])
        else:
            wa.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            wa.set_xlabel("Time within observed segment", fontsize=6.5, labelpad=2)
    fig.text(
        outer[2].get_position(fig).x0,
        title_y,
        letters[2] + "  Waveform differences",
        fontsize=8.2,
        fontweight="semibold",
    )
    if standalone:
        fig.savefig(output / "gw_paper_row.pdf", bbox_inches="tight", pad_inches=0.025)
        fig.savefig(output / "gw_paper_row.png", dpi=600, bbox_inches="tight", pad_inches=0.025)
        plt.close(fig)
