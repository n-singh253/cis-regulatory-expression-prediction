"""Static scientific recovery figures using training cells and saved audit metadata."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cisreg.analysis.phase1_plots import save_figure


def audit_plot(audit, path):
    fig, ax = plt.subplots(figsize=(12, 5))
    stages = [
        "available",
        "candidate_lineage",
        "training_split",
        "joint_graph_available",
        "branch_filter",
        "root_component",
        "final_trajectory",
    ]
    for population, group in audit[audit.partition.eq("train")].groupby("population"):
        indexed = group.set_index("stage")
        ax.plot(
            range(len(stages)),
            [indexed.loc[s, "n_cells"] for s in stages],
            marker="o",
            label=population,
        )
    ax.set_xticks(range(len(stages)), stages, rotation=30, ha="right")
    ax.set(
        ylabel="Cells",
        title="Original cell selection: splitting and explicit RNA branch restriction",
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, path)


def marker_plot(evidence, path):
    available = evidence[evidence.measured].copy()
    populations = list(available.population.unique())
    genes = list(available.gene.unique())
    fig, ax = plt.subplots(figsize=(16, 5))
    for row, population in enumerate(populations):
        values = available[available.population.eq(population)].set_index("gene").loc[genes]
        points = ax.scatter(
            np.arange(len(genes)),
            np.repeat(row, len(genes)),
            s=values.detection_rate.to_numpy() * 190 + 2,
            c=values.mean_log_expression,
            cmap="viridis",
            vmin=0,
            vmax=available.mean_log_expression.max(),
        )
    ax.set_xticks(range(len(genes)), genes, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(populations)), populations)
    ax.set_title("Training population markers: dot size = detection; color = mean log-expression")
    fig.colorbar(points, ax=ax, label="Mean full-library log-normalized RNA")
    fig.tight_layout()
    save_figure(fig, path)


def paga_plot(tables, path):
    fig, axes = plt.subplots(1, len(tables), figsize=(5 * len(tables), 5), squeeze=False)
    for ax, (k, table) in zip(axes.flat, tables.items(), strict=True):
        image = ax.imshow(table.to_numpy(), vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(table)), table.columns, rotation=70, ha="right", fontsize=7)
        ax.set_yticks(range(len(table)), table.index, fontsize=7)
        ax.set_title(f"Training PAGA k={k}")
        fig.colorbar(image, ax=ax, shrink=0.6)
    fig.suptitle("Annotated-population connectivity, not chronological direction")
    fig.tight_layout()
    save_figure(fig, path)


def candidate_plot(
    name, obs, root, endpoint, scores, coords, time, comparisons, markers, terminal_genes, path
):
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for population in sorted(obs.cell_type.unique()):
        mask = obs.cell_type.eq(population).to_numpy()
        axes[0, 0].scatter(coords[mask, 1], coords[mask, 2], s=3, label=population)
    axes[0, 0].scatter(coords[root["row"], 1], coords[root["row"], 2], marker="*", s=140, c="red")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set(
        xlabel="Diffusion component 1",
        ylabel="Diffusion component 2",
        title="Training populations and candidate root",
    )
    points = axes[0, 1].scatter(scores[:, 0], scores[:, 1], c=time, s=3, cmap="viridis")
    fig.colorbar(points, ax=axes[0, 1], label="Training DPT")
    axes[0, 1].set(
        xlabel="Training PCA 1", ylabel="Training PCA 2", title="DPT; unassigned cells remain NaN"
    )
    for population in sorted(obs.cell_type.unique()):
        mask = obs.cell_type.eq(population).to_numpy() & np.isfinite(time)
        axes[0, 2].hist(time[mask], bins=25, alpha=0.5, label=population)
    axes[0, 2].legend(fontsize=7)
    axes[0, 2].set(xlabel="Training DPT", ylabel="Cells", title=f"Endpoint: {endpoint}")
    valid = np.flatnonzero(np.isfinite(time))
    chunks = (
        np.array_split(valid[np.argsort(time[valid])], min(20, len(valid))) if len(valid) else []
    )
    for gene in terminal_genes:
        if gene in markers and chunks:
            axes[1, 0].plot(
                [time[c].mean() for c in chunks],
                [markers[gene].iloc[c].mean() for c in chunks],
                label=gene,
            )
    axes[1, 0].set(xlabel="Training DPT", ylabel="Mean expression", title="Endpoint-marker trends")
    axes[1, 0].legend(fontsize=7)
    for gene in ["Dlx3", "Shh", "Lef1", "Mki67", "Top2a"]:
        if gene in markers and chunks:
            axes[1, 1].plot(
                [time[c].mean() for c in chunks],
                [markers[gene].iloc[c].mean() for c in chunks],
                label=gene,
            )
    axes[1, 1].set(
        xlabel="Training DPT",
        ylabel="Mean expression",
        title="Progenitor/lineage/cycling diagnostics",
    )
    axes[1, 1].legend(fontsize=7)
    selected = comparisons[~comparisons.is_primary]
    labels = [f"k{r.neighbors} {r.root_kind}" for r in selected.itertuples()]
    axes[1, 2].bar(np.arange(len(selected)), selected.spearman.fillna(0))
    axes[1, 2].set_xticks(range(len(selected)), labels, rotation=70, ha="right", fontsize=7)
    axes[1, 2].axhline(0.8, color="orange", linestyle="--")
    axes[1, 2].axhline(0.6, color="red", linestyle=":")
    axes[1, 2].set(
        ylabel="Spearman with primary DPT", ylim=(-1, 1), title="All alternate roots and k values"
    )
    fig.suptitle(name + " — candidate training trajectory; not observed future fate")
    fig.tight_layout()
    save_figure(fig, path)


def comparison_plot(summary, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, metric, threshold in zip(
        axes,
        ["endpoint_separation", "median_stability", "minimum_stability"],
        [0.15, 0.8, 0.6],
        strict=True,
    ):
        ax.barh(
            summary.experiment,
            summary[metric].fillna(0),
            color=["seagreen" if p else "steelblue" for p in summary.passed],
        )
        ax.axvline(threshold, color="red", linestyle="--", label=f"Required >= {threshold}")
        ax.set(title=metric, xlabel="Observed metric")
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, path)
