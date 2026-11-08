"""Diagnostic figures for training trajectories and non-test target distributions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cisreg.analysis.phase1_plots import save_figure


def trajectory_figures(scores, coords, time, obs, root, markers, connectivity, stability, paths):
    """All geometry and marker panels here use training cells only."""
    labels = obs.cell_type.astype(str).to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for label in sorted(set(labels)):
        mask = labels == label
        axes[0].scatter(coords[mask, 1], coords[mask, 2], s=4, label=label)
    axes[0].legend(fontsize=7)
    point = axes[1].scatter(coords[:, 1], coords[:, 2], c=time, s=4, cmap="viridis")
    fig.colorbar(point, ax=axes[1], label="Training DPT (not chronological time)")
    axes[2].scatter(scores[:, 0], scores[:, 1], s=3, color="lightgrey")
    r = root["row"]
    axes[2].scatter(
        scores[r, 0], scores[r, 1], marker="*", c="crimson", s=180, label=root["population"]
    )
    axes[2].legend()
    for ax in axes[:2]:
        ax.set(xlabel="Diffusion component 1", ylabel="Diffusion component 2")
    axes[0].set_title("Primary-branch training annotations")
    axes[1].set_title("Training DPT; disconnected cells unassigned")
    axes[2].set(
        xlabel="Training PCA 1", ylabel="Training PCA 2", title="Candidate root (not validated)"
    )
    fig.tight_layout()
    save_figure(fig, paths["trajectory"] / "mouse_skin_pseudotime.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    table = connectivity.pivot(index="source", columns="target", values="outgoing_fraction")
    im = axes[0].imshow(table.to_numpy(), cmap="viridis", vmin=0, vmax=1)
    axes[0].set_xticks(range(len(table)), table.columns, rotation=65, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(table)), table.index, fontsize=8)
    axes[0].set_title("Training Gaussian graph: weighted transition fractions")
    fig.colorbar(im, ax=axes[0])
    counts = obs.cell_type.value_counts()
    axes[1].barh(counts.index, counts.values)
    axes[1].set(title="Eligible primary training cells", xlabel="Cells")
    fig.tight_layout()
    save_figure(fig, paths["trajectory"] / "mouse_skin_branch_connectivity.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in sorted(set(labels)):
        valid = (labels == label) & np.isfinite(time)
        axes[0].hist(time[valid], bins=30, alpha=0.45, label=label)
    axes[0].legend(fontsize=7)
    axes[0].set(
        xlabel="Training DPT", ylabel="Cells", title="Pseudotime distributions by population"
    )
    axes[1].scatter(obs.early_score, obs.terminal_score, s=3, alpha=0.5)
    axes[1].scatter(
        obs.early_score.iloc[r], obs.terminal_score.iloc[r], marker="*", s=180, c="crimson"
    )
    axes[1].set(
        xlabel="Standardized Dlx3/Shh score",
        ylabel="Standardized terminal-marker score",
        title="Root marker evidence",
    )
    fig.tight_layout()
    save_figure(fig, paths["trajectory"] / "mouse_skin_root_diagnostics.png")
    marker_rows = (len(markers.columns) + 3) // 4
    fig, axes = plt.subplots(marker_rows, 4, figsize=(18, marker_rows * 3.5), squeeze=False)
    order = np.flatnonzero(np.isfinite(time))
    order = order[np.argsort(time[order])]
    chunks = np.array_split(order, min(20, len(order)))
    for ax, gene in zip(axes.flat, markers.columns, strict=False):
        ax.plot([time[c].mean() for c in chunks], [markers[gene].iloc[c].mean() for c in chunks])
        ax.set(title=gene, xlabel="Training DPT", ylabel="Mean log-normalized expression")
    for ax in list(axes.flat)[len(markers.columns) :]:
        ax.set_visible(False)
    fig.suptitle("Training marker consistency, not independent chronological validation")
    fig.tight_layout()
    save_figure(fig, paths["trajectory"] / "mouse_skin_marker_trends.png")
    fig, ax = plt.subplots(figsize=(12, 5))
    labels = stability.apply(
        lambda row: f"k={row['neighbors']} {row['root_population']} {row['root_kind']}", axis=1
    )
    ax.bar(np.arange(len(stability)), stability.spearman.fillna(0))
    ax.set_xticks(range(len(stability)), labels, rotation=75, ha="right", fontsize=7)
    ax.axhline(0.8, color="orange", linestyle="--", label="Median stability requirement")
    ax.axhline(0.6, color="red", linestyle=":", label="Minimum stability requirement")
    ax.set(ylabel="Spearman correlation with primary training DPT", ylim=(-1, 1.05))
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, paths["trajectory"] / "mouse_skin_pseudotime_stability.png")


def target_figures(targets, paths):
    table = targets[
        targets.partition.ne("test") & targets.supported & np.isclose(targets.horizon, 0.1)
    ]
    genes = sorted(table.gene_id.unique())
    for column, name in [
        ("current_expression", "selected_gene_trends"),
        ("future_expression", "downstream_expression_targets"),
        ("delta_expression", "expression_change_targets"),
    ]:
        fig, axes = plt.subplots(2, 4, figsize=(18, 8), squeeze=False)
        for ax, gene in zip(axes.flat, genes, strict=False):
            rows = table[(table.gene_id == gene) & table.partition.eq("train")]
            ax.scatter(rows.pseudotime, rows[column], s=2, alpha=0.25)
            ax.set(title=gene, xlabel="Training DPT", ylabel=column)
        for ax in list(axes.flat)[len(genes) :]:
            ax.set_visible(False)
        fig.tight_layout()
        save_figure(fig, paths["targets"] / f"{name}.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    summary = targets.groupby(["partition", "horizon"]).supported.mean().unstack(0)
    summary.plot.bar(ax=axes[0], ylim=(0, 1))
    axes[0].set(
        title="Technical support only; no test outcome distributions", ylabel="Supported fraction"
    )
    for gene, rows in table.groupby("gene_id"):
        axes[1].scatter(rows.current_expression, rows.delta_expression, s=1, alpha=0.15, label=gene)
    axes[1].legend(fontsize=6)
    axes[1].set(
        xlabel="Current expression",
        ylabel="Inferred expression change",
        title="Current expression is subtracted in the target",
    )
    fig.tight_layout()
    save_figure(fig, paths["targets"] / "target_support.png")
    fig, ax = plt.subplots(figsize=(10, 5))
    for gene, rows in table[table.partition.eq("validation")].groupby("gene_id"):
        rows = rows.sort_values("pseudotime")
        ax.plot(rows.pseudotime, rows.future_expression, linewidth=1, label=gene)
    ax.set(
        xlabel="Frozen projected validation pseudotime",
        ylabel="Inferred downstream expression",
        title="Frozen curves make future labels functions of RNA-derived pseudotime",
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, paths["targets"] / "pseudotime_circularity.png")
