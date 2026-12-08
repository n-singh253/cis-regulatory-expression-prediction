"""Render Workstream 7 trajectory and descriptive training RNA diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cisreg.data.phase4_inputs import POPULATIONS, PairedMeasurements
from cisreg.features.phase4_rna import measured_outcomes
from cisreg.phase12 import OUT

COLORS = ["#245c86", "#b54a31"]
METHODS = {
    "historical": ("Historical RNA", "#4b5563"),
    "matched_rna": ("Matched RNA", COLORS[0]),
    "joint": ("Joint RNA + ATAC", COLORS[1]),
}


def save(fig, name):
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(directory / f"{name}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(table):
    sensitivity = pd.read_csv(OUT / "trajectory_sensitivity.csv")
    held = pd.read_csv(OUT / "held_out_projection_metrics.csv")
    task = pd.read_csv(OUT / "largest_rank_changes.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for state, color in zip(POPULATIONS, COLORS, strict=True):
        local = table[table.cell_type.eq(state)]
        label = "Hair shaft" if state == POPULATIONS[1] else state
        axes[0, 0].scatter(
            local.matched_rna, local.joint, c=color, alpha=0.23, s=8, rasterized=True, label=label
        )
        axes[1, 1].hist(
            local.atac_weight,
            bins=np.linspace(0.2, 0.8, 25),
            density=True,
            color=color,
            histtype="step",
            linewidth=1.6,
            label=label,
        )
    axes[0, 0].plot([0, 1], [0, 1], ls="--", color="0.55", lw=1)
    axes[0, 0].scatter(
        task.matched_rna,
        task.joint,
        facecolors="none",
        edgecolors="black",
        linewidth=0.35,
        s=20,
        label="30 largest rank shifts",
    )
    axes[0, 0].set(xlabel="Matched RNA DPT", ylabel="Joint DPT", title="Training ordering")
    axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1, 1].set(xlabel="ATAC weight", ylabel="Density", title="Weights by cell state")
    axes[1, 1].legend(frameon=False, fontsize=8)
    for j, name in enumerate(("matched_rna", "joint")):
        label, color = METHODS[name]
        scores = sensitivity.loc[sensitivity.method.eq(name), "rho_to_primary"]
        axes[0, 1].bar(
            np.arange(4) + (j - 0.5) * 0.34, scores, width=0.34, color=color, label=label
        )
        group = held[held.method.eq(name)]
        axes[1, 0].plot(group.fold, group.rho, "o-", color=color, label=label)
    axes[0, 1].axhline(0.70, ls=":", color=".35", label="Minimum stability")
    axes[0, 1].set(
        xticks=range(4),
        xticklabels=["Root 1", "Root 2", "k = 20", "k = 45"],
        ylabel="Spearman ρ to primary DPT",
        title="Root and graph sensitivity",
    )
    axes[0, 1].legend(frameon=False, fontsize=8)
    axes[1, 0].axhline(0.85, ls=":", color=".35", label="Projection threshold")
    axes[1, 0].set(
        xlabel="Held-out training fold",
        ylabel="Spearman ρ to full-training DPT",
        title="Projection with representations refitted",
        xticks=range(5),
    )
    axes[1, 0].legend(frameon=False, fontsize=8)
    for ax, letter in zip(axes.flat, "ABCD", strict=True):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"{letter}   {title}", loc="left", fontweight="semibold")
        ax.spines[["top", "right"]].set_visible(False)
    save(fig, "trajectory_comparison")


def plot_observed_trends(table):
    reader = PairedMeasurements(OUT.resolve().parents[1])
    ids = reader.selected_ids("train")
    assert table.index.equals(ids)
    counts, _ = reader.read(ids, purpose="fit")
    expression = measured_outcomes(counts, reader.genes, reader.targets)
    edges = np.linspace(0, 1, 21)
    centers = (edges[1:] + edges[:-1]) / 2
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.7), layout="constrained", sharex=True)
    rows = []
    for name, (label, color) in METHODS.items():
        bins = np.clip(np.searchsorted(edges, table[name], side="right") - 1, 0, len(centers) - 1)
        n = np.bincount(bins, minlength=len(centers))
        for j, (gene, ax) in enumerate(zip(reader.targets, axes.flat, strict=True)):
            means = np.bincount(bins, weights=expression[:, j], minlength=len(centers))
            means = np.divide(means, n, out=np.full(len(n), np.nan), where=n >= 30)
            rows.extend(
                dict(gene=gene, method=name, bin_midpoint=mid, n_cells=cells, mean_expression=mean)
                for mid, cells, mean in zip(centers, n, means, strict=True)
            )
            ax.plot(centers, means, color=color, linewidth=1.4, label=label)
            ax.set_title(gene, fontweight="semibold")
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Observed training expression in DPT bins with at least 30 cells")
    fig.supxlabel("Normalized diffusion pseudotime")
    fig.supylabel("Mean log-normalized RNA")
    pd.DataFrame(rows).to_csv(OUT / "observed_training_gene_trends.csv", index=False)
    save(fig, "observed_training_gene_trends")


if __name__ == "__main__":
    frame = pd.read_csv(OUT / "training_pseudotime.csv", index_col="cell_id")
    plot_trajectory(frame)
    plot_observed_trends(frame)
