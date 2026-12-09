"""Vector figures for exploratory Phase 14 diagnostics."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

OBSERVED = "#086f82"
P503 = "#93602d"
P521 = "#a68a4c"
RNA = "#5f7289"


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def mouse_genes(data, out):
    data = data.sort_values("delta_r2")
    fig, ax = plt.subplots(figsize=(6.8, 4.1), layout="constrained")
    i = np.arange(len(data))
    for col, color, label, offset in [
        ("delta_r2", OBSERVED, "Observed ATAC", 0),
        ("observed_minus_M-RDA-P503", P503, "Permutation 503", -0.18),
        ("observed_minus_M-RDA-P521", P521, "Permutation 521", 0.18),
    ]:
        values = data[col] if offset == 0 else data.delta_r2 - data[col]
        ax.scatter(values, i + offset, color=color, label=label, s=23)
    ax.axvline(0, color=".4", lw=0.8)
    ax.set(
        ylabel="Gene",
        yticks=i,
        yticklabels=data.gene,
        xlabel="ΔR² relative to RNA + depth",
        title="Mouse ten-gene holdout · post hoc",
    )
    ax.legend(loc="lower right", frameon=False)
    save(fig, out, "A_mouse_gene_effects")


def panel(data, associations, out):
    name = {
        "train_mean": "Mean expression",
        "train_detection": "RNA detection",
        "train_variance": "Expression variance",
        "standardized_state_effect": "State contrast",
        "train_baseline_cv_r2": "RNA-only CV R²",
        "train_promoter_accessibility": "Promoter detection",
        "train_distal_accessibility": "Distal detection",
        "distal_zero_fraction": "Distal sparsity",
        "linked_distal_peaks": "Linked peaks",
        "train_link_stability": "Link stability",
    }
    d = data.query("strategy=='block'")
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(10.4, 4.25), width_ratios=[1, 1.15], layout="constrained"
    )
    ax.scatter(d.train_variance, d.observed_minus_RNA, color=OBSERVED, alpha=0.5, s=13)
    ax.axhline(0, color=".4", lw=0.8)
    ax.set(
        xscale="log",
        xlabel="Training expression variance (log scale)",
        ylabel="Held-out ΔR² vs RNA",
        title="Separate-penalty ridge",
    )
    ax.xaxis.set_major_locator(FixedLocator([0.3, 0.5, 1, 2, 3]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    g = associations.query("strategy=='block'").sort_values("rho")
    positions = np.arange(len(g))
    bx.hlines(positions, g.conditional_low, g.conditional_high, color=RNA, lw=1.6)
    bx.scatter(g.rho, positions, color=OBSERVED, s=20)
    bx.axvline(0, color=".4", lw=0.8)
    bx.set(
        yticks=positions,
        yticklabels=g.characteristic.map(name),
        xlabel="Spearman ρ and conditional cell-bootstrap interval",
        title="Training characteristics",
    )
    fig.suptitle("Mouse 250-gene heterogeneity · post hoc", fontsize=12)
    save(fig, out, "B_panel_heterogeneity")


def ridge(summary, coefficients, out):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    order = ["original", "extended", "block"]
    labels = ["Original shared", "Expanded shared", "Separate penalties"]
    d = summary.query("model=='PD-original'").set_index("strategy").loc[order]
    ax.barh(labels, d.mean_delta, color=[RNA, RNA, OBSERVED])
    ax.axvline(0, color=".4", lw=0.8)
    ax.invert_yaxis()
    ax.set(xlabel="Mean validation ΔR² vs matched RNA", title="Promoter + distal performance")
    norms = coefficients.query("model=='PD-original'").pivot(
        index="gene", columns="strategy", values="atac_coef_norm"
    )
    match = norms.loc[:, ["extended", "block"]].to_numpy()
    bx.plot([0, 1], match.T, color=RNA, alpha=0.55, marker="o", markersize=3)
    bx.plot([0, 1], np.median(match, axis=0), color=OBSERVED, lw=3, marker="o", label="Median")
    bx.set(
        xticks=[0, 1],
        xticklabels=["Expanded shared", "Separate penalties"],
        ylabel="Standardized ATAC coefficient norm",
        title="Shrinkage per gene",
    )
    bx.legend(frameon=False)
    fig.suptitle("Mouse local ATAC regularization · historical validation", fontsize=12)
    save(fig, out, "C_local_atac_regularization")


def human(d, out):
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(8.8, 4.2), layout="constrained"
    )
    genes = sorted(d.gene.unique())
    i = np.arange(len(genes))
    for ax, label in zip(axes, ["donor9", "donor10"], strict=True):
        g = d[d.donor.eq(label)].set_index("gene").loc[genes]
        ax.scatter(g["observed_minus_H-MP503_r2"], i - 0.13, color=P503, label="vs permutation 503")
        ax.scatter(g["observed_minus_H-MP521_r2"], i + 0.13, color=P521, label="vs permutation 521")
        ax.axvline(0, color=".4", lw=0.75)
        ax.set(
            title=label.replace("donor", "Donor "),
            yticks=i,
            yticklabels=genes,
            xlabel="Observed-minus-permuted ΔR²",
        )
    axes[0].invert_yaxis()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", frameon=False, ncols=2)
    fig.suptitle("Human donor test · gene-level control comparisons (post hoc)", fontsize=12)
    save(fig, out, "D_human_donor_control_diagnostics")


def figures(out):
    folder = out / "figures"
    folder.mkdir()

    def load(name):
        return pd.read_csv(out / f"{name}.csv")

    mouse_genes(load("A_mouse_gene_contributions"), folder)
    panel(load("B_panel_gene_diagnostics"), load("B_panel_rank_associations"), folder)
    ridge(load("C_regularization_summary"), load("C_regularization_coefficients"), folder)
    human(load("D_human_donor_gene_effects"), folder)
