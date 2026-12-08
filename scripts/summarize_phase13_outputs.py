"""Summarize the matched exploratory comparisons and render visual diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

OUT = Path("results/phase13")
COLORS = ("#1c6393", "#b24c32", "#6c7c3c", "#795898", "#5c626d")


def save(fig, name):
    path = OUT / "figures"
    path.mkdir(exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(path / f"{name}.{suffix}", dpi=210, bbox_inches="tight")
    plt.close(fig)


def matched_controls(folder, local):
    data = pd.read_csv(folder / "per_gene.csv")
    reference = {
        "Global": ["RNA-depth", "Global-permuted-503", "Global-permuted-521"],
        local: [
            "RNA-depth",
            "PD-random-401",
            "PD-random-419",
            "PD-permuted-503",
            "PD-permuted-521",
        ],
    }
    if local == "PD-revised":
        reference[local] += ["PD-count-matched"]
        reference["PD-aggregate"] = [
            "RNA-depth",
            "P-depth",
            "PD-aggregate-random-401",
            "PD-aggregate-random-419",
            "PD-aggregate-permuted-503",
            "PD-aggregate-permuted-521",
        ]
    rows = []
    for model, options in reference.items():
        actual = data[data.model.eq(model)].set_index(["gene", "strategy"])
        for control in options:
            comp = data[data.model.eq(control)].set_index(["gene", "strategy"])
            common = actual.index.intersection(comp.index)
            a, b = actual.loc[common], comp.loc[common]
            rows.append(
                pd.DataFrame(
                    dict(
                        model=model,
                        control=control,
                        r2_actual=a.r2,
                        r2_control=b.r2,
                        delta_r2=a.r2 - b.r2,
                        delta_mse=a.mse - b.mse,
                    )
                ).reset_index()
            )
    matched = pd.concat(rows, ignore_index=True)
    matched.to_csv(folder / "matched_control_gene_effects.csv", index=False)
    matched.groupby(["model", "control", "strategy"]).agg(
        genes=("delta_r2", "count"),
        mean_r2_difference=("delta_r2", "mean"),
        median_r2_difference=("delta_r2", "median"),
        mean_mse_difference=("delta_mse", "mean"),
    ).to_csv(folder / "matched_control_summary.csv")


def ridge_plot():
    folder = OUT / "ridge"
    path = pd.read_parquet(folder / "cv_paths.parquet", filters=[("strategy", "=", "extended")])
    models = ["RNA", "Global", "P", "PD-original", "PD-revised", "PD-aggregate"]
    labels = ["RNA", "Global ATAC", "Promoter", "Original P+D", "Revised P+D", "Aggregated P+D"]
    full = pd.read_csv(folder / "summary.csv").pivot(
        index="model", columns="strategy", values="mean_delta"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, (model, label) in enumerate(zip(models, labels, strict=True)):
        line = path[path.model.eq(model)].groupby("penalty").pooled_mse_contribution.sum() / 10
        axes[0].plot(line.index, line, color=COLORS[i % 5], ls="--" if i == 5 else "-", label=label)
    axes[0].axvline(1000, ls=":", color=".4")
    axes[0].set(
        xscale="log",
        xlabel="Shared ridge α (sum-of-squares scale)",
        ylabel="Mean training CV MSE",
        title="A   Shared penalty search",
    )
    axes[0].set_xlim(0.01, 1e8)
    axes[0].legend(fontsize=8, frameon=False)
    for j, mode in enumerate(("original", "extended", "block")):
        axes[1].barh(
            np.arange(5) + (j - 1) * 0.23,
            full.loc[models[1:], mode],
            height=0.22,
            label=mode.capitalize(),
            color=COLORS[j],
        )
    axes[1].set(
        yticks=range(5),
        yticklabels=labels[1:],
        xlabel="Mean validation ΔR² vs RNA",
        title="B   Matched validation effects",
    )
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=".4", lw=1)
    axes[1].legend(fontsize=8, frameon=False)
    save(fig, "ridge_regularization")


def panel_plot():
    folder = OUT / "panel"
    d = pd.read_csv(folder / "panel_gene_effects.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    series = [
        [
            ("Global", "Global ATAC"),
            ("RNA-depth", "Sequencing depth"),
            ("Global-permuted-503", "Permuted ATAC 503"),
            ("Global-permuted-521", "Permuted ATAC 521"),
        ],
        [
            ("PD-linked", "Linked promoter/distal"),
            ("PD-random-401", "Matched random peaks 401"),
            ("PD-random-419", "Matched random peaks 419"),
            ("PD-permuted-503", "Permuted distal 503"),
            ("PD-permuted-521", "Permuted distal 521"),
        ],
    ]
    for ax, families, title in zip(
        axes, series, ["A   Global ATAC and depth", "B   Linked regulatory features"], strict=True
    ):
        for i, (model, label) in enumerate(families):
            values = (
                d[d.model.eq(model) & d.strategy.eq("block")]
                .delta_r2.dropna()
                .sort_values()
                .to_numpy()
            )
            ax.step(
                np.r_[values[0], values],
                np.arange(len(values) + 1) / len(values),
                where="post",
                color=COLORS[i],
                label=label,
                lw=1.4,
            )
        ax.axvline(0, color=".3", ls=":")
        ax.set(xlabel="Per-gene validation ΔR² vs RNA", title=title, ylim=(0, 1))
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set(ylabel="Cumulative fraction of genes")
    save(fig, "expanded_panel_distribution")
    cols = [
        "detection_hair_shaft",
        "detection_tac1",
        "variance_y",
        "promoter_peaks",
        "linked_distal_peaks",
        "distal_zero_fraction",
    ]
    rows = []
    for (model, mode), group in d.groupby(["model", "strategy"]):
        if model.startswith(("Global", "PD-linked", "P")) and not model.startswith(
            ("PD-random", "PD-permuted")
        ):
            for cov in cols:
                subset = group[["delta_r2", cov]].dropna()
                if len(subset) > 2 and subset[cov].nunique() > 1:
                    rows.append(
                        dict(
                            model=model,
                            strategy=mode,
                            property=cov,
                            n=len(subset),
                            spearman_rho=spearmanr(subset[cov], subset.delta_r2).statistic,
                        )
                    )
    pd.DataFrame(rows).to_csv(folder / "gene_effect_associations.csv", index=False)


def metacell_plot():
    folders = [OUT / "metacells" / str(s) for s in (20, 40)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    models = ["Global", "P", "PD-linked", "RNA-depth", "Global-permuted-503", "PD-random-401"]
    labels = ["Global ATAC", "Promoter", "Linked P+D", "Depth", "Permuted global", "Random distal"]
    for i, (folder, size) in enumerate(zip(folders, (20, 40), strict=True)):
        d = pd.read_csv(folder / "sparsity.csv").set_index("partition").loc["validation"]
        s = pd.read_csv(folder / "summary.csv").query("strategy=='block'").set_index("model")
        axes[0].bar(
            np.array([0, 1]) + (i - 0.5) * 0.32,
            [d.raw_median_detected_peaks, d.metacell_median_detected_peaks],
            0.31,
            color=COLORS[i],
            label=f"Size ≈{size} ({int(d.n_metacells)} validation)",
        )
        axes[1].barh(
            np.arange(len(models)) + (i - 0.5) * 0.32,
            s.loc[models].mean_delta,
            0.31,
            color=COLORS[i],
        )
    axes[0].set(
        xticks=[0, 1],
        xticklabels=["Single cell", "Metacell"],
        ylabel="Median detected ATAC peaks",
        title="A   Accessibility coverage",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(
        yticks=range(len(models)),
        yticklabels=labels,
        xlabel="Mean ΔR² vs RNA within size",
        title="B   Block ridge validation",
    )
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=".4", lw=1)
    save(fig, "metacell_results")


def human_plot():
    folder = OUT / "human"
    d = pd.read_csv(folder / "paired_deltas.csv")
    observed = d[d.model.eq("H-global-depth")]
    paired = []
    for seed in (503, 521):
        ctrl = d[d.model.eq(f"H-depth-global-perm-{seed}")]
        pair = observed.merge(
            ctrl, on=["axis", "group", "gene", "seed"], suffixes=("_observed", "_permuted")
        )
        paired.append(
            pair.assign(permutation_seed=seed, r2_excess=pair.r2_observed - pair.r2_permuted)[
                ["axis", "group", "gene", "seed", "permutation_seed", "r2_excess"]
            ]
        )
    pd.concat(paired).to_csv(folder / "observed_minus_permuted_per_gene.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharex=True)
    for ax, tag, title in zip(
        axes,
        ["all_genes", "without_HBB"],
        ["A   Ten genes", "B   HBB-excluded sensitivity"],
        strict=True,
    ):
        c = pd.read_csv(folder / f"contrasts_{tag}.csv")
        for i, (model, label) in enumerate(
            zip(
                ["H-global-depth", "H-depth-global-perm-503", "H-depth-global-perm-521"],
                ["Observed ATAC", "Permuted ATAC 503", "Permuted ATAC 521"],
                strict=True,
            )
        ):
            for j, group in enumerate(["donor4", "donor8", "donors4+8"]):
                v = c[c.model.eq(model) & c.group.eq(group)].delta_r2
                y = np.repeat(j + (i - 1) * 0.22, len(v))
                ax.scatter(v, y, s=13, color=COLORS[i], alpha=0.65, label=label if j == 0 else None)
                ax.plot(v.mean(), y[0], "|", ms=11, mew=2, color=COLORS[i])
        ax.set(
            yticks=range(3),
            yticklabels=["Donor 4", "Donor 8", "Donor macro"],
            title=title,
            xlabel="ΔR² vs RNA + depth",
        )
        ax.axvline(0, color=".5", lw=1)
        ax.invert_yaxis()
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "human_depth_permutation")


if __name__ == "__main__":
    matched_controls(OUT / "ridge", "PD-revised")
    matched_controls(OUT / "panel", "PD-linked")
    for approximate in (20, 40):
        matched_controls(OUT / "metacells" / str(approximate), "PD-linked")
    ridge_plot()
    metacell_plot()
    panel_plot()
    human_plot()
