"""Compact vector figures for the frozen evidence package."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ["#657582", "#2474a7", "#b34d34", "#758b42", "#8b6fa4"]


def save(fig, path):
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def panels(root, out, plan):
    mouse_test = "mouse" in plan["authorized_datasets"]
    if mouse_test:
        raw = pd.read_csv(out / "mouse_primary/models.csv")
        mouse = raw.set_index("model").mean_r2
        names = ["M-R0", "M-RD", "M-RDA", "M-RDA-P503", "M-RDA-P521"]
        label = "A  Mouse  •  protected test"
    else:
        raw = pd.read_csv(root / "results/phase13/ridge/summary.csv").query("strategy=='block'")
        mouse = raw.set_index("model").mean_r2
        names = ["RNA", "RNA-depth", "Global", "Global-permuted-503", "Global-permuted-521"]
        label = "A  Mouse  •  historical validation"
    actual = pd.read_csv(out / "human/models_full.csv").query(
        "axis=='donor_macro' and algorithm=='mlp'"
    )
    h = actual.groupby("model").mean_r2.mean()
    names_h = ["H-M0", "H-M1", "H-MP503", "H-MP521"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, vals, keys, title in [
        (axs[0], mouse, names, label),
        (axs[1], h, names_h, "B  Human  •  protected donors"),
    ]:
        ax.bar(np.arange(len(keys)), vals.loc[keys], color=COLORS[: len(keys)])
        ax.axhline(0, color=".4", lw=0.75)
        ax.set(
            xticks=np.arange(len(keys)), xticklabels=keys, title=title, ylabel="Mean gene-wise R²"
        )
        ax.tick_params(axis="x", labelrotation=24)
    save(fig, out / "figures/A_measured_expression.pdf")
    a_mouse = pd.DataFrame(
        dict(
            dataset="mouse",
            partition="test" if mouse_test else "historical_validation",
            model=names,
            mean_r2=mouse.loc[names].to_numpy(),
        )
    )
    historical = pd.read_csv(root / "results/phase13/human/macro.csv")
    aliases = {
        "H-depth": "H-M0",
        "H-global-depth": "H-M1",
        "H-depth-global-perm-503": "H-MP503",
        "H-depth-global-perm-521": "H-MP521",
    }
    old = historical[historical.model.isin(aliases)].assign(
        dataset="human",
        partition="historical_validation",
        model=lambda d: d.model.map(aliases),
        mean_r2=lambda d: d.donor_macro_r2,
        mean_mse=lambda d: d.donor_macro_mse,
        aggregation="equal donor and seed",
    )
    human = (
        actual.groupby("model")[["mean_r2", "mean_mse"]]
        .mean()
        .reset_index()
        .assign(dataset="human", partition="test", aggregation="equal donor and seed")
    )
    pd.concat([a_mouse, old[human.columns], human], ignore_index=True).to_csv(
        out / "table_A_main_metrics.csv", index=False
    )


def expanded(root, out, plan):
    test = "mouse" in plan["authorized_datasets"]
    if test:
        data = pd.read_csv(out / "mouse_panel/contrasts.csv")
        data = data[data.control.eq("RNA/block")].assign(
            model=lambda d: d.model.str.replace("/block", "", regex=False)
        )
    else:
        data = pd.read_csv(root / "results/phase13/panel/per_gene.csv").query("strategy=='block'")
    fig, ax = plt.subplots(figsize=(6.6, 4), layout="constrained")
    series = ["Global", "RNA-depth", "Global-permuted-503", "Global-permuted-521"]
    labels = ["Observed global ATAC", "Sequencing depth", "Permuted ATAC 503", "Permuted ATAC 521"]
    for i, (model, label) in enumerate(zip(series, labels, strict=True)):
        d = data.loc[data.model.eq(model), "delta_r2"].dropna().sort_values().to_numpy()
        ax.step(
            np.r_[d[:1], d],
            np.arange(len(d) + 1) / len(d),
            where="post",
            color=COLORS[i],
            label=label,
        )
    ax.axvline(0, color=".4", lw=0.75)
    ax.axvline(0.01, color=".4", lw=0.75, ls=":")
    ax.set(
        title="250-gene mouse panel  •  " + ("protected test" if test else "historical validation"),
        xlabel="Per-gene ΔR² relative to RNA",
        ylabel="Cumulative fraction of genes",
    )
    ax.legend(frameon=False, loc="lower right")
    save(fig, out / "figures/B_mouse_panel.pdf")


def donors(out):
    f = pd.read_csv(out / "human/paired_deltas.csv")
    g = (
        f[f.axis.eq("donor") & f.control.eq("H-M0")]
        .groupby(["group", "model", "gene"], as_index=False)
        .delta_r2.mean()
    )
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    genes = ["ALAS2", "AHSP", "HBB", "GYPA", "KLF1", "GATA1", "SLC4A1", "EPB42", "CA1", "FECH"]
    for ax, donor in zip(axs, ["donor9", "donor10"], strict=True):
        local = (
            g[g.group.eq(donor)].pivot(index="gene", columns="model", values="delta_r2").loc[genes]
        )
        for i, name in enumerate(["H-M1", "H-MP503", "H-MP521"]):
            ax.scatter(
                local[name], np.arange(10) + (i - 1) * 0.18, s=24, color=COLORS[i + 1], label=name
            )
        ax.axvline(0, color=".3", lw=0.9)
        ax.set(
            title=donor.replace("donor", "Donor "),
            xlabel="Per-gene ΔR² relative to RNA + depth",
            yticks=np.arange(10),
            yticklabels=genes,
        )
    axs[0].invert_yaxis()
    axs[1].legend(frameon=False, loc="best")
    save(fig, out / "figures/C_human_donor_effects.pdf")


def figures(root, out, plan):
    (out / "figures").mkdir(exist_ok=True)
    panels(root, out, plan)
    expanded(root, out, plan)
    donors(out)
