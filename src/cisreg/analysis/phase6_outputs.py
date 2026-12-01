"""Matched historical references, metric aggregation and validation figures."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from cisreg.data.phase6_inputs import GENES, MATCHED
from cisreg.evaluation.phase3_metrics import regression_metrics

CRRL = ["CRRL-promoter", "CRRL-distal", "CRRL-promoter_distal"]
CONTROLS = [
    "RNA-depth",
    "CRRL-depth",
    "R3-random",
    "CRRL-random",
    "R1-permuted",
    "R3-permuted",
    "CRRL-permuted",
]
LABELS = ["RNA only", "+ Global ATAC", "+ Promoter", "+ Promoter and distal"]


def historical_metrics(archive, ids, y, designs):
    metrics_path = archive.tables / "per_gene_metrics.csv"
    predictions_path = archive.data / "validation_predictions.parquet"
    archive.require(metrics_path, predictions_path)
    models = set(MATCHED.values()) | set(CRRL) | set(CONTROLS)
    original = pd.read_csv(metrics_path)
    original = original[original.model.isin(models)].set_index(
        ["model", "replicate", "gene_id"], verify_integrity=True
    )
    pred = pd.read_parquet(predictions_path, filters=[("model", "in", list(sorted(models)))])
    if not pred.partition.eq("validation").all():
        raise ValueError("Historical predictions contain other partitions")
    maximum_error = 0.0
    ridge_to_mlp = {ridge: mlp for mlp, ridge in MATCHED.items()}
    checked = original.status.eq("completed").copy()
    for key, frame in pred.groupby(["model", "replicate", "gene_id"], sort=False):
        model, rep, gene = key
        observed = y[:, GENES.index(gene)]
        frame = frame.set_index("cell_id", verify_integrity=True)
        if set(frame.index) != set(ids) or not checked.loc[key]:
            raise ValueError(f"Incompatible historical validation IDs or status for {key}")
        frame = frame.loc[ids]
        np.testing.assert_array_equal(frame.measured_log_expression, observed)
        values = frame.prediction.to_numpy()
        result = regression_metrics(observed, values)
        row = original.loc[key]
        if row.n_validation != len(ids):
            raise ValueError(f"Incompatible historical cohort size for {key}")
        np.testing.assert_allclose([row.r2, row.mse], [result["r2"], result["mse"]], atol=1e-12)
        if model in ridge_to_mlp:
            x = designs[ridge_to_mlp[model], gene]
            if row.n_predictor_features != x.shape[1]:
                raise ValueError(f"Incompatible historical feature count for {key}")
            with archive.load(f"models/{model}__{rep}__{gene}.npz") as state:
                replay = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state["intercept"]
            np.testing.assert_allclose(replay, values, atol=3e-6, rtol=3e-6)
            maximum_error = max(maximum_error, float(np.max(np.abs(replay - values))))
        checked.loc[key] = False
    if checked.any():
        raise ValueError("Missing completed historical predictions")
    result = original.reset_index()
    return result, {
        "matched_ridge_designs_replayed": len(MATCHED) * len(GENES),
        "historical_model_gene_rows_verified": int(original.status.eq("completed").sum()),
        "maximum_ridge_replay_absolute_error": maximum_error,
    }


def comparisons(metrics, reference):
    table = metrics.copy()
    table["matched_ridge"] = table.model.map(MATCHED)
    ridge = reference.set_index(["model", "gene_id"]).loc[list(MATCHED.values())]
    table = table.join(
        ridge[["r2"]].rename(columns={"r2": "matched_ridge_r2"}),
        on=["matched_ridge", "gene_id"],
        validate="many_to_one",
    )
    table["rna_ridge_r2"] = table.gene_id.map(ridge.loc["R0", "r2"])
    rna = table[table.model.eq("MLP-R0")].set_index(["gene_id", "seed"])
    table = table.join(
        rna[["r2"]].rename(columns={"r2": "rna_mlp_r2"}),
        on=["gene_id", "seed"],
        validate="many_to_one",
    )
    table["delta_r2_vs_R0"] = table.r2 - table.rna_ridge_r2
    table["delta_r2_vs_matched_ridge"] = table.r2 - table.matched_ridge_r2
    table["delta_r2_vs_MLP_R0"] = table.r2 - table.rna_mlp_r2
    per_gene = (
        table.groupby(["model", "gene_id"], sort=False)
        .agg(
            n_seeds_requested=("seed", "size"),
            n_seeds_defined_r2=("r2", "count"),
            mean_r2=("r2", "mean"),
            sd_r2=("r2", "std"),
            mean_mse=("mse", "mean"),
            sd_mse=("mse", "std"),
            mean_delta_r2_vs_R0=("delta_r2_vs_R0", "mean"),
            mean_delta_r2_vs_matched_ridge=("delta_r2_vs_matched_ridge", "mean"),
            mean_delta_r2_vs_MLP_R0=("delta_r2_vs_MLP_R0", "mean"),
            sd_delta_r2_vs_MLP_R0=("delta_r2_vs_MLP_R0", "std"),
        )
        .reset_index()
    )
    seed = (
        table.groupby(["model", "seed"], sort=False)
        .agg(
            n_genes_requested=("gene_id", "size"),
            n_genes_completed=("status", lambda s: s.eq("completed").sum()),
            n_genes_defined_r2=("r2", "count"),
            n_genes_paired_to_MLP_R0=("delta_r2_vs_MLP_R0", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            mean_delta_r2_vs_R0=("delta_r2_vs_R0", "mean"),
            mean_delta_r2_vs_matched_ridge=("delta_r2_vs_matched_ridge", "mean"),
            mean_delta_r2_vs_MLP_R0=("delta_r2_vs_MLP_R0", "mean"),
        )
        .reset_index()
    )
    # A seed with missing genes stays visible in the seed summary but cannot be
    # combined with full-panel replicates in a macro comparison.
    macro = []
    for model, group in seed.groupby("model", sort=False):
        matched = ridge.loc[MATCHED[model], "r2"]
        full = group[group.n_genes_defined_r2.eq(group.n_genes_requested)]
        paired = full[full.n_genes_paired_to_MLP_R0.eq(full.n_genes_requested)]
        macro.append(
            {
                "model": model,
                "matched_ridge": MATCHED[model],
                "n_seeds_requested": len(group),
                "n_full_panel_seeds": len(full),
                "n_paired_full_panel_seeds": len(paired),
                "mean_r2": full.mean_r2.mean(),
                "sd_r2": full.mean_r2.std(),
                "median_r2": full.median_r2.mean(),
                "sd_median_r2": full.median_r2.std(),
                "mean_mse": full.mean_mse.mean(),
                "sd_mse": full.mean_mse.std(),
                "ridge_mean_r2": matched.mean(),
                "ridge_median_r2": matched.median(),
                "ridge_mean_mse": ridge.loc[MATCHED[model], "mse"].mean(),
                "mean_delta_r2_vs_R0": full.mean_delta_r2_vs_R0.mean(),
                "mean_delta_r2_vs_matched_ridge": full.mean_delta_r2_vs_matched_ridge.mean(),
                "mean_delta_r2_vs_MLP_R0": paired.mean_delta_r2_vs_MLP_R0.mean(),
                "sd_delta_r2_vs_MLP_R0": paired.mean_delta_r2_vs_MLP_R0.std(),
            }
        )
    historical = (
        reference.groupby(["model", "replicate"])
        .agg(
            n_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            mean_delta_r2_vs_R0=("delta_r2_vs_R0", "mean"),
        )
        .reset_index()
    )
    return table, per_gene, seed, pd.DataFrame(macro), historical


def figures(path, aggregate, per_gene, reference, histories, cv, final):
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    order = list(MATCHED)
    table = aggregate.set_index("model").loc[order]
    x = np.arange(len(order))
    blue, gray = "#1D6685", "#9AA3AB"

    fig, ax = plt.subplots(figsize=(7.1, 3.4), layout="constrained")
    ax.bar(x - 0.18, table.ridge_mean_r2, width=0.33, label="Phase 4 ridge", color=gray)
    ax.bar(x + 0.18, table.mean_r2, width=0.33, label="MLP (±1 seed SD)", color=blue)
    for i, row in enumerate(table.itertuples()):
        if np.isfinite(row.sd_r2):
            ax.errorbar(
                i + 0.18, row.mean_r2, yerr=row.sd_r2, fmt="none", color="#24313B", capsize=3
            )
    crrl = reference.loc[reference.model.eq("CRRL-promoter_distal"), "mean_r2"].iloc[0]
    ax.axhline(crrl, color="#8C512E", ls="--", lw=1, label="Phase 4 CRRL (promoter and distal)")
    ax.axhline(0, color="#282828", lw=0.7)
    ax.set(xticks=x, xticklabels=LABELS, ylabel="Mean gene-wise validation $R^2$")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    save_figure(fig, path / "01_ridge_vs_mlp")

    models = order[1:]
    scores = per_gene.pivot(index="gene_id", columns="model", values="mean_delta_r2_vs_MLP_R0")
    values = scores.loc[list(GENES), models].T.to_numpy()
    reference_matrix = reference[reference.model.isin(MATCHED.values())]
    ridge_gains = [
        reference_matrix.loc[reference_matrix.model.eq(MATCHED[m]), "mean_delta_r2_vs_R0"].iloc[0]
        for m in models
    ]
    mlp_gains = table.loc[models, "mean_delta_r2_vs_MLP_R0"]
    finite = np.abs(values[np.isfinite(values)])
    limit = max(float(finite.max()) if finite.size else 0, 0.005)
    fig, axes = plt.subplots(
        1, 2, figsize=(9.1, 3.0), gridspec_kw={"width_ratios": [1.1, 2]}, layout="constrained"
    )
    ax = axes[0]
    y = np.arange(len(models))
    ax.barh(y - 0.18, ridge_gains, height=0.33, color=gray, label="Ridge")
    ax.barh(y + 0.18, mlp_gains, height=0.33, color=blue, label="MLP (±1 paired seed SD)")
    for i, model in enumerate(models):
        sd = table.loc[model, "sd_delta_r2_vs_MLP_R0"]
        if np.isfinite(sd):
            ax.errorbar(mlp_gains[model], i + 0.18, xerr=sd, fmt="none", color="#24313B", capsize=3)
    ax.axvline(0, color="black", lw=0.7)
    ax.set(yticks=y, yticklabels=LABELS[1:], xlabel="Mean $\\Delta R^2$ vs. RNA only")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.01))
    ax = axes[1]
    heat = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(
        yticks=y, yticklabels=["Global", "Promoter", "Promoter + distal"], xticks=range(len(GENES))
    )
    ax.set_xticklabels(GENES, rotation=55, ha="right", rotation_mode="anchor")
    ax.set_title("Gene-wise MLP change vs. RNA only")
    fig.colorbar(heat, ax=ax, label="$\\Delta R^2$")
    save_figure(fig, path / "02_atac_ablation")

    selected = final[["model", "gene_id", "candidate"]].dropna().drop_duplicates()
    chosen = histories.merge(selected, on=["model", "gene_id", "candidate"])
    chosen = chosen[chosen.fold.ge(0)].merge(
        cv[["model", "gene_id", "candidate", "seed", "fold", "best_epoch"]],
        on=["model", "gene_id", "candidate", "seed", "fold"],
        validate="many_to_one",
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(7.5, 4.6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, model in zip(axes.flat, order, strict=True):
        histories_model = chosen[chosen.model.eq(model)].copy()
        if not histories_model.empty:
            group = ["gene_id", "seed", "fold"]
            for metric, caption, color in [
                ("fit_mse", "Fitting cells", gray),
                ("query_mse", "Held training fold", blue),
            ]:
                histories_model["relative"] = histories_model[metric] / histories_model.groupby(
                    group
                )[metric].transform("first").replace(0, np.nan)
                curve = histories_model.groupby("epoch").relative.median()
                ax.plot(curve.index, curve, color=color, label=caption)
            best = histories_model.groupby(group).best_epoch.first().median()
            if np.isfinite(best):
                ax.axvline(best, color="#8C512E", ls="--", lw=1, label="Median best epoch")
        ax.set_title(model)
    if axes[0, 0].lines:
        axes[0, 0].legend(frameon=False, fontsize=7)
    fig.supxlabel("Epoch (curves summarize fits still running)")
    fig.supylabel("Median MSE relative to epoch 1")
    save_figure(fig, path / "03_training_diagnostics")


def save_figure(fig, base):
    fig.savefig(base.with_suffix(".pdf"))
    fig.savefig(base.with_suffix(".png"), dpi=200)
    plt.close(fig)
