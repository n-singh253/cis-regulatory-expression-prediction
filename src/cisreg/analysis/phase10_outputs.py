"""External validation metrics and figures with equal weight per held-out donor."""

import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cisreg.data.phase10_inputs import qc_summary, sha
from cisreg.features.phase10_human import matrices, project
from cisreg.models.phase6_mlp import predict_checkpoint
from cisreg.models.phase8_structured import replay
from cisreg.models.phase10_training import checked_manifest
from cisreg.phase1 import write_json


def load_predictions(registry, features, work, config):
    predictions = []
    for row in registry.itertuples(index=False):
        x = features[row.gene][row.model]
        path = work / row.checkpoint
        if sha(path) != row.sha256 or x.shape[1] != row.n_features:
            raise ValueError(f"Invalid checkpoint or design: {row.checkpoint}")
        with np.load(path) as state:
            if row.algorithm == "ridge":
                yhat = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state["intercept"]
            else:
                cfg = config[row.algorithm]
                candidate = next(c for c in cfg["candidates"] if c["id"] == row.candidate)
                if row.algorithm == "mlp":
                    yhat = predict_checkpoint(state, x, candidate, cfg["training"])
                else:
                    spec = {"promoter": row.promoter_width, "gated": row.model == "S4"}
                    yhat = replay(state, x, spec, candidate, cfg)["prediction"]
        predictions.append(yhat)
    output = np.column_stack(predictions)
    if not np.isfinite(output).all():
        raise ValueError("Nonfinite estimates reached evaluation")
    return output


def groups(meta):
    yield "pooled", "all", np.arange(len(meta))
    for label, columns in (
        ("donor", ["DonorNumber"]),
        ("cell_type", ["cell_type"]),
        ("donor_cell_type", ["DonorNumber", "cell_type"]),
        ("site", ["Site"]),
        ("batch", ["batch"]),
    ):
        for group, idx in meta.groupby(columns, observed=True).indices.items():
            name = "/".join(group) if isinstance(group, tuple) else group
            yield label, name, idx


def score(y, pred, floor):
    mse = np.mean((y - pred) ** 2, axis=0)
    variance = np.var(y, axis=0)
    usable = (variance > floor) & (len(y) > 1)
    r2 = 1 - np.divide(mse, variance, out=np.full_like(mse, np.nan), where=usable)
    return mse, r2, variance, np.where(usable, "", "within_group_variance_at_or_below_floor")


def summarize(registry, targets, data, predictions, floor):
    score_rows = []
    columns = ["algorithm", "model", "gene", "seed"]
    gene_index = pd.Index(targets).get_indexer(registry.gene)
    y = data["y"][:, gene_index]
    for axis, group, idx in groups(data["meta"]):
        neutral = registry[columns].copy()
        mse, r2, var, reason = score(y[idx], predictions[idx], floor)
        neutral = neutral.assign(
            axis=axis,
            group=group,
            n_cells=len(idx),
            mse=mse,
            r2=r2,
            y_variance=var,
            undefined_r2_reason=reason,
        )
        score_rows.append(neutral)
    per_gene = pd.concat(score_rows, ignore_index=True)
    common = ["algorithm", "model", "seed"]
    summary = (
        per_gene.groupby(common + ["axis", "group"])
        .agg(
            n_cells=("n_cells", "first"),
            usable_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            median_mse=("mse", "median"),
        )
        .reset_index()
    )
    core = ["mean_r2", "median_r2", "mean_mse", "median_mse"]
    donor = summary[summary.axis.eq("donor")]
    macro = donor.groupby(common)[core].mean().add_prefix("donor_macro_")
    pooled = summary[summary.axis.eq("pooled")].set_index(common)[core].add_prefix("pooled_")
    seeds = macro.join(pooled).reset_index()
    summary_mean = (
        seeds.groupby(["algorithm", "model"])
        .agg(
            donor_macro_r2=("donor_macro_mean_r2", "mean"),
            donor_macro_median_r2=("donor_macro_median_r2", "mean"),
            donor_macro_mse=("donor_macro_mean_mse", "mean"),
            seed_sd_donor_macro_r2=("donor_macro_mean_r2", "std"),
            pooled_r2=("pooled_mean_r2", "mean"),
            pooled_mse=("pooled_mean_mse", "mean"),
        )
        .reset_index()
    )
    return per_gene, summary, seeds, summary_mean


def comparisons(config):
    result = [
        ("global_vs_RNA", "H-R1", "H-R0"),
        ("depth_vs_RNA", "H-depth", "H-R0"),
        ("global_at_equal_depth", "H-global-depth", "H-depth"),
        ("global_vs_depth", "H-R1", "H-depth"),
        ("promoter_vs_RNA", "H-R2", "H-R0"),
        ("original_distal_vs_promoter", "H-R3", "H-R2"),
        ("revised_distal_vs_promoter", "H-R3-revised", "H-R2"),
        ("original_vs_RNA", "H-R3", "H-R0"),
        ("revised_vs_RNA", "H-R3-revised", "H-R0"),
        ("structured_vs_RNA", "S4", "S0"),
    ]
    for seed in config["permutation_seeds"]:
        result.append((f"global_vs_permutation_{seed}", "H-R1", f"H-global-perm-{seed}"))
    for seed in config["random_peak_seeds"]:
        for role, actual in (
            ("promoter", "H-R2"),
            ("original", "H-R3"),
            ("revised", "H-R3-revised"),
        ):
            result.append((f"{role}_vs_random_{seed}", actual, f"H-{role}-random-{seed}"))
    return result


def paired(per_gene, config):
    index = ["algorithm", "axis", "group", "gene", "seed"]
    rows = []
    for label, model, reference in comparisons(config):
        left = per_gene[per_gene.model.eq(model)].set_index(index)
        right = per_gene[per_gene.model.eq(reference)].set_index(index)
        difference = left[["r2", "mse"]] - right[["r2", "mse"]]
        rows.append(difference.add_prefix("delta_").reset_index().assign(comparison=label))
    return pd.concat(rows, ignore_index=True)


def technical_diagnostics(registry, targets, data, predictions):
    index = registry.reset_index().set_index(["algorithm", "model", "gene", "seed"])["index"]
    metrics = []
    for algorithm in ("ridge", "mlp"):
        seeds = registry.loc[registry.algorithm.eq(algorithm), "seed"].unique()
        for gene, target in zip(targets, data["y"].T, strict=True):
            base = np.mean(
                (predictions[:, index.loc[(algorithm, "H-R0", gene, seeds)]] - target[:, None])
                ** 2,
                axis=1,
            )
            global_atac = np.mean(
                (predictions[:, index.loc[(algorithm, "H-R1", gene, seeds)]] - target[:, None])
                ** 2,
                axis=1,
            )
            for donor, idx in data["meta"].groupby("DonorNumber").indices.items():
                for j, tech in enumerate(
                    (
                        "RNA_context_counts",
                        "RNA_context_genes",
                        "ATAC_peak_counts",
                        "ATAC_detected_peaks",
                    )
                ):
                    depth = data["depth"][idx, j]
                    improvement = (base - global_atac)[idx]
                    rho = (
                        spearmanr(depth, improvement).statistic
                        if np.ptp(depth) and np.ptp(improvement)
                        else np.nan
                    )
                    metrics.append(
                        {
                            "algorithm": algorithm,
                            "donor": donor,
                            "gene": gene,
                            "covariate": tech,
                            "n_cells": len(idx),
                            "spearman_rho": rho,
                        }
                    )
    return pd.DataFrame(metrics)


def selected_fold_summary(tables, registry):
    keys = ["algorithm", "model", "gene", "seed", "candidate"]
    cv = pd.read_csv(tables / "training_donor_cv.csv.gz", dtype={"candidate": str})
    selected = cv.merge(registry[keys], on=keys, validate="many_to_one")
    return (
        selected.groupby(["algorithm", "model", "fold", "seed"])
        .agg(
            n_cells=("n_query", "first"),
            usable_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
        )
        .reset_index()
    )


def plots(differences, targets, paths):
    donor = differences[differences.axis.eq("donor")]
    global_delta = donor[donor.comparison.eq("global_vs_RNA")]
    labels = {
        "global_vs_RNA": "Global ATAC",
        "depth_vs_RNA": "Depth covariates",
        "global_at_equal_depth": "Global ATAC, with depth",
        "promoter_vs_RNA": "Promoter",
        "original_vs_RNA": "Promoter + distal",
        "revised_vs_RNA": "Promoter + revised distal",
        "structured_vs_RNA": "Structured S4 vs S0",
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(10.4, 4.4), sharex=True, sharey=True, layout="constrained"
    )
    for ax, held in zip(axes, sorted(donor.group.unique()), strict=True):
        values = donor[donor.group.eq(held)].groupby(["algorithm", "comparison"]).delta_r2.mean()
        for offset, algorithm, color in (
            (-0.19, "ridge", "#175675"),
            (0, "mlp", "#aa4021"),
            (0.19, "structured", "#63518c"),
        ):
            valid = [
                (i, values.loc[(algorithm, key)])
                for i, key in enumerate(labels)
                if (algorithm, key) in values.index
            ]
            ax.scatter(
                [val for _, val in valid],
                [i + offset for i, _ in valid],
                color=color,
                label=algorithm.upper() if algorithm == "mlp" else algorithm,
                marker="D" if algorithm == "structured" else "o",
                s=34,
                zorder=3,
            )
        ax.axvline(0, color="0.5", linewidth=0.9)
        ax.set(
            title=held,
            xlabel="Mean per-gene ΔR²",
            yticks=np.arange(len(labels)),
            yticklabels=list(labels.values()),
        )
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, loc="best")
    save_figure(fig, paths["figures"] / "donor_performance")

    matrix = global_delta.groupby(["algorithm", "group", "gene"]).delta_r2.mean().unstack("gene")
    matrix = matrix.reindex(columns=targets)
    fig, ax = plt.subplots(figsize=(10, 3.2), layout="constrained")
    max_abs = max(np.nanmax(np.abs(matrix.to_numpy())), 1e-4)
    image = ax.imshow(matrix, cmap="RdBu", vmin=-max_abs, vmax=max_abs, aspect="auto")
    for (row, col), value in np.ndenumerate(matrix.to_numpy()):
        if np.isfinite(value):
            color = "white" if abs(value) > 0.55 * max_abs else "#17212b"
            ax.text(col, row, f"{value:+.3f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_xticks(range(len(targets)), targets, rotation=40, ha="right")
    ax.set_yticks(range(len(matrix)), [f"{a.upper()} · {d}" for a, d in matrix.index])
    ax.set_title("Global ATAC improvement on held-out donors")
    fig.colorbar(image, ax=ax, label="ΔR² vs RNA context")
    save_figure(fig, paths["figures"] / "global_atac_gene_improvement")


def save_figure(fig, path):
    for suffix in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{suffix}"), dpi=240)
    plt.close(fig)


def evaluate(reader, split, paths):
    work, tables = paths["work"], paths["tables"]
    ready = checked_manifest(work, "training_complete.json")
    cfg = json.loads((work / "protocol.json").read_text())["config"]
    config = cfg["human"]
    targets = json.loads((work / "panel.json").read_text())["targets"]
    registry = pd.read_csv(work / "model_registry.csv", dtype={"candidate": str})
    # Verify the entire checkpoint roster before opening external validation measurement rows.
    for row in registry.itertuples(index=False):
        if sha(work / row.checkpoint) != row.sha256:
            raise ValueError(f"Changed checkpoint: {row.checkpoint}")
    ids = split["cells"]["validation"]
    all_val = reader.meta.index[reader.meta.DonorNumber.isin(config["donors"]["validation"])]
    qc_summary(reader.qc("validation", all_val), "validation").to_csv(
        tables / "validation_dataset_qc.csv", index=False
    )
    rna, atac = reader.counts("validation", ids)
    genes = reader.var["rna"].index.to_numpy(dtype=str)
    peaks = reader.var["atac"].index.to_numpy(dtype=str)
    data = matrices(rna, atac, reader.meta.loc[ids], genes, targets)
    data["exclusions"].to_csv(tables / "validation_exclusions.csv")
    scope = joblib.load(work / "transforms.joblib")["final"]
    features, permutation = project(data, scope, peaks, targets, config)
    pd.concat(permutation, ignore_index=True).to_csv(
        work / "validation_permutations.csv.gz", index=False
    )
    predictions = load_predictions(registry, features, work, cfg)
    np.savez_compressed(
        work / "validation_predictions.npz",
        predictions=predictions,
        outcomes=data["y"],
        cell_ids=data["meta"].index.to_numpy(dtype=str),
        genes=np.asarray(targets, dtype=str),
    )
    per_gene, donor, seed, summary = summarize(
        registry, targets, data, predictions, config["validation_r2_variance_floor"]
    )
    differences = paired(per_gene, config)
    for name, frame in (
        ("validation_gene_metrics", per_gene),
        ("validation_group_metrics", donor),
        ("validation_seed_summary", seed),
        ("validation_models", summary),
        ("validation_paired_deltas", differences),
    ):
        frame.to_csv(tables / f"{name}.csv", index=False)
    delta = (
        differences[differences.axis.eq("donor")]
        .groupby(["algorithm", "comparison", "group"])[["delta_r2", "delta_mse"]]
        .mean()
        .reset_index()
    )
    delta.to_csv(tables / "validation_donor_deltas.csv", index=False)
    paired_summary = (
        delta.groupby(["algorithm", "comparison"])
        .agg(
            delta_r2=("delta_r2", "mean"),
            delta_mse=("delta_mse", "mean"),
            donors_with_higher_r2=("delta_r2", lambda a: int((a > 0).sum())),
            donors_with_lower_mse=("delta_mse", lambda a: int((a < 0).sum())),
        )
        .reset_index()
    )
    paired_summary.to_csv(tables / "validation_contrasts.csv", index=False)
    technical_diagnostics(registry, targets, data, predictions).to_csv(
        tables / "validation_depth_diagnostics.csv", index=False
    )
    selected_fold_summary(tables, registry).to_csv(
        tables / "training_selected_fold_summary.csv", index=False
    )
    plots(differences, targets, paths)
    write_json(
        paths["metrics"] / "evaluation.json",
        {
            "status": "completed",
            "evaluation_partition": "validation",
            "n_cells": len(data["meta"]),
            "n_predictions_per_cell": len(registry),
            "donors": data["meta"].DonorNumber.value_counts().to_dict(),
            "state": ready,
            "primary": "arithmetic mean of per-gene R2 within each donor, then donors",
            "protected_partition": "metadata only",
        },
    )
    print(f"Completed Phase 10 validation for {len(data['meta'])} cells", flush=True)
