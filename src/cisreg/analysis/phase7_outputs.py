"""Ridge comparisons, historical replay checks, and link diagnostics."""

from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from cisreg.analysis.phase6_outputs import historical_metrics, save_figure
from cisreg.data.phase7_inputs import HISTORICAL_MLP, HISTORICAL_RIDGE, PRIMARY
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.features.phase4_rna import RidgeFit, best_alphas, ridge_grid


def train_ridges(rna, folds, designs, paths):
    states, summary, cv = {}, [], []
    alphas = rna.config["alpha_grid"]
    for (model, gene), blocks in designs.items():
        j = rna.targets.index(gene)
        y = rna.y[:, j]
        errors = []
        for fold, ((fit, query), (x, query_x)) in enumerate(zip(folds, blocks[:-1], strict=True)):
            p = ridge_grid(x, y[fit], query_x, alphas)[:, 0, :]
            sse = np.sum((y[query, None] - p) ** 2, axis=0)
            tss = np.sum((y[query] - y[query].mean()) ** 2)
            errors.append(sse)
            cv.extend(
                {
                    "model": model,
                    "gene_id": gene,
                    "fold": fold,
                    "alpha": alpha,
                    "n_query": len(query),
                    "mse": loss / len(query),
                    "r2": 1 - loss / tss if tss > 0 else None,
                }
                for alpha, loss in zip(alphas, sse, strict=True)
            )
        total = np.sum(errors, axis=0)
        alpha = float(best_alphas(total, len(y), rna.config)[0])
        x = blocks[-1][0]
        estimator = RidgeFit(alpha).fit(x, y)
        states[model, gene] = estimator
        np.savez_compressed(
            paths["ridge"] / f"{model}__{gene}.npz",
            mean=estimator.scaler_.mean_,
            scale=estimator.scaler_.scale_,
            coef=estimator.model_.coef_,
            intercept=estimator.model_.intercept_,
        )
        summary.append(
            {
                "model": model,
                "gene_id": gene,
                "alpha": alpha,
                "n_features": x.shape[1],
                "cv_mse": total[alphas.index(alpha)] / len(y),
            }
        )
    choices, folds_table = pd.DataFrame(summary), pd.DataFrame(cv)
    choices.to_csv(paths["tables"] / "ridge_training_choices.csv", index=False)
    folds_table.to_csv(paths["tables"] / "ridge_cv_fits.csv", index=False)
    return states, choices, folds_table


def evaluate_ridges(rna, states, choices, ids, y, designs, paths):
    predictions, scores = [], []
    for row in choices.to_dict("records"):
        model, gene = row["model"], row["gene_id"]
        observed = y[:, rna.targets.index(gene)]
        values = states[model, gene].predict(designs[model, gene])
        predictions.append(
            pd.DataFrame(
                {
                    "model": model,
                    "gene_id": gene,
                    "cell_id": ids,
                    "partition": "validation",
                    "prediction": values,
                    "measured_log_expression": observed,
                }
            )
        )
        scores.append(
            row | {"status": "completed", "seed": -1} | regression_metrics(observed, values)
        )
    predictions = pd.concat(predictions, ignore_index=True)
    predictions.to_parquet(
        paths["data"] / "ridge_validation_predictions.parquet", index=False, compression="zstd"
    )
    return pd.DataFrame(scores), predictions


def verify_history(archive, phase6_paths, recorded, ids, y, designs, ridge, mlp, paths):
    mapped = {
        (historical, gene): designs[model, gene]
        for model, historical in HISTORICAL_MLP.items()
        for gene in ridge.gene_id.unique()
    }
    old, verification = historical_metrics(archive, ids, y, mapped)
    original_distal = pd.read_parquet(
        archive.data / "validation_predictions.parquet", filters=[("model", "=", "R3-distal")]
    )
    if not original_distal.partition.eq("validation").all():
        raise ValueError("Archive distal prediction partition differs")
    for gene, rows in original_distal.groupby("gene_id"):
        indexed = rows.set_index("cell_id", verify_integrity=True)
        if set(indexed.index) != set(ids):
            raise ValueError("Archive distal IDs differ")
        observed = y[:, ridge.gene_id.unique().tolist().index(gene)]
        np.testing.assert_array_equal(indexed.loc[ids, "measured_log_expression"], observed)
        x = designs["D-original", gene]
        with archive.load(f"models/R3-distal__-1__{gene}.npz") as state:
            replay = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state["intercept"]
        np.testing.assert_allclose(replay, indexed.loc[ids, "prediction"], atol=3e-6, rtol=3e-6)
    archive_distal = pd.read_csv(archive.tables / "per_gene_metrics.csv").query(
        "model == 'R3-distal' and replicate == -1"
    )
    old = pd.concat([old, archive_distal], ignore_index=True)
    source = old.set_index(["model", "replicate", "gene_id"], verify_integrity=True)
    errors = {"ridge_r2": 0.0, "mlp_r2": 0.0}
    for row in ridge[ridge.model.isin(HISTORICAL_RIDGE)].itertuples():
        prior = source.loc[HISTORICAL_RIDGE[row.model], -1, row.gene_id]
        if row.n_validation != prior.n_validation or row.n_features != prior.n_predictor_features:
            raise ValueError("Historical ridge feature dimensions or cohort differ")
        np.testing.assert_allclose([row.r2, row.mse], [prior.r2, prior.mse], atol=2e-7)
        errors["ridge_r2"] = max(errors["ridge_r2"], abs(float(row.r2) - float(prior.r2)))

    # Historical held-out scores are opened only after fitting is frozen, with an
    # exact validation identity and the same Phase 6 model protocol.
    from cisreg.phase1 import artifacts_valid

    historical_mlp = phase6_paths["tables"] / "per_seed_gene_metrics.csv"
    validation_data = phase6_paths["data"] / "validation_designs.npz"
    needed = {
        str(p.relative_to(archive.root)): recorded[str(p.relative_to(archive.root))]
        for p in [historical_mlp, validation_data]
    }
    if not artifacts_valid(archive.root, needed):
        raise ValueError("Phase 6 validation reference checksum differs")
    with np.load(validation_data, allow_pickle=False) as old_design:
        np.testing.assert_array_equal(old_design["ids"], ids)
        np.testing.assert_array_equal(old_design["genes"], ridge.gene_id.unique())
        np.testing.assert_array_equal(old_design["y"], y)
        for (name, gene), value in mapped.items():
            np.testing.assert_allclose(value, old_design[f"{name}__{gene}"], atol=2e-6, rtol=2e-6)
    historical_mlp = pd.read_csv(historical_mlp)
    source_mlp = historical_mlp.set_index(["model", "gene_id", "seed"], verify_integrity=True)
    for row in mlp[mlp.model.isin(HISTORICAL_MLP)].itertuples():
        prior = source_mlp.loc[HISTORICAL_MLP[row.model], row.gene_id, row.seed]
        if row.candidate != prior.candidate or row.refit_epochs != prior.refit_epochs:
            raise ValueError("Historical MLP refit choices differ")
        np.testing.assert_allclose([row.r2, row.mse], [prior.r2, prior.mse], atol=2e-7)
        errors["mlp_r2"] = max(errors["mlp_r2"], abs(float(row.r2) - float(prior.r2)))
    old.to_csv(paths["tables"] / "phase4_reference_per_gene.csv", index=False)
    historical_mlp.to_csv(paths["tables"] / "phase6_reference_per_gene.csv", index=False)
    return verification | {
        "matched_distal_only_ridges_replayed": int(original_distal.gene_id.nunique()),
        "maximum_recomputed_metric_difference": errors,
    }


def metric_tables(ridge, mlp, paths):
    metrics = pd.concat(
        [ridge.assign(estimator="Ridge"), mlp.assign(estimator="MLP")], ignore_index=True
    )
    family = metrics.model.str.extract(r"^(.*-(?:random|permuted))-(\d+)$")
    metrics["family"] = family[0].fillna(metrics.model)
    metrics["control_seed"] = family[1].fillna(-1).astype(int)
    before = metrics.set_index(["estimator", "model", "gene_id", "seed"], verify_integrity=True)
    rna = before.xs("RNA", level="model").r2
    metrics = metrics.join(
        rna.rename("rna_r2"), on=["estimator", "gene_id", "seed"], validate="many_to_one"
    )
    metrics["delta_r2_vs_rna"] = metrics.r2 - metrics.rna_r2
    original = before.r2.to_dict()
    metrics["original_distal_r2"] = [
        original.get((e, f"{model.split('-')[0]}-original", gene, seed), np.nan)
        for e, model, gene, seed in zip(
            metrics.estimator, metrics.model, metrics.gene_id, metrics.seed, strict=True
        )
    ]
    metrics["delta_r2_vs_original_distal"] = metrics.r2 - metrics.original_distal_r2
    metrics.to_csv(paths["tables"] / "per_gene_seed_metrics.csv", index=False)
    by_gene = (
        metrics.groupby(["estimator", "family", "gene_id"])
        .agg(
            n_runs=("r2", "count"),
            mean_r2=("r2", "mean"),
            sd_r2=("r2", "std"),
            mean_mse=("mse", "mean"),
            sd_mse=("mse", "std"),
            mean_delta_vs_rna=("delta_r2_vs_rna", "mean"),
            mean_delta_vs_original=("delta_r2_vs_original_distal", "mean"),
        )
        .reset_index()
    )
    by_gene.to_csv(paths["tables"] / "gene_comparison.csv", index=False)
    runs = (
        metrics.groupby(["estimator", "family", "model", "control_seed", "seed"])
        .agg(
            n_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            delta_vs_rna=("delta_r2_vs_rna", "mean"),
            delta_vs_original=("delta_r2_vs_original_distal", "mean"),
        )
        .reset_index()
    )
    runs.to_csv(paths["tables"] / "per_run_comparison.csv", index=False)
    full = runs[runs.n_genes.eq(metrics.gene_id.nunique())]
    aggregate = (
        full.groupby(["estimator", "family"])
        .agg(
            n_full_runs=("mean_r2", "size"),
            mean_r2=("mean_r2", "mean"),
            sd_r2=("mean_r2", "std"),
            min_r2=("mean_r2", "min"),
            max_r2=("mean_r2", "max"),
            median_r2=("median_r2", "mean"),
            mean_mse=("mean_mse", "mean"),
            delta_vs_rna=("delta_vs_rna", "mean"),
            sd_delta_vs_rna=("delta_vs_rna", "std"),
            delta_vs_original=("delta_vs_original", "mean"),
        )
        .reset_index()
    )
    aggregate.to_csv(paths["tables"] / "aggregate_comparison.csv", index=False)
    runs[~runs.family.isin(PRIMARY)].to_csv(paths["tables"] / "control_comparison.csv", index=False)
    return aggregate


def selected_cv(rna, folds, ridge_choices, ridge_cv, mlp_choices, mlp_cv, paths):
    ridge = ridge_cv.merge(
        ridge_choices[["model", "gene_id", "alpha"]],
        on=["model", "gene_id", "alpha"],
        validate="many_to_one",
    )
    ridge = ridge.assign(estimator="Ridge", seed=-1)
    target_ss = [
        {
            "fold": fold,
            "gene_id": gene,
            "tss": np.sum((rna.y[query, j] - rna.y[query, j].mean()) ** 2),
        }
        for fold, (_, query) in enumerate(folds)
        for j, gene in enumerate(rna.targets)
    ]
    match = ["model", "gene_id", "seed", "candidate"]
    mlp = mlp_cv.merge(mlp_choices[match], on=match, validate="many_to_one").merge(
        pd.DataFrame(target_ss), on=["fold", "gene_id"], validate="many_to_one"
    )
    mlp["mse"] = mlp.query_sse / mlp.n_query
    mlp["r2"] = 1 - mlp.query_sse / mlp.tss.where(mlp.tss > 0)
    mlp["estimator"] = "MLP"
    scores = pd.concat([ridge, mlp], ignore_index=True)
    scores.to_csv(paths["tables"] / "selected_cv_fold_metrics.csv", index=False)
    scores.groupby(["estimator", "model", "gene_id"]).agg(
        n_fold_seed_rows=("r2", "count"),
        mean_fold_r2=("r2", "mean"),
        sd_fold_seed_r2=("r2", "std"),
        mean_fold_mse=("mse", "mean"),
        sd_fold_seed_mse=("mse", "std"),
    ).reset_index().to_csv(paths["tables"] / "cv_variability.csv", index=False)


def link_stability(links, paths):
    rows = []
    for gene in sorted({row["gene_id"] for row in links}):
        blocks = {row["fold"]: row for row in links if row["gene_id"] == gene}
        for key in ["original", "count_matched", "revised"]:
            for i, j in combinations(sorted(k for k in blocks if k >= 0), 2):
                a, b = set(blocks[i][key]), set(blocks[j][key])
                rows.append(
                    {
                        "gene_id": gene,
                        "method": key,
                        "fold_a": i,
                        "fold_b": j,
                        "n_a": len(a),
                        "n_b": len(b),
                        "intersection": len(a & b),
                        "union": len(a | b),
                        "jaccard": len(a & b) / len(a | b) if a | b else np.nan,
                    }
                )
    pair = pd.DataFrame(rows)
    entry = (
        pair.groupby(["gene_id", "method"])
        .agg(
            evaluable_fold_pairs=("jaccard", "count"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            min_jaccard=("jaccard", "min"),
        )
        .reset_index()
    )
    pair.to_csv(paths["tables"] / "link_stability_fold_pairs.csv", index=False)
    entry.to_csv(paths["tables"] / "link_stability.csv", index=False)
    return entry


def figures(aggregate, stability, paths):
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    families = [
        ("Global", "Global ATAC"),
        ("P", "Promoter"),
        ("D-original", "Original distal"),
        ("D-count-matched", "Original distal, matched count"),
        ("D-revised", "Co-accessible distal"),
        ("D-aggregate", "Aggregated co-accessible distal"),
        ("PD-original", "Promoter + original distal"),
        ("PD-count-matched", "Promoter + original, matched count"),
        ("PD-revised", "Promoter + co-accessible distal"),
        ("PD-aggregate", "Promoter + aggregated distal"),
        ("PD-random", "Promoter + matched random peaks"),
        ("PD-permuted", "Promoter + permuted distal"),
        ("P-depth", "Promoter + depth"),
        ("RNA-depth", "Depth only"),
    ]
    colors = {"Ridge": "#4E6273", "MLP": "#007C76"}
    fig, ax = plt.subplots(figsize=(8.5, 6.2), layout="constrained")
    y = np.arange(len(families))
    for offset, est in zip([-0.14, 0.14], colors, strict=True):
        data = (
            aggregate[aggregate.estimator.eq(est)].set_index("family").loc[[f for f, _ in families]]
        )
        ax.errorbar(
            data.delta_vs_rna,
            y + offset,
            xerr=data.sd_delta_vs_rna.fillna(0),
            fmt="o",
            capsize=2.5,
            markersize=4.5,
            color=colors[est],
            label=est,
        )
    ax.set(
        yticks=y,
        yticklabels=[label for _, label in families],
        xlabel="Mean validation ΔR² relative to RNA only",
    )
    ax.invert_yaxis()
    ax.axvline(0, lw=0.8, color="#6E6E6E", zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2, frameon=False)
    save_figure(fig, paths["figures"] / "01_regulatory_prediction")

    links = pd.read_csv(paths["tables"] / "candidate_links.csv").query("fold == -1")
    diagnostics = pd.read_csv(paths["tables"] / "feature_diagnostics.csv").query("fold == -1")
    fig, axes = plt.subplots(2, 2, figsize=(9.3, 6), layout="constrained")
    old, new, small = "#657681", "#007C76", "#A6643D"
    measures = {
        "Original": links[links.original_rank.notna()],
        "Original, matched count": links[links.count_matched_original_rank.notna()],
        "Co-accessible": links[links.revised_rank.notna()],
    }
    for (label, values), color in zip(measures.items(), [old, small, new], strict=True):
        n = len(values)
        for ax, field, transform in [
            (axes[0, 0], "tss_distance_bp", 0.001),
            (axes[0, 1], "cell_prevalence", 100),
        ]:
            if n:
                ax.step(
                    np.sort(values[field]) * transform,
                    np.arange(1, n + 1) / n,
                    where="post",
                    label=label,
                    color=color,
                )
    axes[0, 0].set(xlabel="Distance to nearest TSS (kb)", ylabel="Cumulative link fraction")
    axes[0, 1].set(xlabel="Training cells with detected peak (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    genes = diagnostics.gene_id.unique().tolist()
    for (model, color), offset in zip(
        [("D-original", old), ("D-revised", new)], [-0.18, 0.18], strict=True
    ):
        values = diagnostics[diagnostics.model.eq(model)].set_index("gene_id")
        axes[1, 0].bar(
            np.arange(len(genes)) + offset,
            values.loc[genes, "retained_distal_links"],
            width=0.34,
            color=color,
        )
    axes[1, 0].set(ylabel="Retained distal links")
    for method, color in zip(
        ["original", "count_matched", "revised"], [old, small, new], strict=True
    ):
        values = stability[stability.method.eq(method)].set_index("gene_id")
        axes[1, 1].plot(
            genes, values.loc[genes, "mean_jaccard"], marker="o", markersize=3, lw=0.8, color=color
        )
    axes[1, 1].set(ylim=(0, 1), ylabel="Mean training-fold Jaccard")
    for ax in axes[1]:
        ax.set_xticks(np.arange(len(genes)), genes, rotation=42, ha="right")
    save_figure(fig, paths["figures"] / "02_link_coverage_and_stability")
