"""Validation-only scientific figures and executed baseline report."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cisreg.models.phase3_baselines import MODELS
from cisreg.phase1 import _markdown_table

COLORS = dict(
    zip(MODELS, ["#888888", "#2773a4", "#2f865b", "#b98b40", "#8b67ad", "#bd4e4e"], strict=True)
)


def figures(paths, metrics, predictions, config):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
            "pdf.fonttype": 42,
        }
    )
    primary = metrics[metrics.experiment.eq("primary")]
    change = primary[primary.task.eq("delta_expression")]
    genes = list(change.gene_id.unique())
    pred = predictions[predictions.experiment.eq("primary")]

    def save(fig, name):
        fig.savefig(paths["figures"] / f"{name}.png", bbox_inches="tight")
        fig.savefig(paths["figures"] / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    data = change.pivot(index="gene_id", columns="model", values="r2").loc[genes, list(MODELS)]
    bound = max(1.0, float(np.abs(data.to_numpy()).max()))
    im = ax.imshow(data, aspect="auto", cmap="RdBu", vmin=-bound, vmax=bound)
    ax.set(
        xticks=range(len(MODELS)),
        xticklabels=MODELS,
        yticks=range(10),
        yticklabels=genes,
        title="Validation R² · inferred expression change · primary cross-fitted training labels",
    )
    for i in range(10):
        for j in range(len(MODELS)):
            ax.text(
                j,
                i,
                f"{data.iloc[i, j]:.4f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(data.iloc[i, j]) > 0.65 * bound else "black",
            )
    fig.colorbar(im, ax=ax, label="Gene-wise validation R² (negative values retained)")
    save(fig, "01_per_gene_change_r2")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, task, title in zip(
        axes,
        ["delta_expression", "future_expression"],
        ["Inferred change", "Inferred future"],
        strict=True,
    ):
        group = (
            primary[primary.task.eq(task)]
            .groupby("model")
            .r2.agg(["mean", "median"])
            .loc[list(MODELS)]
        )
        x = np.arange(len(MODELS))
        ax.bar(
            x - 0.18,
            group["mean"],
            width=0.36,
            color=[COLORS[m] for m in MODELS],
            label="Mean gene-wise R²",
        )
        ax.scatter(
            x + 0.18, group["median"], marker="D", color="black", s=22, label="Median gene-wise R²"
        )
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xticks=x, xticklabels=MODELS, ylabel="Validation R²", title=title)
        ax.tick_params(axis="x", rotation=35)
    axes[0].legend(fontsize=8)
    save(fig, "02_aggregate_r2")

    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    data = change.pivot(index="gene_id", columns="model", values="mse").loc[genes, list(MODELS)]
    for j, model in enumerate(MODELS):
        ax.bar(
            np.arange(10) + (j - 2.5) * 0.13,
            data[model],
            width=0.13,
            label=model,
            color=COLORS[model],
        )
    ax.set(
        xticks=range(10),
        xticklabels=genes,
        ylabel="Validation MSE (log-expression change squared)",
        title="Per-gene error against inferred change targets",
    )
    ax.set_yscale("log")
    ax.set_ylabel("Validation MSE (log-expression change squared; log scale)")
    ax.legend(ncol=6, fontsize=8)
    save(fig, "03_per_gene_change_mse")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for column, gene in enumerate(config["representative_genes"]):
        for row, task in enumerate(["delta_expression", "future_expression"]):
            ax = axes[row, column]
            for model in ["M1", "M2", "M4"]:
                values = pred[pred.gene_id.eq(gene) & pred.task.eq(task) & pred.model.eq(model)]
                ax.scatter(
                    values.observed_inferred_target,
                    values.prediction,
                    s=5,
                    alpha=0.35,
                    label=model,
                    c=COLORS[model],
                    rasterized=True,
                )
            lower, upper = (
                values.observed_inferred_target.min(),
                values.observed_inferred_target.max(),
            )
            ax.plot([lower, upper], [lower, upper], color="black", lw=0.7, ls="--")
            ax.set(
                title=f"{gene} · {'change' if row == 0 else 'future'}",
                xlabel="Inferred target",
                ylabel="Validation prediction",
            )
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Prespecified representative genes · inferred labels, not observed future states")
    save(fig, "04_target_prediction_scatter")

    def performance_pair(first, second, filename, title):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
        for ax, task in zip(axes, ["delta_expression", "future_expression"], strict=True):
            values = primary[primary.task.eq(task)].pivot(
                index="gene_id", columns="model", values="r2"
            )
            for position, gene in enumerate(genes):
                ax.scatter(
                    values.loc[gene, first],
                    values.loc[gene, second],
                    s=34,
                    color=plt.get_cmap("tab10")(position),
                    label=gene,
                )
            lo = min(values[first].min(), values[second].min(), 0) - 0.04
            ax.plot([lo, 1], [lo, 1], color="black", ls="--", lw=0.7)
            ax.set(
                xlabel=f"{first} validation R²",
                ylabel=f"{second} validation R²",
                title="Inferred change" if task == "delta_expression" else "Inferred future",
            )
        fig.suptitle(title)
        fig.legend(
            *axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=5, fontsize=8
        )
        save(fig, filename)

    performance_pair(
        "M1", "M2", "05_rna_increment", "Adding RNA context beyond current target-gene expression"
    )
    performance_pair(
        "M2", "M3-spline", "06_pseudotime_rna", "Frozen pseudotime control versus RNA context"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, task in zip(axes, ["delta_expression", "future_expression"], strict=True):
        values = (
            primary[primary.task.eq(task)]
            .pivot(index="gene_id", columns="model", values="r2")
            .loc[genes]
        )
        for model in ["M1", "M2", "M3-spline", "M4"]:
            ax.plot(range(10), values[model], "o-", lw=1, ms=4, label=model, c=COLORS[model])
        ax.set(
            xticks=range(10),
            xticklabels=genes,
            ylabel="Validation R²",
            title="Inferred change" if task == "delta_expression" else "Inferred future",
        )
        ax.tick_params(axis="x", rotation=45)
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Circularity controls · M4 combines pseudotime and current expression · M5 excluded"
    )
    save(fig, "07_circularity_controls")

    fig, axes = plt.subplots(2, 5, figsize=(15, 6.4), layout="constrained")
    for ax, gene in zip(axes.flat, genes, strict=True):
        for model in ["M1", "M2", "M3-spline", "M4"]:
            values = pred[
                pred.gene_id.eq(gene) & pred.task.eq("delta_expression") & pred.model.eq(model)
            ]
            ax.scatter(
                values.pseudotime,
                values.residual,
                s=3,
                alpha=0.25,
                c=COLORS[model],
                label=model,
                rasterized=True,
            )
        ax.axhline(0, color="black", lw=0.7)
        ax.set(title=gene, xlabel="Frozen inferred pseudotime", ylabel="Inferred change residual")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Validation residuals against inferred change targets · all ten genes")
    save(fig, "08_residual_pseudotime")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    future = primary[primary.task.eq("future_expression")]
    values = future.pivot(index="gene_id", columns="model", values="r2").loc[genes, list(MODELS)]
    im = axes[0].imshow(values, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    axes[0].set(
        xticks=range(len(MODELS)),
        xticklabels=MODELS,
        yticks=range(10),
        yticklabels=genes,
        title="Inferred future-expression validation R²",
    )
    axes[0].tick_params(axis="x", rotation=35)
    fig.colorbar(im, ax=axes[0], fraction=0.035)
    for model in ["M1", "M2", "M3-spline", "M4"]:
        group = future[future.model.eq(model)].set_index("gene_id").loc[genes]
        axes[1].plot(range(10), group.mse, "o-", lw=1, label=model, c=COLORS[model])
    axes[1].set(
        xticks=range(10),
        xticklabels=genes,
        ylabel="Validation MSE (log expression squared)",
        title="Secondary task · inferred future expression",
    )
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(fontsize=8)
    save(fig, "09_future_expression")


def report(paths, manifest):
    metrics = pd.read_csv(paths["tables"] / "per_gene_metrics.csv")
    aggregate = pd.read_csv(paths["tables"] / "baseline_metrics.csv")
    comparison = pd.read_csv(paths["tables"] / "model_comparison.csv")
    identity = pd.read_csv(paths["tables"] / "exact_construction_diagnostic.csv")
    configs = pd.read_csv(paths["tables"] / "selected_configurations.csv")
    coefficients = metrics[
        metrics.experiment.eq("primary") & metrics.model.isin(["M1", "M2", "M4"])
    ][["gene_id", "task", "model", "current_expression_coefficient"]]
    validation_path = paths["metrics"] / "phase3_validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    complete = validation.get("status") == "passed"
    primary = metrics[metrics.experiment.eq("primary")]
    gains = comparison[comparison.experiment.eq("primary") & comparison.model.eq("M2")][
        ["task", "gene_id", "r2_gain_vs_M1", "mse_reduction_vs_M1"]
    ]
    observed = []
    for task in ["delta_expression", "future_expression"]:
        rows = primary[primary.task.eq(task)]
        means = rows.groupby("model").r2.mean()
        rna = rows[rows.model.eq("M2")].sort_values("r2")
        increment = gains[gains.task.eq(task)].r2_gain_vs_M1.mean()
        observed.append(
            f"For {task}, mean gene-wise R² is {means['M1']:.6f} for M1, "
            f"{means['M2']:.6f} for M2 (mean gain {increment:.6f}), "
            f"{means['M3-spline']:.6f} for M3-spline and {means['M4']:.6f} for M4. "
            f"The lowest M2 gene is {rna.iloc[0].gene_id} ({rna.iloc[0].r2:.6f}); "
            f"the highest is {rna.iloc[-1].gene_id} ({rna.iloc[-1].r2:.6f})."
        )
    sensitivity_changes = []
    for experiment in ["full_reference", "recovered_PCA"]:
        for task in ["delta_expression", "future_expression"]:
            p = aggregate[aggregate.experiment.eq("primary") & aggregate.task.eq(task)]
            s = aggregate[aggregate.experiment.eq(experiment) & aggregate.task.eq(task)]
            joined = s.merge(p, on="model", suffixes=("_sensitivity", "_primary"))
            for row in joined.itertuples():
                sensitivity_changes.append(
                    {
                        "experiment": experiment,
                        "task": task,
                        "model": row.model,
                        "mean_r2_change": row.mean_r2_sensitivity - row.mean_r2_primary,
                        "mean_mse_change": row.mean_mse_sensitivity - row.mean_mse_primary,
                    }
                )
    texts = [
        "# Phase 3: RNA Baselines and Circularity Controls",
        "",
        "Status: **"
        + ("COMPLETE" if complete else "EXECUTED; independent validation pending")
        + "**. "
        "All reported model results are held-out **validation** agreement with constructed labels. "
        "No Phase 3 test-content reads or final test metrics occurred.",
        "",
        "## Experimental setup",
        "",
        "The unchanged recovered TAC-1 to Hair Shaft-cuticle.cortex "
        "trajectory defines the ten-gene "
        "experiment at horizon 0.10. Regression uses exactly 3,000 "
        "supported training and 633 supported "
        "validation cells per gene for each task and every model. All "
        "3,083 training cells contribute "
        "to final unsupervised RNA PCA, including 83 cells without supported regression labels. "
        "No cells or difficult genes were removed based on performance. No trajectory, target-gene "
        "list, frozen partitions or primary targets were regenerated.",
        "",
        "Genes: " + ", ".join(manifest["selected_genes"]) + ".",
        "",
        "Targets retain their full-library-normalized log-expression scale: "
        "future_expression=mu_g(t+0.10), and delta_expression=mu_g(t+0.10)-current_expression. "
        "Counts are normalized over all 23,296 measured genes to 10,000 and log1p once, before "
        "feature exclusion. Current expression was checked against Stage 2B values.",
        "",
        "## Models and training-only selection",
        "",
        "M0 predicts the training target mean. M1 is "
        "current-gene-expression ridge. Primary M2 adds "
        "30 RNA PCs excluding all ten targets from HVG/PCA features. M3-linear uses pseudotime; "
        "M3-spline uses a cubic pseudotime spline. M4 adds current expression to that spline. "
        "Branch identity is constant and omitted as a redundant column. M5 reconstructs the "
        "known reference/fold identity and is excluded from learned rankings.",
        "",
        "Five saved population-stratified reference folds are shared across genes and tasks. Each "
        "inner PCA excludes the fold's query expression, using the remaining training cells and "
        "the same 2,000-HVG/30-PC protocol. Unsupported training cells "
        "remain eligible for unsupervised "
        "PCA. Scalers and quantile spline knots fit only fold training "
        "rows. Final PCA reconstructs "
        "the saved numeric states; no whole-dataset exploratory embedding is used.",
        "",
        "Ridge alpha grid: 0.01, 0.1, 1, 10, 100, 1000. Cubic spline knot counts: 3, 5, 7, 9; "
        "bias basis omitted; linear feature extrapolation. Selection minimizes pooled training-CV "
        "MSE separately for each gene/model/task, with numerical ties favoring fewer knots then "
        "larger alpha. Labels are not standardized. Scikit-learn Ridge uses deterministic SVD. "
        "All fitted models, configurations and preprocessing are hashed before validation access. "
        "M3 variants are both retained; no validation winner replaces a prespecified model.",
        "",
        "CV is conditional on the frozen Stage 2B trajectory, gene "
        "selection and constructed labels. "
        "Refitting inner-fold predictors does not cross-fit those earlier decisions or remove "
        "cross-fold dependence already present in Stage 2B reference labels.",
        "",
        _markdown_table(configs),
        "",
        "## Executed validation results",
        "",
        "R² uses the validation target mean in its denominator. A training-mean M0 prediction "
        "therefore need not score exactly zero. Negative R² is preserved. Undefined correlations "
        "for constant M0 predictions remain null with explicit reasons. Gene-wise metrics are "
        "aggregated with equal gene weight, separately by target and "
        "experiment; no pooled-gene R² is used.",
        "",
        _markdown_table(aggregate),
        "",
        *observed,
        "",
    ]
    for task in ["delta_expression", "future_expression"]:
        texts += [
            "### " + task.replace("_", " "),
            "",
            _markdown_table(
                primary[primary.task.eq(task)]
                .pivot(index="gene_id", columns="model", values="r2")
                .reset_index()
            ),
            "",
        ]
    texts += [
        "Incremental RNA context beyond current expression:",
        "",
        _markdown_table(gains),
        "",
        "Full per-gene R²/MSE/MAE/Pearson/Spearman, denominators, current-expression coefficients "
        "and paired improvements against primary M1/M2 are in the tables. Models were fitted "
        "separately for each gene and target; regularization and spline complexity may differ.",
        "",
        "## Circularity and interpretation",
        "",
        "For a known saved reference/fold, pseudotime and branch determine inferred future means. "
        "Current expression then determines change by subtraction. M4 "
        "approximates this mathematical "
        "construction with a spline and learned current-expression coefficient. High agreement is "
        "therefore compatible with target construction and cannot establish biological forecasting "
        "or independent ATAC information conditional on those RNA-derived variables.",
        "",
        _markdown_table(coefficients),
        "",
        "The executed comparison shows a strong arithmetic contribution: current-expression-only "
        "regression agrees much more closely with change than with future-expression labels. "
        "Pseudotime splines show the opposite pattern. Combining pseudotime and current expression "
        "in M4 nearly reconstructs change labels, as expected from their definition. These are "
        "properties of the constructed task, not evidence for forecasted observed futures.",
        "Dlx3 illustrates the distinction: its high change-target agreement coexists with much "
        "weaker RNA-context future-expression agreement. Its modest, uneven reference trend was "
        "already flagged in Stage 2B. Differences in R² between the two tasks also reflect "
        "different target variances; M2's mean squared errors are similar across the two tasks.",
        "",
        "In the change task, M1 can benefit directly from the negative-current-expression term; "
        "compare its coefficient and performance with the future task rather than interpreting "
        "that advantage as recovered dynamic regulation. M3-spline "
        "measures pseudotime-only agreement; "
        "M2-minus-M1 quantifies added RNA context. Poor M2 performance is not evidence that ATAC "
        "contains the missing information.",
        "",
        "M5 maximum absolute reconstruction errors (construction identity, not generalization):",
        "",
        _markdown_table(
            identity.groupby(["partition", "gene_id"])[
                ["future_max_absolute_error", "change_max_absolute_error"]
            ]
            .max()
            .reset_index()
        ),
        "",
        "## Reference and PCA sensitivities",
        "",
        "The primary model uses Stage 2B out-of-fold training reference labels; validation labels "
        "use its frozen full-training reference. The full-reference sensitivity substitutes "
        "full-training-reference labels on exactly the same 3,000 training cells, preserving "
        "features and primary hyperparameters. Validation labels remain"
        " unchanged. These sensitivity "
        "labels are separate derived artifacts and do not overwrite primary targets.",
        "",
        _markdown_table(pd.read_csv(paths["tables"] / "reference_label_mismatch.csv")),
        "",
        "The recovered-PCA sensitivity uses its original saved 30-PC state, with equivalent "
        "inner-fold refitting and separate alpha selection. Target contributions:",
        "",
        _markdown_table(pd.read_csv(paths["tables"] / "pca_target_contributions.csv")),
        "",
        "The aggregate sensitivity results above separate label-reference mismatch and direct "
        "target-gene inclusion in RNA context. Differences are descriptive validation results; "
        "they do not revise the frozen primary experiment.",
        "",
        _markdown_table(pd.DataFrame(sensitivity_changes)),
        "",
        "Full-reference label fitting changes the aggregate results only slightly here; it "
        "does not explain the main RNA-versus-pseudotime differences. Retaining target genes in "
        "the recovered PCA improves M2 modestly, so direct target inclusion is reported as a "
        "representation sensitivity rather than a new primary result. Neither comparison "
        "isolates a causal source of model error.",
        "",
        "## Test isolation, preservation and validation",
        "",
        manifest["planning_access_exception"],
        "",
        "During implementation/execution the allowlisted loader admits training and validation "
        "only. An additional audit guard rejects opens of actual test payloads; test metadata "
        "manifests may be read for preservation. Test payload sizes, inode/device, modification "
        "and change times were unchanged; their recorded historical hashes were carried forward "
        "without reading payload bytes. Prior raw/Phase 1/failed Phase 2/recovery/Stage 2B content "
        "checksums and recorded historical code hashes were verified. Old phase runners/validators "
        "were not rerun because they reopen test targets or compare the expanded code inventory.",
        "",
        f"Fitted final baseline instances: {manifest['n_fitted_baselines']} (120 primary, 120 "
        "full-reference sensitivity, 20 recovered-PCA sensitivity), plus inner-CV fits. "
        f"Independent validation: `{validation.get('status', 'pending')}`.",
        "",
    ]
    for check in validation.get("checks", []):
        texts += [f"- `{check['command']}`: exit {check['returncode']}."]
    texts += [
        "",
        "Synthetic tests cover adversarial held-out mutations, fitting/scaling/PCA isolation, "
        "metric definitions and negative R², identity alignment, "
        "support arithmetic, and denied test "
        "access. The independent validator reopens saved trusted models"
        " and reproduces predictions, "
        "CV selections, metrics, exact identities and preservation. "
        "Figure review and cache evidence "
        "are recorded separately. Artifacts are capped at 5 MiB each for version control.",
        "",
        "## Figures",
        "",
    ]
    for path in sorted(paths["figures"].glob("*.png")):
        texts += [f"![{path.stem.replace('_', ' ')}](../../results/phase3/figures/{path.name})", ""]
    texts += [
        "## Limitations and final-project direction",
        "",
        "These cross-sectional cells have inferred RNA pseudotime, annotation-conditioned lineage "
        "membership and deterministic reference-mean targets. "
        "Validation projection is approximate, "
        "gene/trajectory decisions use training RNA, and no verified biological replicate field "
        "supports replicate-held-out inference. Reference cross-fitting does not make the full "
        "pipeline independent. Validation performance is preliminary and no confirmatory test "
        "evaluation has occurred.",
        "",
        "Promoter ATAC is **deferred** because no local validated TSS annotation/assembly mapping "
        "exists. Later work should verify assembly and ±2 kb promoters,"
        " evaluate distal associations "
        "and training-fitted global ATAC context under matched RNA baselines, then consider "
        "donor-held-out bone marrow using verified donors. Joint "
        "trajectory sensitivity or observed "
        "time/perturbation outcomes are needed to assess independent dynamic biology. These are "
        "future analyses, not results from this phase.",
        "",
        "## Reproduction and artifacts",
        "",
        "```bash",
        "source .venv/bin/activate",
        "python -m cisreg.phase3",
        "python scripts/validate_phase3_outputs.py --checks",
        "python -m ruff check .",
        "python -m ruff format --check .",
        "python -m pytest",
        "python -m pip check",
        "```",
        "",
        "Valid fingerprinted reruns reuse completed Phase 3 outputs. `--rebuild` rebuilds Phase 3 "
        "only; earlier phases remain immutable. Numeric preprocessing state, trusted fitted pickle "
        "models, CV tables, predictions and manifests live under ignored "
        "`data/interim/mouse_skin/phase3/`. Small tables, metrics and PNG/PDF figures live under "
        "`results/phase3/`. No dataset/annotation download, MLP, ATAC "
        "model, Git commit or push occurs.",
        "",
    ]
    paths["report"].write_text("\n".join(texts))
