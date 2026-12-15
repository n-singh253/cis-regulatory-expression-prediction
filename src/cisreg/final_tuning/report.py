"""Publication figures and a report assembled from independently checked predictions."""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from cisreg.final_tuning.features import DATASETS

NAMES = {"mouse": "Mouse skin", "human": "Human bone marrow", "panel": "Mouse 250-gene panel"}
TEAL = "#137d73"
PURPLE = "#654d9e"
GRAY = "#687785"
ORANGE = "#b65a26"
CV = "training_cv"
VAL = "historical_validation_exploratory"


def save(fig, target, stem):
    fig.savefig(target / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(target / f"{stem}.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(out, summary, per_fold, deltas, expanded):
    directory = out / "figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "axes.labelsize": 9,
        }
    )
    labels = ["RNA", "RNA + depth", "Global ATAC", "Local ATAC", "Promoter + aggregated distal"]
    keys = ["rna/common", "depth/common", "global/common", "local/common", "aggregate/common"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained", sharey=True)
    for ax, (dataset, title) in zip(axes, NAMES.items(), strict=True):
        block = summary[(summary.dataset == dataset) & (summary.section == CV)].set_index("model")
        ridge = block.loc[keys]
        row = np.arange(len(labels))
        ax.errorbar(
            ridge.mean_r2,
            row,
            xerr=ridge.sd_r2 / ridge.n_folds**0.5,
            fmt="o",
            color=TEAL,
            capsize=2,
            label="Ridge",
        )
        if dataset != "panel":
            neural = block.loc[
                [
                    "neural/early/rna/ensemble",
                    "neural/early/depth/ensemble",
                    "neural/early/global/ensemble",
                    "neural/struct-gate/aggregate/ensemble",
                ]
            ]
            ax.errorbar(
                neural.mean_r2,
                row[[0, 1, 2, 4]] + 0.17,
                xerr=neural.sd_r2 / neural.n_folds**0.5,
                fmt="s",
                color=PURPLE,
                capsize=2,
                label="Neural",
            )
        ax.set(yticks=row, yticklabels=labels, xlabel="Mean training-CV gene-wise R²", title=title)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[0].legend(loc="best", frameon=False)
    save(fig, directory, "01_model_comparison")

    comparisons = [
        "depth",
        "perm-503-vs-depth",
        "perm-521-vs-depth",
        "random-401-vs-depth",
        "random-419-vs-depth",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.8), layout="constrained", sharey=True)
    for ax, (dataset, family) in zip(
        axes.flat,
        [
            ("mouse", "ridge_global"),
            ("human", "ridge_global"),
            ("mouse", "early"),
            ("human", "early"),
        ],
        strict=True,
    ):
        frame = deltas.loc[
            (deltas.dataset == dataset) & (deltas.section == CV) & (deltas.family == family)
        ]
        fold = frame.groupby(["comparison", "fold"]).delta_r2.mean()
        for i, kind in enumerate(comparisons):
            values = fold.loc[kind].to_numpy()
            ax.scatter(
                values, np.full(len(values), i), color=TEAL if i == 0 else GRAY, alpha=0.6, s=15
            )
            ax.scatter(values.mean(), i, marker="D", color=ORANGE, s=28, zorder=3)
        ax.axvline(0, color="#303030", lw=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set(
            yticks=np.arange(5),
            yticklabels=[
                "Observed",
                "Permutation 503",
                "Permutation 521",
                "Random 401",
                "Random 419",
            ],
            xlabel="ΔR² relative to optimized RNA + depth",
            title=f"{NAMES[dataset]} · {'ridge' if family == 'ridge_global' else 'MLP'}",
        )
    axes[0, 0].invert_yaxis()
    fig.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=GRAY, label="Fold or donor"),
            Line2D([], [], marker="D", linestyle="none", color=ORANGE, label="Mean"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    save(fig, directory, "02_matched_controls")

    panel = deltas.loc[
        (deltas.dataset == "panel")
        & deltas.family.isin(["ridge_global", "ridge_local", "ridge_aggregate"])
        & deltas.comparison.eq("depth")
    ]
    panel_gene = panel.groupby(["section", "family", "gene"], as_index=False).delta_r2.mean()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained", sharex=True, sharey=True)
    for ax, section in zip(axes, (CV, VAL), strict=True):
        for name, color in (
            ("ridge_global", TEAL),
            ("ridge_local", PURPLE),
            ("ridge_aggregate", ORANGE),
        ):
            values = np.sort(
                panel_gene.loc[
                    (panel_gene.section == section) & (panel_gene.family == name), "delta_r2"
                ]
            )
            ax.step(
                values,
                np.arange(1, len(values) + 1) / max(1, len(values)),
                where="post",
                color=color,
                label=name.replace("ridge_", "").title(),
            )
        ax.axvline(0, color="#333333", lw=0.8)
        ax.set(
            title="Training CV" if section == CV else "Historical validation · exploratory",
            xlabel="Gene-wise ΔR² relative to RNA + depth",
        )
    axes[0].set_ylabel("Cumulative fraction of genes")
    axes[0].legend(frameon=False, loc="lower right")
    save(fig, directory, "03_expanded_gene_effects")

    fig, ax = plt.subplots(figsize=(6.3, 3.2), layout="constrained")
    human = per_fold[(per_fold.dataset == "human") & (per_fold.section == CV)]
    for model, label, color, marker in (
        ("depth/common", "Ridge · RNA + depth", TEAL, "o"),
        ("global/common", "Ridge · RNA + depth + ATAC", GRAY, "o"),
        ("neural/early/depth/ensemble", "MLP · RNA + depth", PURPLE, "s"),
        ("neural/early/global/ensemble", "MLP · RNA + depth + ATAC", ORANGE, "s"),
    ):
        values = human[human.model.eq(model)]
        ax.plot(values.fold, values.fold_r2, marker=marker, ms=4, label=label, color=color)
    ax.set(xlabel="Held training donor", ylabel="Mean gene-wise R²")
    ax.legend(frameon=False, ncol=2, fontsize=8)
    save(fig, directory, "04_human_donors")

    fig, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    for ax, (dataset, title) in zip(axes, NAMES.items(), strict=True):
        frame = pd.read_parquet(out / dataset / "ridge_search_history.parquet")
        data = frame.loc[
            frame.model.isin(["rna", "depth", "global", "local"]) & frame.objective.eq("sse")
        ]
        for model, family in data.groupby("model"):
            curve = family.groupby("penalty").cv_r2.mean()
            ax.plot(curve.index, curve, lw=1.3, label=model)
        ax.set(xscale="log", xlabel="Shared ridge penalty (SSE units)", title=title)
    axes[0].set_ylabel("Mean training-CV gene-wise R²")
    axes[0].legend(frameon=False)
    save(fig, directory, "05_ridge_penalty_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    for ax, dataset in zip(axes, ("mouse", "human"), strict=True):
        data = pd.read_parquet(out / dataset / "neural_search_history.parquet")
        data = data[data.stage.eq("robust") & data.failure.eq("")]
        for prefix, color in (
            ("early", TEAL),
            ("late", GRAY),
            ("gate", PURPLE),
            ("shrink", ORANGE),
            ("struct", "#324d67"),
        ):
            view = data[data.model.str.startswith(prefix)]
            ax.scatter(view.train_r2, view.cv_r2, label=prefix, color=color, s=9, alpha=0.40)
        ax.set(
            xlabel="Refit training gene-wise R²",
            ylabel="Held-fold gene-wise R²",
            title=NAMES[dataset],
        )
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, directory, "06_neural_generalization")


def table(headers, rows):
    return (
        "\n".join(
            [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(["---"] * len(headers)) + " |",
                *["| " + " | ".join(map(str, row)) + " |" for row in rows],
            ]
        )
        + "\n"
    )


def human_history(root):
    history = pd.read_csv(root / "results/phase10/tables/training_selected_fold_summary.csv")
    history = history.groupby(["algorithm", "model"]).mean_r2.mean()
    return history.get(("ridge", "H-depth"), 0.28045), history.get(("mlp", "H-depth"), 0.25683)


def comparison_row(summary, dataset, model):
    subset = summary[summary.dataset.eq(dataset) & summary.model.eq(model)].set_index("section")
    cv = subset.loc[CV]
    val = subset.loc[VAL, "mean_r2"] if VAL in subset.index else np.nan
    return f"{cv.mean_r2:.5f}", f"{cv.sd_r2:.5f}", f"{cv.median_gene_r2:.5f}", f"{val:.5f}"


def report(root, out, registry, summary, per_fold, panel, contrasts, compute, cfg):
    df = contrasts.set_index(["dataset", "section", "family", "comparison"])
    protocol = registry["candidates"]
    keys = ("depth", "perm-503", "perm-521", "random-401", "random-419", "capacity")

    def effect(dataset, family, kind, phase=CV):
        if (dataset, phase, family, kind) not in df.index:
            return "—"
        return f"{df.loc[(dataset, phase, family, kind), 'mean']:+.5f}"

    validation_evaluated = VAL in set(summary.section)
    validation_description = (
        "The 660-cell mouse validation set and human donors 4 and 8 were evaluated "
        "after the joint freeze. These scores are exploratory. "
        if validation_evaluated
        else "Historical validation has yet to be scored. "
    )
    text = [
        "# Final RNA and ATAC optimization\n",
        "All configuration choices used the original training cohorts. "
        + validation_description
        + "The original Phase 14 evaluation remains the project’s confirmatory evidence.\n",
        "## Performance selected in training CV\n",
    ]
    scores = []
    for dataset in DATASETS:
        for label, model in protocol[dataset]["roles"].items():
            scores.append(
                [
                    NAMES[dataset],
                    label.replace("_", " "),
                    model,
                    *comparison_row(summary, dataset, model),
                ]
            )
    text.append(
        table(
            [
                "Cohort",
                "Role",
                "Frozen procedure",
                "CV mean R²",
                "CV fold SD",
                "CV median gene R²",
                "Exploratory R²",
            ],
            scores,
        )
    )
    text.append(
        "Ridge rows use fully nested selection within each outer fold. Family rankings use those "
        "outer scores and are descriptive. Neural candidates were screened and shortlisted on "
        "these same training folds. Early stopping was estimated on a separate fitting-complement "
        "fold, but neural CV performance is selection-conditioned. Human scores average genes "
        "within each held donor and weight each donor equally. Negative R² values enter "
        "all means.\n"
    )
    text.append("## Incremental and ATAC-specific prediction\n")
    rows = []
    for dataset in DATASETS:
        families = ["ridge_global", "ridge_local", "ridge_aggregate"]
        if dataset != "panel":
            families += ["early", "late", "gate", "shrink", "struct-fixed", "struct-gate"]
        for family in families:
            rows.append(
                [
                    NAMES[dataset],
                    family,
                    *(effect(dataset, family, key) for key in keys),
                    effect(dataset, family, "depth", VAL),
                ]
            )
    text.append(
        table(
            [
                "Cohort",
                "Comparison",
                "Observed − depth",
                "Observed − perm 503",
                "Observed − perm 521",
                "Observed − random 401",
                "Observed − random 419",
                "Observed − capacity",
                "Exploratory observed − depth",
            ],
            rows,
        )
    )
    preferred = []
    for dataset in ("mouse", "human"):
        for family in (
            "ridge_global",
            "ridge_local",
            "ridge_aggregate",
            "early",
            "late",
            "gate",
            "shrink",
            "struct-fixed",
            "struct-gate",
        ):
            tests = [float(effect(dataset, family, k)) for k in ("depth", "perm-503", "perm-521")]
            if tests[0] >= cfg["practical_delta_r2"] and min(tests[1:]) > 0:
                preferred.append(f"{NAMES[dataset]} {family}")
    if preferred:
        assessment = (
            "The following comparisons clear the descriptive mean gain benchmark and both "
            f"permutation means in training CV: {', '.join(preferred)}. These mean comparisons "
            "are exploratory and must be read with fold, gene, donor, and validation variation. "
            "They do not establish a generalizable or regulatory-specific advantage."
        )
    else:
        assessment = (
            "No evaluated controlled ridge or neural comparison cleared the +0.005 training-CV "
            "mean gain benchmark while also exceeding both matched permutation means. This "
            "campaign provides inconclusive evidence that ATAC adds useful predictive "
            "information beyond RNA and depth."
        )
    text.append(assessment + "\n")
    mouse = summary[summary.dataset.eq("mouse")].set_index(["section", "model"]).mean_r2
    structured = "neural/struct-gate/aggregate/ensemble"
    standard_depth = protocol["mouse"]["roles"]["mlp_depth"]
    structured_delta = mouse.loc[(CV, structured)] - mouse.loc[(CV, standard_depth)]
    text.append(
        "Structured ATAC increments in the table use the matched structured RNA + depth "
        f"baseline. The mouse gated structured model gained {structured_delta:+.5f} R² "
        "against the strongest RNA + depth model across the evaluated families.\n"
    )
    text.append(
        "Permutations preserve donor, fold side, train-fitted RNA-state cluster and coarse "
        "ATAC-depth bin. They retain recipient depth covariates. Global random controls use "
        "equal-width signed projections of randomly drawn training-covered ATAC peaks. "
        "Local random controls match distal coverage and TSS proximity, with promoter controls "
        "matched by training prevalence. The MLP capacity control adds independent features "
        "at the same selected design dimensionality for a given trial. Two fixed replicates "
        "per control give descriptive sensitivity estimates.\n"
    )
    text.append("## Expanded 250-gene panel\n")
    text.append(
        table(
            [
                "Scope",
                "Model",
                "Genes",
                "Mean ΔR²",
                "Median ΔR²",
                "Fraction improving",
                "Fraction ≥ +0.01",
            ],
            (
                [
                    r.section,
                    r.family,
                    r.genes,
                    f"{r.mean:+.5f}",
                    f"{r.median:+.5f}",
                    f"{r.fraction_positive:.1%}",
                    f"{r.fraction_ge_threshold:.1%}",
                ]
                for r in panel.itertuples(index=False)
            ),
        )
    )
    coeff = pd.read_parquet(out / "panel/ridge_coefficients.parquet")
    coeff = coeff[coeff.fold.eq("final")]
    exclusions = []
    for key in ("ridge_global", "ridge_local", "ridge_aggregate"):
        model = protocol["panel"]["roles"][key]
        block = coeff[coeff.model.eq(model)]
        exclusions.append(
            [
                model,
                f"{np.mean(block.atac_norm <= 1e-6):.1%}",
                f"{block.atac_norm.median():.5g}",
                f"{block.rna_norm.median():.5g}",
            ]
        )
    text.append(
        table(
            [
                "Frozen panel model",
                "ATAC norm ≤ 10⁻⁶",
                "Median ATAC norm",
                "Median RNA + depth norm",
            ],
            exclusions,
        )
    )
    text.append(
        "The 250 targets were frozen before the campaign and all 250 were removed "
        "before constructing RNA context. The gene effect and rank-association tables link "
        "ΔR² to training expression, detection, variance and differentiation-state contrast.\n"
    )
    original_ridge, original_mlp = human_history(root)
    text.extend(
        [
            "## Historical comparison and optimization findings\n",
            "Phase 4 searched six shared ridge alphas. Phase 6 varied width, dropout, learning "
            "rate "
            "and weight decay around a single two-layer MLP. Phase 7 added fold-local "
            "co-accessibility links and matched feature sets. Phase 8 tuned learning rate, "
            "dropout, "
            "decay and correction shrinkage with mostly fixed branch widths. Phase 10 used two "
            "neural candidates and six donor folds. Phase 13 extended shared and separate ridge "
            "penalties and evaluated metacells and the expanded panel. Its separate ATAC penalty "
            "already recovered much of the shared-penalty local loss. "
            "[Phase 4](../../reports/interim/phase4_summary.md) · "
            "[Phase 10](../../reports/interim/phase10/summary.md) · "
            "[Phase 13](../../reports/interim/phase13/summary.md) · "
            "[Phase 14](../../reports/interim/phase14/completion.md) · "
            "[Post-hoc diagnostics](../../posthoc/phase14/findings.md)\n",
            (
                f"On the archived human training-donor folds, historical RNA + depth ridge and MLP "
                f"averaged {original_ridge:.5f} and {original_mlp:.5f} R². "
                "The corresponding historical validation scores were 0.20943 and 0.12801. "
                "Mouse historical validation scored 0.22409 for RNA ridge, 0.21805 for RNA MLP, "
                "0.22618 for RNA + global ATAC ridge and 0.22804 for RNA + global ATAC MLP. "
                "Compare validation with validation above. Historical neural figures average seed "
                "scores, while the tuned primary neural figures score averaged predictions. "
                "[Historical mouse neural comparison]"
                "(../../results/phase6/standard_mlp/tables/aggregate_comparison.csv)\n"
            ),
        ]
    )
    for dataset in ("mouse", "human"):
        chosen = protocol[dataset]["roles"]
        comparative = summary[summary.dataset.eq(dataset) & summary.section.eq(CV)].set_index(
            "model"
        )
        get = comparative.mean_r2.__getitem__
        delta = get(chosen["mlp_depth"]) - get(chosen["ridge_depth"])
        local = get(chosen["ridge_local"]) - get(chosen["ridge_global"])
        aggregate = get(chosen["ridge_aggregate"]) - get(chosen["ridge_global"])
        structured = get(chosen["best_structured"]) - get(chosen["ridge_depth"])
        historic = get(chosen["ridge_depth"]) - get("depth/historical")
        text.append(
            f"- {NAMES[dataset]} RNA + depth ridge changed {historic:+.5f} R² relative to "
            "the nested six-penalty replay. "
            f"RNA + depth MLP minus ridge was {delta:+.5f}. Revised local and aggregated distal "
            f"ridge minus global ridge were {local:+.5f} and {aggregate:+.5f}. The selected "
            f"structured variant minus RNA + depth ridge was {structured:+.5f}."
        )
    text.append(
        "\nThe search varies neural capacity, activation, normalization, learning rate, "
        "optimizer, batch size, regularization and ATAC dimension jointly. Their individual "
        "importance cannot be separated from interactions by this observational search. "
        "The ridge sensitivity curves isolate the shared penalty when features and folds are "
        "fixed. Training and held-fold loss, selected epochs, seed-specific metrics, parameter "
        "counts, weight norms and learned gate/contribution magnitudes are provided for "
        "diagnosing generalization and convergence.\n"
    )
    text.append("## Execution and reproducibility\n")
    text.append(
        table(
            ["Dataset", "Stage", "Fits", "Summed seconds", "Failures"],
            (
                [
                    r.dataset,
                    r.stage,
                    r.fits,
                    f"{r.seconds:.1f}" if np.isfinite(r.seconds) else "—",
                    int(r.failed) if np.isfinite(r.failed) else "—",
                ]
                for r in compute.itertuples(index=False)
            ),
        )
    )
    text.append(
        "Ridge fit counts are candidate–gene solutions sharing eigendecompositions, "
        "with separate Elastic Net fits. Robust neural trials include one extra "
        "fitting-complement early-stopping fit each. Summed task durations overlap across "
        "workers. The panel search was bounded to ridge and Elastic Net. No independent "
        "per-gene neural search was run for the expanded panel.\n"
        "\nThe standard and structured neural candidates use a shared RNA encoder across targets. "
        "Structured variants retain separate promoter and distal branches and gene-specific "
        "correction heads, with fixed or RNA-conditioned fusion. This differs from the archived "
        "target-by-target neural training and is part of the architectural comparison. "
        "Peak coordinates and revised co-accessibility rules were inherited, with "
        "coverage and retained links recomputed on fitting cells. "
        "The bounded local Elastic Net profiles out a ridge-penalized RNA + depth block "
        "and sparsifies the local ATAC block.\n"
    )
    text.append("## Handoff for the separate residual experiment\n")
    for dataset in ("mouse", "human"):
        roles = protocol[dataset]["roles"]
        depth_models = [
            roles["ridge_depth"],
            roles["mlp_depth"],
            "neural/structured-rna/depth/ensemble",
        ]
        subset = summary[
            (summary.dataset == dataset)
            & (summary.section == CV)
            & summary.model.isin(depth_models)
        ].sort_values("mean_r2", ascending=False)
        base = subset.iloc[0].model
        text.append(
            f"- {NAMES[dataset]} training-CV RNA + depth foundation is `{base}` "
            f"({subset.iloc[0].mean_r2:.5f} R²). Retain `{roles['ridge_depth']}` as a ridge "
            "reference. Preserve "
            f"`{roles['ridge_aggregate']}` and `{roles['ridge_global']}` as fixed "
            "reference ATAC representations. The selected penalties, network settings, "
            "epoch counts and feature manifests are in the frozen registry."
        )
    text.append(
        "\n[Protocol](search_protocol.json) · [Frozen configurations](frozen_candidates.json) · "
        "[Per-donor and per-fold metrics](fold_donor_performance.csv) · "
        "[Per-gene metrics](gene_wise_metrics.parquet) · "
        "[Matched ATAC contrasts](matched_atac_summary.csv) · "
        "[Fold and donor stability](paired_effect_stability.csv) · "
        "[Ensemble effects](ensemble_effects.csv) · "
        "[Neural sensitivity](neural_hyperparameter_sensitivity.csv) · "
        "[Expanded panel traits](expanded_trait_associations.csv) · "
        "[Numerical and leakage audit](leakage_audit.json) · "
        "[Figures](figures/01_model_comparison.pdf)\n"
    )
    path = out / "report.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(text))
    os.replace(temporary, path)
