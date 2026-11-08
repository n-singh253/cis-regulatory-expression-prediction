"""Executed Stage 2B figures and report; test outcomes never enter visual diagnostics."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cisreg.phase1 import _markdown_table


def make_figures(
    paths,
    trajectory,
    cells,
    expression,
    models,
    targets,
    comparisons,
    summary,
    agreement,
    circularity,
):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.dpi": 180,
            "pdf.fonttype": 42,
        }
    )
    genes = list(models[-1].gene_ids_)
    train = targets[targets.partition.eq("train")]
    main = train[np.isclose(train.horizon, 0.1) & train.supported]
    colors = {"TAC-1": "#276080", "Hair Shaft-cuticle.cortex": "#bd6241"}

    def save(fig, name):
        fig.savefig(paths["figures"] / f"{name}.png", bbox_inches="tight")
        fig.savefig(paths["figures"] / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)

    def panels():
        fig, axes = plt.subplots(2, 5, figsize=(15, 6.4), layout="constrained")
        for ax in axes.flat[len(genes) :]:
            ax.set_visible(False)
        return fig, list(axes.flat)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    coordinates = trajectory["diffusion"][:, 1:3]
    dots = axes[0].scatter(*coordinates.T, c=cells.pseudotime, s=4, cmap="viridis", rasterized=True)
    fig.colorbar(dots, ax=axes[0], label="Recovered training DPT")
    for population, color in colors.items():
        mask = cells.cell_type.eq(population)
        axes[1].scatter(*coordinates[mask].T, s=4, c=color, label=population, rasterized=True)
    for ax in axes:
        ax.set(xlabel="Diffusion component 2", ylabel="Diffusion component 3")
    axes[1].legend(markerscale=3, fontsize=8)
    fig.suptitle("Recovered TAC-1 to hair-shaft trajectory · training cells only")
    save(fig, "01_recovered_trajectory")

    order = np.argsort(cells.pseudotime.to_numpy(), kind="stable")
    chunks = np.array_split(order, 20)
    time = cells.pseudotime.to_numpy()
    bin_time = np.array([time[c].mean() for c in chunks])
    fig, axes = panels()
    for j, gene in enumerate(genes):
        axes[j].scatter(time, expression[:, j], s=2, alpha=0.12, color="#276080", rasterized=True)
        axes[j].plot(bin_time, [expression[c, j].mean() for c in chunks], color="#bd6241", lw=2)
        axes[j].set(title=gene, xlabel="Recovered pseudotime", ylabel="Current log expression")
    fig.suptitle("Selected genes · training observations and 20 equal-count-bin means")
    save(fig, "02_gene_trends")

    grid = np.linspace(0, 1, 301)
    curves = []
    for model in models.values():
        _, values, _, _ = model.predict(grid, [model.branch_] * len(grid), delta=0)
        curves.append(values)
    fig, axes = panels()
    for j, gene in enumerate(genes):
        for curve in curves[1:]:
            axes[j].plot(grid, curve[:, j], color="#aabec9", lw=0.8)
        axes[j].plot(grid, curves[0][:, j], color="#bd6241", lw=1.8, label="Full training")
        axes[j].set(
            title=gene, xlabel="Reference pseudotime", ylabel="Inferred mean log expression"
        )
    axes[0].legend(fontsize=8)
    fig.suptitle("Epanechnikov reference curves · five excluded-fold fits in pale blue")
    save(fig, "03_reference_curves")

    fig, axes = panels()
    for j, gene in enumerate(genes):
        group = main[main.gene_id.eq(gene)]
        axes[j].hexbin(
            group.current_expression,
            group.future_expression,
            gridsize=25,
            mincnt=1,
            bins="log",
            cmap="Blues",
            linewidths=0,
            rasterized=True,
        )
        axes[j].set(
            title=gene, xlabel="Current log expression", ylabel="Inferred downstream log expression"
        )
    fig.suptitle("Current versus inferred downstream expression · training OOF · horizon 0.10")
    save(fig, "04_current_future")

    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    ax.violinplot(
        [main.loc[main.gene_id.eq(g), "delta_expression"].to_numpy() for g in genes],
        showmedians=True,
        showextrema=False,
    )
    ax.set(
        xticks=np.arange(1, len(genes) + 1),
        xticklabels=genes,
        ylabel="Inferred change in log expression",
        title="Training cross-fitted expression-change targets · horizon 0.10",
    )
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    save(fig, "05_change_distributions")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    one = train[train.gene_id.eq(genes[0]) & np.isclose(train.horizon, 0.1)]
    for status, color in [(True, "#276080"), (False, "#bd6241")]:
        group = one[one.supported.eq(status)]
        axes[0].scatter(
            group.query_pseudotime,
            group.effective_reference_count,
            s=5,
            color=color,
            label="Supported" if status else "Unsupported",
            rasterized=True,
        )
    axes[0].axhline(20, color="black", lw=0.7, ls="--")
    axes[0].set(xlabel="Requested downstream pseudotime", ylabel="Effective reference cells")
    axes[0].legend(fontsize=8)
    reasons = one.unsupported_reason.replace("", "supported").value_counts()
    axes[1].barh(np.arange(len(reasons)), reasons.values, color="#276080")
    axes[1].set(
        yticks=np.arange(len(reasons)),
        yticklabels=[s.replace("_", " ") for s in reasons.index],
        xlabel="Training cells",
    )
    fig.suptitle("Reference support · training OOF · no extrapolation or boundary clamping")
    save(fig, "06_reference_support")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for population, color in colors.items():
        group = comparisons[comparisons.cell_type.eq(population)]
        axes[0].scatter(
            group.pseudotime,
            group.exclusion_pseudotime_aligned,
            s=4,
            c=color,
            label=population,
            rasterized=True,
        )
        ordered = [group.pseudotime, group.exclusion_pseudotime_aligned]
        for i, values in enumerate(ordered):
            axes[1].hist(
                values,
                bins=30,
                density=True,
                histtype="step",
                color=color,
                linestyle="-" if i == 0 else "--",
                label=f"{population} {'primary' if i == 0 else 'excluded'}",
            )
    axes[0].plot([0, 1], [0, 1], color="black", lw=0.7)
    axes[0].set(xlabel="Primary recovered DPT", ylabel="Target-excluded DPT (direction aligned)")
    axes[1].set(xlabel="Training pseudotime", ylabel="Density")
    axes[1].legend(fontsize=7)
    fig.suptitle("Target-gene exclusion sensitivity · diagnostic training refit")
    save(fig, "07_exclusion_sensitivity")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    matrix = np.array(
        [
            [
                next(
                    v["within_total_ratio"]
                    for v in circularity["genes"][g]["within_bin_variation"]
                    if v["width"] == width and v["partition"] == "train"
                )
                for width in [0.01, 0.02, 0.05]
            ]
            for g in genes
        ]
    )
    im = axes[0].imshow(matrix, aspect="auto", cmap="magma", vmin=0, vmax=1)
    axes[0].set(
        xticks=range(3),
        xticklabels=["0.01", "0.02", "0.05"],
        yticks=range(len(genes)),
        yticklabels=genes,
        xlabel="Pseudotime bin width",
        title="Within-bin / total future variance",
    )
    fig.colorbar(im, ax=axes[0], fraction=0.04)
    axes[1].barh(
        genes,
        [circularity["genes"][g]["current_vs_change_spearman"] for g in genes],
        color="#276080",
    )
    axes[1].set(
        xlabel="Spearman correlation",
        title="Current expression versus inferred change",
        xlim=(-1, 1),
    )
    ag = agreement[np.isclose(agreement.horizon, 0.1)].set_index("gene_id").loc[genes]
    axes[1].invert_yaxis()
    axes[2].barh(genes, ag.mean_absolute_difference, color="#bd6241")
    axes[2].set(
        xlabel="Mean absolute log-expression difference", title="OOF versus full reference targets"
    )
    axes[2].invert_yaxis()
    fig.suptitle("Construction circularity · train only · exact reconstruction is an identity")
    save(fig, "08_circularity")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for partition, color in [("train", "#276080"), ("validation", "#bd6241")]:
        group = summary[summary.partition.eq(partition)].groupby("horizon").valid_fraction.mean()
        axes[0].plot(group.index, group, "o-", color=color, label=partition)
    axes[0].set(xlabel="Pseudotime horizon", ylabel="Supported target fraction", ylim=(0, 1))
    axes[0].legend()
    for gene in genes:
        group = summary[summary.partition.eq("train") & summary.gene_id.eq(gene)]
        axes[1].plot(group.horizon, group.delta_variance, "o-", lw=1, label=gene)
    axes[1].set(xlabel="Pseudotime horizon", ylabel="Training inferred-change variance")
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Horizon sensitivity · 0.10 remains primary · no test outcome distributions")
    save(fig, "09_horizons")


def write_report(paths, metadata, test=None):
    selected = pd.read_csv(paths["tables"] / "selected_genes.csv")
    counts = pd.read_csv(paths["tables"] / "partition_counts.csv")
    support = pd.read_csv(paths["tables"] / "target_support.csv")
    agreement = pd.read_csv(paths["tables"] / "crossfit_full_agreement.csv")
    exclusion = metadata["exclusion_sensitivity"]
    circularity = json.loads((paths["metrics"] / "circularity.json").read_text())
    validation_path = paths["metrics"] / (
        "validation.json" if test else "development_validation.json"
    )
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    complete = test is not None and validation.get("status") == "passed"
    status = "COMPLETE" if complete else "DEVELOPMENT COMPLETE; final validation/test pending"
    main = support[np.isclose(support.horizon, 0.1)]
    diagnostics = pd.DataFrame(
        [
            {
                "gene_id": g,
                "current_change_rho": d["current_vs_change_spearman"],
                "fold_curve_mean_sd": d["mean_reference_fold_curve_sd"],
                "mean_abs_grid_increment": d["mean_absolute_grid_increment"],
                "identity_future_max_error": d["construction_identity_future_max_error"],
                "identity_change_max_error": d["construction_identity_change_max_error"],
            }
            for g, d in circularity["genes"].items()
        ]
    )
    narrow_bins = pd.DataFrame(
        [
            {"gene_id": gene, **row}
            for gene, values in circularity["genes"].items()
            for row in values["within_bin_variation"]
        ]
    )
    text = [
        "# Stage 2B: Recovered TAC-1 to Hair-Shaft Inferred Targets",
        "",
        f"Status: **{status}**. No prediction models were trained. "
        "Original raw, Phase 1, failed Phase 2A "
        "and recovery artifacts are checksum-protected and unchanged.",
        "",
        "## Frozen trajectory and scope",
        "",
        "The primary ordering is the saved `tac1_to_hair_shaft` recovery DPT, without refitting, "
        "branch-absorption filtering, or root replacement. It contains 3,083 training cells "
        "(2,289 TAC-1; 794 hair shaft). Its operational endpoint separation is 0.367001, median "
        "stability 0.921986 and minimum stability 0.726302. Separation is hair-shaft minus TAC-1 "
        "median normalized DPT; stability is Spearman agreement on common finite training cells "
        "across recovery roots and k=15/30/50. The original gates remain "
        ">=0.15, >=0.80 and >=0.60.",
        "",
        f"The unchanged primary root is `{metadata['primary_root_unchanged']['cell_id']}`. "
        "Saved numeric PCA reconstruction maximum absolute error: "
        f"{metadata['PCA_reconstruction_max_abs_error']:.3g}. "
        "Primary k=30 Gaussian exact-neighbor graph, ten diffusion/DPT components, seed 42. "
        "The [SHARE-seq "
        "study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) "
        "motivates separate "
        "TAC and differentiation branches; this annotation-conditioned "
        "ordering is inferred, not lineage tracing.",
        "",
        _markdown_table(counts),
        "",
        "TAC-2, IRS, medulla and all other cells are outside this "
        "experiment. Frozen partition membership "
        "is unchanged. No biological replicates are inferred from barcode plates.",
        "",
        "## Training-only selection and normalization",
        "",
        "Counts are read through backed sparse row access. Every cell is "
        "normalized using all 23,296 "
        "measured genes to 10,000 counts and log1p exactly once, before "
        "gene selection or PCA projection. "
        "Feature identities/order are checked. Dataset feature IDs and "
        "symbols coincide; no Ensembl mappings are invented.",
        "",
        "Eligibility requires detection >=5%, >=50 expressing training "
        "cells, nonconstant expression "
        "(variance >1e-8), 20 equal-count-bin amplitude >=0.25 log units, "
        "absolute binned Spearman >=0.30, "
        "cross-fitted main-horizon support >=50%, and supported inferred-future variance >=0.0001. "
        "Mitochondrial/ribosomal prefixes are excluded. Rank by absolute "
        "binned association, ties by gene ID; "
        "prefer up to four qualifying prespecified literature-panel genes,"
        " then fill the top ten from a 50-gene shortlist. "
        "All selection uses training RNA only; no ATAC, held-out trends or"
        " model performance enters selection.",
        "",
        _markdown_table(
            selected[
                [
                    "gene_id",
                    "detection_rate",
                    "expression_variance",
                    "binned_trend_amplitude",
                    "pseudotime_association",
                    "training_coverage",
                    "literature_supported",
                    "selection_rationale",
                ]
            ]
        ),
        "",
        "Literature preference is contextual, not proof of exclusive "
        "hair-shaft specificity: Lef1/Hoxc13/Wnt3, "
        "Dlx3/Shh, Tchh and measured hair keratins are the prespecified panel. "
        "[Yang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5510744/) "
        "supports heterogeneous TAC programs. "
        "Other ranked genes are statistical differentiation/cycling "
        "candidates without invented functional annotation. "
        "Sparse or weakly trending literature genes receive no exemption; "
        "complete measured-gene and candidate statistics "
        "are stored under the ignored data directory.",
        "Dlx3 meets the fixed thresholds but has a modest, nonmonotonic signal and low "
        "future-curve variance compared with the strongest targets. Its retention reflects "
        "the prespecified panel preference; it is a weaker target and is not presented as "
        "a strong terminal marker. The method was not changed after inspecting its plot.",
        "",
        "## Reference curves, cross-fitting and projection",
        "",
        "The compact Epanechnikov kernel has fixed bandwidth 0.05. Query q=t+delta must lie inside "
        "reference coverage, with >=30 positive-weight references, "
        "effective sample size >=20, and >=5 "
        "references strictly on each side. Observed zero expression is "
        "valid; expressing-reference counts "
        "are recorded separately. Unsupported queries retain current "
        "expression and explicit reasons with null "
        "future/change labels. No extrapolation or terminal clamping "
        "occurs. Standard errors describe "
        "local weighted reference variability; they do not include "
        "trajectory or biological-fate uncertainty.",
        "",
        "Five seed-42 population-stratified reference folds exclude the "
        "query's entire training fold. "
        "The full-training curve is separately fitted for validation/test."
        " The trajectory and gene selection "
        "still use all training cells: this is cross-fitting reference "
        "observations, not the full pipeline.",
        "",
        "Held-out cells use saved training PCA plus inverse-distance "
        "15-neighbor training pseudotime "
        "projection. Reliability requires weighted pseudotime SD <=0.15 "
        "and mean distance <=training "
        f"leave-one-out 99th percentile ({metadata['distance_threshold']:.6g}). "
        "Validation reliable: "
        f"{metadata['validation_reliable']}/{metadata['validation_cells']}. "
        "Unreliable cells remain in exports "
        "with null targets. RNA is explicitly used for projection and "
        "current expression; these are not ATAC-only labels.",
        "",
        "## Main-horizon support and horizon sensitivity",
        "",
        _markdown_table(main),
        "",
        _markdown_table(support),
        "",
        "Boundary and support reasons are in `support_reasons.csv`. Main "
        "horizon stays 0.10; 0.05/0.15 "
        "are sensitivity analyses. Support depends on pseudotime geometry,"
        " so it is common across genes; "
        "zero expression does not remove support. Reference-curve "
        "stability at identical training queries:",
        "",
        _markdown_table(agreement),
        "",
        "## Excluding target genes from trajectory features",
        "",
        "The diagnostic refits full-library-normalized RNA HVGs/PCA excluding all selected genes, "
        "on the same 3,083 training cells, k=30, ten diffusion/DPT "
        "components and the same population "
        "PCA-medoid root principle. This can produce a different root cell"
        " because geometry changes; "
        "it never replaces the frozen primary trajectory. Direction is "
        "reversed only if the diagnostic "
        "training hair-shaft median lies below TAC-1, not to maximize agreement.",
        "",
        f"Raw/aligned Spearman: {exclusion['raw_spearman']:.6f}/"
        f"{exclusion['aligned_spearman']:.6f}; "
        f"orientation reversed: {exclusion['orientation_reversed']}. "
        f"Kendall tau-b: {exclusion['kendall_tau_b']:.6f} "
        "(pairwise concordance derived from tau: "
        f"{exclusion['pairwise_concordance_from_tau']:.4f}; "
        "ties use tau-b). "
        f"Diagnostic endpoint separation: {exclusion['exclusion_separation_raw']:.6f}; "
        "root component fraction: "
        f"{exclusion['root_component_fraction']:.4f}. Terminal-module binned rho: "
        f"{exclusion['primary_module_rho']:.4f} primary, "
        f"{exclusion['exclusion_module_rho']:.4f} excluded. "
        f"Substantial-change flag (aligned |rho|<0.80): {exclusion['substantial_change_flag']}. "
        f"Diagnostic root: `{exclusion['root']['cell_id']}`. "
        "Per-marker trends, population quantiles, "
        "support changes and inferred-label mean absolute changes are "
        "saved. This sensitivity analysis "
        "does not independently validate biological time or remove all shared RNA information.",
        "",
        _markdown_table(pd.read_csv(paths["tables"] / "exclusion_target_sensitivity.csv")),
        "",
        "## Circularity and Phase 3 boundaries",
        "",
        "For known reference curve/fold and branch, future_expression=mu(t+delta); "
        "delta_expression=mu(t+delta)-current_expression. They are "
        "deterministically constructed labels. "
        "Exact reconstruction below is a construction identity, not learned predictive success. "
        "Narrow-bin residual variation reflects within-bin pseudotime and "
        "fold differences, not independent "
        "future measurement. Within-bin widths 0.01/0.02/0.05, total "
        "future/change variance, curve smoothness "
        "on a 0.005 grid and OOF/full discrepancies are quantified in JSON/CSV outputs.",
        "",
        _markdown_table(diagnostics),
        "",
        _markdown_table(narrow_bins),
        "",
        "Cross-fitting removes direct query-fold contribution to its "
        "reference curve, but not influence "
        "through trajectory fitting or gene selection. Deterministic "
        "RNA-derived labels cannot establish "
        "independent ATAC information conditional on exact RNA pseudotime,"
        " branch, curve/fold and current expression. "
        "Phase 3 must compare training-mean, pseudotime-only, "
        "current-expression-only, pseudotime+current-expression, "
        "and exact-construction baselines before RNA/ATAC comparisons "
        "using equal available information. "
        "For an independent biological prediction claim, use observed "
        "time/perturbation outcomes or another "
        "externally measured target. No model is trained here.",
        "",
        "## Freeze, test isolation and validation",
        "",
    ]
    if test:
        text += [
            "After independent development checks passed, a hash-based freeze manifest "
            "locked config, "
            "gene list, training IDs, transforms, reference folds/curves, projector, "
            "recovery state and "
            f"software/code. One journaled test RNA read projected {test['test_cells']} cells; "
            f"{test['reliable_cells']} met reliability rules. "
            "Targets were generated once and stored "
            "separately. Only technical integrity and support counts were inspected; test outcome "
            "distributions and prediction performance were not evaluated. "
            "Reruns verify and reuse test files.",
            "",
            _markdown_table(
                pd.read_csv(paths["tables"] / "test_support.csv").drop(
                    columns=["future_variance", "delta_variance"]
                )
            ),
            "",
        ]
    text += [
        f"Independent validation status: `{validation.get('status', 'pending')}`. Checks: "
        + ", ".join(
            f"{c['command']} (exit {c['returncode']})" for c in validation.get("checks", [])
        ),
        "",
        "The validator reopens Parquet/NPZ artifacts, verifies frozen partitions, query/reference "
        "disjointness, arithmetic, support, full-library normalization, training-only state, curve "
        "reconstruction, source preservation and lightweight artifact "
        "size. Synthetic adversarial tests "
        "perturb held-out RNA and check training fits, selection and "
        "references. Scientific limitations "
        "include annotation-conditioned lineage, approximate held-out DPT,"
        " no verified replicate grouping, "
        "cross-sectional inferred states, and training-conditioned gene selection.",
        "",
        "## Figures",
        "",
    ]
    for path in sorted(paths["figures"].glob("*.png")):
        text += [f"![{path.stem.replace('_', ' ')}](../../results/phase2b/figures/{path.name})", ""]
    text += [
        "## Reproduction and artifacts",
        "",
        "```bash",
        "source .venv/bin/activate",
        "python -m cisreg.phase2b --stage all",
        "python scripts/validate_phase2b_outputs.py --checks",
        "python -m ruff check .",
        "python -m ruff format --check .",
        "python -m pytest",
        "python -m pip check",
        "```",
        "",
        "`--stage develop` stops before freezing/test. `--stage all` "
        "validates development, freezes, "
        "generates test once, then validates outputs. `--stage "
        "finalize-test` requires a preexisting "
        "validated freeze. A partial test-generation journal blocks automatic retries. Frozen code "
        "changes require an explicitly separate protocol rather than automatic regeneration.",
        "",
        "Large per-cell Parquet, fitted NPZ state, folds, access logs and "
        "provenance are ignored under "
        "`data/interim/mouse_skin/phase2b/`. Lightweight tables, metrics "
        "and PNG/PDF figures are under "
        "`results/phase2b/`. Each version-control-ready artifact is <=5 MiB.",
        "",
        "Readiness: "
        + (
            "ready for initial baseline regression experiments under the circularity "
            "controls above; these labels are inferred reference means, not observed futures."
            if complete
            else "pending final validation/test completion."
        ),
        "",
    ]
    paths["report"].write_text("\n".join(text))
