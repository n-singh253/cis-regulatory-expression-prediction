"""Executed observed-expression summaries and six prespecified scientific figure themes."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PRIMARY = [
    "R0",
    "R0-HVG",
    "R1",
    "R2-aggregate",
    "R2-individual",
    "R3-promoter_distal",
    "R3-distal",
    "CRRL-promoter",
    "CRRL-distal",
    "CRRL-promoter_distal",
    "RNA-depth",
    "CRRL-depth",
    "RNA-calibration",
]
LABELS = {
    "R0": "RNA PCs",
    "R0-HVG": "RNA HVGs",
    "R1": "RNA + global ATAC",
    "R2-aggregate": "RNA + promoter sum",
    "R2-individual": "RNA + promoter peaks",
    "R3-promoter_distal": "RNA + promoter/distal",
    "R3-distal": "RNA + distal",
    "CRRL-promoter": "CRRL promoter",
    "CRRL-distal": "CRRL distal",
    "CRRL-promoter_distal": "CRRL promoter/distal",
    "RNA-depth": "RNA + ATAC depth",
    "CRRL-depth": "CRRL depth",
    "RNA-calibration": "RNA + mean OOF residual",
}


def markdown(frame):
    """Small portable tables, without an optional tabulate dependency."""
    display = frame.copy().fillna("undefined")
    for column in display:
        display[column] = display[column].map(
            lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
        )
    rows = [" | ".join(map(str, display.columns)), " | ".join(["---"] * len(display.columns))]
    rows += [" | ".join(row) for row in display.astype(str).to_numpy()]
    return "\n".join("| " + row + " |" for row in rows)


def save(fig, paths, name):
    fig.savefig(paths["figures"] / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(paths["figures"] / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figures(paths, metrics, predictions, aggregate, genes):
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}
    )
    base = metrics[metrics.replicate.eq(-1)]
    summary = aggregate[aggregate.replicate.eq(-1)].set_index("model").reindex(PRIMARY)
    fig, ax = plt.subplots(figsize=(8, 5.7), layout="constrained")
    positions = np.arange(len(PRIMARY))
    ax.hlines(positions, summary.mean_r2, summary.median_r2, color="0.65")
    ax.scatter(summary.mean_r2, positions, label="Mean gene-wise R²", color="#2166ac")
    ax.scatter(
        summary.median_r2, positions, marker="|", s=95, label="Median gene-wise R²", color="#b35806"
    )
    ax.set(
        yticks=positions,
        yticklabels=[LABELS[m] for m in PRIMARY],
        xlabel="Validation R² (observed log-normalized RNA)",
        title="RNA-only and multimodal comparisons",
    )
    ax.invert_yaxis()
    ax.axvline(0, color="0.7", lw=0.7)
    ax.legend(loc="best", fontsize=9)
    save(fig, paths, "01_rna_multimodal_r2")

    models = [
        "R1",
        "R2-aggregate",
        "R2-individual",
        "R3-promoter_distal",
        "R3-distal",
        "CRRL-promoter",
        "CRRL-distal",
        "CRRL-promoter_distal",
    ]
    table = base.pivot(index="gene_id", columns="model", values="delta_r2_vs_R0").reindex(
        index=genes, columns=models
    )
    limit = max(0.01, float(np.nanmax(np.abs(table.to_numpy()))))
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    view = ax.imshow(table.to_numpy(), aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
    ax.set(
        yticks=np.arange(len(genes)),
        yticklabels=genes,
        xticks=np.arange(len(models)),
        xticklabels=[LABELS[m] for m in models],
        title="Per-gene change from the RNA-PC baseline",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", fontsize=9)
    for i in range(len(genes)):
        for j in range(len(models)):
            value = table.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:+.4f}" if np.isfinite(value) else "N/A",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.65 * limit else "black",
            )
    fig.colorbar(view, ax=ax, label="ΔR² relative to R0")
    save(fig, paths, "02_per_gene_increment")

    ablations = [
        "R2-aggregate",
        "R3-distal",
        "R3-promoter_distal",
        "CRRL-promoter",
        "CRRL-distal",
        "CRRL-promoter_distal",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, selected, title in zip(
        axes, [ablations[:3], ablations[3:]], ["Joint ridge", "Residual correction"], strict=True
    ):
        for j, model in enumerate(selected):
            values = base[base.model.eq(model)].set_index("gene_id").reindex(genes)
            ax.scatter(np.full(len(genes), j), values.delta_r2_vs_R0, alpha=0.65, s=22)
            ax.scatter(j, values.delta_r2_vs_R0.mean(), marker="D", color="black", s=40)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set(
            xticks=range(3),
            xticklabels=["Promoter", "Distal", "Promoter + distal"],
            title=title,
            ylabel="Validation ΔR² versus R0",
        )
    axes[1].text(
        0.02,
        0.98,
        "Dots: genes; black diamonds: macro means",
        transform=axes[1].transAxes,
        fontsize=8,
        va="top",
    )
    save(fig, paths, "03_promoter_distal_ablation")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    for ax, gene in zip(axes, ["Krt35", "Dlx3", "Dsp"], strict=True):
        frame = predictions[
            predictions.model.eq("CRRL-promoter_distal")
            & predictions.gene_id.eq(gene)
            & predictions.replicate.eq(-1)
        ]
        if not frame.empty:
            error = frame.measured_log_expression - frame.RNA_prediction
            ax.scatter(error, frame.correction, s=8, alpha=0.35, rasterized=True)
            lo = min(error.min(), frame.correction.min())
            hi = max(error.max(), frame.correction.max())
            ax.plot([lo, hi], [lo, hi], "--", color="0.5", lw=0.8)
        ax.axhline(0, color="0.8", lw=0.6)
        ax.axvline(0, color="0.8", lw=0.6)
        ax.set(title=gene, xlabel="Measured RNA − R0 prediction", ylabel="ATAC residual correction")
    fig.suptitle("Validation correction versus remaining RNA-PC error")
    save(fig, paths, "04_residual_correction")

    annotation = (
        pd.read_csv(paths["tables"] / "gene_annotation_summary.csv")
        .set_index("gene_id")
        .reindex(genes)
    )
    selected = json.loads((paths["selections"] / "R3-promoter_distal__-1.json").read_text())
    n_selected = {v["gene_id"]: len(v["final_spec"]["distal"]) for v in selected}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    x = np.arange(len(genes))
    axes[0].bar(x, annotation.get("n_promoter_peaks", pd.Series(0, index=genes)), color="#5ab4ac")
    axes[0].set(ylabel="Distinct peaks", title="Annotation-linked promoter peaks")
    axes[1].bar(
        x,
        annotation.get("n_distal_candidates", pd.Series(0, index=genes)),
        color="#b2abd2",
        label="Annotation candidates",
    )
    axes[1].bar(
        x, [n_selected.get(g, 0) for g in genes], color="#5e3c99", label="Selected in training"
    )
    axes[1].set(ylabel="Distinct peaks", title="Distal candidate and selected features")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set(xticks=x, xticklabels=genes)
        plt.setp(ax.get_xticklabels(), rotation=50, ha="right")
    save(fig, paths, "05_peak_features")

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=True)
    families = [
        ("R1", None, "R1-permuted"),
        ("R3-promoter_distal", "R3-random", "R3-permuted"),
        ("CRRL-promoter_distal", "CRRL-random", "CRRL-permuted"),
    ]
    for ax, (main, random, perm) in zip(axes, families, strict=True):
        labels = []
        for j, model in enumerate([main] + ([random] if random else []) + [perm]):
            values = aggregate[aggregate.model.eq(model)].mean_delta_r2.to_numpy()
            ax.scatter(j + np.linspace(-0.10, 0.10, len(values)), values, s=32, alpha=0.8)
            labels.append(
                "Observed" if model == main else ("Random peaks" if model == random else "Permuted")
            )
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set(
            title=LABELS[main],
            xticks=np.arange(len(labels)),
            xticklabels=labels,
            ylabel="Macro mean validation ΔR² versus R0",
        )
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.suptitle("All matched-random and state-preserving permutation replicates")
    save(fig, paths, "06_negative_controls")


def report(paths, manifest):
    tables = paths["tables"]
    metrics = pd.read_csv(tables / "per_gene_metrics.csv")
    summary = pd.read_csv(tables / "aggregate_metrics.csv")
    base = metrics[metrics.replicate.eq(-1)]
    aggregate = summary[summary.replicate.eq(-1)].set_index("model").reindex(PRIMARY).reset_index()
    gene_table = base.pivot(index="gene_id", columns="model", values="r2").reindex(
        index=manifest["genes"],
        columns=[
            "R0",
            "R0-HVG",
            "R1",
            "R2-aggregate",
            "R3-promoter_distal",
            "CRRL-promoter_distal",
        ],
    )
    annotation = pd.read_csv(tables / "gene_annotation_summary.csv")
    diagnostic = pd.read_csv(tables / "rna_crossfit_diagnostics.csv")
    statuses = (
        metrics.groupby(["model", "status"], dropna=False).size().rename("gene_fits").reset_index()
    )
    population = pd.read_csv(tables / "population_metrics.csv")
    population = (
        population[population.replicate.eq(-1)]
        .groupby(["model", "cell_type"])
        .agg(
            n_genes=("gene_id", "size"),
            n_cells_per_gene=("n_validation", "min"),
            mean_r2=("r2", "mean"),
        )
        .reset_index()
    )
    validation_path = paths["metrics"] / "phase4_validation.json"
    validation = (
        json.loads(validation_path.read_text())
        if validation_path.exists()
        else {"status": "pending"}
    )
    if validation.get("fingerprint") != manifest["fingerprint"]:
        validation = {"status": "pending_current_run_validation"}
    r0 = float(aggregate.loc[aggregate.model.eq("R0"), "mean_r2"].iloc[0])
    hvg = float(aggregate.loc[aggregate.model.eq("R0-HVG"), "mean_r2"].iloc[0])
    narratives = []
    for model in ["R1", "R3-promoter_distal", "CRRL-promoter_distal"]:
        row = aggregate[aggregate.model.eq(model)].iloc[0]
        narratives.append(
            f"{LABELS[model]}: macro mean R² {row.mean_r2:.4f}, ΔR² {row.mean_delta_r2:+.4f}, "
            f"{int(row.n_genes_available)}/10 genes with defined R²."
        )
    control_ranges = (
        summary[summary.replicate.ge(0)]
        .groupby("model")
        .agg(
            replicates=("replicate", "size"),
            mean_delta_r2=("mean_delta_r2", "mean"),
            minimum_delta_r2=("mean_delta_r2", "min"),
            maximum_delta_r2=("mean_delta_r2", "max"),
        )
        .reset_index()
    )
    harm = {
        model: int((base[base.model.eq(model)].delta_r2_vs_R0 < 0).sum())
        for model in ["R3-promoter_distal", "CRRL-promoter_distal"]
    }
    cohort = pd.read_csv(tables / "cohort_summary.csv")
    hvg_boundary = int(
        (base[base.model.eq("R0-HVG")].alpha == max(manifest["config"]["alpha_grid"])).sum()
    )
    depth_gain = float(aggregate.loc[aggregate.model.eq("RNA-depth"), "mean_delta_r2"].iloc[0])
    gains = aggregate.set_index("model").mean_delta_r2
    cis_statement = (
        "Cis comparisons are incomplete; unavailable estimates support no biological claim."
    )
    if np.isfinite(gains.loc[["R3-promoter_distal", "CRRL-promoter_distal"]]).all():
        direction = (
            "did not improve"
            if (gains.loc[["R3-promoter_distal", "CRRL-promoter_distal"]] <= 0).all()
            else "gave mixed or positive increments in"
        )
        cis_statement = (
            f"Gene-linked promoter/distal accessibility {direction} aggregate validation."
        )
    hvg_direction = "worse" if hvg < r0 else "better"
    reference_statement = "Random and permuted controls must be compared descriptively."
    if set(["R3-random", "CRRL-random"]) <= set(control_ranges.model):
        random_means = control_ranges.set_index("model").mean_delta_r2
        if (
            gains["R3-promoter_distal"] <= random_means["R3-random"]
            and gains["CRRL-promoter_distal"] <= random_means["CRRL-random"]
        ):
            reference_statement = (
                "Linked distal models do not improve on random-peak control "
                "averages; their negative increments resemble permutation controls."
            )
    fig_captions = [
        (
            "01_rna_multimodal_r2",
            "Mean and median gene-wise validation R² for observed target RNA. Negative "
            "values are retained; each model uses the same eligible validation cells.",
        ),
        (
            "02_per_gene_increment",
            "Per-gene validation ΔR² relative to the 30-PC RNA baseline for accessibility "
            "families, displayed to four decimals. RNA-HVG sensitivity is in Figure 1 and "
            "the tables. N/A denotes unavailable comparisons.",
        ),
        (
            "03_promoter_distal_ablation",
            "Promoter, distal, and combined accessibility increments for joint ridge and "
            "CRRL. Each point is a gene; diamonds are available-gene macro means, without "
            "significance claims.",
        ),
        (
            "04_residual_correction",
            "Frozen CRRL promoter/distal corrections versus validation RNA-baseline error "
            "for prespecified Krt35, Dlx3, and Dsp. The diagonal is perfect error "
            "correction; these are simultaneous measurements.",
        ),
        (
            "05_peak_features",
            "Distinct promoter peaks and distal candidates from all GENCODE M25 transcript "
            "TSSs, with training-selected distal counts. Proximity and association do not "
            "validate enhancer activity.",
        ),
        (
            "06_negative_controls",
            "All five matched-random and ten within-RNA-state permutation replicates, "
            "summarized by macro mean validation ΔR². Validation inputs stay unpermuted. No "
            "replicate is selected and no permutation p-value is calculated.",
        ),
    ]
    text = f"""# Phase 4: conditional observed-expression learning

Execution: **{manifest["status"]}**. Independent validation: **{validation["status"]}**.
This is a separate actual-data experiment. No previous results or evidence figures were replaced.

## Cohort, outcomes, and isolation

All {manifest["n_training"]:,} training and {manifest["n_validation"]:,} validation
TAC-1/hair-shaft cells are eligible; zero context-library exclusions:
{int(cohort.context_zero_libraries.sum())}. No Phase 2B support,
projection, or pseudotime filters apply. The ten native gene identifiers are
{", ".join(manifest["genes"])}. Outcomes are measured simultaneous RNA:
`log1p(10000 × gene count / total counts across all 23296 measured genes)`;
observed zeros remain valid.
The predictor context removes **all ten genes before** library totals, normalization, HVGs or PCA,
leaving 23286 genes. Outcome normalization still depends on full-library target counts. Consequently
this experiment tests incremental prediction beyond specified RNA representations, not independence
from the entire transcriptome or an independently normalized outcome.

Logical measurement accesses: {json.dumps(manifest["access_log"])}.
Training choices were frozen before validation measurement access. Frozen test measurement/target
reads: {manifest["test_measurement_reads"]}; future-label/reference payload reads:
{manifest["future_target_reads"]}. Only prior partition/fold/gene metadata is reused. Metadata and
historical recorded source hashes are checked individually; protected payloads are monitored with
filesystem metadata without reopening their contents. Earlier planning exceptions remain documented
in earlier reports and do not authorize Phase 4 test access.

## Methods and fitting boundaries

RNA context is normalized to 10000 non-target counts, log-transformed once, and fitted to 2000
Seurat-dispersion HVGs and 30 centered, unscaled PCs. R0-HVG instead fits sparse ridge directly to
the same 2000 HVGs with sparse scaling and LSQR. All other ridge designs are standardized using
fitting rows only. Global accessibility uses sparse term frequency times `log1p(n/(1+df))` and 30
randomized LSI components with seven iterations; component one is retained. Training depth
correlations are in `training_LSI_depth_correlations.csv`. Local peaks use
`log1p(10000 × peak count / retained-peak total)`; promoter counts are summed before normalization
and log transformation. Technical controls use recalculated peak totals and detected-peak counts.

Five saved population-stratified training fold assignments cover all training cells; three seeded
Inner folds tune each nuisance RNA fit. Ordinary families refit HVGs/PCA, LSI, scaling
and supervised
peak selection within each main fitting subset. RNA Stage A OOF predictions exclude the query fold
from alpha selection as well as all fitting. In each residual-model main CV fold, its fitting subset
gets another three-fold cross-fit; every subfit tunes alpha through its own fitting-only
three folds.
Distal ranking and correction fitting use these honest residuals; the main query fold is
excluded
from the entire pipeline. Stage B alpha minimizes pooled main-fold measured-expression MSE, then
the final correction is fitted to full-training honest OOF residuals. Validation receives the frozen
full-training RNA refit plus the frozen correction. R0 and the nuisance full-training RNA
fit share
the same prespecified five-fold selection. Alpha candidates are 0.01, 0.1, 1, 10, 100,
1000; numerical
ties prefer larger alpha. Seed is 42, with at most four numerical threads and an 8 GiB budget.

Pseudotime, future labels, reference curves, current target-gene RNA, and cell-type predictors are
absent. Annotations define the already frozen cohort, stratification, and diagnostic
subgroups only.
Branches and trajectory fitting are not changed. Models are independently fitted per gene.

## Genomic compatibility and candidate features

Annotation audit status: **{manifest["annotation"]["status"]}**.
"""
    if manifest["annotation"]["status"] == "completed":
        audit = manifest["annotation"]
        text += f"""
Every local peak ({audit["unchanged_BED_matches"]:,}/{audit["all_local_peaks"]:,}) occurs unchanged
in the [author BED](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.peaks.bed.gz);
start+1 matches: {audit["start_plus_one_matches"]}. The curator directly formats BED coordinates
as `chr:start-end`, without shifting, and uses the mm10 blacklist. This import provenance, the
mouse mm10 processing provenance, complete BED membership, chromosome conventions and bounds
jointly support compatibility; overlap rates alone do not establish assembly.
The [GENCODE M25 release](https://www.gencodegenes.org/mouse/release_M25.html) specifies GRCm38.p6;
its chromosome-level comprehensive GTF is used with
[UCSC mm10 chromosome sizes](https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes).
Only these three authorized resources were downloaded, with SHA-256 checksums in the annotation
resource manifest; no genome sequence or new expression data were downloaded.

Each native symbol resolves to one annotation gene identity, while external gene and transcript
IDs remain separate fields. Every distinct annotated transcript TSS is used. One-based GTF TSSs
become zero-based `start-1` (+ strand) or `end-1` (− strand). Promoters are clipped half-open
`[TSS-2000,TSS+2001)` windows. Overlapping peaks are counted once across alternative TSSs.
Distal candidates have midpoint distance ≤250 kb from any TSS and exclude every promoter peak.
Individual features require detection in ≥10 fitting cells and nonconstant transformed values.
Promoter individuals are capped at 50 by detection; distal candidates are capped at 50 by absolute
Pearson association with fitting-subset honest RNA OOF residuals, with genomic-identifier ties.
These are candidate associations, not experimentally verified regulatory links.

"""
    else:
        reason = manifest["annotation"].get("reason", "unverified coordinates")
        text += f"Cis models are incomplete: {reason}.\n\n"
    text += markdown(annotation) + "\n\n## Validation results\n\n"
    text += "Executed cohort counts:\n\n" + markdown(cohort) + "\n\n"
    text += f"R0 macro mean R²: **{r0:.4f}**. RNA-HVG sensitivity: **{hvg:.4f}**.\n\n"
    text += "\n\n".join(narratives) + "\n\n"
    text += f"""{cis_statement}
Joint promoter/distal ridge reduced R² for {harm["R3-promoter_distal"]}/10 requested genes;
CRRL promoter/distal reduced it for {harm["CRRL-promoter_distal"]}/10 requested genes.
Promoter aggregate ΔR²: {gains["R2-aggregate"]:+.4f}. Global ATAC ΔR²: {gains["R1"]:+.4f};
RNA-plus-depth ΔR²: {depth_gain:+.4f}. Technical information is a relevant comparator.
The matched-random and state-preserving controls below provide descriptive context; they do not
establish a significance level or gene-specific regulation. {reference_statement}
All negative outcomes and all control seeds are retained.

The higher-dimensional RNA-HVG sensitivity performs {hvg_direction} than RNA PCs on this validation
set ({hvg:.4f} versus {r0:.4f}); higher dimensionality alone does not make it a stronger baseline.
It selects the largest permitted alpha for {hvg_boundary}/10 genes, indicating a grid-boundary
limitation when this count is nonzero. The grid was not expanded after validation. This sensitivity
does not prove that 30 PCs capture all useful non-target RNA information, nor turn a global
increment
into
evidence of independence from the transcriptome.

"""
    text += markdown(
        aggregate[
            [
                "model",
                "n_genes_available",
                "mean_r2",
                "median_r2",
                "mean_mse",
                "mean_mae",
                "mean_delta_r2",
            ]
        ]
    )
    text += "\n\nGene-wise validation R² (all ten retained):\n\n" + markdown(
        gene_table.reset_index()
    )
    text += "\n\n## Honest residual and calibration diagnostics\n\n" + markdown(diagnostic)
    text += """

OOF residuals differ from in-sample final-refit errors. The mean-OOF-residual-only control isolates
an intercept/calibration adjustment; absent or constant cis features are explicitly marked
RNA-equivalent or calibration-only in the per-gene table. Correction-versus-error figures do not
make the validation error available to model fitting.

## Focused negative controls and subgroup diagnostics

Five matched-random sets match raw promoter-peak and selected distal-feature counts. They exclude
the union of all ten genes' promoter/distal candidate regions, prefer matching chromosomes, and
require detection within a factor of two (zero matches zero). Unmatchable sets are unavailable.
Ten permutations derange ATAC rows within ten clusters fitted exclusively on fitting-row RNA
context PCs. Clustering, derangement, supervised peak selection, scaling and ridge are repeated
within fitting scopes; query and validation inputs remain unpermuted. Singletons and shuffled
fractions are recorded in the ATAC fitting ledger. Every replicate is reported below; no best seed,
donor-level significance claim, or permutation p-value is used.

"""
    text += markdown(control_ranges) + "\n\nEvery control replicate:\n\n"
    text += markdown(
        summary[summary.replicate.ge(0)][
            ["model", "replicate", "n_genes_available", "mean_r2", "mean_delta_r2"]
        ]
    )
    text += (
        "\n\nTAC-1 versus hair-shaft diagnostics (macro means across defined gene-wise "
        "R²; subgroups require ≥30 cells and nonconstant outcomes):\n\n"
    )
    text += markdown(population)
    text += "\n\n## Model and control execution status\n\n" + markdown(statuses)
    unavailable = metrics[metrics.status.ne("completed")][
        ["gene_id", "model", "replicate", "status", "reason"]
    ]
    if len(unavailable):
        text += "\n\n" + markdown(unavailable)
    text += """

## Scientific interpretation and limits

These results measure validation agreement with observed simultaneous target RNA. Phase 3's
deterministic pseudotime-derived future/change labels are not used. Removing all targets before
RNA-context normalization prevents direct predictor leakage through target counts, but outcomes
retain full-library compositional dependence. Gains over 30 PCs can reflect RNA information lost
by dimensionality reduction; the higher-dimensional HVG-only sensitivity and depth, calibration,
matched
random, and state-preserving permutation controls must accompany any ATAC claim. Negative or
control-sized increments are not evidence of a specific regulatory contribution. Cells are not
independent donors, biological replicates are unverified, and validation is one frozen cell-level
partition of a previously selected differentiation cohort and genes. No new gene selection is
performed. Conditional prediction does not establish causality, temporal precedence, regulatory
priming, or observed future-state prediction. Functional assays, independent biological cohorts,
or independently measured dynamic outcomes are needed for those claims. No validation-driven
feature or method replacement is performed here.

## Figures and exact captions

All values come from executed measurements and saved validation predictions; there are no
illustrative, simulated, or reconstructed performance examples. Both vector PDF and PNG versions
are saved. Missing cis results, if any, remain missing rather than being imputed.

"""
    for name, caption in fig_captions:
        text += (
            f"**{name}.pdf.** {caption}\n\n"
            f"![{caption}](../../results/phase4/figures/{name}.png)\n\n"
        )
    text += f"""## Validation, reproduction, and artifacts

Independent validation: **{validation["status"]}**; see
`results/phase4/metrics/phase4_validation.json` for checks and discrepancies.
All per-cell outcomes, residuals, folds, fitting-ID ledgers, models, numeric preprocessing state,
annotation downloads, freeze records, and predictions remain under ignored
`data/interim/mouse_skin/phase4/`. Lightweight CSV/JSON and six figure pairs are under
`results/phase4/`; these do not contain complete count matrices or checkpoints. Prior artifacts
are preserved by checksums and filesystem metadata, and historical source hashes are verified
individually. Cache reuse requires exact input, configuration, code, software and artifact hashes;
`--rebuild` is confined to Phase 4.

```bash
source .venv/bin/activate
python -m cisreg.phase4
python scripts/validate_phase4_outputs.py --checks
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

No frozen-test evaluation, automatic commit, or push was performed.
"""
    paths["report"].write_text(text)
