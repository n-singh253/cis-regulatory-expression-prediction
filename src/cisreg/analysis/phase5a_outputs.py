"""Executed velocity feasibility reporting; never manufacture blocked prediction scores."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cisreg.analysis.phase4_outputs import markdown

CAPTIONS = {
    ("01_source_coverage"): (
        "Published RNA source coverage and matched training/validation cohort "
        "sizes. Coverage uses identifiers and annotation metadata only; "
        "normalized MultiVelo layers are not raw splicing counts."
    ),
    ("02_training_phase_portraits"): (
        "Training-only unsmoothed normalized spliced/unspliced phase "
        "portraits for all ten frozen genes. Lines use the primary scVelo "
        "extreme-quantile slope. Missing Dlx3 is explicitly marked; axes are "
        "retained-source counts per 10000, not log expression."
    ),
    ("03_training_velocity_QC"): (
        "Primary training kinetic slopes with 95% bootstrap percentile "
        "intervals, full-population phase-portrait R², and splicing detection "
        "fractions. Lines show the prespecified operational thresholds; no "
        "threshold was relaxed."
    ),
    ("04_estimator_sensitivity"): (
        "Training-only comparisons of the primary and 98th-percentile slopes, "
        "and RNA-only dynamical derivative diagnostics. Shared measurements "
        "can produce high label correlation despite poor phase-portrait fit; "
        "agreement does not validate biological time."
    ),
    ("05_prediction_status"): (
        "Validation comparison status. When the primary five-gene support "
        "gate fails, no V0–V4 or control is fitted and no validation R² is "
        "computed. Missing scores are not zeros."
    ),
}


def save(fig, paths, name):
    fig.savefig(paths["figures"] / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(paths["figures"] / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def figures(paths, manifest):
    plt.rcParams.update(
        {"font.size": 10, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    coverage = pd.read_csv(paths["tables"] / "gene_coverage.csv")
    genes = list(pd.read_csv(paths["tables"] / "primary_velocity_QC.csv").gene_id)
    cohort = pd.read_csv(paths["tables"] / "source_cohort_overlap.csv")
    sources = ["multivelo_rna", "ocelli_rna"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    values = np.array(
        [
            coverage[coverage.source.eq(source)]
            .set_index("gene_id")
            .loc[genes, "native_symbol_present"]
            .to_numpy(dtype=int)
            for source in sources
        ]
    )
    axes[0].imshow(values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    axes[0].set(
        xticks=np.arange(len(genes)),
        xticklabels=genes,
        yticks=[0, 1],
        yticklabels=["MultiVelo\nnormalized", "Ocelli\nraw counts"],
        title="Measured frozen genes",
    )
    plt.setp(axes[0].get_xticklabels(), rotation=55, ha="right", fontsize=8)
    for i in range(2):
        for j in range(len(genes)):
            axes[0].text(
                j,
                i,
                "Yes" if values[i, j] else "No",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if values[i, j] else "black",
            )
    for j, partition in enumerate(["train", "validation"]):
        counts = [
            cohort[
                cohort.source.eq(source)
                & cohort.partition.eq(partition)
                & cohort.cell_type.isin(["TAC-1", "Hair Shaft-cuticle.cortex"])
            ].cells.sum()
            for source in sources
        ]
        axes[1].bar(np.arange(2) + (j - 0.5) * 0.35, counts, width=0.35, label=partition)
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["MultiVelo", "Ocelli"],
        ylabel="Matched lineage cells",
        title="Frozen cohort overlap",
    )
    axes[1].legend()
    save(fig, paths, "01_source_coverage")
    data = np.load(paths["data"] / "primary_training_velocity.npz", allow_pickle=False)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), layout="constrained")
    for ax, gene in zip(axes.ravel(), genes, strict=True):
        if gene not in data["genes"]:
            ax.text(
                0.5,
                0.5,
                "Unavailable\nin raw count source",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        else:
            j = list(data["genes"]).index(gene)
            s = data["S"][:, j]
            u = data["U"][:, j]
            ax.scatter(s, u, s=5, alpha=0.25, rasterized=True)
            x = np.array([0, s.max()])
            ax.plot(x, data["gamma"][j] * x, color="#b2182b", lw=1)
        ax.set(title=gene, xlabel="Spliced / 10k", ylabel="Unspliced / 10k")
    fig.suptitle("Training phase portraits — unsmoothed RNA only")
    save(fig, paths, "02_training_phase_portraits")
    qc = (
        pd.read_csv(paths["tables"] / "primary_velocity_QC.csv").set_index("gene_id").reindex(genes)
    )
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    x = np.arange(len(genes))
    valid = qc.gamma.notna().to_numpy()
    position = x[valid]
    axes[0].errorbar(
        position,
        qc.gamma[valid],
        yerr=np.vstack(
            [
                np.maximum(qc.gamma[valid] - qc["gamma_bootstrap_2.5_percent"][valid], 0),
                np.maximum(qc["gamma_bootstrap_97.5_percent"][valid] - qc.gamma[valid], 0),
            ]
        ),
        fmt="o",
        capsize=3,
    )
    axes[0].set(title="Kinetic slope and bootstrap interval", ylabel="Gamma")
    axes[1].bar(x, qc.phase_portrait_r2, color="#b2182b")
    axes[1].axhline(0.01, color="black", ls="--", lw=1)
    axes[1].set(title="Phase-portrait fit", ylabel="Training R²")
    axes[2].plot(x, qc.spliced_detection_fraction, "o-", label="Spliced")
    axes[2].plot(x, qc.unspliced_detection_fraction, "s-", label="Unspliced")
    axes[2].axhline(0.05, color="black", ls="--", lw=1)
    axes[2].legend(fontsize=8)
    axes[2].set(title="Raw-count detection", ylabel="Fraction of training cells")
    for ax in axes:
        ax.set(xticks=x, xticklabels=genes)
        plt.setp(ax.get_xticklabels(), rotation=55, ha="right", fontsize=8)
    save(fig, paths, "03_training_velocity_QC")
    quantile = pd.read_csv(paths["tables"] / "quantile_sensitivity.csv")
    dynamic = pd.read_csv(paths["tables"] / "dynamical_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    axes[0].scatter(quantile.primary_gamma, quantile.p98_gamma)
    maximum = max(quantile.primary_gamma.max(), quantile.p98_gamma.max())
    axes[0].plot([0, maximum], [0, maximum], "--", color="0.5")
    axes[0].set(
        xlabel="Primary gamma",
        ylabel="98th-percentile gamma",
        title="Steady-state rate sensitivity",
    )
    axes[1].bar(np.arange(len(quantile)), quantile.spearman)
    axes[1].set(
        xticks=np.arange(len(quantile)),
        xticklabels=quantile.gene_id,
        ylim=(-1, 1),
        ylabel="Spearman correlation",
        title="Primary versus p98 labels",
    )
    if "spearman_with_primary" in dynamic:
        axes[2].bar(np.arange(len(dynamic)), dynamic.spearman_with_primary)
        axes[2].set(
            xticks=np.arange(len(dynamic)),
            xticklabels=dynamic.gene_id,
            ylim=(-1, 1),
            ylabel="Spearman correlation",
            title="Dynamical versus primary labels",
        )
    else:
        axes[2].text(
            0.5, 0.5, "Dynamical diagnostic blocked", transform=axes[2].transAxes, ha="center"
        )
    for ax in axes[1:]:
        plt.setp(ax.get_xticklabels(), rotation=55, ha="right", fontsize=8)
    save(fig, paths, "04_estimator_sensitivity")
    table = pd.read_csv(paths["tables"] / "per_gene_metrics.csv")
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    if not manifest["validation_outcomes_read"]:
        ax.axis("off")
        ax.text(
            0.5,
            0.8,
            "VALIDATION COMPARISON BLOCKED"
            if manifest["gate"]["status"] != "passed"
            else "PREDICTION STAGE NOT REQUESTED",
            fontsize=15,
            weight="bold",
            ha="center",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.55,
            (
                f"{manifest['gate']['n_qualified']} supported genes; "
                f"at least {manifest['gate']['minimum_genes']} required"
            ),
            fontsize=12,
            ha="center",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.27,
            (
                "V0–V4 and all predictive controls: not fitted\n"
                "Validation RNA outcomes: not read\n"
                "Validation R² and ATAC increments: not computed"
            ),
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    else:
        primary = table[
            table.estimator.eq("primary")
            & table.model.isin(["V0", "V1", "V2", "V3", "V4"])
            & table.replicate.eq(-1)
        ]
        mean = primary.groupby("model").r2.mean()
        ax.bar(mean.index, mean)
        ax.set(ylabel="Mean gene-wise validation R²", title="RNA velocity prediction")
    save(fig, paths, "05_prediction_status")


def report(paths, manifest):
    tables = paths["tables"]
    gate = manifest["gate"]
    source = pd.read_csv(tables / "source_inventory.csv")
    cohort = pd.read_csv(tables / "source_cohort_overlap.csv")
    lineage = cohort[
        cohort.cell_type.isin(["TAC-1", "Hair Shaft-cuticle.cortex"])
        & cohort.partition.isin(["train", "validation"])
    ]
    qc = pd.read_csv(tables / "primary_velocity_QC.csv")
    sensitivity = pd.read_csv(tables / "p98_velocity_QC.csv")
    quantile = pd.read_csv(tables / "quantile_sensitivity.csv")
    dynamic = pd.read_csv(tables / "dynamical_sensitivity.csv")
    layer = pd.read_csv(tables / "layer_representation_audit.csv")
    annotations = pd.read_csv(tables / "published_annotation_comparison.csv")
    ocelli_annotations = annotations[annotations.source.eq("ocelli_rna")]
    different = int(
        ocelli_annotations.loc[
            ocelli_annotations.published_cell_type.ne(ocelli_annotations.frozen_cell_type), "cells"
        ].sum()
    )
    validation_path = paths["metrics"] / "phase5a_validation.json"
    validation = (
        json.loads(validation_path.read_text())
        if validation_path.exists()
        else {"status": "pending"}
    )
    if validation.get("fingerprint") != manifest["fingerprint"]:
        validation = {"status": "pending_current_run"}
    metrics = pd.read_csv(tables / "per_gene_metrics.csv")
    statuses = (
        metrics.groupby(["estimator", "model", "status"])
        .size()
        .rename("requested_gene_fits")
        .reset_index()
    )
    selected = qc[
        [
            "gene_id",
            "status",
            "n_spliced_detected",
            "n_unspliced_detected",
            "n_joint_detected",
            "spliced_detection_fraction",
            "unspliced_detection_fraction",
            "gamma",
            "phase_portrait_r2",
            "gamma_bootstrap_cv",
            "qualified",
            "reason",
        ]
    ]
    text = f"""# Phase 5A: RNA velocity feasibility and conditional ATAC prediction

Scientific outcome: **{manifest["status"].upper()}**. Independent output validation:
**{validation["status"]}**. Qualifying primary genes: **{gate["n_qualified"]}/10**; the
prespecified minimum is **{gate["minimum_genes"]}**. No scientific threshold was relaxed.

## Exact execution and count recovery

Existing local mouse RNA has 31220 cells and 23296 genes, with original counts but no spliced or
unspliced layers. The original ten genes remain frozen. Public repository trees/releases, versioned
Figshare inputs, source preprocessing code, the author barcode crosswalk, and ENA run metadata
were examined. No full unfiltered skin loom was located in the examined public resources.

The [MultiVelo Figure 4 inputs](https://multivelo.readthedocs.io/en/latest/MultiVelo_Fig4.html)
contain 6436 cells and 962 genes. Seven frozen genes are present; Pawr, Ammecr1 and Kcnh1 are
absent.
Their spliced/unspliced layers contain normalized noninteger values, as confirmed in 100 matched
training rows. The integer combined matrix does not separately recover raw S and U. Published
Ms/Mu, graphs, latent times, velocities and gene-aggregated ATAC were not used as labels or
features.

The [Ocelli source](https://ocelli.readthedocs.io/en/latest/notebooks/tutorial2.html) provides
7160 cells and 6731 genes with integer raw splicing layers. Nine frozen genes are measured; Dlx3
is missing by symbol and by ENSMUSG00000001510. Both complete selected training splicing matrices
were validated for nonnegative finite integer values and canonical sparse structure. Missing
genes were not replaced or filled with zeros. The published source already removed doublets,
low-support cells/genes, three contamination-associated genes, and genes correlated above 0.18
with a proliferation signature. The specific filter that removed Dlx3 is not established.
These inherited filters used the published full cohort and cannot be claimed training-only.

"""
    text += (
        markdown(source)
        + "\n\nMatched frozen lineage populations (identifier metadata only):\n\n"
        + markdown(lineage)
        + "\n\n"
    )
    text += """MultiVelo identifiers are in the ATAC namespace. Alignment uses the author's explicit
ATAC-to-RNA barcode crosswalk, documented comma-to-dot formatting, and the repository's stage
suffix. Ocelli identifiers are already in the RNA namespace and need only the stage suffix.
No barcode arithmetic, inferred cell matching, or plate-as-replicate interpretation is used.
Test identifiers were used only for metadata overlap; no test matrix rows were selected.

"""
    text += (
        f"Published annotations differ literally for **{different}/6898** matched Ocelli cells. "
    )
    text += (
        """Some differences reflect finer names (for example cortex and IRS subtypes), but there
are also same-name TAC-1/TAC-2 assignment differences. Frozen labels were independently checked
against the original author crosswalk and agree exactly. Both source annotations and the original
frozen cohort are preserved; no label mapping, cell removal, or cohort reassignment reconciles
this disagreement. Its cause is unresolved: reannotation or upstream curation differences cannot
be distinguished from identifiers alone. It is an additional lineage-interpretation limitation.

"""
        + markdown(ocelli_annotations)
        + "\n\n"
    )
    text += (
        """

Layer representation evidence (samples are training only; moment/ATAC payloads were not read):

"""
        + markdown(layer)
        + "\n\n"
    )
    text += (
        """An actionable full-count recovery route **was found** in ENA for SRR10428407:
`skin.late.anagen.rna.norg.bam`, **20996217777 bytes** (about 21.0 GB), and a **16006144-byte**
BAI; run metadata reports 308650018 reads and paired layout. The original
[MultiVelo methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246490/) describe author-provided
alignment, while [current ENA metadata](https://www.ebi.ac.uk/ena/browser/view/SRR10428407)
now supplies an aligned-BAM retrieval route. The BAM was not opened or downloaded; barcode/UMI
tags, annotation compatibility, and successful recount remain unverified. Full-count recovery is
therefore **deferred**, not impossible. This run followed the approved raw-count fallback rather
than starting substantial alignment/recount processing. URLs, source MD5/SHA-256 checksums,
repository commit IDs, and retrieval evidence are in the isolated provenance records.

## Primary estimator and fitting boundaries

Raw spliced and unspliced libraries are separately normalized to 10000 counts over the retained
6731-gene source universe. These are not full-original-23296-gene totals. Kinetic inputs stay
linear; neither layer is log-transformed for label construction. The primary RNA-only estimator
uses scVelo 0.3.4's no-intercept extreme-quantile regression and beta=1:
`v = U_normalized - gamma * S_normalized`. Query derivatives use each query cell's own S/U and
frozen reference-fitted gamma. Units are normalized abundance per relative splicing-time unit,
not hours or experimentally calibrated future change.

An implementation detail was verified against the installed scVelo source: its `[5,95]`
argument becomes the **upper 95th percentile only** when `fit_intercept=False`; `[5,98]` becomes
the upper 98th percentile. The implementation follows that pinned behavior exactly and records
it rather than describing an unexecuted two-tail fit. The lower five-percent tail is not used.
The low-level scVelo regression primitive avoids automatic relaxation of velocity-gene thresholds.

Only matched frozen training TAC-1/hair-shaft cells fitted kinetics, bootstrap estimates,
quantile sensitivity and dynamical diagnostics. Training cell IDs were sorted, existing five
reference-fold memberships were reused as metadata, and five separate kinetic fits per
steady-state estimator excluded each query fold. Fold label shifts and correlations are saved.
No published moments, external pseudotime, previous future-expression curves, ATAC-informed
velocity, validation neighborhood, or validation smoothing was used. The dynamical diagnostic
fits RNA kinetic states internally; its derivative is computed from S/U and rates, without using
global RNA pseudotime or exporting fitted kinetic time as a predictor or target.

Only zero spliced/unspliced libraries or zero target-excluded context libraries can exclude a
cell. Target-gene observed zeros remain valid observations. Eligibility records list every cell.
The predictor implementation removes all ten targets from original RNA before library totals,
normalization, 2000 Seurat HVGs and 30 centered PCs; current spliced linear/log expression is
added separately. No unspliced value or unspliced library total enters a predictor.

## Prespecified training quality gate and observed results

Each gene requires at least 5% detection and 50 expressing cells in each splicing layer,
20 jointly expressing cells, finite nonconstant velocity, positive finite gamma, full-population
phase-portrait R² >=0.01, and gamma coefficient of variation <=0.50 across 100 seeded training
bootstraps. Required prediction-fitting scopes must retain positive finite kinetic estimates.
These are operational checks, not universal standards or proof of temporal validity. Primary
gene eligibility never depends on prediction R² or validation outcomes.

"""
        + markdown(selected)
        + "\n\n"
    )
    if gate["status"] != "passed":
        text += """**The primary gate failed.**
None of the nine measured genes satisfies all checks.
Krt35 is the only gene with phase-portrait R² above 0.01, but its unspliced detection is below
5%. Other measured genes fail phase-portrait fit and/or splicing detection/support requirements.
Dlx3 is unavailable. Consequently V0–V4, matched-random, depth, calibration and analytical
predictive controls were **not fitted**, and no validation RNA outcomes were read. Their R²,
MSE and ATAC increments are null with explicit blocked reasons, not zero-valued scores.
There is no velocity prediction result establishing either benefit or absence of ATAC information.

"""
    elif not manifest["validation_outcomes_read"]:
        text += (
            "The velocity-only stage completed. Predictive models and validation outcomes "
            "were not requested.\n\n"
        )
    else:
        text += (
            "Primary comparison results:\n\n"
            + markdown(pd.read_csv(tables / "aggregate_metrics.csv"))
            + "\n\n"
        )
    text += (
        "## Prespecified sensitivity diagnostics\n\n98th-percentile QC:\n\n"
        + markdown(
            sensitivity[
                [
                    "gene_id",
                    "gamma",
                    "phase_portrait_r2",
                    "gamma_bootstrap_cv",
                    "qualified",
                    "reason",
                ]
            ]
        )
        + "\n\n"
    )
    text += "Training label sensitivity to quantile choice:\n\n" + markdown(quantile) + "\n\n"
    text += "RNA-only dynamical derivative diagnostics:\n\n" + markdown(dynamic) + "\n\n"
    text += (
        """Sensitivity estimates do not replace the primary estimator
or rescue a failed primary gate.
High label correlations can arise because estimates share the same U and S observations. They
are not independent confirmation of a differentiation direction or biological velocity accuracy.
The dynamical diagnostic uses the frozen derivative formula
`effective_beta * (U / fit_scaling) - gamma * S`, matching scVelo's parameter conventions.
It does not use a MultiVelo label, RNA velocity graph, or ATAC-informed moment estimate.
Computed dynamical derivatives are not a support-gate pass. Low fitted likelihood, including
Trps1 below scVelo's 0.001 default, is flagged separately. No dynamical validation outcomes were
read and this diagnostic was not substituted for the failed primary estimator.

## Conditional models and execution status

The implemented gated comparison is V0 (current spliced expression plus protected RNA context),
V1 (+fresh global TF-IDF/30-LSI), V2 (+promoter sum), V3 (+promoter/at-most-50 selected distal
peaks), and V4 (V0 plus honest residual correction). The inherited Phase 4 genomic definitions
are verified rather than refitted from expression. The alpha grid is 0.01,0.1,1,10,100,1000,
with pooled training-CV MSE and larger-alpha ties. Main folds are the frozen five assignments;
RNA nuisance fits use three inner folds. Kinetic estimates are refitted within those scopes.
Distal ranking and correction training use nested OOF residuals whose query cells fitted neither
kinetics nor RNA regression. OOF-versus-final label drift is explicitly saved when modeling runs.

Five random-peak sets match promoter/distal feature counts and training detection, excluding
all ten genes' candidate cis regions. RNA/ATAC depth and mean-residual calibration controls are
prespecified. The analytical subtraction control predicts `mean(training U) - gamma*S`;
its error is exactly `U_query - mean(training U)`, exposing the arithmetic RNA dependence.
Subgroup validation R² requires at least 30 cells and nonconstant outcomes. All ten genes,
including unavailable/unreliable cases, remain in reporting. No outcome-based gene ranking is used.

"""
        + markdown(statuses)
        + "\n\n"
    )
    text += """## Three tasks and their remaining circularity

| Task | What the target measures | What it avoids | What remains |
| --- | --- | --- | --- |
| Phases 2–3 downstream/change expression | RNA-pseudotime kernel curves and subtraction | \
Does not pretend to measure chronological follow-up | Deterministic curve/pseudotime \
construction; RNA-derived order and selection; explicit current-expression subtraction |
| Phase 4 measured expression | Simultaneous measured target RNA | Avoids future-curve \
identity; excludes targets before predictor normalization | Shared compositional library, \
correlated transcriptome, cohort/gene selection; no dynamics |
| Phase 5A RNA velocity | Model-based unspliced-minus-spliced kinetic residual | Uses target \
unspliced information withheld from predictors; avoids prior pseudotime curves and \
ATAC-derived labels | Shared spliced subtraction, normalization, steady-state/kinetic \
assumptions, count noise, inherited source filtering and prior cohort/gene selection |

None measures observed future expression. R² values across these tasks are not directly comparable
because labels, units, support and noise differ. ATAC gains, if established in a supported velocity
experiment, would be conditional associations beyond specified RNA features, not proof of
causality, regulatory priming, temporal precedence or independent biological forecasting.

## Recommendation for Phase 5B

The present panel does not support treating the primary velocity estimate as a validated dynamic
prediction endpoint. First assess the public 21 GB BAM in a separate recount task: verify reference
assembly, CB/UMI tags or documented barcode parsing, recover the exact matching GTF/repeat
annotation, and quantify an unfiltered Velocyto loom retaining Dlx3 and the full measured gene
universe. Validate identities/count provenance against available raw splicing counts before use.
An alternative is an unsent request for `skin_XCISH.loom` and its original quantification protocol.
Do not silently loosen this run's QC thresholds or choose genes by noisy prediction performance.

For temporal validation, prioritize independent biological replicates with actual sampled times
or metabolic-labeling measurements, ideally paired with ATAC and matching differentiation states.
Use verified replicate-held-out partitions and freeze target/feature choices in training.
Destructive
single-cell assays generally require population/replicate-level temporal validation rather than
claiming repeated observations of the same cell. Snapshot kinetic residuals alone cannot validate
the proposed regulatory-priming mechanism. Phase 5B is a recommendation, not an executed experiment.

## Figures and provenance

All displayed numerical values derive from actual executed source inspection and training-only
RNA measurements. No illustrative performance values or fabricated validation predictions appear.

"""
    for name, caption in CAPTIONS.items():
        text += (
            f"**{name}.pdf.** {caption}\n\n"
            f"![{caption}](../../results/phase5a/figures/{name}.png)\n\n"
        )
    text += f"""## Validation and reproduction

Independent validation: **{validation["status"]}**. Source files, selected-row count integrity,
arithmetic reconstruction, kinetic fitting ledgers, blocked-prediction enforcement, previous
artifact preservation, and numerical reproducibility are checked independently. Earlier code,
results, the evidence package, and environment/dependency files are preserved. Test measurement
reads: {manifest["test_measurement_reads"]}; future-target/reference payload reads:
{manifest["future_reference_reads"]}; validation outcomes read:
{manifest["validation_outcomes_read"]}.
Full validation/test splicing layers were not validated or inspected when the training gate failed.

The isolated scVelo 0.3.4 environment is frozen in `requirements-phase5a-lock.txt`. Large inputs,
per-cell outputs and fitted states stay in ignored Phase 5A data directories. Lightweight artifacts
are <=5 MiB, with seed 42, an 8 GiB budget and at most four numerical threads. Cache reuse checks
input, code, configuration, software and artifact hashes; rebuilding is restricted to Phase 5A.

```bash
source .venv-phase5a/bin/activate
export PYTHONPATH=src
python -m cisreg.phase5a --stage all
python scripts/validate_phase5a_outputs.py --checks
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

No test evaluation, author correspondence, substantial BAM processing, automatic commit or push
was performed. A scientific blocker is distinct from a software-validation failure.
"""
    paths["report"].write_text(text)
