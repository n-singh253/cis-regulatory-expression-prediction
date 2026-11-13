# Phase 5A: RNA velocity feasibility and conditional ATAC prediction

Scientific outcome: **SCIENTIFICALLY_BLOCKED**. Independent output validation:
**passed**. Qualifying primary genes: **0/10**; the
prespecified minimum is **5**. No scientific threshold was relaxed.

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

| source | cells | genes_or_gene_activities | shared_original_genes | source_only_genes | original_genes_absent | cells_matched_to_repository | unmatched_source_cells |
| --- | --- | --- | --- | --- | --- | --- | --- |
| multivelo_rna | 6436 | 962 | 943 | 19 | 22353 | 6230 | 206 |
| multivelo_atac | 6436 | 962 | 943 | 19 | 22353 | 6230 | 206 |
| ocelli_rna | 7160 | 6731 | 6560 | 171 | 16736 | 6898 | 262 |

Matched frozen lineage populations (identifier metadata only):

| source | cell_type | partition | cells | measurement_read |
| --- | --- | --- | --- | --- |
| multivelo_rna | Hair Shaft-cuticle.cortex | train | 674 | False |
| multivelo_rna | Hair Shaft-cuticle.cortex | validation | 152 | False |
| multivelo_rna | TAC-1 | train | 2073 | False |
| multivelo_rna | TAC-1 | validation | 435 | False |
| multivelo_atac | Hair Shaft-cuticle.cortex | train | 674 | False |
| multivelo_atac | Hair Shaft-cuticle.cortex | validation | 152 | False |
| multivelo_atac | TAC-1 | train | 2073 | False |
| multivelo_atac | TAC-1 | validation | 435 | False |
| ocelli_rna | Hair Shaft-cuticle.cortex | train | 789 | False |
| ocelli_rna | Hair Shaft-cuticle.cortex | validation | 169 | False |
| ocelli_rna | TAC-1 | train | 2283 | False |
| ocelli_rna | TAC-1 | validation | 488 | False |

MultiVelo identifiers are in the ATAC namespace. Alignment uses the author's explicit
ATAC-to-RNA barcode crosswalk, documented comma-to-dot formatting, and the repository's stage
suffix. Ocelli identifiers are already in the RNA namespace and need only the stage suffix.
No barcode arithmetic, inferred cell matching, or plate-as-replicate interpretation is used.
Test identifiers were used only for metadata overlap; no test matrix rows were selected.

Published annotations differ literally for **5283/6898** matched Ocelli cells. Some differences reflect finer names (for example cortex and IRS subtypes), but there
are also same-name TAC-1/TAC-2 assignment differences. Frozen labels were independently checked
against the original author crosswalk and agree exactly. Both source annotations and the original
frozen cohort are preserved; no label mapping, cell removal, or cohort reassignment reconciles
this disagreement. Its cause is unresolved: reannotation or upstream curation differences cannot
be distinguished from identifiers alone. It is an additional lineage-interpretation limitation.

| source | published_cell_type | frozen_cell_type | cells |
| --- | --- | --- | --- |
| ocelli_rna | HS - Cortex | Hair Shaft-cuticle.cortex | 957 |
| ocelli_rna | HS - Cortex | IRS | 1 |
| ocelli_rna | HS - Cortex | Medulla | 4 |
| ocelli_rna | HS - Cortex | TAC-1 | 181 |
| ocelli_rna | HS - Cortex | TAC-2 | 37 |
| ocelli_rna | HS - Medulla | Hair Shaft-cuticle.cortex | 29 |
| ocelli_rna | HS - Medulla | IRS | 2 |
| ocelli_rna | HS - Medulla | Medulla | 617 |
| ocelli_rna | HS - Medulla | TAC-1 | 196 |
| ocelli_rna | HS - Medulla | TAC-2 | 15 |
| ocelli_rna | IRS - Henle's layer | Hair Shaft-cuticle.cortex | 4 |
| ocelli_rna | IRS - Henle's layer | IRS | 505 |
| ocelli_rna | IRS - Henle's layer | Medulla | 171 |
| ocelli_rna | IRS - Henle's layer | TAC-1 | 223 |
| ocelli_rna | IRS - Henle's layer | TAC-2 | 339 |
| ocelli_rna | IRS - Huxley's layer | Hair Shaft-cuticle.cortex | 48 |
| ocelli_rna | IRS - Huxley's layer | IRS | 1 |
| ocelli_rna | IRS - Huxley's layer | Medulla | 10 |
| ocelli_rna | IRS - Huxley's layer | TAC-1 | 534 |
| ocelli_rna | IRS - Huxley's layer | TAC-2 | 301 |
| ocelli_rna | TAC-1 | Hair Shaft-cuticle.cortex | 29 |
| ocelli_rna | TAC-1 | IRS | 60 |
| ocelli_rna | TAC-1 | Medulla | 13 |
| ocelli_rna | TAC-1 | TAC-1 | 1485 |
| ocelli_rna | TAC-1 | TAC-2 | 145 |
| ocelli_rna | TAC-2 | Hair Shaft-cuticle.cortex | 61 |
| ocelli_rna | TAC-2 | IRS | 70 |
| ocelli_rna | TAC-2 | Medulla | 87 |
| ocelli_rna | TAC-2 | TAC-1 | 643 |
| ocelli_rna | TAC-2 | TAC-2 | 130 |



Layer representation evidence (samples are training only; moment/ATAC payloads were not read):

| source | layer | storage | shape | sample_partition | sample_cells | matrix_payload_read | noninteger_fraction | finite | nonnegative |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| multivelo_rna | spliced | csr_matrix | (np.int64(6436), np.int64(962)) | train | 100 | True | 0.9995 | True | True |
| multivelo_rna | unspliced | csr_matrix | (np.int64(6436), np.int64(962)) | train | 100 | True | 1.0000 | True | True |
| multivelo_rna | Ms | array | (6436, 962) | train | 0 | False | undefined | undefined | undefined |
| multivelo_rna | Mu | array | (6436, 962) | train | 0 | False | undefined | undefined | undefined |
| multivelo_atac | Mc | csr_matrix | (np.int64(6436), np.int64(962)) | train | 0 | False | undefined | undefined | undefined |
| ocelli_rna | spliced | csr_matrix | (np.int64(7160), np.int64(6731)) | train | 100 | True | 0.0000 | True | True |
| ocelli_rna | unspliced | csr_matrix | (np.int64(7160), np.int64(6731)) | train | 100 | True | 0.0000 | True | True |

An actionable full-count recovery route **was found** in ENA for SRR10428407:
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

| gene_id | status | n_spliced_detected | n_unspliced_detected | n_joint_detected | spliced_detection_fraction | unspliced_detection_fraction | gamma | phase_portrait_r2 | gamma_bootstrap_cv | qualified | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | unreliable | 191.0000 | 75.0000 | 16.0000 | 0.0622 | 0.0244 | 0.0124 | -0.0140 | 0.3957 | False | unspliced_detection_below_5_percent;fewer_than_20_joint_expressing_cells;phase_portrait_r2_below_0.01 |
| Krt35 | unreliable | 394.0000 | 68.0000 | 45.0000 | 0.1283 | 0.0221 | 0.0275 | 0.0233 | 0.2024 | False | unspliced_detection_below_5_percent |
| Lef1 | unreliable | 531.0000 | 1355.0000 | 393.0000 | 0.1729 | 0.4411 | 0.5608 | -0.2428 | 0.1082 | False | phase_portrait_r2_below_0.01 |
| Dlx3 | unavailable | undefined | undefined | undefined | undefined | undefined | undefined | undefined | undefined | False | absent_from_raw_splicing_gene_universe |
| Dsp | unreliable | 1934.0000 | 761.0000 | 576.0000 | 0.6296 | 0.2477 | 0.0955 | -0.1173 | 0.1305 | False | phase_portrait_r2_below_0.01 |
| Pawr | unreliable | 112.0000 | 541.0000 | 35.0000 | 0.0365 | 0.1761 | 0.0609 | -0.1349 | 0.3498 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |
| Trps1 | unreliable | 262.0000 | 1046.0000 | 198.0000 | 0.0853 | 0.3405 | 0.5817 | -0.1729 | 0.1320 | False | phase_portrait_r2_below_0.01 |
| Ammecr1 | unreliable | 378.0000 | 678.0000 | 185.0000 | 0.1230 | 0.2207 | 0.3169 | -0.1196 | 0.1473 | False | phase_portrait_r2_below_0.01 |
| Slc7a8 | unreliable | 77.0000 | 260.0000 | 23.0000 | 0.0251 | 0.0846 | 0.0686 | -0.0497 | 0.3198 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |
| Kcnh1 | unreliable | 91.0000 | 604.0000 | 56.0000 | 0.0296 | 0.1966 | 0.3617 | -0.1163 | 0.1408 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |

**The primary gate failed.**
None of the nine measured genes satisfies all checks.
Krt35 is the only gene with phase-portrait R² above 0.01, but its unspliced detection is below
5%. Other measured genes fail phase-portrait fit and/or splicing detection/support requirements.
Dlx3 is unavailable. Consequently V0–V4, matched-random, depth, calibration and analytical
predictive controls were **not fitted**, and no validation RNA outcomes were read. Their R²,
MSE and ATAC increments are null with explicit blocked reasons, not zero-valued scores.
There is no velocity prediction result establishing either benefit or absence of ATAC information.

## Prespecified sensitivity diagnostics

98th-percentile QC:

| gene_id | gamma | phase_portrait_r2 | gamma_bootstrap_cv | qualified | reason |
| --- | --- | --- | --- | --- | --- |
| Hoxc13 | 0.0114 | -0.0140 | 0.5266 | False | unspliced_detection_below_5_percent;fewer_than_20_joint_expressing_cells;phase_portrait_r2_below_0.01;unstable_bootstrap_gamma |
| Krt35 | 0.0407 | -0.0069 | 0.2503 | False | unspliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |
| Lef1 | 0.5210 | -0.2398 | 0.1393 | False | phase_portrait_r2_below_0.01 |
| Dlx3 | undefined | undefined | undefined | False | absent_from_raw_splicing_gene_universe |
| Dsp | 0.0961 | -0.1190 | 0.1718 | False | phase_portrait_r2_below_0.01 |
| Pawr | 0.0591 | -0.1349 | 0.4771 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |
| Trps1 | 0.5014 | -0.1713 | 0.1811 | False | phase_portrait_r2_below_0.01 |
| Ammecr1 | 0.3491 | -0.1315 | 0.2136 | False | phase_portrait_r2_below_0.01 |
| Slc7a8 | 0.0645 | -0.0497 | 0.3708 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |
| Kcnh1 | 0.3955 | -0.1168 | 0.2229 | False | spliced_detection_below_5_percent;phase_portrait_r2_below_0.01 |

Training label sensitivity to quantile choice:

| gene_id | primary_gamma | p98_gamma | spearman | sign_agreement |
| --- | --- | --- | --- | --- |
| Hoxc13 | 0.0124 | 0.0114 | 1.0000 | 1.0000 |
| Krt35 | 0.0275 | 0.0407 | 1.0000 | 1.0000 |
| Lef1 | 0.5608 | 0.5210 | 0.9939 | 0.9967 |
| Dsp | 0.0955 | 0.0961 | 1.0000 | 1.0000 |
| Pawr | 0.0609 | 0.0591 | 1.0000 | 1.0000 |
| Trps1 | 0.5817 | 0.5014 | 0.9890 | 0.9967 |
| Ammecr1 | 0.3169 | 0.3491 | 0.9856 | 0.9971 |
| Slc7a8 | 0.0686 | 0.0645 | 1.0000 | 1.0000 |
| Kcnh1 | 0.3617 | 0.3955 | 0.9927 | 0.9990 |

RNA-only dynamical derivative diagnostics:

| gene_id | status | fit_alpha | fit_beta | effective_beta | fit_gamma | fit_scaling | fit_likelihood | spearman_with_primary | sign_agreement_nonzero_primary | n_finite | query_derivative_rule | likelihood_below_0.001 | reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | completed | 233.3454 | 17.7377 | 8.3661 | 2.3645 | 0.4717 | 0.0922 | 0.9926 | 0.9960 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Krt35 | completed | 356.5801 | 9.3150 | 2.9033 | 1.6000 | 0.3117 | 0.0426 | 0.9116 | 0.9520 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Lef1 | completed | 67.9802 | 0.7132 | 1.0523 | 0.4071 | 1.4755 | 0.0916 | 0.9982 | 0.9980 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Dsp | completed | 109.2623 | 2.1294 | 0.7602 | 0.3537 | 0.3570 | 0.1414 | 0.9614 | 0.9481 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Pawr | completed | 71.9917 | 2.6308 | 2.8820 | 0.9722 | 1.0955 | 0.0132 | 0.9812 | 0.9887 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Trps1 | completed | 102.5163 | 0.8345 | 1.2506 | 0.5158 | 1.4986 | 0.0003 | 0.9946 | 0.9955 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | True | undefined |
| Ammecr1 | completed | 71.8405 | 1.3289 | 1.5709 | 0.6081 | 1.1821 | 0.0285 | 0.9382 | 0.9564 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Slc7a8 | completed | 96.6335 | 2.5992 | 3.3399 | 2.0211 | 1.2850 | 0.0892 | 0.9110 | 0.9522 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Kcnh1 | completed | 178.7298 | 2.8002 | 1.4176 | 1.0391 | 0.5063 | 0.0043 | 0.9951 | 0.9969 | 3072.0000 | frozen rates: effective_beta * (U / scaling) - gamma * S | False | undefined |
| Dlx3 | unavailable | undefined | undefined | undefined | undefined | undefined | undefined | undefined | undefined | undefined | undefined | undefined | absent_from_raw_splicing_gene_universe |

Sensitivity estimates do not replace the primary estimator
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

| estimator | model | status | requested_gene_fits |
| --- | --- | --- | --- |
| p98 | V-ATAC-depth | scientifically_blocked | 10 |
| p98 | V-RNA-depth | scientifically_blocked | 10 |
| p98 | V-calibration | scientifically_blocked | 10 |
| p98 | V-residual-depth | scientifically_blocked | 10 |
| p98 | V-subtraction | scientifically_blocked | 10 |
| p98 | V0 | scientifically_blocked | 10 |
| p98 | V1 | scientifically_blocked | 10 |
| p98 | V2 | scientifically_blocked | 10 |
| p98 | V3 | scientifically_blocked | 10 |
| p98 | V3-random | scientifically_blocked | 50 |
| p98 | V4 | scientifically_blocked | 10 |
| p98 | V4-random | scientifically_blocked | 50 |
| primary | V-ATAC-depth | scientifically_blocked | 10 |
| primary | V-RNA-depth | scientifically_blocked | 10 |
| primary | V-calibration | scientifically_blocked | 10 |
| primary | V-residual-depth | scientifically_blocked | 10 |
| primary | V-subtraction | scientifically_blocked | 10 |
| primary | V0 | scientifically_blocked | 10 |
| primary | V1 | scientifically_blocked | 10 |
| primary | V2 | scientifically_blocked | 10 |
| primary | V3 | scientifically_blocked | 10 |
| primary | V3-random | scientifically_blocked | 50 |
| primary | V4 | scientifically_blocked | 10 |
| primary | V4-random | scientifically_blocked | 50 |

## Three tasks and their remaining circularity

| Task | What the target measures | What it avoids | What remains |
| --- | --- | --- | --- |
| Phases 2–3 downstream/change expression | RNA-pseudotime kernel curves and subtraction | Does not pretend to measure chronological follow-up | Deterministic curve/pseudotime construction; RNA-derived order and selection; explicit current-expression subtraction |
| Phase 4 measured expression | Simultaneous measured target RNA | Avoids future-curve identity; excludes targets before predictor normalization | Shared compositional library, correlated transcriptome, cohort/gene selection; no dynamics |
| Phase 5A RNA velocity | Model-based unspliced-minus-spliced kinetic residual | Uses target unspliced information withheld from predictors; avoids prior pseudotime curves and ATAC-derived labels | Shared spliced subtraction, normalization, steady-state/kinetic assumptions, count noise, inherited source filtering and prior cohort/gene selection |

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

**01_source_coverage.pdf.** Published RNA source coverage and matched training/validation cohort sizes. Coverage uses identifiers and annotation metadata only; normalized MultiVelo layers are not raw splicing counts.

![Published RNA source coverage and matched training/validation cohort sizes. Coverage uses identifiers and annotation metadata only; normalized MultiVelo layers are not raw splicing counts.](../../results/phase5a/figures/01_source_coverage.png)

**02_training_phase_portraits.pdf.** Training-only unsmoothed normalized spliced/unspliced phase portraits for all ten frozen genes. Lines use the primary scVelo extreme-quantile slope. Missing Dlx3 is explicitly marked; axes are retained-source counts per 10000, not log expression.

![Training-only unsmoothed normalized spliced/unspliced phase portraits for all ten frozen genes. Lines use the primary scVelo extreme-quantile slope. Missing Dlx3 is explicitly marked; axes are retained-source counts per 10000, not log expression.](../../results/phase5a/figures/02_training_phase_portraits.png)

**03_training_velocity_QC.pdf.** Primary training kinetic slopes with 95% bootstrap percentile intervals, full-population phase-portrait R², and splicing detection fractions. Lines show the prespecified operational thresholds; no threshold was relaxed.

![Primary training kinetic slopes with 95% bootstrap percentile intervals, full-population phase-portrait R², and splicing detection fractions. Lines show the prespecified operational thresholds; no threshold was relaxed.](../../results/phase5a/figures/03_training_velocity_QC.png)

**04_estimator_sensitivity.pdf.** Training-only comparisons of the primary and 98th-percentile slopes, and RNA-only dynamical derivative diagnostics. Shared measurements can produce high label correlation despite poor phase-portrait fit; agreement does not validate biological time.

![Training-only comparisons of the primary and 98th-percentile slopes, and RNA-only dynamical derivative diagnostics. Shared measurements can produce high label correlation despite poor phase-portrait fit; agreement does not validate biological time.](../../results/phase5a/figures/04_estimator_sensitivity.png)

**05_prediction_status.pdf.** Validation comparison status. When the primary five-gene support gate fails, no V0–V4 or control is fitted and no validation R² is computed. Missing scores are not zeros.

![Validation comparison status. When the primary five-gene support gate fails, no V0–V4 or control is fitted and no validation R² is computed. Missing scores are not zeros.](../../results/phase5a/figures/05_prediction_status.png)

## Validation and reproduction

Independent validation: **passed**. Source files, selected-row count integrity,
arithmetic reconstruction, kinetic fitting ledgers, blocked-prediction enforcement, previous
artifact preservation, and numerical reproducibility are checked independently. Earlier code,
results, the evidence package, and environment/dependency files are preserved. Test measurement
reads: 0; future-target/reference payload reads:
0; validation outcomes read:
False.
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
