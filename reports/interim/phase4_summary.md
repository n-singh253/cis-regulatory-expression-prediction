# Phase 4: conditional observed-expression learning

Execution: **actual_data_executed**. Independent validation: **passed**.
This is a separate actual-data experiment. No previous results or evidence figures were replaced.

## Cohort, outcomes, and isolation

All 3,083 training and 660 validation
TAC-1/hair-shaft cells are eligible; zero context-library exclusions:
0. No Phase 2B support,
projection, or pseudotime filters apply. The ten native gene identifiers are
Hoxc13, Krt35, Lef1, Dlx3, Dsp, Pawr, Trps1, Ammecr1, Slc7a8, Kcnh1. Outcomes are measured simultaneous RNA:
`log1p(10000 × gene count / total counts across all 23296 measured genes)`;
observed zeros remain valid.
The predictor context removes **all ten genes before** library totals, normalization, HVGs or PCA,
leaving 23286 genes. Outcome normalization still depends on full-library target counts. Consequently
this experiment tests incremental prediction beyond specified RNA representations, not independence
from the entire transcriptome or an independently normalized outcome.

Logical measurement accesses: [{"operation": "paired_metadata", "expression_read": false}, {"operation": "frozen_partition_metadata", "expression_read": false}, {"operation": "frozen_ten_gene_metadata", "expression_read": false}, {"operation": "paired_counts", "purpose": "fit", "n_cells": 3083, "partitions": {"train": 3083}, "training_frozen": false}, {"operation": "frozen_reference_fold_metadata", "expression_read": false}, {"operation": "paired_counts", "purpose": "frozen_validation", "n_cells": 660, "partitions": {"validation": 660}, "training_frozen": true}].
Training choices were frozen before validation measurement access. Frozen test measurement/target
reads: 0; future-label/reference payload reads:
0. Only prior partition/fold/gene metadata is reused. Metadata and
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

Annotation audit status: **completed**.

Every local peak (340,341/340,341) occurs unchanged
in the [author BED](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.peaks.bed.gz);
start+1 matches: 0. The curator directly formats BED coordinates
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

| gene_id | status | reason | annotation_gene_id | chrom | strand | n_TSS | n_promoter_peaks | n_distal_candidates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | completed | undefined | ENSMUSG00000001655.6 | chr15 | + | 1 | 7 | 255 |
| Krt35 | completed | undefined | ENSMUSG00000048013.9 | chr11 | - | 2 | 4 | 229 |
| Lef1 | completed | undefined | ENSMUSG00000027985.14 | chr3 | + | 5 | 9 | 176 |
| Dlx3 | completed | undefined | ENSMUSG00000001510.8 | chr11 | + | 1 | 7 | 328 |
| Dsp | completed | undefined | ENSMUSG00000054889.10 | chr13 | + | 3 | 10 | 225 |
| Pawr | completed | undefined | ENSMUSG00000035873.8 | chr10 | + | 2 | 9 | 170 |
| Trps1 | completed | undefined | ENSMUSG00000038679.16 | chr15 | - | 8 | 11 | 94 |
| Ammecr1 | completed | undefined | ENSMUSG00000042225.3 | chrX | - | 1 | 5 | 81 |
| Slc7a8 | completed | undefined | ENSMUSG00000022180.7 | chr14 | - | 2 | 4 | 146 |
| Kcnh1 | completed | undefined | ENSMUSG00000058248.12 | chr1 | + | 2 | 5 | 139 |

## Validation results

Executed cohort counts:

| partition | cell_type | available_cells | context_zero_libraries | ATAC_zero_libraries | eligible_cells |
| --- | --- | --- | --- | --- | --- |
| train | Hair Shaft-cuticle.cortex | 794 | 0 | 0 | 794 |
| train | TAC-1 | 2289 | 0 | 0 | 2289 |
| validation | Hair Shaft-cuticle.cortex | 170 | 0 | 0 | 170 |
| validation | TAC-1 | 490 | 0 | 0 | 490 |

R0 macro mean R²: **0.2241**. RNA-HVG sensitivity: **0.0484**.

RNA + global ATAC: macro mean R² 0.2262, ΔR² +0.0021, 10/10 genes with defined R².

RNA + promoter/distal: macro mean R² 0.1986, ΔR² -0.0255, 10/10 genes with defined R².

CRRL promoter/distal: macro mean R² 0.2050, ΔR² -0.0191, 10/10 genes with defined R².

Gene-linked promoter/distal accessibility did not improve aggregate validation.
Joint promoter/distal ridge reduced R² for 9/10 requested genes;
CRRL promoter/distal reduced it for 9/10 requested genes.
Promoter aggregate ΔR²: +0.0001. Global ATAC ΔR²: +0.0021;
RNA-plus-depth ΔR²: +0.0010. Technical information is a relevant comparator.
The matched-random and state-preserving controls below provide descriptive context; they do not
establish a significance level or gene-specific regulation. Linked distal models do not improve on random-peak control averages; their negative increments resemble permutation controls.
All negative outcomes and all control seeds are retained.

The higher-dimensional RNA-HVG sensitivity performs worse than RNA PCs on this validation
set (0.0484 versus 0.2241); higher dimensionality alone does not make it a stronger baseline.
It selects the largest permitted alpha for 10/10 genes, indicating a grid-boundary
limitation when this count is nonzero. The grid was not expanded after validation. This sensitivity
does not prove that 30 PCs capture all useful non-target RNA information, nor turn a global
increment
into
evidence of independence from the transcriptome.

| model | n_genes_available | mean_r2 | median_r2 | mean_mse | mean_mae | mean_delta_r2 |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | 10 | 0.2241 | 0.2061 | 0.8797 | 0.6728 | 0.0000 |
| R0-HVG | 10 | 0.0484 | 0.0489 | 1.0692 | 0.7677 | -0.1757 |
| R1 | 10 | 0.2262 | 0.2096 | 0.8762 | 0.6732 | 0.0021 |
| R2-aggregate | 10 | 0.2242 | 0.2065 | 0.8790 | 0.6726 | 0.0001 |
| R2-individual | 10 | 0.2220 | 0.2037 | 0.8821 | 0.6739 | -0.0021 |
| R3-promoter_distal | 10 | 0.1986 | 0.1794 | 0.9125 | 0.6860 | -0.0255 |
| R3-distal | 10 | 0.1985 | 0.1791 | 0.9133 | 0.6862 | -0.0256 |
| CRRL-promoter | 10 | 0.2240 | 0.2065 | 0.8794 | 0.6722 | -0.0001 |
| CRRL-distal | 10 | 0.2051 | 0.1838 | 0.9032 | 0.6790 | -0.0190 |
| CRRL-promoter_distal | 10 | 0.2050 | 0.1840 | 0.9028 | 0.6789 | -0.0191 |
| RNA-depth | 10 | 0.2251 | 0.2078 | 0.8783 | 0.6728 | 0.0010 |
| CRRL-depth | 10 | 0.2246 | 0.2053 | 0.8792 | 0.6727 | 0.0005 |
| RNA-calibration | 10 | 0.2241 | 0.2062 | 0.8797 | 0.6726 | 0.0000 |

Gene-wise validation R² (all ten retained):

| gene_id | R0 | R0-HVG | R1 | R2-aggregate | R3-promoter_distal | CRRL-promoter_distal |
| --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | 0.1255 | -0.0544 | 0.1257 | 0.1267 | 0.1013 | 0.1103 |
| Krt35 | 0.2878 | 0.1933 | 0.2882 | 0.2869 | 0.2646 | 0.2728 |
| Lef1 | 0.4464 | 0.3201 | 0.4507 | 0.4462 | 0.4068 | 0.4244 |
| Dlx3 | 0.0486 | -0.2038 | 0.0496 | 0.0482 | 0.0099 | 0.0071 |
| Dsp | 0.1532 | -0.0243 | 0.1597 | 0.1530 | 0.1044 | 0.1119 |
| Pawr | 0.0506 | -0.1669 | 0.0523 | 0.0506 | 0.0572 | 0.0548 |
| Trps1 | 0.3734 | 0.2662 | 0.3765 | 0.3775 | 0.3585 | 0.3641 |
| Ammecr1 | 0.2591 | 0.1222 | 0.2596 | 0.2599 | 0.2544 | 0.2562 |
| Slc7a8 | 0.0787 | -0.2241 | 0.0793 | 0.0746 | 0.0568 | 0.0570 |
| Kcnh1 | 0.4177 | 0.2554 | 0.4201 | 0.4181 | 0.3723 | 0.3912 |

## Honest residual and calibration diagnostics

| gene_id | OOF_RNA_mse | final_in_sample_RNA_mse | OOF_residual_mean | OOF_vs_final_mean_absolute_difference |
| --- | --- | --- | --- | --- |
| Hoxc13 | 0.3597 | 0.3494 | -0.0014 | 0.0460 |
| Krt35 | 0.5864 | 0.5730 | -0.0014 | 0.0731 |
| Lef1 | 1.3921 | 1.3602 | -0.0013 | 0.1341 |
| Dlx3 | 0.6606 | 0.6477 | -0.0013 | 0.0648 |
| Dsp | 1.6683 | 1.6305 | 0.0012 | 0.1127 |
| Pawr | 0.8505 | 0.8317 | -0.0003 | 0.0692 |
| Trps1 | 1.3607 | 1.3334 | 0.0003 | 0.1330 |
| Ammecr1 | 1.0467 | 1.0300 | 0.0001 | 0.0839 |
| Slc7a8 | 0.4643 | 0.4513 | 0.0010 | 0.0572 |
| Kcnh1 | 0.7902 | 0.7724 | -0.0039 | 0.0968 |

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

| model | replicates | mean_delta_r2 | minimum_delta_r2 | maximum_delta_r2 |
| --- | --- | --- | --- | --- |
| CRRL-permuted | 10 | -0.0192 | -0.0251 | -0.0100 |
| CRRL-random | 5 | -0.0098 | -0.0138 | -0.0059 |
| R1-permuted | 10 | 0.0003 | -0.0006 | 0.0014 |
| R3-permuted | 10 | -0.0240 | -0.0310 | -0.0131 |
| R3-random | 5 | -0.0137 | -0.0180 | -0.0093 |

Every control replicate:

| model | replicate | n_genes_available | mean_r2 | mean_delta_r2 |
| --- | --- | --- | --- | --- |
| CRRL-permuted | 0 | 10 | 0.2014 | -0.0227 |
| CRRL-permuted | 1 | 10 | 0.2024 | -0.0217 |
| CRRL-permuted | 2 | 10 | 0.2141 | -0.0100 |
| CRRL-permuted | 3 | 10 | 0.2088 | -0.0153 |
| CRRL-permuted | 4 | 10 | 0.1990 | -0.0251 |
| CRRL-permuted | 5 | 10 | 0.2002 | -0.0239 |
| CRRL-permuted | 6 | 10 | 0.2113 | -0.0128 |
| CRRL-permuted | 7 | 10 | 0.2048 | -0.0193 |
| CRRL-permuted | 8 | 10 | 0.2015 | -0.0226 |
| CRRL-permuted | 9 | 10 | 0.2057 | -0.0184 |
| CRRL-random | 0 | 10 | 0.2134 | -0.0107 |
| CRRL-random | 1 | 10 | 0.2161 | -0.0080 |
| CRRL-random | 2 | 10 | 0.2136 | -0.0105 |
| CRRL-random | 3 | 10 | 0.2103 | -0.0138 |
| CRRL-random | 4 | 10 | 0.2182 | -0.0059 |
| R1-permuted | 0 | 10 | 0.2241 | -0.0000 |
| R1-permuted | 1 | 10 | 0.2246 | 0.0005 |
| R1-permuted | 2 | 10 | 0.2235 | -0.0006 |
| R1-permuted | 3 | 10 | 0.2249 | 0.0008 |
| R1-permuted | 4 | 10 | 0.2242 | 0.0001 |
| R1-permuted | 5 | 10 | 0.2245 | 0.0004 |
| R1-permuted | 6 | 10 | 0.2236 | -0.0005 |
| R1-permuted | 7 | 10 | 0.2242 | 0.0002 |
| R1-permuted | 8 | 10 | 0.2248 | 0.0007 |
| R1-permuted | 9 | 10 | 0.2255 | 0.0014 |
| R3-permuted | 0 | 10 | 0.1963 | -0.0278 |
| R3-permuted | 1 | 10 | 0.1967 | -0.0274 |
| R3-permuted | 2 | 10 | 0.2109 | -0.0131 |
| R3-permuted | 3 | 10 | 0.2053 | -0.0188 |
| R3-permuted | 4 | 10 | 0.1931 | -0.0310 |
| R3-permuted | 5 | 10 | 0.1949 | -0.0292 |
| R3-permuted | 6 | 10 | 0.2076 | -0.0165 |
| R3-permuted | 7 | 10 | 0.1988 | -0.0253 |
| R3-permuted | 8 | 10 | 0.1958 | -0.0283 |
| R3-permuted | 9 | 10 | 0.2014 | -0.0227 |
| R3-random | 0 | 10 | 0.2101 | -0.0140 |
| R3-random | 1 | 10 | 0.2119 | -0.0122 |
| R3-random | 2 | 10 | 0.2092 | -0.0149 |
| R3-random | 3 | 10 | 0.2061 | -0.0180 |
| R3-random | 4 | 10 | 0.2148 | -0.0093 |

TAC-1 versus hair-shaft diagnostics (macro means across defined gene-wise R²; subgroups require ≥30 cells and nonconstant outcomes):

| model | cell_type | n_genes | n_cells_per_gene | mean_r2 |
| --- | --- | --- | --- | --- |
| CRRL-depth | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0664 |
| CRRL-depth | TAC-1 | 10 | 490 | 0.1070 |
| CRRL-distal | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0341 |
| CRRL-distal | TAC-1 | 10 | 490 | 0.0836 |
| CRRL-promoter | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0654 |
| CRRL-promoter | TAC-1 | 10 | 490 | 0.1067 |
| CRRL-promoter_distal | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0339 |
| CRRL-promoter_distal | TAC-1 | 10 | 490 | 0.0837 |
| R0 | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0652 |
| R0 | TAC-1 | 10 | 490 | 0.1068 |
| R0-HVG | Hair Shaft-cuticle.cortex | 10 | 170 | -0.0642 |
| R0-HVG | TAC-1 | 10 | 490 | -0.2188 |
| R1 | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0669 |
| R1 | TAC-1 | 10 | 490 | 0.1094 |
| R2-aggregate | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0654 |
| R2-aggregate | TAC-1 | 10 | 490 | 0.1070 |
| R2-individual | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0628 |
| R2-individual | TAC-1 | 10 | 490 | 0.1026 |
| R3-distal | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0200 |
| R3-distal | TAC-1 | 10 | 490 | 0.0749 |
| R3-promoter_distal | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0198 |
| R3-promoter_distal | TAC-1 | 10 | 490 | 0.0755 |
| RNA-calibration | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0651 |
| RNA-calibration | TAC-1 | 10 | 490 | 0.1069 |
| RNA-depth | Hair Shaft-cuticle.cortex | 10 | 170 | 0.0675 |
| RNA-depth | TAC-1 | 10 | 490 | 0.1073 |

## Model and control execution status

| model | status | gene_fits |
| --- | --- | --- |
| CRRL-depth | completed | 10 |
| CRRL-distal | completed | 10 |
| CRRL-permuted | completed | 100 |
| CRRL-promoter | completed | 10 |
| CRRL-promoter_distal | completed | 10 |
| CRRL-random | completed | 50 |
| R0 | completed | 10 |
| R0-HVG | completed | 10 |
| R1 | completed | 10 |
| R1-permuted | completed | 100 |
| R2-aggregate | completed | 10 |
| R2-individual | completed | 10 |
| R3-distal | completed | 10 |
| R3-permuted | completed | 100 |
| R3-promoter_distal | completed | 10 |
| R3-random | completed | 50 |
| RNA-calibration | completed | 10 |
| RNA-depth | completed | 10 |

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

**01_rna_multimodal_r2.pdf.** Mean and median gene-wise validation R² for observed target RNA. Negative values are retained; each model uses the same eligible validation cells.

![Mean and median gene-wise validation R² for observed target RNA. Negative values are retained; each model uses the same eligible validation cells.](../../results/phase4/figures/01_rna_multimodal_r2.png)

**02_per_gene_increment.pdf.** Per-gene validation ΔR² relative to the 30-PC RNA baseline for accessibility families, displayed to four decimals. RNA-HVG sensitivity is in Figure 1 and the tables. N/A denotes unavailable comparisons.

![Per-gene validation ΔR² relative to the 30-PC RNA baseline for accessibility families, displayed to four decimals. RNA-HVG sensitivity is in Figure 1 and the tables. N/A denotes unavailable comparisons.](../../results/phase4/figures/02_per_gene_increment.png)

**03_promoter_distal_ablation.pdf.** Promoter, distal, and combined accessibility increments for joint ridge and CRRL. Each point is a gene; diamonds are available-gene macro means, without significance claims.

![Promoter, distal, and combined accessibility increments for joint ridge and CRRL. Each point is a gene; diamonds are available-gene macro means, without significance claims.](../../results/phase4/figures/03_promoter_distal_ablation.png)

**04_residual_correction.pdf.** Frozen CRRL promoter/distal corrections versus validation RNA-baseline error for prespecified Krt35, Dlx3, and Dsp. The diagonal is perfect error correction; these are simultaneous measurements.

![Frozen CRRL promoter/distal corrections versus validation RNA-baseline error for prespecified Krt35, Dlx3, and Dsp. The diagonal is perfect error correction; these are simultaneous measurements.](../../results/phase4/figures/04_residual_correction.png)

**05_peak_features.pdf.** Distinct promoter peaks and distal candidates from all GENCODE M25 transcript TSSs, with training-selected distal counts. Proximity and association do not validate enhancer activity.

![Distinct promoter peaks and distal candidates from all GENCODE M25 transcript TSSs, with training-selected distal counts. Proximity and association do not validate enhancer activity.](../../results/phase4/figures/05_peak_features.png)

**06_negative_controls.pdf.** All five matched-random and ten within-RNA-state permutation replicates, summarized by macro mean validation ΔR². Validation inputs stay unpermuted. No replicate is selected and no permutation p-value is calculated.

![All five matched-random and ten within-RNA-state permutation replicates, summarized by macro mean validation ΔR². Validation inputs stay unpermuted. No replicate is selected and no permutation p-value is calculated.](../../results/phase4/figures/06_negative_controls.png)

## Validation, reproduction, and artifacts

Independent validation: **passed**; see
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
