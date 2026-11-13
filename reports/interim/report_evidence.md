# COMS W4762 interim-report evidence package

Review date: 2026-11-12 (America/New_York). This is evidence for a three-page report, not a new experiment or a final test evaluation. All paths below are repository-relative or package-relative; no machine-specific paths or cell-level data are distributed.

## 1. Recommended report focus

**Defensible conclusion:** RNA-context ridge improves validation agreement beyond current target-gene expression for these inferred labels, while pseudotime controls reveal strong construction circularity. Independent chromatin contribution and biological forecasting remain untested.

For a three-page report, prioritize the recovered pseudotime panel, aggregate validation R-squared figure, and a compact results table. Use PCA/UMAP as descriptive context if space allows. The copied UMAPs are complete multi-panel originals; their fine annotation legends need full-width placement. All six requested figure themes are supplied, but they need not all appear in three pages. Prefer supplied PDF counterparts where available; PNGs are suitable for LaTeX otherwise.

## 2. Verified dataset and sample counts

| Dataset | Modality | Cells | Features |
| --- | --- | --- | --- |
| mouse_skin | RNA | 31,220 | 23,296 |
| mouse_skin | ATAC | 31,220 | 340,341 |
| bone_marrow | RNA | 69,249 | 13,431 |
| bone_marrow | ATAC | 69,249 | 116,490 |

These are available curated matrices, not an assertion about every sequenced cell or every genomic feature. Mouse modalities have exact paired identifiers and 22 supplied cell-type labels. Phase 1 applied no additional biological QC cutoffs and retained all available cells/features; earlier curation is incompletely documented. Bone marrow (10 donors, four sites) was inspected separately and did **not** supply the Phase 3 regression results.

PCA diagnostic: PC1=3.024894%, PC2=2.683357%, cumulative PC1+PC2=5.708251%. Percentages come directly from saved explained-variance ratios for centered, unscaled PCA on 2,000 HVGs; they are not renormalized over displayed components. All 31,220 saved two-dimensional PCA rows are finite and have annotations. No RNA count matrix was loaded for this rendering.

### Recovered lineage and frozen target support

The selected recovery experiment is `tac1_to_hair_shaft`. It contains **3,083 training cells: 2,289 TAC-1 and 794 Hair Shaft-cuticle.cortex**. All lie in the primary root component. The root is a TAC-1 population PCA medoid; individual sparse-marker zeros do not veto a root.

| Recovery quantity | Verified value | Prespecified operational threshold |
| --- | --- | --- |
| Hair-shaft minus TAC-1 median normalized DPT | 0.367001429 | at least 0.15 |
| Median pseudotime stability Spearman | 0.921985670 | at least 0.80 |
| Minimum pseudotime stability Spearman | 0.726302174 | at least 0.60 |
| Primary root-component coverage | 1.000000 | at least 0.90 |
| Terminal-module binned association | 0.876691729 | at least 0.50 |

Stability is **eight comparisons against the primary k=30 medoid trajectory**: k=15/30/50 crossed with the population medoid and two seeded central alternatives, excluding the primary self-comparison. Spearman is computed on shared finite training cells. It is neither all pairwise comparisons nor independent lineage-tracing validation. The remaining operational checks in the saved recovery result also passed.

| Partition | Lineage cells | Supported per gene | Support (%) | Evidence |
| --- | --- | --- | --- | --- |
| train | 3,083 | 3,000 | 97.308 | target table checked |
| validation | 660 | 633 | 95.909 | target table checked |
| test (metadata only) | 662 | 637 | 96.224 | saved support aggregate only |

The 637 supported test cells are verified **only against the saved aggregate support CSV**. No frozen test target, test assignment or test predictor file was opened in this review. All performance numbers below use validation cells, not these test cells. Lineage total is 4,405 across the frozen partitions; inclusion in a partition does not guarantee target support.

Selected measured feature IDs/symbols, unchanged from Stage 2B: **Hoxc13, Krt35, Lef1, Dlx3, Dsp, Pawr, Trps1, Ammecr1, Slc7a8, Kcnh1**. Each passes saved training-only detection/trend/support criteria; no Ensembl identities are invented. Dlx3 has a comparatively weak, uneven reference trend and should not be described as a robust terminal marker.

## 3. Verified validation performance

The saved prediction table contains 260 model instances times 633 validation cells = 164,580 prediction rows. Every predicted cell ID maps to the frozen validation partition and to the same supported validation cell set. There are 120 primary instances, 120 full-reference-label sensitivity instances and 20 recovered-PCA sensitivity instances. No M5 row appears among learned models.

Recomputing per-gene R-squared, MSE, MAE and defined Pearson/Spearman correlations from the saved predictions agrees with the saved metric CSV within tolerance (maximum absolute numeric difference 2.22e-16; tolerance 1e-12 absolute plus 1e-10 relative). Every saved observed target in all 164,580 prediction rows also exactly matches the corresponding supported Stage 2B validation label. The aggregate rows were independently recomputed from ten per-gene rows. These checks only read saved predictions; they do not refit or rerun any model.

### Primary macro metrics (equal weight per gene; not pooled-gene R-squared)

| task | model | mean_r2 | median_r2 | mean_mse | mean_mae |
| --- | --- | --- | --- | --- | --- |
| inferred change | M0 | -0.005333 | -0.004290 | 0.969941 | 0.723662 |
| inferred change | M1 | 0.839694 | 0.880044 | 0.148802 | 0.246223 |
| inferred change | M2 | 0.952134 | 0.964071 | 0.044423 | 0.148134 |
| inferred change | M3-linear | -0.001285 | -0.002521 | 0.965695 | 0.722335 |
| inferred change | M3-spline | 0.007579 | 0.004232 | 0.954312 | 0.705676 |
| inferred change | M4 | 0.998103 | 0.998664 | 0.001462 | 0.022357 |
| inferred future | M0 | -0.009423 | -0.006158 | 0.195816 | 0.282608 |
| inferred future | M1 | 0.136940 | 0.131306 | 0.148809 | 0.246259 |
| inferred future | M2 | 0.679739 | 0.740947 | 0.044424 | 0.148145 |
| inferred future | M3-linear | 0.825044 | 0.933152 | 0.009383 | 0.065298 |
| inferred future | M3-spline | 0.974292 | 0.991657 | 0.001466 | 0.022347 |
| inferred future | M4 | 0.974318 | 0.991648 | 0.001466 | 0.022375 |

### Per-gene inferred-change validation R-squared

| gene_id | M0 | M1 | M2 | M3-linear | M3-spline | M4 |
| --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | -0.005944 | 0.914384 | 0.975991 | -0.004495 | -0.004518 | 0.993789 |
| Krt35 | -0.001612 | 0.529477 | 0.860785 | 0.020049 | 0.003825 | 0.996708 |
| Lef1 | -0.005347 | 0.845704 | 0.952151 | -0.000547 | 0.030653 | 0.998433 |
| Dlx3 | -0.000075 | 0.992084 | 0.993392 | 0.001640 | 0.004640 | 0.999117 |
| Dsp | -0.002742 | 0.943560 | 0.983057 | 0.003897 | 0.005109 | 0.999390 |
| Pawr | -0.010662 | 0.960179 | 0.987407 | -0.010406 | -0.002225 | 0.999333 |
| Trps1 | -0.013766 | 0.804049 | 0.935571 | -0.007099 | 0.020614 | 0.998741 |
| Ammecr1 | -0.003234 | 0.738932 | 0.939254 | 0.000957 | 0.000464 | 0.997324 |
| Slc7a8 | -0.009439 | 0.952010 | 0.981665 | -0.007850 | 0.017818 | 0.999605 |
| Kcnh1 | -0.000510 | 0.716559 | 0.912065 | -0.008990 | -0.000586 | 0.998586 |

### Per-gene inferred-future validation R-squared

| gene_id | M0 | M1 | M2 | M3-linear | M3-spline | M4 |
| --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | -0.005575 | 0.037785 | 0.730306 | 0.889096 | 0.929941 | 0.930231 |
| Krt35 | -0.000739 | 0.290083 | 0.789901 | 0.960423 | 0.995028 | 0.995032 |
| Lef1 | -0.005941 | 0.212165 | 0.755709 | 0.936744 | 0.992022 | 0.992002 |
| Dlx3 | -0.032956 | -0.034106 | 0.133396 | 0.025603 | 0.877433 | 0.877429 |
| Dsp | -0.012473 | 0.090818 | 0.727078 | 0.929560 | 0.990168 | 0.990169 |
| Pawr | -0.010867 | -0.012422 | 0.679791 | 0.854681 | 0.983034 | 0.983030 |
| Trps1 | -0.013445 | 0.244474 | 0.751587 | 0.945910 | 0.995148 | 0.995147 |
| Ammecr1 | -0.003245 | 0.171793 | 0.807289 | 0.985046 | 0.991516 | 0.991507 |
| Slc7a8 | -0.006375 | 0.001917 | 0.618634 | 0.740206 | 0.991798 | 0.991789 |
| Kcnh1 | -0.002616 | 0.366898 | 0.803697 | 0.983170 | 0.996834 | 0.996844 |

Adding RNA PCs to current expression increases mean validation R-squared by **0.112440** for change and **0.542798** for future expression. For M4, mean change R-squared is 0.998103; this near-determination is expected from the target formula, not independent temporal prediction. M1's change score is 0.839694, versus only 0.136940 for future expression, consistent with the explicit subtraction of current expression. M3-spline future R-squared is 0.974292 but change R-squared is 0.007579.

M5 maximum saved reconstruction error is **0** for both tasks. It is a deterministic identity check, **not a trained model**, and must not be ranked with M0-M4.

### Sensitivities, kept separate from the primary experiment

Cross-fitted versus full-reference training future-label mean absolute differences range from 0.019657 to 0.034442 log-expression units. Full-reference training-label sensitivity retains the same 3,000 training rows, primary features/hyperparameters, and unchanged validation labels. Mean M2 R-squared becomes 0.952154 (change) and 0.680081 (future), close to primary values; this mismatch does not explain the main pseudotime-control advantage. The recovered-PCA sensitivity, which includes six selected genes in its HVGs, yields M2 mean R-squared 0.957345/0.701751 (change/future); do not substitute these for primary target-excluded PCA results.

The Stage 2B target-excluded **trajectory** diagnostic is a different sensitivity: training pseudotime Spearman=0.970371, Kendall tau-b=0.860826, endpoint separation=0.308706, root-component coverage=1.000. It did not replace the primary trajectory.

## 4. Copy-ready methods (compact report prose)

**Preprocessing.** We analyzed paired mouse-skin SHARE-seq RNA/accessibility from 31,220 cells, retaining the supplied 23,296 genes and 340,341 peaks without new biological QC cutoffs. Exploratory RNA used per-cell normalization to 10,000 retained-feature counts, one log1p transform, 2,000 Seurat-dispersion HVGs and 50 centered, unscaled PCs. ATAC used sparse TF-IDF and 50-component randomized LSI; UMAP used 15 neighbors, min_dist=0.3 and seed 42 (Euclidean RNA; cosine ATAC). These full-population embeddings were descriptive only.

**Trajectory and targets.** Frozen population-stratified 70/15/15 partitions were reused. The recovered TAC-1/hair-shaft training system used training-only 2,000-HVG/30-PC RNA, Gaussian exact kNN graphs, ten diffusion/DPT components, a TAC-1 population-medoid root and primary k=30; k=15/50 and alternative roots assessed stability. Future labels were Epanechnikov-smoothed training mean log expression at t+0.10 (bandwidth 0.05), requiring at least 30 references, effective size 20 and five references on each side, without extrapolation. Five population-stratified reference folds excluded each training query's entire fold; validation used the frozen full-training reference. Change labels subtract current expression. Held-out pseudotime was projected through frozen PCA and inverse-distance 15-neighbor training mapping; unreliable or unsupported cells did not receive finite targets.

**Baselines and evaluation.** Separate per-gene ridge baselines used current expression, target-excluded RNA PCs, linear/spline pseudotime, and pseudotime plus current expression. Five training-only CV folds selected alpha from 0.01-1000 and cubic-spline knot count from 3/5/7/9, refitting HVGs/PCA, spline bases and scalers within each fold. Final PCA used all 3,083 training cells; regression/scaling used 3,000 supported training cells. Hyperparameters were frozen before evaluating 633 supported validation cells per gene. R-squared, MSE, MAE and correlations were reported per gene and aggregated with equal gene weight, separately by target. Exact-construction reconstruction was reported separately. No ATAC regressor or confirmatory test evaluation was performed.

The TF-IDF convention is TF=count/retained-peak row sum and IDF=log1p(n_cells/(1+feature_detection_count)); all LSI components were retained. Validation projection reliability used pseudotime dispersion at most 0.15 and distance at most the training leave-one-out 99th percentile. Final M2 used the saved target-excluded PCA; each inner PCA excluded that CV query fold while retaining the other training cells, including unsupported cells. M3-spline and M4 used cubic quantile-knot bases and ridge. Targets were not standardized or interpreted as observed fold changes.

## 5. Scientific-claim audit and discrepancies

| Statement to avoid or qualify | Evidence-based replacement / issue |
| --- | --- |
| “We predict observed future gene expression” | “We regress RNA-derived population reference-mean labels at a downstream inferred-pseudotime coordinate.” Delta=0.10 is dimensionless, not hours; no cell was followed longitudinally. |
| “High R-squared demonstrates biological forecasting” | M4 approximates the label's defining function; M5 reconstructs it exactly. Agreement with a constructed label is not external biological validation. |
| “ATAC adds independent predictive information” or “ATAC is unnecessary” | Neither conclusion was tested. No promoter/global/distal ATAC prediction model was executed. Verified TSS/assembly prerequisites remain missing. |
| “TAC-1 becomes TAC-2 and then hair shaft” | TAC-1 and TAC-2 are distinct candidate early-state populations. The selected TAC-1-to-hair-shaft ordering is root/annotation-conditioned; it does not establish a mandatory TAC-1-to-TAC-2 sequence or fate transitions. |
| “UMAP/PCA geometry proves lineage direction” | Full-population embeddings are descriptive. Diffusion/DPT root choice and marker consistency support an operational ordering, not chronological or causal proof. PC1+PC2 capture only 5.71% of HVG variance. |
| “All preprocessing was fitted only on training cells” without qualification | This is true for supervised Phase 3 transformations, but **not** for exploratory Phase 1 PCA/UMAP, which used all paired cells. Keep the exploratory figure separate from supervised inputs. |
| “The pipeline is leakage-free / fully nested” | Predictors/scalers were training-fitted, but frozen trajectory, target-gene selection and constructed labels already used the training population. Inner CV remains conditional on those choices and reference-fold dependencies. No verified biological replicate split exists. |
| “Cross-fitting makes the future labels independent” | Cross-fitting removes query-fold reference observations, not their earlier influence through trajectory/gene selection. Future labels remain deterministic given pseudotime, branch and reference/fold; change adds current RNA. |
| “M2 contains no target RNA information” | The ten targets are excluded as direct HVG/PCA features, but current target expression is explicitly included, correlated RNA remains, and full-library normalization still includes all measured counts. |
| “The test set was never opened” | The prior planning-stage schema/support-count inspection is documented. Phase 3 execution recorded zero test-payload reads and no test evaluation; this review also made zero frozen-label reads. Do not erase the historical exception. |
| “There were 3,083 regression training cells” | There were 3,083 trajectory/final-PCA training cells but 3,000 supported regression training cells. Validation is 633 supported out of 660 lineage cells. |
| “R-squared=1 / perfect learned prediction” | Figure values are rounded. The highest change-model M4 score remains below one; zero-error M5 is an identity, not learned performance. Preserve negative R-squared, including weak current-only future results. |
| “Stability=0.922 is a p-value / independent biological validation” | It is the median of eight Spearman comparisons against the primary trajectory; thresholds are prespecified operational checks. |
| “93.04% of cell pairs have the same order” from the exclusion diagnostic | The saved 0.9304 value was derived as (1+Kendall tau-b)/2. With ties this is not necessarily the literal concordant-pair fraction. Report tau-b=0.860826 or Spearman=0.970371 instead. |

**Review outcome:** No numeric discrepancy was found among the checked dataset shapes, trajectory result/summary/stability table, selected-gene records, support summaries, per-gene metric table, prediction-derived metrics and macro summaries. Counts and validation provenance reconcile. Caveats above are reporting qualifications, not changes to results. The original failed Phase 2A remains failed; its branch filter left 1,105 training cells (229 TAC-1, 82 TAC-2, 794 hair shaft). The separate recovery retained all 3,083 annotated TAC-1/hair-shaft training cells and passed its original operational gates. Do not conflate the failed and recovered experiments.

Prior human bone-marrow embeddings are inherited with incomplete fitting provenance. One reduced LSI representation had invalid entries and was not reused; this does not affect the selected mouse figures or Phase 3 regression. Raw/count-like classification establishes numerical suitability, not complete pre-download preprocessing provenance. Existing mouse ATAC QC totals disagree with retained-peak totals; do not assert an unverified biological or technical cause.

## 6. Exact figure captions and package files

Use the following captions verbatim or shorten without removing the exploratory/validation/inferred-target qualifications. PDF and PNG counterparts show the same figure; include only one format per figure in LaTeX.

### mouse_skin_rna_pca_exploratory.png

Exploratory RNA PCA of all 31,220 paired mouse-skin cells, colored by 22 supplied cell-type annotations. PC1 and PC2 explain 3.02% and 2.68% of variance in the 2,000-HVG log-expression space. This is a new rendering of saved Phase 1 coordinates, without refitting; the full-population embedding is descriptive and was not used for supervised evaluation.

LaTeX caption:

```latex
\caption{Exploratory RNA PCA of all 31,220 paired mouse-skin cells, colored by 22 supplied cell-type annotations. PC1 and PC2 explain 3.02\% and 2.68\% of variance in the 2,000-HVG log-expression space. This is a new rendering of saved Phase 1 coordinates, without refitting; the full-population embedding is descriptive and was not used for supervised evaluation.}
```

- [mouse_skin_rna_pca_exploratory.png](figures/mouse_skin_rna_pca_exploratory.png)

### mouse_skin_rna_umap.png

Exploratory mouse-skin RNA UMAP for 31,220 paired cells, copied unchanged from executed Phase 1. Panels show cell type, the single late-anagen stage, retained-feature library counts, detected features, and mitochondrial percentage. UMAP used 50 centered RNA PCs, 15 Euclidean neighbors and min_dist=0.3 (seed 42). Spatial layout does not establish lineage direction or chronological time.

LaTeX caption:

```latex
\caption{Exploratory mouse-skin RNA UMAP for 31,220 paired cells, copied unchanged from executed Phase 1. Panels show cell type, the single late-anagen stage, retained-feature library counts, detected features, and mitochondrial percentage. UMAP used 50 centered RNA PCs, 15 Euclidean neighbors and min\_dist=0.3 (seed 42). Spatial layout does not establish lineage direction or chronological time.}
```

- [mouse_skin_rna_umap.png](figures/mouse_skin_rna_umap.png)

### mouse_skin_atac_umap.png

Exploratory mouse-skin ATAC UMAP for 31,220 paired cells, copied unchanged from executed Phase 1. Panels show cell type, the single late-anagen stage, retained-peak library counts and detected peaks. UMAP used all 50 TF-IDF/LSI components, 15 cosine neighbors and min_dist=0.3 (seed 42). This descriptive embedding is not an ATAC prediction experiment or evidence of a regulatory association.

LaTeX caption:

```latex
\caption{Exploratory mouse-skin ATAC UMAP for 31,220 paired cells, copied unchanged from executed Phase 1. Panels show cell type, the single late-anagen stage, retained-peak library counts and detected peaks. UMAP used all 50 TF-IDF/LSI components, 15 cosine neighbors and min\_dist=0.3 (seed 42). This descriptive embedding is not an ATAC prediction experiment or evidence of a regulatory association.}
```

- [mouse_skin_atac_umap.png](figures/mouse_skin_atac_umap.png)

### recovered_tac1_hair_shaft_pseudotime

Recovered training-only RNA ordering of 3,083 cells (2,289 TAC-1 and 794 annotated hair-shaft cells), shown on diffusion components 2 and 3. Left: normalized DPT pseudotime; right: supplied population annotations. The TAC-1 population-medoid root and primary k=30 graph define an annotation-conditioned lineage hypothesis, not observed cell-fate transitions. This Stage 2B display reuses the passing recovery trajectory without refitting.

LaTeX caption:

```latex
\caption{Recovered training-only RNA ordering of 3,083 cells (2,289 TAC-1 and 794 annotated hair-shaft cells), shown on diffusion components 2 and 3. Left: normalized DPT pseudotime; right: supplied population annotations. The TAC-1 population-medoid root and primary k=30 graph define an annotation-conditioned lineage hypothesis, not observed cell-fate transitions. This Stage 2B display reuses the passing recovery trajectory without refitting.}
```

- [recovered_tac1_hair_shaft_pseudotime.pdf](figures/recovered_tac1_hair_shaft_pseudotime.pdf)
- [recovered_tac1_hair_shaft_pseudotime.png](figures/recovered_tac1_hair_shaft_pseudotime.png)

### baseline_aggregate_validation_r2

Validation agreement with constructed labels across ten genes and the same 633 supported validation cells per gene. Bars show mean gene-wise R-squared; black diamonds show medians. Left: inferred expression change; right: inferred future expression at pseudotime horizon 0.10. Models were fitted on 3,000 supported training cells per gene using cross-fitted training reference labels. M5 reconstruction identity is excluded; high M4 agreement reflects label construction, not demonstrated biological forecasting.

LaTeX caption:

```latex
\caption{Validation agreement with constructed labels across ten genes and the same 633 supported validation cells per gene. Bars show mean gene-wise R-squared; black diamonds show medians. Left: inferred expression change; right: inferred future expression at pseudotime horizon 0.10. Models were fitted on 3,000 supported training cells per gene using cross-fitted training reference labels. M5 reconstruction identity is excluded; high M4 agreement reflects label construction, not demonstrated biological forecasting.}
```

- [baseline_aggregate_validation_r2.pdf](figures/baseline_aggregate_validation_r2.pdf)
- [baseline_aggregate_validation_r2.png](figures/baseline_aggregate_validation_r2.png)

### baseline_per_gene_change_validation_r2

Per-gene validation R-squared for inferred expression-change regression at horizon 0.10, using 3,000 training and 633 validation cells per gene. M0: training mean; M1: current target-gene RNA; M2: current RNA plus 30 target-excluded RNA PCs; M3-linear/M3-spline: frozen pseudotime; M4: pseudotime spline plus current RNA. Negative values are retained. These scores quantify agreement with RNA-derived reference labels, not observed future expression.

LaTeX caption:

```latex
\caption{Per-gene validation R-squared for inferred expression-change regression at horizon 0.10, using 3,000 training and 633 validation cells per gene. M0: training mean; M1: current target-gene RNA; M2: current RNA plus 30 target-excluded RNA PCs; M3-linear/M3-spline: frozen pseudotime; M4: pseudotime spline plus current RNA. Negative values are retained. These scores quantify agreement with RNA-derived reference labels, not observed future expression.}
```

- [baseline_per_gene_change_validation_r2.pdf](figures/baseline_per_gene_change_validation_r2.pdf)
- [baseline_per_gene_change_validation_r2.png](figures/baseline_per_gene_change_validation_r2.png)

## 7. Provenance: executed versus rendered versus reconstructed

- **New PCA image:** a new descriptive rendering of the actual saved Phase 1 PC1/PC2 coordinates and annotations. No PCA/UMAP/trajectory/model was refitted. Explained variance is the actual saved diagnostic, not a hypothetical percentage.
- **RNA and ATAC UMAPs:** byte-identical copies of actual executed Phase 1 exploratory plots, with all original panels retained.
- **Recovered pseudotime:** a byte-identical copy of the Stage 2B display of actual saved recovery diffusion coordinates and DPT assignments. It does not introduce a new trajectory or a synthetic example.
- **Aggregate and per-gene R-squared plots:** byte-identical copies of executed Phase 3 primary validation results. They exclude the sensitivity experiments and exclude M5 from learned rankings. The aggregate figure's black diamonds are medians, not error bars.
- **Frozen PCA reconstruction in Phase 2B/3:** applying saved fitted loadings/means to RNA was a numerical reconstruction of an executed training fit, not a simulated illustration. The saved Phase 2B maximum training-score reconstruction difference was 2.861e-6.
- **M5 and inferred futures:** displayed zero reconstruction error and all downstream target values are mathematically constructed from RNA-derived training references. They are real executed calculations, but are not observed future measurements or independent predictions.
- **Illustrations:** none of the packaged figures uses toy/synthetic observations or illustrative performance values. Synthetic fixtures were used in historical automated tests only and do not supply these plots.

### New PCA rendering provenance

The source is `data/processed/mouse_skin/rna_exploratory.h5ad`, specifically `obsm/X_pca[:, :2]` and `obs/cell_type`; its `uns/phase1` metadata marks the fit population as all eligible paired cells and the purpose as exploratory only. The explained-variance vector and 2,000-HVG mask are from `data/interim/mouse_skin/rna_pca_diagnostics.npz`. No expression matrix or supervised fit was loaded to render this panel. This full-population view can include cells later assigned to validation/test, but no frozen prediction target is displayed or accessed.

New PCA PNG SHA-256: `33fc76fd6c92eac6373eadc6f5d8787e7f78db89bd4b98271b24b7576f5c5b61`. Image size is 3,335 by 2,014 pixels at 300 dpi; it is a descriptive rendering, not an additional PCA analysis.

### Byte-copy provenance

| Packaged file | Original repository artifact | SHA-256 (both original and copy) |
| --- | --- | --- |
| `mouse_skin_rna_umap.png` | `results/figures/embeddings/mouse_skin_rna_umap.png` | `b1785f16379043ba53491b00bd55b6737fa6769970b2b6c0fb2abc6c7c927adc` |
| `mouse_skin_atac_umap.png` | `results/figures/embeddings/mouse_skin_atac_umap.png` | `b193a91e29a4e606f8187e96a0a2651249c3fa261598bcb94b1ead0221403a73` |
| `recovered_tac1_hair_shaft_pseudotime.png` | `results/phase2b/figures/01_recovered_trajectory.png` | `5fa22addec1d6a6c24adf6e9f051ec927aba3da97024cfa0743f42064dc2b06e` |
| `recovered_tac1_hair_shaft_pseudotime.pdf` | `results/phase2b/figures/01_recovered_trajectory.pdf` | `0e7d13738df894346152ccc312a06e73c1453204080e0b2646d09d954c2128ad` |
| `baseline_aggregate_validation_r2.png` | `results/phase3/figures/02_aggregate_r2.png` | `da451b5e6ce6c64f64d2f50900d26640e6d4ce8155986ebe5ee14ffa3416c7cb` |
| `baseline_aggregate_validation_r2.pdf` | `results/phase3/figures/02_aggregate_r2.pdf` | `6093b45d0d3a76129fd9192f950d4ead8c7e6bb34a592082260a3d7879dd005f` |
| `baseline_per_gene_change_validation_r2.png` | `results/phase3/figures/01_per_gene_change_r2.png` | `ec078236063559bcb46539660f37307d98184672c7bcb6bb82d2cb2241b17d6f` |
| `baseline_per_gene_change_validation_r2.pdf` | `results/phase3/figures/01_per_gene_change_r2.pdf` | `3f5053c5939ddfa4ae2624cd13a214938ade70604ae850ac5ee3172d1c58f08c` |

### Evidence-source checksums

The following relative references identify reproducible source artifacts in the repository; they are not included in this ZIP.

| Repository artifact | SHA-256 |
| --- | --- |
| `data/interim/mouse_skin/phase2/cell_partitions.csv` | `28a8020759c3599d2d591a5acc6532cec925b2237e46c8226eaf0826b8a1b22c` |
| `data/interim/mouse_skin/phase2a_recovery/tac1_to_hair_shaft/assignments.csv` | `42dd6dc29588b94c1cd9df777027cd57a7f27b3a99f24c23c01d0db0f864cc95` |
| `data/interim/mouse_skin/phase2a_recovery/tac1_to_hair_shaft/result.json` | `ff7661f05bd644429b038dd55d7271c398aabe3f443259d8a69bf05a4d20f94b` |
| `data/interim/mouse_skin/phase2b/selected_genes.csv` | `184e87d48c7447e5e45b3cb9f4b37976f41ef03fb9056205f610c3a26fa451e4` |
| `data/interim/mouse_skin/phase2b/training_targets.parquet` | `e3fa9b03be69a44aae573425093b9a8d2b53c9b3cbe665401654b1838ea34338` |
| `data/interim/mouse_skin/phase2b/validation_targets.parquet` | `aab57eecef7669ed618a080299beb68f01743ce0fdadafc18528ad29434bff34` |
| `data/interim/mouse_skin/phase3/predictions/validation_predictions.parquet` | `2c0435440c7198b9fa23ca87f2e158c01155db4434b3edb0b2202232059bcc38` |
| `data/interim/mouse_skin/rna_pca_diagnostics.npz` | `bc075b872787973e2ac271a8151857fd71bf304e356990f92af66b7cee8e6a67` |
| `results/phase2a_recovery/tables/candidate_summary.csv` | `7c6bc7ca499110558be9719bd265875944618d8d5049dd6d9af915a3e76a7908` |
| `results/phase2a_recovery/tables/tac1_to_hair_shaft_stability.csv` | `8412aec43c1dede9a0ddafa44c0697cda0d0806af3e9e4d0e28ac7be728d7c36` |
| `results/phase2b/tables/test_support.csv` | `34ea6d50570f1c77bc11147cdd7b124fdb6a1be6d75de11d3e9d506717086405` |
| `results/phase3/tables/baseline_metrics.csv` | `ec22f0d94ad0732139a000208d6a456d9147bb6e191dae0f0336c7bc93871fad` |
| `results/phase3/tables/exact_construction_diagnostic.csv` | `24134a6c720f2df211875b90cee7e0a00d2c5fa4addc72c9e96d3718a630bdc8` |
| `results/phase3/tables/per_gene_metrics.csv` | `97bbe5301680bd55deaf4bc56443df764324daffdfb37da1e88608bba994cc48` |
| `results/phase3/tables/reference_label_mismatch.csv` | `53b4163f721697d0bbb3473af79b27d14f00c8900880425b225cd631da018632` |
| `results/tables/dataset_summary.csv` | `859b12abaaf976494dae28c36f0f3f63aa4fa1a1c249996a3765c3201903642f` |

### Additional provenance records

| Repository artifact | SHA-256 |
| --- | --- |
| `data/interim/mouse_skin/phase1_result.json` | `00759eb5f63e2d42cabc5b4914dac8009a75f38082d366896a0a45953001eeb2` |
| `data/interim/bone_marrow/phase1_result.json` | `5a90d8ed6eae25d0e8e6f382042a840d9d0c74dc6d0b9cbb0831f9354c362704` |
| `data/interim/mouse_skin/phase2b/target_metadata.json` | `eb15d9c33c4e4bc4b7b354f3ab75141f1838fcc4d3c407077ceee9210f9c4852` |
| `data/interim/mouse_skin/phase2b/freeze_manifest.json` | `bd1a3b34a8f48ad37f0b70adaae3c255b7dcc0d621360e41e6043fe20128b73e` |
| `data/interim/mouse_skin/phase3/experiment_manifest.json` | `458c5d11b900936fa0ada0dac90316e7a8e126ca84c12f6847a30048ffcd35c8` |
| `results/metrics/phase1_validation.json` | `e035fad732cf943dd26fe5201da980efdaffecff1efce5b228be7eb720a8e4e6` |
| `results/phase2a_recovery/metrics/recovery_results.json` | `8cc9074c071ab9e0c98a2349715be4464138db25b2496b2bd427341b5be5ca99` |
| `results/phase2a_recovery/metrics/validation.json` | `0381eb48da4f3d846a7ccda679c7a5d662d1c2f2fffbf80a807db353c133ddd1` |
| `results/phase3/metrics/phase3_validation.json` | `7df57c6662503f0a5ebba85a818a43fe1b68c377dddcfd6037236a2028e244e2` |
| `data/interim/mouse_skin/phase2/phase2_result.json` | `36a6edb714410331d3edbc3112141cb855562470f801721bf824096a0c32b5cc` |
| `data/interim/mouse_skin/phase2/training_trajectory_assignments.csv` | `fd9fdfe54671bb9f7e5f60eb22bef8b1ea022ae37661cf1a7ced2cbb02945be4` |

### Review checks and limits

Current review: Ruff lint and formatting checks passed (54 Python files checked for formatting), and `pip check` reported no broken requirements. Recorded source-file hashes for all 39 Stage 2B files and all 45 Phase 3 files match the current repository. No tests that fit models were rerun. The review also checked sparse shape metadata and saved-coordinate finiteness/annotation alignment; independently recalculated recovery summaries and saved validation prediction metrics; verified aggregate arithmetic, matching row identities, train/validation separation, per-gene support and unchanged copied-figure bytes; inspected image/PDF representations; screened distributed text and image/PDF metadata/streams for private local paths; checked archive CRCs and allowed member names. All checks passed. This is not a fresh full-matrix validation, model refit, trajectory rerun, or test-label inspection.

Historical recorded checks: Phase 1 validation passed; recovery artifact validation passed with scientific PASS; Stage 2B completed; Phase 3 validation passed with 59 tests, Ruff lint/format checks and dependency checks. Historical Phase 3 validation independently reproduced 600 winning CV fits and saved predictions with zero reconstruction difference. These are prior execution records, **not** checks or refits rerun for this evidence package. Existing expensive validators were intentionally not invoked.

All pre-existing experimental files retain their size, modification/change times and inode/device signatures; existing non-data results/code/report files additionally retain SHA-256 hashes. Test artifacts were monitored through filesystem metadata without reading their payloads. The ZIP contains only the nine figure-format files and this evidence document: no datasets, AnnData, per-cell tables, fitted models, scripts, logs, private paths or hidden system files. Keep target support aggregates distinct from test prediction performance; no test R-squared is reported.

Primary-study context already cited by the project: Ma et al., *Chromatin Potential Identified by Shared Single-Cell Profiling of RNA and Chromatin*, Cell (2020), https://doi.org/10.1016/j.cell.2020.09.056. Literature motivates the lineage hypothesis; the figures do not independently prove it.
