# Phase 5B completion — SHARE-seq RNA velocity

December 7, 2026. The full training recount and kinetic evaluation completed. None of the ten genes passed the prespecified Phase 5A gate, which required at least five qualifying genes for prediction. The velocity prediction stage exited with `scientifically_blocked` and zero fitted models. This completes the Phase 5B feasibility study. The effect of ATAC on prediction of transcriptional dynamics remains unresolved. [Run status](../../../results/phase11/metrics/kinetic_status.json) · [Prediction status](../../../results/phase11/metrics/velocity_prediction.json)

## Archive and training recount

The original ENA SRR10428407 BAM passed its registered length of 20,996,217,777 bytes and MD5 `9526a80e5c286d8d25e817e0af9e7c47` after repair of four damaged BGZF blocks. The companion BAI matched MD5 `0c89cac5fb203d1ba0ad339dc65b9d63`. The recount verified the indexed coordinate-sorted BAM, the 66-contig header, and the previously audited GENCODE M25 mm10 exon annotation. The archived annotation maps the mitochondrial sequence to the BAM's `chrMT` name. [Archive and annotation checks](../../../data/interim/phase11/recount_input_verification.json)

The scan inspected 711,681,178 alignment records for barcode identity. The repository contained 31,220 of the 3,658,985 distinct identifiers observed in the archive (0.853%). Within the prespecified training lineage, all 3,083 of 3,083 barcodes were recovered (100%). The frozen authorization filter passed 9,310,891 eligible alignments. Within the authorized training cohort, the filter discarded 19,428,322 alignments by flag, 6,204,172 for non-unique mapping or missing `NH`, and 4,394 for ambiguous UMIs. The counter used only eligible training alignments with their reconstructed `CB` and `UB` tags. The frozen test audit confirmed zero protected measurements counted. [Alignment ledger](../../../data/interim/phase11/recount_alignment_ledger.json)

| Recount quantity | Count |
| --- | ---: |
| Training cells with counts in both layers | 3,083 |
| Annotated genes in the sparse matrices | 55,401 |
| Genes observed in either splicing layer | 19,334 |
| Genes observed in the spliced layer | 15,080 |
| Genes observed in the unspliced layer | 16,403 |
| Genes with both layers detected in at least one same cell | 6,239 |
| Unique training cell-barcode–UMI pairs submitted | 6,352,335 |
| Additional alignments sharing an existing pair | 2,958,556 |
| Spliced molecules | 2,491,528 |
| Unspliced molecules | 1,985,996 |
| Ambiguous molecules retained in their own layer | 232,357 |
| Total assigned molecules including ambiguous | 4,709,881 |
| Unassigned candidate barcode–UMI pairs | 1,642,454 |

Velocyto-rs 0.1.0 groups alignments by cell barcode and UMI and assigns at most one count per pair to one layer under its default Permissive10X logic. The validation script independently reconciled molecule totals against distinct pairs in the barcode-sorted training BAM, confirmed the whitelist and alignment totals, and checked sparse unsigned integer types, canonical sparse indices, and cell and gene alignment. The 1,642,454 unassigned pairs represent an aggregate across rejection causes. The 5th, 50th, and 95th percentiles of the number of detected genes per cell were 96, 241, and 675 for spliced counts, and 120, 328, and approximately 847 for unspliced counts. [Sparse counts](../../../data/interim/phase11/recount_train.h5ad) · [Count manifest](../../../data/interim/phase11/recount_complete.json) · [Coverage quantiles](../../../results/phase11/tables/recount_coverage_quantiles.csv) · [Independent validation](../../../results/phase11/metrics/independent_validation.json)

## Comparison with Ocelli

The published Ocelli matrix contained 7,160 cells, 6,731 features, and nine targets. Within the frozen training lineage, the recount added 11 cells and restored Dlx3. All ten targets had observed molecules. The matched comparison uses the same 3,072 training cells and 6,722 overlapping Ensembl accessions, with version suffixes removed for matching. Counts agreed exactly at 95.48% of entries detected by either source for spliced counts and 94.66% for unspliced counts. Spearman correlations for matched per-cell depth were 0.99967 and 0.99986, respectively. [Target coverage](../../../results/phase11/tables/recount_target_coverage.csv) · [Count concordance](../../../results/phase11/tables/recount_ocelli_concordance.csv)

| Detection among matched cells and genes | Recount | Ocelli |
| --- | ---: | ---: |
| Spliced-positive cell–gene entries | 630,851 | 640,767 |
| Unspliced-positive cell–gene entries | 939,003 | 964,013 |
| Joint-positive cell–gene entries | 76,437 | 78,879 |
| Genes jointly detected in at least one cell | 5,026 | 5,128 |
| Cells with at least one jointly detected gene | 3,032 | 3,030 |

The recount broadened gene and cell coverage. Detection on shared cell–gene entries was modestly lower across all three comparisons. The original author crosswalk agreed exactly with the frozen labels. Ocelli labels differed literally from the frozen labels for 2,035 of 3,072 shared cells, including nomenclature differences such as `HS - Cortex`. The comparison used identity matching and retained the frozen labels and partitions. The underlying Ocelli filtering step that excluded Dlx3 remains unresolved. [Matched detection](../../../results/phase11/tables/recount_ocelli_shared_detection.csv) · [Annotation cross-tabulation](../../../results/phase11/tables/recount_annotation_comparison.csv)

## Kinetic quality

The original Phase 5A RNA-only estimator used 3,083 training cells and the unchanged quality criteria. These include at least 5% detection and 50 detected cells in each layer, at least 20 joint detections, positive finite rates, phase-portrait R² of at least 0.01, bootstrap CV of at most 0.50, and finite, nonconstant velocity. All ten genes met the primary rate and stability requirements. Nine failed the R² threshold. Krt35 passed R² but had only 2.21% unspliced detection. Dlx3 had 363 spliced detections, 115 unspliced detections, and 19 joint detections. It failed the unspliced detection, joint detection, and R² requirements. Phase 5A also qualified zero genes. The 98th-percentile sensitivity analysis also qualified zero genes. [Primary diagnostics](../../../results/phase11/tables/primary_velocity_QC.csv) · [Direct comparison with Phase 5A](../../../results/phase11/tables/phase5b_vs_phase5a_kinetic_quality.csv) · [Sensitivity diagnostics](../../../results/phase11/tables/p98_velocity_QC.csv)

| Gene | Spliced detection | Unspliced detection | Joint cells | Phase-portrait R² | Bootstrap CV | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Hoxc13 | 6.26% | 2.43% | 16 | -0.0131 | 0.404 | Fail |
| Krt35 | 12.84% | 2.21% | 45 | 0.0224 | 0.207 | Fail |
| Lef1 | 17.39% | 43.33% | 396 | -0.2092 | 0.095 | Fail |
| Dlx3 | 11.77% | 3.73% | 19 | -0.0149 | 0.418 | Fail |
| Dsp | 62.96% | 24.81% | 579 | -0.0880 | 0.114 | Fail |
| Pawr | 2.95% | 17.55% | 25 | -0.1359 | 0.397 | Fail |
| Trps1 | 8.50% | 34.06% | 198 | -0.1692 | 0.242 | Fail |
| Ammecr1 | 12.29% | 22.12% | 185 | -0.0966 | 0.136 | Fail |
| Slc7a8 | 2.50% | 8.34% | 23 | -0.0455 | 0.301 | Fail |
| Kcnh1 | 2.95% | 19.69% | 56 | -0.1067 | 0.173 | Fail |

Because the inferred velocities failed the target quality gate, the RNA-only and multimodal prediction models, their negative controls, and their validation measurements were skipped. RNA velocity here represents a derivative inferred from RNA splicing, and there was no directly observed future-expression target in this assay. The previously completed chronological investigation remains scientifically infeasible for held-out forecasting, with seven descriptive paired scTIE libraries and insufficient independent early-to-later experimental units. [Chronological investigation](summary.md#route-b--observed-chronological-change) · [Chronology decision](../../../results/phase11/metrics/chronological_prediction.json)

## Reproducibility

Run commands from the repository root with the existing base and isolated Phase 5A environments. The earlier transfer log and blocked status files were retained. The full run wrote new counts, diagnostics, and logs under the existing Phase 11 directories. Historical Phase 1–10 artifacts passed the preservation check, and the independent validator rechecked the existing chronology artifacts.

```sh
export PYTHONPATH=src:data/interim/phase11/python-tools:data/interim/phase11/neural-tools
caffeinate -is .venv-phase5a/bin/python -m cisreg.phase11 recount --local-only
caffeinate -is .venv-phase5a/bin/python -m cisreg.phase11 kinetics
caffeinate -is .venv-phase5a/bin/python -m cisreg.phase11 velocity-predict
caffeinate -is .venv-phase5a/bin/python scripts/validate_phase11_outputs.py
.venv/bin/ruff check .
git diff --check
.venv/bin/pytest -q
.venv/bin/python -m pip check
PYTHONPATH=src .venv-phase5a/bin/python -m pytest -q -p no:cacheprovider tests/test_phase5a.py
.venv-phase5a/bin/python -m pip check
```

The independent validator passed the count integrity, alignment, kinetic recomputation, frozen-test access, and historical preservation checks. Ruff and both dependency checks passed. The main test suite passed 93 tests. Its 13 environment-specific skips passed in the isolated Phase 5A run. [Recount log](../../../data/interim/phase11/recount_full_run.log) · [Kinetics log](../../../data/interim/phase11/kinetics_full_run.log) · [Verification log](../../../data/interim/phase11/validation_full_run.log)
