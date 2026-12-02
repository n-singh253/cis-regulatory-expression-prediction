# Phase 10 — Measured expression in held-out human erythroid donors

Global ATAC gave ridge a small donor-average R² gain and reduced the standard MLP's donor-average R². Ridge gained more from depth covariates alone, while the global MLP scored below both RNA-state permutations. The gated model improved over its RNA-only counterpart, with most of the gain attributable to HBB. These data provide limited evidence that accessibility adds predictive information about current RNA across human donors.

## Dataset and frozen cohort

The validated GSE194122 Multiome subset contains 69,249 paired cells, 13,431 RNA genes, 116,490 ATAC peaks, 10 donors, 4 sites, 13 batches and 22 annotated cell types. Donor number, donor ID, site, batch and cell labels were complete and agreed across the two modalities. Each batch represents one donor–site combination. Donors 1 and 3 span multiple sites, and the other eight donors each come from one site. All four sites are represented in training. The two external validation donors each have a different site and batch, so their donor, site and batch effects cannot be estimated separately. [GEO series GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122)

The cohort includes 2,300 proerythroblasts, 4,916 erythroblasts and 1,780 normoblasts. These existing labels cover three stages of committed erythroid differentiation and occur in every donor. All other labels were excluded, including the mixed megakaryocyte/erythroid progenitor annotation. The metadata-only roster required at least eight cells per stage in each training donor and at least 30 cells per stage and 300 total cells in each external donor. All 8,996 rostered cells were retained within their respective partitions. The training and validation matrices had positive context RNA and ATAC libraries for every cohort cell. Final-test eligibility is defined by annotation pending measurement access in Workstream 8.

| Partition | Donors | Cells |
| --- | --- | ---: |
| Training | 1, 2, 3, 5, 6, 7 | 4,455 |
| External validation | 4 (site 2), 8 (site 4) | 3,598 |
| Protected final test | 9 (site 4), 10 (site 3) | 943 |

Donor4 contributed 316 proerythroblasts, 1,485 erythroblasts and 641 normoblasts. Donor8 contributed 800, 266 and 90, respectively. Across all cell types in these two donors, median RNA library sizes were 1,578 and 819 counts and median ATAC library sizes were 4,705 and 7,618 retained-peak counts. Median RNA detection fractions were 7.55% and 4.53%, and ATAC sparsity was 98.01% and 96.93%. The audit includes donor-specific quantiles for the six training and two validation donors. Protected donors contribute metadata counts only. [Donor–site audit](../../../results/phase10/tables/dataset_donor_site.csv) · [Cell-type and batch composition](../../../results/phase10/tables/dataset_composition.csv) · [Cohort counts](../../../results/phase10/tables/cohort_donors.csv) · [Training QC](../../../results/phase10/tables/train_dataset_qc.csv) · [Validation QC](../../../results/phase10/tables/validation_dataset_qc.csv)

The frozen panel is ALAS2, AHSP, HBB, GYPA, KLF1, GATA1, SLC4A1, EPB42, CA1 and FECH. It covers heme synthesis, hemoglobin, erythroid membrane and transcriptional regulation. Each selected gene had a mapped promoter peak, at least 5% RNA detection and target variance of at least 0.01 in every training donor. The fixed priority list and per-donor statistics are recorded. [Frozen panel](../../../results/phase10/metrics/panel.json) · [Selection audit](../../../results/phase10/tables/target_panel_selection.csv)

## Model design

RNA context removes all ten targets before per-cell normalization. Each fitting scope learns 2,000 HVGs and 30 centered RNA PCs. Measured targets use log1p counts normalized to 10,000 over the original retained RNA library. The target and context therefore remain compositionally related. Global ATAC uses retained peak counts and 30 training-fitted TF-IDF/LSI components. Phase 10 uses the published count feature catalog and refits each transformation without the upstream embeddings. Models use no donor, site, batch or cell-type identifiers as predictors.

GEO lists GRCh38 with GENCODE v32/Ensembl 98 for the original alignment. Phase 10 uses GENCODE v44 on the same primary assembly, joins transcript TSSs by Ensembl ID and checks all 116,490 peak intervals against GRCh38 contig bounds. Promoters aggregate peaks overlapping any transcript TSS ±2 kb. Distal candidates have a midpoint within 250 kb of the nearest TSS and exclude promoter peaks. The Phase 4 method ranks distal peak accessibility against RNA residuals whose nuisance fits hold out whole donors within each fitting scope. The Phase 7 revision uses depth-adjusted co-accessibility and one weighted aggregate. In the final training fit, the original panel used 296 distal links and the revised panel used 31 across nine genes. ALAS2 had promoter coverage and no supported revised distal link. The structured S4 branches used one promoter and, where supported, one distal aggregate with Phase 8 widths and gate penalties. These links are putative regulatory associations. [Original assembly record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM5828472) · [GENCODE v44](https://www.gencodegenes.org/human/release_44.html) · [Link coverage](../../../results/phase10/tables/link_coverage.csv)

The six training folds each held out one donor. PCA, LSI, RNA-state clustering, scaling and link selection were fitted within folds. Ridge searched six alphas. Both neural families used two previously specified learning-rate settings and seeds 17, 42 and 73. Candidate selection gave each held training donor and seed equal weight in MSE. Fits weighted cells equally, so donor1 contributed the most fitting cells. Neural models refitted for the rounded median selected epoch. Every final model was fitted before validation was read. The mean per-gene CV R² of the selected RNA-only model ranged from 0.067 to 0.359 across ridge folds and from 0.125 to 0.338 across MLP folds after averaging seeds. [Selected fold summary](../../../results/phase10/tables/training_selected_fold_summary.csv)

The depth control uses log counts and detected features for target-excluded RNA and ATAC. The permutation control shuffles LSI rows within training-derived RNA state and within each donor and split block. Original local controls replace each peak using fitting-scope detection frequency and preferentially the same chromosome. Revised controls retain the promoter and replace distal links within the local window, matching on detection, peak depth, distance and feature count. Both control families use two fixed seeds. The global permutation models omit the explicit depth covariates, and the limited S4 comparison uses S0 as its paired reference.

## External validation

All ten genes had usable R² in both validation donors. The primary metric averages per-gene R² within each donor, then averages the two donors. Pooled metrics weight the validation cells equally and are secondary. MSE uses all observations. Neural results average the three fits.

| Estimator | Features | Donor-macro R² | Donor-macro MSE | Pooled R² | Pooled MSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Ridge | RNA | 0.1981 | 0.9985 | 0.2965 | 0.9859 |
| Ridge | RNA + global ATAC | 0.1999 | 0.9941 | 0.2977 | 0.9821 |
| Ridge | RNA + depth | 0.2094 | 0.9881 | 0.3055 | 0.9740 |
| Ridge | RNA + depth + global ATAC | 0.2068 | 0.9871 | 0.3039 | 0.9741 |
| MLP | RNA | 0.1220 | 1.0763 | 0.2451 | 1.0866 |
| MLP | RNA + global ATAC | 0.1143 | 1.0723 | 0.2455 | 1.0857 |
| MLP | RNA + depth | 0.1280 | 1.0819 | 0.2455 | 1.0935 |
| MLP | RNA + depth + global ATAC | 0.1410 | 1.0521 | 0.2586 | 1.0645 |
| Structured | S0 RNA | 0.1220 | 1.0763 | 0.2451 | 1.0866 |
| Structured | S4 gated | 0.1471 | 1.0546 | 0.2580 | 1.0610 |

- **Global ATAC.** Ridge gained 0.0017 and 0.0020 R² in donors 4 and 8 and exceeded both permutations. Depth alone gained 0.0113 donor-macro R². With depth held constant, the ridge R² change from global ATAC was −0.0027. The standard MLP changed by −0.0203 and +0.0050 across donors, and each of its three seed-level donor averages fell. Both permutation MLPs had higher donor-macro R² (0.1347 and 0.1493) than the paired global model (0.1143). The depth-adjusted MLP gained 0.0130 R² over its depth baseline, an improvement on both donors. A permutation with those same explicit depth covariates was outside the frozen comparisons.
- **Donor, gene and stage heterogeneity.** Global MLP improved seven of ten genes per donor, but HBB fell by 0.3261 R² in donor4 and 0.0340 in donor8. Excluding HBB descriptively, the changes averaged +0.0137 and +0.0093 over the remaining genes. The MLP stage results declined in all three donor4 strata and improved in donor8 proerythroblasts. RNA and ATAC depths and stage composition differ across the two donors, and site and donor are aliased in the validation sample. Within-donor correlations between the global model's cell-level squared error improvement and retained-depth covariates were small on average. The two validation donors support descriptive comparisons.
- **Promoter and distal features.** Promoter-only ridge was effectively unchanged. Promoter-only MLP gained 0.0052 R² over RNA with mixed donor results. Original promoter/distal features reduced R² for both estimators on both donors. Revised distal aggregation was effectively flat for ridge. For MLP it improved R² by 0.0085 over the promoter model and by 0.0022–0.0025 over the matched random distal models. This is a small association conditional on the tested models and controls.
- **Nonlinear and structured models.** Ridge outperformed standard MLP for both RNA and RNA plus global ATAC. S4 improved over S0 in both donors by 0.0438 and 0.0065 R² and had donor-macro R² of 0.1471. Most of its gain was associated with HBB. The average change across the other nine genes was about 0.0013. The strongest ridge model reached 0.2094. These results support a limited exploratory S4 effect in this cohort.
- **Mouse comparison.** The small global MLP advantage seen in mouse skin measured-expression analyses did not replicate on the primary donor-macro metric. The penalty from the original distal design recurred. Among retained human distal entries, approximately 93% of original and 87% of revised peak-by-cell entries were zero. Mouse Phase 7's mean per-gene zero fraction was about 98% for both designs. Human training retained fewer revised links, and the two studies differ in tissue, targets, sparsity summaries and holdout structure. Phase 9's inferred downstream target is a separate task. Together the studies suggest that accessibility can contain incremental information in particular settings and that its portability depends on the estimator, controls and biological context.

[Model table](../../../results/phase10/tables/validation_models.csv) · [Donor contrasts](../../../results/phase10/tables/validation_donor_deltas.csv) · [Per-gene, per-donor and per-seed metrics](../../../results/phase10/tables/validation_gene_metrics.csv) · [Donor performance figure](../../../results/phase10/figures/donor_performance.pdf) · [Gene-level heatmap](../../../results/phase10/figures/global_atac_gene_improvement.pdf)

## Reproduction

Run from the repository root with the Phase 6 environment. The commands reuse the local Phase 1 count files and download GENCODE and UCSC references on first use.

```sh
.venv/bin/python -m cisreg.phase10 preflight
.venv/bin/python -m cisreg.phase10 prepare
.venv/bin/python -m cisreg.phase10 train
.venv/bin/python -m cisreg.phase10 evaluate
.venv/bin/python scripts/validate_phase10_outputs.py
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/python -m pip check
PYTHONPATH=src .venv-phase5a/bin/python -m pytest -q tests/test_phase5a.py
.venv-phase5a/bin/python -m pip check
```

The run completed 320 model–gene jobs. Independent validation replayed 660 checkpoints, verified 11,520 CV scores and 10,560 validation metric rows, and exactly reproduced two neural refits. The access ledger shows zero protected measurement rows. Phase 1–9 artifacts passed the preservation check. The primary suite passed 91 tests and the isolated Phase 5A suite passed its 13 tests. Ruff and both dependency checks passed. [Independent validation record](../../../results/phase10/metrics/independent_validation.json)
