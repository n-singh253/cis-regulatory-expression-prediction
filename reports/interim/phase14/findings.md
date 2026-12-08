# Workstream 8B — Confirmatory evaluation and evidence package

December 7, 2026. The human protected-test evaluation completed and passed audit. The mouse protected test remains locked for both panels. Across the two human donors, observed ATAC raised the RNA-plus-depth MLP's mean gene-wise R² by **0.00551**. Both matched ATAC permutations produced larger gains. Observed ATAC improved R² on donor 9 and reduced it on donor 10. The result does not establish an ATAC-specific predictive increment that generalizes to unseen donors.

## Freeze and protected access

| Cohort | Training | Exploratory validation | Protected test |
| --- | --- | --- | --- |
| Mouse SHARE-seq skin, TAC-1 and hair shaft, GSE140203 | 3,083 cells | 660 cells | 662 cells, locked |
| Human bone marrow Multiome erythroid lineage, GSE194122 | 4,455 cells, donors 1, 2, 3, 5, 6, 7 | 3,598 cells, donors 4 and 8 | 943 cells, donors 9 and 10 |

The plan was sealed at 23:27:12 ET before human test access began at 23:27:23 ET. Human Phase 10 and 13 records contained zero prior test measurement reads. The mouse Phase 2B completion record documents a prior RNA read for all 662 mouse test cells to construct frozen pseudotime and expression artifacts. Phase 3 predictive scoring stayed on validation. The prior RNA exposure conflicts with the prespecified zero-prior-measurement-read condition, so Phase 14 performed zero mouse holdout reads and produced zero mouse test predictions. The mouse figures show archived validation. [Plan](../../../data/interim/phase14/plan.json) · [Plan seal](../../../data/interim/phase14/plan_seal.json) · [Phase 2B access record](../../../data/interim/mouse_skin/phase2b/test_completion.json) · [Phase 3 summary](../phase3_summary.md)

The plan SHA-256 is `37657027caec99bfc2696d9a95fc6ef94b776164b749cdd7ec98c8b9ed6cbb29`. The configuration SHA-256 is `ac56fe35e692bc03c54b2e88acd153826f661383f3154dea283bd058b1e6949b`. The plan includes fitted checkpoint, preprocessing, and code hashes. Validation data had informed exploratory choices. All final fits used established training partitions and choices frozen before this test. [Configuration](../../../configs/phase14.yaml) · [Human checkpoint registry](../../../data/interim/phase14/human_registry.csv)

- The measured outcomes are current log-normalized RNA. RNA predictor normalization, feature selection, and PCA excluded all genes in the corresponding target panel. The ATAC transforms and permutation RNA states came from training. The model comparisons share eligible cells and targets.
- Human targets were ALAS2, AHSP, HBB, GYPA, KLF1, GATA1, SLC4A1, EPB42, CA1, and FECH. H-M0 uses RNA plus depth. H-M1 adds observed global ATAC. H-MP503 and H-MP521 replace the 30 ATAC LSI coordinates with matched permutations within donor and training-defined RNA state, preserving each cell's depth features. Each neural family used seeds 17, 42, and 73. Two matched ridge references used RNA alone and RNA plus depth. The resulting archive contains 120 neural and 20 ridge gene-by-fit prediction columns. Both modalities were read once in a single controlled evaluation. [Run completion](../../../data/interim/phase14/test_completed.json) · [Read ledger](../../../data/interim/phase14/test_access.jsonl) · [Sealed predictions](../../../data/interim/phase14/predictions/human.npz) · [Cell and donor index](../../../data/interim/phase14/predictions/human_cells.csv) · [Prediction column index](../../../data/interim/phase14/predictions/human_models.csv) · [Matched permutations](../../../data/interim/phase14/predictions/human_permutations.csv)
- Mouse ten-gene targets were Hoxc13, Krt35, Lef1, Dlx3, Dsp, Pawr, Trps1, Ammecr1, Slc7a8, and Kcnh1. The five frozen ridge families were RNA (M-R0), RNA plus depth (M-RD), RNA plus depth plus observed global ATAC (M-RDA), and its permutations 503 and 521 (M-RDA-P503 and M-RDA-P521). The planned primary contrast is M-RDA minus M-RD in gene-wise R². The separate 250-gene task excludes all 250 targets from RNA context and freezes shared- and separate-penalty variants of RNA, RNA plus depth, RNA plus global ATAC, and both matched global permutations. [Mouse panel](../../../results/phase13/panel/frozen_panel.csv) · [Frozen plan](../../../data/interim/phase14/plan.json)

## Human protected-test results

R² uses the target variance within each donor and gene. Each of the ten genes receives equal weight, followed by equal weights across donors and neural seeds. Reported MSE uses corresponding weights. The audit preserved negative R² and checked that undefined R² stayed missing. Each gene had defined R² in both donors and in the pooled analysis. [Seed-level model scores](../../../results/phase14/human/models_full.csv) · [Gene-wise R² and MSE](../../../results/phase14/human/per_gene.csv)

| Frozen model | Donor 9 R² | Donor 10 R² | Donor-macro R² | Donor-macro MSE | Pooled R² |
| --- | ---: | ---: | ---: | ---: | ---: |
| RNA + depth MLP | 0.20058 | 0.23188 | 0.21623 | 1.08947 | 0.28157 |
| + observed global ATAC | 0.21719 | 0.22628 | 0.22174 | 1.07177 | 0.28556 |
| + permuted ATAC 503 | 0.21394 | 0.23343 | 0.22368 | 1.07241 | 0.28711 |
| + permuted ATAC 521 | 0.21512 | 0.23275 | 0.22394 | 1.07248 | 0.28800 |
| RNA ridge | 0.21244 | 0.28234 | 0.24739 | 1.04098 | 0.31261 |
| RNA + depth ridge | 0.22390 | 0.29477 | 0.25933 | 1.02626 | 0.32390 |

| Paired contrast | Donor 9 ΔR² | Donor 10 ΔR² | Donor-macro ΔR² | Across-seed SD | Donor-macro ΔMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observed − RNA+depth | +0.01661 | −0.00560 | +0.00551 | 0.00587 | −0.01771 |
| Permutation 503 − RNA+depth | +0.01336 | +0.00154 | +0.00745 | 0.00535 | −0.01706 |
| Permutation 521 − RNA+depth | +0.01455 | +0.00087 | +0.00771 | 0.00642 | −0.01699 |
| Observed − permutation 503 | +0.00325 | −0.00714 | −0.00195 | 0.00221 | −0.00065 |
| Observed − permutation 521 | +0.00206 | −0.00647 | −0.00220 | 0.00279 | −0.00072 |

The observed model trailed both permutations on donor-macro R² at every neural seed, and MSE differences from the permutations were mixed across seeds and aggregation methods. The RNA-plus-depth ridge had the highest mean gene-wise R² and lowest MSE among the prespecified references on both donors. On historical validation donors 4 and 8, the observed donor-macro MLP gain was +0.01302 and the stronger permutation gained +0.01223. [Full contrast summary](../../../results/phase14/human/contrasts_summary_full.csv) · [Seed-level contrasts](../../../results/phase14/human/contrasts_full.csv) · [Table A, results by dataset and partition](../../../results/phase14/table_A_main_metrics.csv)

| Gene | Donor 9 observed ΔR² | Donor 10 observed ΔR² | Donor-macro observed ΔR² |
| --- | ---: | ---: | ---: |
| ALAS2 | +0.04898 | +0.00265 | +0.02582 |
| AHSP | +0.00766 | −0.00405 | +0.00180 |
| HBB | +0.01267 | −0.09815 | −0.04274 |
| GYPA | +0.02699 | +0.02139 | +0.02419 |
| KLF1 | −0.01298 | −0.01419 | −0.01359 |
| GATA1 | −0.00051 | +0.00934 | +0.00442 |
| SLC4A1 | +0.04095 | +0.03399 | +0.03747 |
| EPB42 | −0.00331 | −0.01750 | −0.01040 |
| CA1 | +0.02793 | +0.03757 | +0.03275 |
| FECH | +0.01773 | −0.02708 | −0.00468 |

Observed ATAC improved seed-mean R² for seven of ten genes on donor 9 and five on donor 10, with four positive on both. The HBB-excluded gain rose to +0.01087, versus +0.00870 and +0.01220 for permutations 503 and 521. Donor 10's ΔR² became +0.00468 without HBB. The full ten-gene result remains primary. Exploratory strata with at least 30 cells show positive observed increments across the three erythroid stages in donor 9. Donor 10 showed positive ΔR² in proerythroblasts and negative ΔR² in erythroblasts and normoblasts. [Per-gene controls](../../../results/phase14/human/paired_deltas.csv) · [HBB sensitivity](../../../results/phase14/human/contrasts_summary_without_HBB.csv)

Donor 9 contributed 312 cells from site 4/batch s4d9. Donor 10 contributed 631 from site 3/batch s3d10. Donor, site, and batch are confounded on this holdout. Seed SD quantifies fit variability on these donors. Two donors and two matched permutations provide descriptive comparisons with limited evidence about donor-population generalization. No population interval or permutation significance test was calculated. [Cohort and site/batch counts](../../../results/phase14/human/roster_summary.json)

## Mouse historical validation

The ten-gene Phase 13 block ridge had mean R² 0.22427 for RNA, 0.22754 for RNA plus depth, and 0.22591 for RNA plus global ATAC, with matched global permutations at 0.22431 and 0.22417. The global and depth variants each add a separate feature family to RNA in this archived comparison. Whether ATAC provides an increment after explicit depth adjustment in mouse remains unmeasured on the holdout. [Historical gene-wise scores](../../../results/phase13/ridge/per_gene.csv) · [Matched controls](../../../results/phase13/ridge/matched_control_summary.csv)

In the 250-gene validation task, global shared ridge yielded mean ΔR² +0.00146, median +0.00044, and 5th–95th percentiles −0.00291 to +0.00891. Of all 250 genes, 61.6% improved and 3.6% gained at least 0.01. Global block ridge averaged +0.00138, with 50.4% improving and 4.0% gaining at least 0.01. The block-ridge depth increment was +0.00499. Both panels therefore showed small exploratory global effects alongside larger depth gains. Cross-species agreement on a confirmatory depth-adjusted ATAC effect remains unresolved. [Panel distributions and coverage](../../../results/phase13/panel/panel_gene_effects.csv) · [Expanded-panel controls](../../../results/phase13/panel/matched_control_summary.csv)

## Secondary experimental evidence

- Reduced distal feature counts recovered much of the original MLP loss. The aggregate revised representation gained +0.00090 over RNA, while its matched permuted and random controls gained +0.00182 and +0.00200. Separate ridge penalties changed the original promoter/distal loss from −0.02548 to −0.00092. Extending the shared penalty grid alone left that loss essentially unchanged. Neither experiment established a local regulatory-specific increment. [Regulatory linking](../../../results/phase7/regulatory_links/tables/aggregate_comparison.csv) · [Ridge regularization](../phase13/summary.md)
- RNA-conditioned structured fusion gave results close to the structured RNA-only and matched control models. Metacells substantially improved accessibility coverage, but linked gains were small or negative and the global increment varied by metacell size. Size-40 global ATAC exceeded its stronger permutation by 0.00091 across 16 validation metacells. [Structured fusion](../../../results/phase8/structured_cis/tables/aggregate_comparison.csv) · [Metacells](../phase13/summary.md#b-metacell-aggregation)
- Phase 9 used RNA-derived pseudotime to define inferred downstream labels. At offset 0.10, the pseudotime spline reconstructed inferred downstream expression with R² 0.97429. The construction control combining trajectory and current RNA reconstructed inferred change with R² 0.99814. The existing Phase 9 runner supports validation only. [Phase 9 archive summary](../../../results/phase14/phase9_inferred_summary.csv) · [Per-offset negative controls](../../../results/phase9/inferred_downstream/tables/control_comparison.csv)
- The full SHARE-seq RNA-velocity recount qualified zero genes under the original training gate. Alternative estimators, added genes, and an expanded lineage did not meet the prediction gate. The independent chronological route yielded descriptive pseudobulks with insufficient linked experimental units for forecasting. Adding ATAC changed pseudotime in Phase 12, but root and training-held-out stability and projection failed, so joint-derived targets were unfit for downstream evaluation. [Full recount](../phase11/completion.md) · [Velocity recovery](../phase5c/recovery.md) · [Joint trajectory](../phase12/summary.md)

| Historical validation offset | Observed ΔR² for inferred downstream expression | Permuted ΔR² | Observed ΔR² for inferred change | Permuted ΔR² |
| --- | ---: | ---: | ---: | ---: |
| 0.05 | +0.00453 | +0.00078 | +0.00022 | +0.00039 |
| 0.10 | +0.01820 | +0.00920 | −0.00019 | −0.00004 |
| 0.15 | +0.01988 | +0.01863 | −0.00065 | −0.00016 |

These experiments quantify agreement with constructed labels. No independent dynamic-prediction experiment qualified. The measured-expression comparisons describe predictive association with current transcriptional states. Causal gene regulation and future transcriptional change remain unestablished. [Phase 9 raw comparisons](../../../results/phase9/inferred_downstream/tables/aggregate_comparison.csv) · [Table B, secondary evidence index](../../../results/phase14/secondary_evidence.csv)

## Reproducibility

The audit verified the plan and prediction hashes, donor and cell identities, matched permutations, prior access records, gene-level metrics, donor-macro scores and paired contrasts. It checked historical artifact preservation and found one controlled test execution with two human modality entries. The first validator stopped at CSV parsing of numeric-looking donor IDs. A separately hashed audit revision preserved each ID as a string and completed verification from sealed predictions. No prediction, model fit, or protected measurement read was retried. Ruff and dependency checks passed. Pytest reported 93 passed and 13 Phase 5A skips in the base environment. The isolated run passed all 15 Phase 5A and access-gate checks. [Audit](../../../results/phase14/independent_validation.json) · [Base test log](../../../data/interim/phase14/pytest.log) · [Isolated test log](../../../data/interim/phase14/pytest_isolated.log)

The commands below record the execution order.

```sh
.venv/bin/python -m cisreg.phase14 preflight
.venv/bin/python -m cisreg.phase14 freeze
.venv/bin/python -m cisreg.phase14 evaluate-test
.venv/bin/python -m cisreg.phase14 validate
.venv/bin/python -m cisreg.phase14_audit
SOURCE_DATE_EPOCH=1796704032 .venv/bin/python -m cisreg.phase14 report
```

The first three commands record the completed run. The audit revision and report stages can be reproduced from the sealed outputs. The report artifacts reproduced identical hashes under the recorded PDF metadata timestamp. Figure C uses donor-specific horizontal scales. [Package seal](../../../data/interim/phase14/evidence_seal.json) · [Artifact manifest](../../../results/phase14/evidence_manifest.json) · [Figure A, measured expression](../../../results/phase14/figures/A_measured_expression.pdf) · [Figure B, mouse 250-gene validation](../../../results/phase14/figures/B_mouse_panel.pdf) · [Figure C, human donor effects](../../../results/phase14/figures/C_human_donor_effects.pdf)
