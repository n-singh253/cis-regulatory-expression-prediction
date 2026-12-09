# Predicting gene expression from RNA and chromatin accessibility

A final project for Columbia University’s COMS W4762, Machine Learning for Functional Genomics.

## Biological question

Does knowing which regions of DNA are accessible help predict a gene’s expression when we already know which other genes are expressed in the same cell? We also asked whether accessibility can help predict how expression changes as cells differentiate. The final tests focused on current expression measured in mouse hair follicles and human bone marrow. Earlier experiments looked at changes estimated from the order of cells in differentiation.

## How the project progressed

| Phase | What we tested and found |
| --- | --- |
| **1. Data preparation** | Paired RNA and ATAC by cell, checked data quality, and reviewed cell types and donor coverage. [Data preparation notes](reports/interim/phase1_summary.md) |
| **2. Mouse differentiation** | The first trajectory failed its checks. A narrower path from TAC-1 to hair shaft passed and was used to estimate later expression. [Trajectory recovery](reports/interim/phase2a_recovery.md) · [Estimated targets](reports/interim/phase2b_summary.md) |
| **3. RNA baselines** | A cell’s position on the trajectory already predicted the estimated targets well. Much of the apparent accuracy came from how the targets were built. [RNA baselines](reports/interim/phase3_summary.md) |
| **4. Measured expression with ridge regression** | Switched to predicting measured RNA and excluded the target genes from the RNA inputs. Adding ATAC from across the genome helped slightly on mouse validation cells. Adding many peaks near each gene made predictions worse. [Ridge results](reports/interim/phase4_summary.md) |
| **5. RNA velocity feasibility** | Tested whether spliced and unspliced RNA could give us a usable estimate of expression change. The initial data fell short. [Initial feasibility](reports/interim/phase5a_feasibility.md) |
| **6. Standard neural networks** | Adding ATAC from across the genome raised mouse validation R² by about 0.01 over the same network using RNA alone. The ATAC network and its ridge counterpart scored similarly. [Model comparisons](posthoc/phase14/findings.md#scientific-synthesis-and-paper-emphasis) |
| **7. Regulatory links** | Using fewer, better matched peaks near each gene recovered much of the original loss. The revised features showed little advantage over matched controls. [Regulatory link analysis](reports/interim/phase13/summary.md) |
| **8. Structured neural networks** | A network designed to use peaks linked to each gene offered no clear advantage over simpler models and controls. [Structured model results](posthoc/phase14/findings.md#scientific-synthesis-and-paper-emphasis) |
| **9. Estimated later expression** | ATAC helped predict later expression estimated from the RNA trajectory. Estimates of expression change saw little improvement. Whether ATAC predicts actual future expression remains open. [Downstream results](posthoc/phase14/findings.md#scientific-synthesis-and-paper-emphasis) |
| **10. Human donor validation** | Tested models on bone marrow donors kept out of training. Sequencing depth helped ridge regression more than adding ATAC did, and the neural network showed no consistent benefit from ATAC. [Human validation](reports/interim/phase10/summary.md) |
| **11 and Phase 5C. Follow-up on expression change** | A full RNA recount and alternative velocity methods still yielded too few reliable genes for prediction. A separate time course study had too few independent units linked across time to test forecasting. [Recount and time course](reports/interim/phase11/completion.md) · [Alternative methods](reports/interim/phase5c/recovery.md) |
| **12. Joint RNA and ATAC trajectory** | Adding ATAC changed the estimated order of differentiation, but that order failed stability and validation checks. [Joint trajectory results](reports/interim/phase12/summary.md) |
| **13. Regularization, grouped cells, and more genes** | Tuning RNA and ATAC penalties separately recovered most of the loss from adding nearby ATAC peaks. Grouping cells made more peaks detectable without consistently improving prediction. We also expanded the mouse panel to 250 genes. [Phase 13 results](reports/interim/phase13/summary.md) |
| **14. Final tests** | Evaluated the frozen models on the mouse holdout and two human donors kept out of training. [Final experiment report](reports/interim/phase14/completion.md) |

## Final results

**ATAC did not reliably improve prediction beyond RNA and sequencing depth.** The mouse gain was small and uncertain. In human bone marrow, both models given shuffled ATAC scored higher than the one given each cell’s own ATAC.

| Final test | RNA plus depth | With observed ATAC | With shuffled ATAC |
| --- | ---: | ---: | ---: |
| Mouse skin, 10 genes, ridge | 0.23439 | 0.23502 | 0.23448 and 0.23456 |
| Human bone marrow, neural network | 0.21623 | 0.22174 | 0.22368 and 0.22394 |

The table shows average R² across genes. The human scores give both test donors equal weight. The mouse test used 662 cells from one cohort. An earlier phase had processed their RNA, so we report this as a qualified holdout. [Mouse holdout audit](reports/interim/phase14/mouse_holdout_provenance.md)

One gene, *Lef1*, accounted for most of the small gain in the original mouse panel. Across the 250 mouse genes, adding sequencing depth to RNA helped more on average than adding ATAC to RNA. The human ridge model using RNA and depth scored 0.25933, the highest score among the models tested on those donors. [Gene and donor results](posthoc/phase14/findings.md) · [Selected figures](posthoc/phase14/figures) · [Replication options](posthoc/phase14/replication_feasibility.md)

## Data

| Dataset | Assay | Source |
| --- | --- | --- |
| Mouse hair follicle cells | SHARE-seq | [GSE140203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140203) |
| Human bone marrow cells in the erythroid lineage | 10x Multiome | [GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122) |

The repository does not bundle the datasets, fitted models, or individual cell predictions. See the [data preparation notes](reports/interim/phase1_summary.md) for the exact files and how they were checked.

## Setup

Use Python 3.11 and run these commands from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

The dependency snapshot records the versions used in the main research environment. The velocity analysis uses a separate environment. [Dependency snapshot](requirements-lock.txt) · [Velocity analysis](reports/interim/phase11/completion.md)
