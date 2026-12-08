# Phase 5C RNA-velocity recovery

## Counting and preprocessing audit

The original fixed-cohort result remains 0/10. The full archive carried a three-round barcode plus plate identifier and 10-base UMI in the read name. The training filter used the author barcode crosswalk, selected primary uniquely mapped alignments, and excluded ambiguous UMIs. The GENCODE M25 exon annotation reconciles the mm10 mitochondrial contig name. The default velocyto counting logic groups reads sharing a cell barcode and UMI, then uses compatible transcript mappings to assign at most one molecule. The original run used no optional repeat mask. The chemistry and software checks support this interpretation of the deposited BAM. [SHARE-seq methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) · [Reference counter](https://velocyto.org/velocyto.py/_modules/velocyto/counter.html) · [Counting options](https://velocyto.org/velocyto.py/tutorial/cli.html)

Python velocyto 0.17.17 and the Phase 5B Rust counter agreed exactly on the existing 182-alignment training pilot, across 143 cells, 55,401 accession-matched genes, and all three count layers. The pilot contained 10 spliced and 54 unspliced molecules. It gives limited coverage of transcript structures. The independent full-data checks include the previous Ocelli agreement and duplicate-molecule audit. [Phase 5B evidence](../phase11/completion.md) · [Reference check](../../../scripts/phase5c_reference_check.py)

On the original ten genes the audit reproduced every historical gamma and phase-portrait R² from training counts. Phase 5B fits an upper-tail slope through the origin on unsmoothed, separately depth-normalized linear counts. Replacing separate depth factors with one combined per-cell factor still yielded only one gene over the 0.01 R² threshold. Unnormalized integer counts yielded three. Raw counts share cell-depth variation, so their stronger association can include a technical effect. These comparisons isolate the R² criterion and do not reclassify any historical gene. Raw zeros are frequent, especially for unspliced Hoxc13 and Krt35. [Residuals and normalization sensitivity](../../../results/phase5c/raw_residuals.csv) · [Raw phase portraits](../../../results/phase5c/raw_phase_portraits.png)

## Alternative estimators and design

The RNA graph used the 2,000 most variable eligible log-normalized spliced features, 30 PCs and 30 neighbors. All 38 candidate genes were excluded from graph features. Each layer was scaled linearly to 10,000 over its full gene library before taking target columns. scVelo 0.3.4 computed neighborhood moments, deterministic velocity, stochastic velocity, and EM dynamical fits with 20 maximum iterations. Three seeded, state-stratified 80% refits rebuilt the graph and refit the dynamical model. The protocol and marker list were fixed before viewing the Phase 5C fits. Gene times and velocities were inferred from RNA alone. [scVelo methods](https://scvelo.readthedocs.io/en/stable/VelocityBasics.html) · [Dynamical fitting](https://scvelo.readthedocs.io/en/stable/scvelo.tl.recover_dynamics.html) · [Quality criteria](protocol.md) · [Configuration](../../../configs/phase5c.yaml)

The original cohort comprised 2,289 TAC-1 and 794 hair-shaft cells. MultiVelo analyzed about 6,436 cells across proliferating TACs and several terminal fates, using accessibility along with RNA and reporting difficulty orienting the hair-shaft trajectory using RNA alone. The expanded training experiment added 677 TAC-2, 450 IRS, and 636 medulla cells. It reused all original cells' counts and counted only the added cells under the same chemistry, annotation, and assignment rules. Intron validation for these extra cells used the additional-cell BAM. The expansion includes sibling terminal branches, so it does not establish a chronological sequence between IRS, medulla and hair shaft. The direction check compares TAC-1 with shaft in both experiments. [MultiVelo study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10246490/)

The historical unsmoothed dynamical sensitivity fit and the new moment-based dynamical fit were also scored against identical normalized single-cell observations. Across the original ten genes, median spliced/unspliced reconstruction R² was 0.635/0.761 for the historical dynamic fit and 0.034/0.017 for the moment-based fit. Each gene's fitted time uses the same observations that are scored. These are in-sample reconstruction diagnostics, sensitive to smoothing and the fitted time, and do not measure held-out velocity accuracy. [Same-observation comparison](../../../results/phase5c/matched_raw_dynamic_fits.csv)

## Results

| Training cohort | Cells | Original genes with sufficient raw coverage | Original genes clearing both curve-fit thresholds | Original genes clearing refit stability | Exploratory markers clearing raw coverage | Genes qualifying |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed TAC-1 and hair shaft | 3,083 | 4/10 | 6/10 | 1/10 | 3/28 | 0 |
| Expanded hair follicle | 4,846 | 4/10 | 6/10 | 1/10 | 4/28 | 0 |

On the fixed cohort, median unspliced moment residual R² across the original ten was −0.053 for deterministic velocity and −0.544 for stochastic velocity. The dynamical fit had median phase-curve R² of 0.267 in spliced moments and 0.193 in unspliced moments, using cell times inferred in the fit. Lef1, Dsp, and Trps1 cleared raw coverage, both curve-fit thresholds, and the direction check. Their worst rank correlations across the three refits were 0.418, 0.321, and 0.573, respectively, below 0.70. Dlx3 cleared refit stability but had 3.73% raw unspliced detection, 19 joint cells, and weak unspliced phase-curve fit. The new dynamical model provided evidence of structure in the smoothed data, with substantially weaker reconstruction of the matched unsmoothed observations. [Fixed per-gene diagnostics](../../../results/phase5c/fixed/quality.csv) · [Fixed phase portraits](../../../results/phase5c/fixed/phase_portraits.png)

Expanding the cohort improved particular genes and coverage of sibling terminal states. For example, Ammecr1 unspliced curve R² rose from −0.258 to 0.150, Dsp's worst refit correlation rose from 0.321 to 0.565, and Dlx3 joint detection rose from 19 to 41 while unspliced detection remained below 5% at 4.62%. Across the ten genes, median direction AUC fell from 0.774 to 0.674, and the number clearing both phase-curve thresholds remained six. The model assigned nearly all cells to induction for several genes in both cohorts, including Trps1 and Kcnh1. Broader sampling did not establish complete induction and repression coverage for these targets. The expanded count matrix contains 1,549,787 spliced, 1,214,381 unspliced, and 130,716 ambiguous molecules from the 1,763 added cells. [Expanded per-gene diagnostics](../../../results/phase5c/expanded/quality.csv) · [Expanded phase portraits](../../../results/phase5c/expanded/phase_portraits.png) · [Fitted phases by state](../../../results/phase5c/expanded/phase_by_state.csv) · [Raw coverage by state](../../../results/phase5c/expanded/coverage_by_state.csv)

Gata3, Mki67, and Top2a passed raw coverage in both cohorts. Krt71 passed only in the expanded cohort, where IRS supplied 194 of its 333 unspliced-positive cells and 152 of its 236 jointly positive cells. Its expanded fit failed the phase-curve, direction, and stability criteria. Fixed-cohort Mki67 passed all criteria except velocity stability, at 0.695 against the frozen threshold of 0.70. The expanded fit reached 0.543 and also failed spliced curve fit. The 28-marker screen therefore recovered no qualifying exploratory panel. [Fixed resampling results](../../../results/phase5c/fixed/refits.csv) · [Expanded resampling results](../../../results/phase5c/expanded/refits.csv)

## Decision and verification

Both cohorts fell below the five-gene prediction threshold. The RNA-versus-ATAC fits, sequencing-depth controls, and ATAC permutation controls were skipped. Neither validation nor protected-test measurements entered the fits. The results support a negative feasibility conclusion for the prespecified panel, cohorts, and estimators. The contributions of ATAC and the accuracy of inferred velocity as a dynamic proxy remain untested on held-out cells.

For both cohorts, a second run reproduced the per-gene results. Validation independently reconstructed the phase curves and gate decisions, verified count checksums, integer layers, and exact training cells, and checked the reconstructed barcode and UMI on 9,310,891 fixed-cohort alignments and 5,761,967 added-cohort alignments. The original Phase 5B evidence was revalidated read-only. Ruff, dependency checks, and pytest passed. The base environment passed 93 tests and the isolated run passed 15, including the 13 Phase 5A tests skipped in the base environment. [Phase 5C validation](../../../results/phase5c/verification.json) · [Read-only Phase 5B revalidation](../../../results/phase5c/historical_validation.json)

Run from the repository root. The Phase 5C dependency overlay used NumPy 2.3.5 because scVelo 0.3.4's stochastic fit uses an array-to-scalar assignment rejected by NumPy 2.4. It also contains Python velocyto 0.17.17 for the reference check. On this Mac the reference package was built from its PyPI source using Cython 3.3.2 with the optional OpenMP flags removed. The reference wrapper lowers only the input tag-discovery sample length to accommodate the 182-alignment pilot.

```sh
export PYTHONPATH=data/interim/phase5c/compat:src:data/interim/phase11/python-tools
export NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
.venv-phase5a/bin/python scripts/phase5c_additional_counts.py
.venv-phase5a/bin/python scripts/phase5c_reference_check.py
.venv-phase5a/bin/python scripts/phase5c_velocity.py fixed
.venv-phase5a/bin/python scripts/phase5c_velocity.py expanded
.venv-phase5a/bin/python scripts/phase5c_velocity.py fixed --output-root data/interim/phase5c/replicate
.venv-phase5a/bin/python scripts/phase5c_velocity.py expanded --output-root data/interim/phase5c/replicate
.venv-phase5a/bin/python scripts/validate_phase5c_outputs.py
.venv-phase5a/bin/python -m pip check
env -u PYTHONPATH .venv/bin/python -m pip check
env -u PYTHONPATH .venv/bin/ruff check .
env -u PYTHONPATH .venv/bin/pytest -q
.venv-phase5a/bin/python -m pytest -q -p no:cacheprovider tests/test_phase5a.py tests/test_phase11_access_gate.py
```
