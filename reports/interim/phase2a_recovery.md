# Phase 2A Recovery: Selection Audit and Hair-Follicle Trajectories

## Completion decision: PASS

This recovery is an independent experiment. The original failed experiment, frozen partitions, raw data and Phase 1 outputs were preserved. Only training expression was read. No targets, gene selection for prediction, or prediction models were generated.

## Why the original counts were reduced

| population | available | candidate_lineage | training_split | branch_filter | root_component | final_trajectory |
| --- | --- | --- | --- | --- | --- | --- |
| Hair Shaft-cuticle.cortex | 1,135 | 1,135 | 794 | 794 | 794 | 794 |
| IRS | 643 | 643 | 450 | 0 | 0 | 0 |
| Medulla | 908 | 908 | 636 | 0 | 0 | 0 |
| TAC-1 | 3,270 | 3,270 | 2,289 | 229 | 229 | 229 |
| TAC-2 | 968 | 968 | 677 | 82 | 82 | 82 |

The apparent discrepancy combines different denominators: Phase 1 counts include all partitions; the reported Phase 2 counts are branch-filtered training cells. New frozen 70/15/15 partitions left 2,289 TAC-1, 677 TAC-2 and 794 hair-shaft training cells. The explicit RNA absorption filter then removed 2,060 TAC-1 and 595 TAC-2 cells. It required hair shaft to lead at all k=15/30/50 and probability >=0.60 at k=30. All 794 hair-shaft training cells were retained. Root-component selection removed none of these 1,105 cells.

The original training PCA, Gaussian graphs, absorption probabilities, branch mask and cell IDs were replayed and reconciled. No accidental label mismatch, hidden gene/cell QC cutoff, positional alignment error or unexplained loss was found. The deliberate restriction removed about 90% of TAC-1 and 88% of TAC-2 training cells. This can remove uncommitted/weakly RNA-resolvable progenitors and select late/lineage-biased cells, potentially excluding exactly the cells relevant to chromatin priming. Exclusion does not establish that a cell is biologically irrelevant.

The old root rule was also replayed: population early-score medians tied under sparse Dlx3/Shh measurements, invoking the prespecified population-name tie break. The tied upper-quartile rule admitted more than one quarter of cells when many scores were identical. These are limitations of a sparse root-scoring heuristic, not evidence that a zero-expression cell or its entire population is biologically invalid. original_root_score_audit.csv and original_filter_marker_bias.csv quantify these effects.

The long audit CSV distinguishes training graph fitting from validation projection. Test graph/branch/projection stages are marked not evaluated, not zero retained. Original validation eligibility was reconstructed from saved outputs only; no validation expression was used in recovery decisions.

![Original selection audit](../../results/phase2a_recovery/figures/cell_selection_audit.png)

## Literature and biological hypotheses

The [original SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) supports distinct TAC roots and IRS, medulla and cuticle/cortex trajectories; it does not establish a TAC-1 to TAC-2 sequence. We prespecified both TAC populations against all three endpoints, plus combined-TAC hair-shaft controls, before fitting recovery trajectories.

[Yang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5510744/) supports heterogeneous TAC programs and Shh-associated nascent TACs. [Genander et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC4276600/) supports Gata3-associated IRS differentiation. [Potter et al.](https://pubmed.ncbi.nlm.nih.gov/16835220/) supports Foxq1-associated medulla differentiation. Shared structural markers, including Tchh, are not treated as exclusive fate labels. Cycling markers corroborate a proliferative population but do not prove temporal position.

## Population-level marker evidence

| population | gene | measured | n_cells | detected_cells | detection_rate | mean_log_expression | median_log_expression | mean_expressing_cells |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hair Shaft-cuticle.cortex | Dlx3 | True | 794 | 125 | 0.1574 | 0.3373 | 0 | 2.143 |
| Hair Shaft-cuticle.cortex | Shh | True | 794 | 2 | 0.002519 | 0.003327 | 0 | 1.321 |
| Hair Shaft-cuticle.cortex | Lef1 | True | 794 | 672 | 0.8463 | 2.666 | 3.013 | 3.15 |
| Hair Shaft-cuticle.cortex | Mki67 | True | 794 | 181 | 0.228 | 0.5229 | 0 | 2.294 |
| Hair Shaft-cuticle.cortex | Wnt3 | True | 794 | 68 | 0.08564 | 0.1693 | 0 | 1.977 |
| Hair Shaft-cuticle.cortex | Krt31 | True | 794 | 79 | 0.0995 | 0.2207 | 0 | 2.218 |
| Hair Shaft-cuticle.cortex | Gata3 | True | 794 | 39 | 0.04912 | 0.08854 | 0 | 1.803 |
| Hair Shaft-cuticle.cortex | Foxq1 | True | 794 | 4 | 0.005038 | 0.009096 | 0 | 1.805 |
| Hair Shaft-cuticle.cortex | Tchh | True | 794 | 134 | 0.1688 | 0.3626 | 0 | 2.149 |
| IRS | Dlx3 | True | 450 | 123 | 0.2733 | 0.6222 | 0 | 2.276 |
| IRS | Shh | True | 450 | 0 | 0 | 0 | 0 | N/A |
| IRS | Lef1 | True | 450 | 111 | 0.2467 | 0.5773 | 0 | 2.341 |
| IRS | Mki67 | True | 450 | 156 | 0.3467 | 0.8836 | 0 | 2.549 |
| IRS | Wnt3 | True | 450 | 4 | 0.008889 | 0.01928 | 0 | 2.169 |
| IRS | Krt31 | True | 450 | 1 | 0.002222 | 0.005287 | 0 | 2.379 |
| IRS | Gata3 | True | 450 | 201 | 0.4467 | 1.121 | 0 | 2.51 |
| IRS | Foxq1 | True | 450 | 0 | 0 | 0 | 0 | N/A |
| IRS | Tchh | True | 450 | 127 | 0.2822 | 0.8025 | 0 | 2.844 |
| Medulla | Dlx3 | True | 636 | 100 | 0.1572 | 0.326 | 0 | 2.074 |
| Medulla | Shh | True | 636 | 3 | 0.004717 | 0.01045 | 0 | 2.216 |
| Medulla | Lef1 | True | 636 | 308 | 0.4843 | 1.293 | 0 | 2.671 |
| Medulla | Mki67 | True | 636 | 139 | 0.2186 | 0.5067 | 0 | 2.318 |
| Medulla | Wnt3 | True | 636 | 78 | 0.1226 | 0.2518 | 0 | 2.053 |
| Medulla | Krt31 | True | 636 | 7 | 0.01101 | 0.02027 | 0 | 1.842 |
| Medulla | Gata3 | True | 636 | 102 | 0.1604 | 0.3493 | 0 | 2.178 |
| Medulla | Foxq1 | True | 636 | 64 | 0.1006 | 0.2019 | 0 | 2.006 |
| Medulla | Tchh | True | 636 | 488 | 0.7673 | 3.266 | 3.864 | 4.257 |
| TAC-1 | Dlx3 | True | 2,289 | 380 | 0.166 | 0.3617 | 0 | 2.179 |
| TAC-1 | Shh | True | 2,289 | 3 | 0.001311 | 0.002793 | 0 | 2.131 |
| TAC-1 | Lef1 | True | 2,289 | 897 | 0.3919 | 1.048 | 0 | 2.674 |
| TAC-1 | Mki67 | True | 2,289 | 1,565 | 0.6837 | 2.06 | 2.631 | 3.013 |
| TAC-1 | Wnt3 | True | 2,289 | 28 | 0.01223 | 0.02475 | 0 | 2.023 |
| TAC-1 | Krt31 | True | 2,289 | 6 | 0.002621 | 0.005999 | 0 | 2.289 |
| TAC-1 | Gata3 | True | 2,289 | 515 | 0.225 | 0.5198 | 0 | 2.31 |
| TAC-1 | Foxq1 | True | 2,289 | 24 | 0.01048 | 0.02029 | 0 | 1.935 |
| TAC-1 | Tchh | True | 2,289 | 417 | 0.1822 | 0.4167 | 0 | 2.287 |
| TAC-2 | Dlx3 | True | 677 | 139 | 0.2053 | 0.4458 | 0 | 2.171 |
| TAC-2 | Shh | True | 677 | 64 | 0.09453 | 0.2116 | 0 | 2.239 |
| TAC-2 | Lef1 | True | 677 | 356 | 0.5258 | 1.359 | 1.565 | 2.584 |
| TAC-2 | Mki67 | True | 677 | 330 | 0.4874 | 1.369 | 0 | 2.808 |
| TAC-2 | Wnt3 | True | 677 | 25 | 0.03693 | 0.06854 | 0 | 1.856 |
| TAC-2 | Krt31 | True | 677 | 3 | 0.004431 | 0.01051 | 0 | 2.371 |
| TAC-2 | Gata3 | True | 677 | 260 | 0.384 | 0.9444 | 0 | 2.459 |
| TAC-2 | Foxq1 | True | 677 | 7 | 0.01034 | 0.01863 | 0 | 1.801 |
| TAC-2 | Tchh | True | 677 | 191 | 0.2821 | 0.695 | 0 | 2.463 |

All values above are from training cells after full-library normalization/log1p. Availability and missingness are separately recorded; unmeasured Krt85 is not imputed as zero. Roots are population PCA medoids with two seeded central alternatives, not cells selected by individual sparse marker positivity. A zero in any one root cell is never an exclusion rule. Population marker evidence and annotation priors are consistency evidence, not independent lineage tracing.

![Population markers](../../results/phase2a_recovery/figures/population_markers.png)

## Connectivity and exact experiment definitions

Every pairwise candidate includes all annotated training cells in its root and endpoint populations, without the previous branch-probability prefilter or new biological QC. Combined-TAC hair-shaft controls include both TAC populations and evaluate one specified TAC root population at a time. Each candidate gets fresh training-only 2,000-HVG/30-PC fitting, Gaussian exact kNN graphs at k=15/30/50, ten-component diffusion maps and ten-component DPT. k=30 and the population medoid are always primary. No graph, root or embedding was chosen for visual attractiveness or based on prediction performance.

Every graph component is tabulated. DPT is fit only in each proposed root's actual connected component; other cells remain unassigned. Full five-population training PAGA is a connectivity diagnostic, not a chronology or a fate guarantee.

![Training PAGA](../../results/phase2a_recovery/figures/joint_training_paga.png)

## Metric definitions and unchanged thresholds

Recovery stability is assessed within each named TAC-root population (three roots, three k values). The old pooled-root experiment compared roots from both TAC annotations. This is an explicitly different biological lineage hypothesis, not a claim that the mixed-root system now passes. The combined-TAC controls disclose the continuing difficulty with pooling these states. The root-cell rule also changes from sparse marker quartiles to representative population geometry; these changes are not an isolated causal ablation of one source of failure.

Endpoint separation is median normalized DPT in finite endpoint cells minus median normalized DPT in finite cells of the specified root population, using primary k=30/medoid. It must be >=0.15. Each DPT is scaled to [0,1] using that training root component's finite minimum and maximum; these units are not chronological time and cannot be interpreted as equal elapsed duration across lineages.

Stability is Spearman rank correlation between the primary DPT and each of the other eight root/k assignments on identically identified, jointly finite training cells. The primary self-comparison is excluded. All comparisons must be computable and directions must agree. The median must be >=0.80 and the minimum >=0.60. Primary root-component coverage >=90%, >=100 finite root and endpoint cells, terminal-module binned correlation >=0.50, and two individual endpoint-marker correlations >=0.30 retain the original additional safeguards.

The original hair-shaft panel is retained for hair shaft. IRS and medulla use their separately declared, biologically appropriate panels with the same numerical trend criteria; the original failed experiment is never re-scored with these panels. Recovery also requires at least two cycling markers enriched at population level in the root population and at least two terminal markers enriched in the endpoint population. These are additional declared corroboration checks, not independent proof or relaxed quality gates.

| experiment | role | n_cells | root_cells | endpoint_cells | root_component_fraction | endpoint_separation | median_stability | minimum_stability | module_rho | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tac1_to_hair_shaft | primary_candidate | 3,083 | 2,289 | 794 | 1 | 0.367 | 0.922 | 0.7263 | 0.8767 | True |
| tac2_to_hair_shaft | primary_candidate | 1,471 | 677 | 794 | 1 | 0.1012 | 0.8598 | 0.747 | 0.9323 | False |
| tac1_to_irs | primary_candidate | 2,739 | 2,289 | 450 | 1 | 0.3698 | 0.8848 | 0.8565 | 0.9639 | True |
| tac2_to_irs | primary_candidate | 1,127 | 677 | 450 | 1 | 0.1565 | 0.9161 | 0.7864 | 0.8286 | True |
| tac1_to_medulla | primary_candidate | 2,925 | 2,289 | 636 | 1 | 0.3469 | 0.8532 | 0.6465 | 0.9173 | True |
| tac2_to_medulla | primary_candidate | 1,313 | 677 | 636 | 1 | 0.4193 | 0.9592 | 0.8993 | 0.9008 | True |
| combined_tacs_hair_root_tac1 | diagnostic_control | 3,760 | 2,289 | 794 | 1 | 0.2648 | 0.7763 | 0.655 | 0.8947 | False |
| combined_tacs_hair_root_tac2 | diagnostic_control | 3,760 | 677 | 794 | 1 | 0.02866 | 0.7802 | 0.6129 | 0.8707 | False |

| experiment | root_id | failed_checks |
| --- | --- | --- |
| tac1_to_hair_shaft | R1.05.R2.28.R3.77.P1.55__skin.late.anagen | none |
| tac2_to_hair_shaft | R1.75.R2.51.R3.56.P1.54__skin.late.anagen | endpoint_separation |
| tac1_to_irs | R1.05.R2.37.R3.18.P1.54__skin.late.anagen | none |
| tac2_to_irs | R1.77.R2.07.R3.49.P1.55__skin.late.anagen | none |
| tac1_to_medulla | R1.79.R2.80.R3.20.P1.55__skin.late.anagen | none |
| tac2_to_medulla | R1.35.R2.74.R3.71.P1.55__skin.late.anagen | none |
| combined_tacs_hair_root_tac1 | R1.52.R2.35.R3.72.P1.55__skin.late.anagen | median_stability |
| combined_tacs_hair_root_tac2 | R1.35.R2.43.R3.94.P1.54__skin.late.anagen | endpoint_separation, median_stability, all_root_directions_agree |

![Comparison](../../results/phase2a_recovery/figures/candidate_comparison.png)

### tac1_to_hair_shaft

![tac1_to_hair_shaft](../../results/phase2a_recovery/figures/tac1_to_hair_shaft.png)

### tac2_to_hair_shaft

![tac2_to_hair_shaft](../../results/phase2a_recovery/figures/tac2_to_hair_shaft.png)

### tac1_to_irs

![tac1_to_irs](../../results/phase2a_recovery/figures/tac1_to_irs.png)

### tac2_to_irs

![tac2_to_irs](../../results/phase2a_recovery/figures/tac2_to_irs.png)

### tac1_to_medulla

![tac1_to_medulla](../../results/phase2a_recovery/figures/tac1_to_medulla.png)

### tac2_to_medulla

![tac2_to_medulla](../../results/phase2a_recovery/figures/tac2_to_medulla.png)

### combined_tacs_hair_root_tac1

![combined_tacs_hair_root_tac1](../../results/phase2a_recovery/figures/combined_tacs_hair_root_tac1.png)

### combined_tacs_hair_root_tac2

![combined_tacs_hair_root_tac2](../../results/phase2a_recovery/figures/combined_tacs_hair_root_tac2.png)

## Biological conclusion and next action

PASS applies to the recovered annotation-conditioned candidate. The original experiment remains failed. Keeping all TAC-1 cells does not establish that every TAC-1 cell is committed to hair shaft. Cycling programs were not regressed out and could contribute to RNA geometry. This is not chronological timing, lineage tracing, or regulatory causality.

The prespecified primary-candidate ordering identifies tac1_to_hair_shaft as a passing candidate. All experiments and failures remain reported. This supports a separately reviewed Stage 2B experiment conditional on this lineage, not observed descendants. A future Stage 2B must explicitly consume the recovery protocol, training transform, root and membership; the old blocked run is not unlocked. No target stage was executed in recovery.

## Preservation, validation and reproduction

All original experiment and raw/Phase 1 checksums are verified before and after recovery. Test membership is unchanged; the access log contains training rows only. Results and per-cell assignments are isolated under phase2a_recovery. Numerical validation and unit/lint/dependency checks are recorded separately in the recovery validation JSON.

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,trajectory]'
python -m cisreg.phase2a_recovery
python scripts/validate_phase2a_recovery.py --checks
```

Use --force for a fresh recovery computation; the original failed experiment is never rerun or overwritten.
