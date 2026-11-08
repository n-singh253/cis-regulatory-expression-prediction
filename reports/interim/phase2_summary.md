# Phase 2: Training-Only Trajectories and Per-Gene Targets

## Execution status

Stage 2A: **scientifically_blocked**. Stage 2B: **scientifically_blocked**.

Raw data and all snapshotted Phase 1 artifacts passed checksum preservation checks. No prediction models, regulatory associations, or ATAC-based selection were fitted.

## Biological rationale and frozen partitions

TAC-1 and TAC-2 are independently evaluated root-like states, not an assumed ordered pair. Hair shaft is the primary terminal hypothesis; IRS and medulla are alternative annotated endpoints. This late-anagen snapshot does not observe chronological differentiation. The [original SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) motivates the candidate biology.

| partition | Hair Shaft-cuticle.cortex | IRS | Medulla | TAC-1 | TAC-2 |
| --- | --- | --- | --- | --- | --- |
| test | 171 | 96 | 136 | 491 | 145 |
| train | 794 | 450 | 636 | 2,289 | 677 |
| validation | 170 | 97 | 136 | 490 | 146 |

Cells outside the five candidate populations: **24,296**.

New 70/15/15 metadata-stratified partitions use seed 42 and sorted cell IDs; inherited labels are preserved separately. No verified biological replicate field exists. Barcode plates are not treated as replicates. Within-sample similarity limits generalization claims.

## Training-only trajectory and branch support

Full-library normalization to 10,000 and one log1p transform precede fresh training HVGs and centered 30-component PCA. Exact Gaussian kNN graphs use k=15/30/50. Terminal-anchor absorption is an RNA graph-support diagnostic, not observed fate. TACs require hair-shaft-leading support at all settings and probability >=0.60 at k=30. Annotated hair-shaft cells are retained. IRS, medulla and ambiguous TACs are excluded from primary references. This favors RNA-resolvable cells and may omit primed cells where ATAC would be most informative.

| Primary training population | Cells |
| --- | --- |
| Hair Shaft-cuticle.cortex | 794 |
| TAC-1 | 229 |
| TAC-2 | 82 |

Candidate training cells: **4,846**; excluded from primary training branch: **3,741**.

## Root selection and trajectory validation

Chosen root: `R1.26.R2.01.R3.38.P1.56__skin.late.anagen` (TAC-1).

Roots are the PCA medoid and two seeded alternatives within the upper quartile of standardized Dlx3/Shh-minus-terminal expression in each TAC population. Population median early-state scores choose the primary population; ties use population name then cell ID. No model performance enters root selection. Marker/trajectory consistency from the same RNA data is not independent experimental validation.

| Gene | Root log-expression |
| --- | --- |
| Dlx3 | 0 |
| Shh | 0 |
| Wnt3 | 0 |
| Krt31 | 0 |
| Krt32 | 0 |
| Krt33a | 0 |
| Krt35 | 0 |
| Krt86 | 0 |
| Lef1 | 3.712 |
| Hoxc13 | 0 |
| Mki67 | 0 |
| Top2a | 2.897 |
| Pcna | 0 |
| Cenpf | 0 |

Zero measurements do not demonstrate early-marker positivity. Candidate-root expressions and marker detection rates are saved in phase2_root_candidates.csv and phase2_marker_evidence.csv.

Diffusion maps and DPT use ten components and no DPT branching. Finite training values define the [0,1] scale; disconnected cells remain unassigned. Operational thresholds were prespecified and were not relaxed after inspection.

| Prespecified check | Passed |
| --- | --- |
| minimum_training_TAC | True |
| minimum_training_hair_shaft | True |
| root_component_coverage | True |
| terminal_population_separation | False |
| terminal_module_trend | True |
| individual_terminal_trends | True |
| root_direction_agreement | False |
| stability_comparisons_available | True |
| median_stability | False |
| minimum_stability | False |

| Measurement | Observed value |
| --- | --- |
| Primary training cells | 1,105 |
| Training TAC cells | 311 |
| Training hair-shaft cells | 794 |
| Root-component coverage | 1 |
| Endpoint median separation | 0.07955 |
| Terminal-module binned Spearman | 0.9233 |
| Median stability Spearman (self comparison excluded) | 0.6813 |
| Minimum stability Spearman | 0.489 |

![Training pseudotime](../../results/figures/trajectory/mouse_skin_pseudotime.png)
![Branch connectivity](../../results/figures/trajectory/mouse_skin_branch_connectivity.png)
![Root diagnostics](../../results/figures/trajectory/mouse_skin_root_diagnostics.png)
![Marker trends](../../results/figures/trajectory/mouse_skin_marker_trends.png)
![Root and graph stability](../../results/figures/trajectory/mouse_skin_pseudotime_stability.png)

## Held-out projection diagnostics

Validation cells use frozen training PCA and a 15-neighbor inverse-distance training index. Projected pseudotime is approximate, unlike exact training DPT. Reliability requires neighbor pseudotime SD <=0.15 and mean distance below the training leave-one-out 99th percentile. Validation diagnostics do not alter root, graph, branch, or threshold choices.

| Diagnostic | Value |
| --- | --- |
| n_cells | 1,039 |
| eligible_cells | 197 |
| reliable_projection_fraction | 0.7372 |
| median_dispersion | 0.1147 |
| median_distance | 7.53 |

## Scientific blocker and specific alternative

Failed checks: terminal_population_separation, root_direction_agreement, median_stability, minimum_stability.

Stage 2B was not executed. No prediction genes were selected, no reference curves were fitted, no targets or horizon-sensitivity results were generated, and no test expression was accessed. The target-gene-exclusion sensitivity cannot run without a defensible primary trajectory and selected targets.

The next specific alternative is a separate, prespecified TAC-1-rooted versus TAC-2-rooted training-only analysis, accompanied by a broader independently supported early-state marker panel. First resolve root identity and endpoint ordering; do not lower thresholds merely to obtain targets. For missing connectivity, investigate intermediate populations rather than forcing graph connections.

## Circularity and interpretation

For a frozen curve, future_expression = mu_g(t + delta) is deterministic from pseudotime, branch and reference-fold identity. delta_expression additionally subtracts current expression. Flexible pseudotime-plus-current-expression inputs can reconstruct these labels by construction. This cannot establish independent ATAC information conditional on those inputs or biological foresight. Cross-fitting curve references does not cross-fit trajectory fitting or gene selection. Excluding target genes does not remove correlated RNA information or the reference-curve identity. Quantitative circularity diagnostics are produced only when Stage 2B actually executes.

## Reproduction and next steps

```bash
source .venv/bin/activate
python -m cisreg.phase2 --stage all
python scripts/validate_phase2_outputs.py
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

Use --stage trajectory for Stage 2A. --stage targets requires an existing passing Stage 2A with matching provenance. Tests and artifact checks are recorded in phase2_validation.json. A scientific Stage 2A blocker is a valid diagnostic outcome, and does not make this run ready for regression experiments. Human analysis, raw files and Phase 1 outputs are preserved.
