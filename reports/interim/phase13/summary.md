# Workstream 8A — Experimental extensions

December 7, 2026. All four exploratory experiments used measured current RNA expression as the outcome. The mouse analyses used the frozen 3,083 training and 660 validation cells. Human training remained donor-grouped, with donors 4 and 8 reserved for external validation. The final-test measurements were outside the execution allowlists. Earlier validation findings informed the design and these evaluations are exploratory. [Experiment manifest](../../../results/phase13/manifest.json) · [Independent validation](../../../results/phase13/validation.json)

## A. Shared and separate ridge penalties

I reproduced the original Phase 4 RNA, global ATAC, promoter, and promoter/distal results from their archived fold-local representations. Phase 7 supplied the original, revised, count-matched and aggregated local representations and their matched controls. I preserved the original ridge objective (residual sum of squares plus sklearn α times the squared coefficient norm) and extended the grid to 10⁸. None of the tested fits selected a shared α above 1,000. The block models used mean squared loss, with `alpha = n_fit × lambda` inside each fitting scope. They standardized features on fitting rows, fitted an unpenalized intercept, and included an exact zero-ATAC option. [Penalty selection and coefficient diagnostics](../../../results/phase13/ridge/penalties.csv) · [Regularization paths](../../../results/phase13/figures/ridge_regularization.pdf)

| Representation | Original shared mean R² | Expanded shared mean R² | Separate-penalty mean R² | Separate-penalty ΔR² vs RNA |
| --- | ---: | ---: | ---: | ---: |
| RNA | 0.22409 | 0.22409 | 0.22427 | — |
| RNA + global ATAC | 0.22618 | 0.22618 | 0.22591 | +0.00164 |
| RNA + promoter | 0.22416 | 0.22416 | 0.22430 | +0.00003 |
| RNA + original promoter/distal | 0.19862 | 0.19862 | 0.22334 | −0.00092 |
| RNA + revised promoter/distal | 0.21828 | 0.21828 | 0.22357 | −0.00070 |
| RNA + revised aggregated distal | 0.22381 | 0.22381 | 0.22476 | +0.00050 |
| RNA + original distal at revised feature count | 0.21167 | 0.21167 | 0.22438 | +0.00011 |

Separate shrinkage reduced the original local loss from −0.02548 to −0.00092. Its median standardized ATAC coefficient norm fell from 0.1521 to 0.0147, and three of ten genes selected zero ATAC. This identifies a cost of tying RNA and ATAC shrinkage together. Extending the shared grid alone did not recover the loss. Independent penalties can preserve most RNA performance, while the local improvements above the RNA baseline were near zero and small relative to matched controls. The global block model exceeded both global permutations, but RNA plus depth reached +0.00327, above the global gain of +0.00164. Global and depth are separate additions to RNA in this mouse analysis. [Per-gene results](../../../results/phase13/ridge/per_gene.csv) · [Matched controls](../../../results/phase13/ridge/matched_control_summary.csv)

## B. Metacell aggregation

Training cells defined target-excluded RNA PCA and its scaling. Within each annotated population and each split, I formed disjoint groups by choosing the remaining cell with the lowest frozen PC1 score and assigning its nearest RNA neighbors until the balanced group size was reached. The same frozen transformation and grouping rule were applied independently in validation. I summed raw RNA and ATAC counts before normalization. For RNA this produces an aggregate library-normalized expression profile, which differs from averaging cell-wise log expression and weights contributions by their library counts. Predictor normalization, PCA, LSI, co-accessibility links and regularization were fitted within folds of the fixed training metacells. The metacells are units for this comparison within one biological cohort. [Size-20 membership](../../../results/phase13/metacells/20/validation_membership.csv) · [Size-40 membership](../../../results/phase13/metacells/40/validation_membership.csv)

| Approximate cells per metacell | Training / validation metacells | Median validation ATAC peaks detected | Validation ATAC zeros | RNA block-ridge R² | Global block ΔR² | Linked block ΔR² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 154 / 32 | 59,788 | 82.69% | 0.63464 | −0.00318 | −0.00201 |
| 40 | 77 / 16 | 93,179 | 72.73% | 0.73867 | +0.00290 | +0.00018 |

The corresponding single-cell median was about 3,810 peaks and 98.78% zeros. Accessibility became much more detectable. The size-40 global gain was only 0.00091 above the stronger global permutation, and linked accessibility was below matched random or permuted controls. The size-20 global comparison was negative. Mean across-gene validation target variance was 0.394 at size 20 and 0.312 at size 40. Both sizes exceeded the prespecified 15-unit reporting minimum, with the size-40 result especially sensitive to its 16 validation units. The metacell R² values describe a different prediction target from the cell-level R². [Metacell figure](../../../results/phase13/figures/metacell_results.pdf) · [Size-20 results](../../../results/phase13/metacells/20/summary.csv) · [Size-40 results](../../../results/phase13/metacells/40/summary.csv)

## C. Expanded mouse gene panel

Training-only selection required detection in at least 5% of each population, normalized RNA variance of at least 0.05, an unambiguous mm10 annotation, and an absolute standardized difference between the state means of at least 0.20. The 250 selected genes were ranked by that state difference, with variance and symbol as tie breakers. Eight overlapped the original panel (Ammecr1, Dsp, Hoxc13, Kcnh1, Lef1, Pawr, Slc7a8 and Trps1). I removed all 250 from RNA-context normalization, HVG selection and PCA, and excluded current target RNA from the predictors. This changes the RNA context relative to the original ten-gene experiment. Within training folds I re-estimated PCA, LSI, depth-adjusted co-accessibility links, and random-peak and RNA-state permutation controls. Covered promoters were available for 247 genes and matched linked distal comparisons for 244. [Frozen gene panel](../../../results/phase13/panel/frozen_panel.csv) · [Per-gene effects and coverage](../../../results/phase13/panel/panel_gene_effects.csv)

Global ATAC shared ridge had a mean ΔR² of +0.00146, median +0.00044, and 5th–95th percentiles of −0.00291 to +0.00891. Of 250 genes, 61.6% improved and 3.6% gained at least 0.01. Cenpf, Cenpe and Top2a showed the largest gains, while Desi2, Baz1b and Grhl1 showed the largest losses. Global block ridge had mean ΔR² +0.00138, with 50.4% improving and 4.0% gaining at least 0.01. The summaries treat |ΔR²| ≤ 10⁻¹⁰ as numerical zero. Global permutations were slightly negative on average. The depth-only increment was +0.00499 under block ridge, larger than global ATAC's increment. Linked promoter/distal block ridge averaged +0.00003, within the scale of its matched controls. Random distal controls matched peak coverage, counts and TSS distance. This broadens the evidence for a small, heterogeneous global effect, with little evidence for local regulatory specificity. [Effect distribution](../../../results/phase13/figures/expanded_panel_distribution.pdf) · [Control comparisons](../../../results/phase13/panel/matched_control_summary.csv) · [Effect associations](../../../results/phase13/panel/gene_effect_associations.csv)

In 400 resamples of shared validation cells stratified by state, the central 95% range for mean global block ΔR² was +0.00087 to +0.00188. The analogous depth increment ranged from +0.00401 to +0.00614. These ranges condition on the fitted models, selected genes and one mouse cohort. Every gene shares the same resampled cells, so the calculation makes no assumption of independent genes or biological replicates. [Descriptive uncertainty](../../../results/phase13/panel/shared_cell_bootstrap.csv)

## D. Human depth-adjusted permutation control

The frozen Phase 10 MLP architecture grid, six training-donor CV folds, and neural seeds 17, 42 and 73 were reused. The saved RNA+depth and RNA+depth+observed-ATAC checkpoints were replayed. I trained 60 new permutation-control refits using two prespecified permutations (503 and 521). Explicit depth features remained identical to the original models for each cell. Only the 30 ATAC LSI columns were permuted within training-defined RNA states and within individual donors, separately in each fitting or query block. [Human per-gene effects](../../../results/phase13/human/observed_minus_permuted_per_gene.csv) · [Human control figure](../../../results/phase13/figures/human_depth_permutation.pdf)

| Features added to RNA + depth | Donor 4 ΔR² | Donor 8 ΔR² | Donor-macro ΔR² | Pooled-cell ΔR² | Donor-macro ΔR² without HBB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Observed ATAC | +0.00892 | +0.01712 | +0.01302 | +0.01304 | +0.02197 |
| Permutation 503 | +0.01418 | +0.01028 | +0.01223 | +0.01031 | +0.01487 |
| Permutation 521 | +0.00170 | +0.00821 | +0.00495 | +0.00908 | +0.01997 |

The observed gain exceeded the stronger permutation by just 0.00079 overall. On donor 4, permutation 503 did better than observed ATAC. On donor 8, observed ATAC beat both permutations. Without HBB, the stronger permutation was within 0.00200 of observed ATAC on the donor-macro metric. The neural-seed SD of the primary observed gain was 0.01189. The previous +0.0130 gain therefore remains suggestive, with weak separation from a matched null and insufficient independent donors for a strong generalization claim. HBB remains in the ten-gene primary metric. [All-gene seed-level contrasts](../../../results/phase13/human/contrasts_all_genes.csv) · [HBB-excluded sensitivity](../../../results/phase13/human/contrasts_without_HBB.csv)

## Workstream 8B recommendation

Freeze a compact measured-expression comparison before any final-test evaluation. For mouse skin, retain RNA-only ridge, RNA+depth ridge, and RNA+global ATAC ridge, with within-RNA-state permutation controls. Treat the 250-gene ΔR² distribution as a secondary endpoint and retain the historical ten-gene estimand for continuity. If the confirmatory question is incremental global ATAC beyond depth, include one matched depth-adjusted observed-versus-permuted pair under one prespecified ridge rule. For human Multiome, retain the frozen RNA+depth MLP and its observed and within-donor permuted global-ATAC counterparts. Use donor-macro gene-wise R² as primary, donor-specific effects and MSE as paired checks, and pooled scores and HBB exclusion as sensitivities. The local, metacell, inferred-downstream, joint-trajectory and RNA-velocity results can remain separate exploratory or feasibility evidence.

## Reproduction

```sh
.venv/bin/python -m cisreg.phase13 ridge
.venv/bin/python -m cisreg.phase13 metacells
.venv/bin/python -m cisreg.phase13 panel
.venv/bin/python -m cisreg.phase13 human
.venv/bin/python scripts/summarize_phase13_outputs.py
.venv/bin/python scripts/validate_phase13_outputs.py
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/python -m pip check
PYTHONPATH=src:data/interim/phase11/python-tools .venv-phase5a/bin/python -m pytest -q -p no:cacheprovider tests/test_phase5a.py tests/test_phase11_access_gate.py
```

The model validator rechecked the ridge solution against scikit-learn, Phase 4 reproduction, held-out model replay, fold isolation, aggregate membership, and human donor and feature matching. A second fit of each mouse stage reproduced every validation prediction exactly. Historical artifacts passed their preservation checks. Both pytest runs passed (93 main-environment tests and 15 isolated Phase 5A/access tests), along with Ruff and dependency checks. [Validation record](../../../results/phase13/validation.json) · [Mouse rerun comparison](../../../results/phase13/mouse_repeatability.json)
