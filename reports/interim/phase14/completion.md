# Phase 14 experimental completion

December 8, 2026. The qualified mouse measured-expression evaluation is complete. Both mouse panels used the same 662 held-out cells, comprising 491 TAC-1 and 171 hair-shaft cells. The human donor-held-out evaluation was previously completed and sealed. Observed ATAC gave a very small control-beating point estimate on the mouse ten-gene endpoint, with conditional intervals crossing zero. Human observed ATAC trailed both matched permutations on donor-macro R². [Test model table](../../../results/phase14/qualified_mouse/table_A_test_models.csv) · [ATAC contrasts by dataset](../../../results/phase14/qualified_mouse/table_B_atac_increments.csv)

## Authorization, freeze, and reads

The mouse-only authorization accepted the disclosed Phase 2B RNA read and technical support inspection. The prior audit found historical held-out processing without demonstrated modeling contamination. The original zero-prior-read condition was violated. The mouse results are a qualified within-cohort cell holdout. The original analysis plan remained sealed and the mouse-only run used exclusively frozen model and checkpoint choices. [Provenance audit](mouse_holdout_provenance.md) · [Addendum](../../../configs/phase14_mouse_holdout_addendum.json) · [Parent plan](../../../data/interim/phase14/plan.json)

| Seal | SHA-256 |
| --- | --- |
| Original Phase 14 plan | `37657027caec99bfc2696d9a95fc6ef94b776164b749cdd7ec98c8b9ed6cbb29` |
| Mouse provenance addendum | `9928ce65538da436bffb15183061e89168b7a6363ad8bbc89d14c8df479e7754` |
| Qualified mouse preflight | `9a12624d4331caff567684a29d112531a522934643e438ffbfe79d3c0db907d5` |
| Mouse execution completion | `cb213af825ed6a37052c7661a28573d8e8f7915a78c07b384130e748aae63d7c` |
| Mouse evidence | `d0a6febb82028a7ad77ae9110acbd82f621843b10f7331ed61df06cd98386cf9` |

Preflight verified the 202 frozen artifact hashes, the exact partitions of 3,083 training, 660 validation, and 662 test cells, target exclusion and preprocessing membership, the two frozen panels and controls, and the original human evidence seal. Both mouse model sets replayed on the validation cells without refitting. At 00:05:47 ET the preflight was sealed. At 00:05:58 ET a single mouse-only execution acquired the RNA and ATAC test rows once each for both endpoints and sealed the predictions. There were no execution failures or retries. The two test-read entries are in the qualified mouse ledger. The Phase 2B and original human journals retain their original contents. [Preflight record](../../../data/interim/phase14/qualified_mouse/freeze.json) · [New mouse ledger](../../../data/interim/phase14/qualified_mouse/test_access.jsonl) · [Historical mouse ledger](../../../data/interim/mouse_skin/phase2b/test_completion.json) · [Execution seal](../../../data/interim/phase14/qualified_mouse/test_completed.json)

## Primary mouse endpoint

The original targets were Hoxc13, Krt35, Lef1, Dlx3, Dsp, Pawr, Trps1, Ammecr1, Slc7a8, and Kcnh1. All five frozen ridge variants had ten defined, nonnegative R² values. Explicit depth covariates stayed fixed in each permutation while ATAC components were permuted within training-defined RNA states. [Per-gene R² and MSE](../../../results/phase14/qualified_mouse/mouse_primary/per_gene.csv)

| Model | Mean gene-wise R² | Median gene-wise R² | Mean MSE |
| --- | ---: | ---: | ---: |
| M-R0, RNA | 0.233817 | 0.225895 | 0.931960 |
| M-RD, RNA + depth | 0.234386 | 0.228023 | 0.931843 |
| M-RDA, RNA + depth + observed ATAC | 0.235024 | 0.227484 | 0.930436 |
| M-RDA-P503, matched permutation | 0.234479 | 0.227009 | 0.932007 |
| M-RDA-P521, matched permutation | 0.234561 | 0.228023 | 0.931571 |

| Paired contrast | Mean ΔR² | Median ΔR² | Conditional 95% bootstrap interval for mean ΔR² |
| --- | ---: | ---: | --- |
| RNA + depth versus RNA | +0.000569 | +0.001272 | [−0.002253, +0.003365] |
| Observed ATAC versus RNA + depth | +0.000638 | +0.000132 | [−0.000051, +0.001354] |
| Permutation 503 versus RNA + depth | +0.000093 | 0.000000 | [−0.000352, +0.000551] |
| Permutation 521 versus RNA + depth | +0.000175 | 0.000000 | [−0.000292, +0.000597] |
| Observed ATAC versus permutation 503 | +0.000544 | +0.000087 | [−0.000263, +0.001367] |
| Observed ATAC versus permutation 521 | +0.000463 | +0.000132 | [−0.000399, +0.001337] |

Observed ATAC improved six genes above numerical zero, lowered three, and was effectively neutral for Ammecr1. Lef1 gained +0.006534 and accounted for the aggregate net gain. The largest losses were Dsp (−0.001079) and Trps1 (−0.000821). No gene gained at least +0.01 R² from observed ATAC after depth adjustment. Mean ΔMSE for observed ATAC versus RNA plus depth was −0.001407. The paired bootstrap used 2,000 cell resamples stratified by annotated population, conditional on the cohort and fixed fits. The ridge fits are deterministic. Seeds 503 and 521 vary the matched negative control and provide descriptive comparisons. [Gene-wise contrasts](../../../results/phase14/qualified_mouse/mouse_primary/contrasts.csv) · [Bootstrap results](../../../results/phase14/qualified_mouse/mouse_primary/bootstrap.csv)

## Secondary mouse endpoint

The 250-gene task used the frozen Phase 13 panel and excluded all 250 genes before RNA-context normalization and PCA. The ten variants covered RNA, RNA plus global ATAC, RNA plus depth, and the two global ATAC permutations under both shared and separate penalties. In this task, global ATAC and explicit depth are separate additions to RNA. All 250 genes had defined R² in every fit. Each variant had two negative R² values except RNA plus depth with separate penalties, which had one. [Frozen panel](../../../results/phase13/panel/frozen_panel.csv) · [Per-gene test R² and MSE](../../../results/phase14/qualified_mouse/mouse_panel/per_gene.csv)

| Added features | Penalties | Mean ΔR² vs RNA | Median ΔR² | 5th–95th percentile | Improved genes | ΔR² ≥ +0.01 |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Observed ATAC | Shared | +0.001154 | +0.000563 | [−0.003951, +0.008510] | 60.4% | 3.2% |
| Observed ATAC | Separate | +0.001232 | +0.000074 | [−0.002421, +0.008554] | 52.4% | 2.8% |
| Depth | Shared | +0.003921 | +0.002531 | [−0.005249, +0.015795] | 70.0% | 14.0% |
| Depth | Separate | +0.003885 | +0.002467 | [−0.005303, +0.016655] | 70.0% | 13.6% |

Both permutations had negative mean increments under each penalty strategy, ranging from −0.000438 to −0.000071. Observed ATAC exceeded the separate-penalty controls by +0.001355 and +0.001304. Under separate penalties, observed gene-wise effects ranged from −0.011168 for Fnbp1 to +0.025851 for Cenpf. Most changes were small, and depth produced the larger average gain and more genes exceeding +0.01. The complete panel shares test cells, so the gene distribution describes heterogeneity without treating genes as independent replicates. [Full effects and controls](../../../results/phase14/qualified_mouse/mouse_panel/effects.csv) · [Gene-wise contrasts](../../../results/phase14/qualified_mouse/mouse_panel/contrasts.csv) · [Detection, variance and coverage associations](../../../results/phase14/qualified_mouse/mouse_panel/effect_associations.csv)

## Human comparison and interpretation

The sealed human RNA-plus-depth MLP scored 0.21623 donor-macro R². Adding observed ATAC raised it to 0.22174, a gain of +0.00550. The matched permutations gained +0.00745 and +0.00771. The RNA-plus-depth ridge scored 0.25933. Human donor 9 benefited from observed ATAC and donor 10 declined on the primary metric. Donor, site, and batch remain confounded in that two-donor holdout. [Sealed human findings](findings.md) · [Human donor figure](../../../results/phase14/figures/C_human_donor_effects.pdf)

Both systems showed a positive mean observed increment over their respective RNA-plus-depth baselines. The control ordering differed. Mouse observed ATAC modestly exceeded the two matched controls at the point estimate, with conditional intervals spanning zero. Human observed ATAC trailed both controls. The broader mouse panel shows small, heterogeneous associations and favors sequencing depth. Together these results do not provide robust evidence for independent regulatory predictive information across biological systems. The mouse split does not establish biological replication across animals or donors, and the two human donors provide limited evidence on population generalization. No causal claim is supported.

Phase 9 remains exploratory validation against RNA-derived targets. Velocity and joint-trajectory feasibility gates did not support independent dynamic-prediction experiments. The measured-expression endpoints concern current transcriptional state. [Secondary evidence table](../../../results/phase14/secondary_evidence.csv) · [Phase 9 exploratory evidence](../../../results/phase14/phase9_inferred_summary.csv)

## Verification and artifacts

The independent Phase 14 validator ran in a mouse-only namespace and recomputed cell alignment, gene-wise metrics and 21 matched contrasts. The seed-specific permutation identities were verified. A separate recomputation reproduced all seven bootstrap intervals from sealed predictions. The original human seal and tables were verified, with prediction archives kept unopened, and the historic Phase 1–13 and Phase 5C snapshot matched. Ruff and both dependency checks passed. The base pytest run had 93 passes and 13 Phase 5A skips. The isolated Phase 5A and access-gate run passed all 15 tests. The three new vector PDFs were rendered and visually checked. [Audit](../../../results/phase14/qualified_mouse/independent_validation.json) · [Evidence seal](../../../results/phase14/qualified_mouse/evidence_seal.json)

```sh
.venv/bin/python -u -m cisreg.phase14_mouse preflight
.venv/bin/python -u -m cisreg.phase14_mouse evaluate-test
.venv/bin/python -u -m cisreg.phase14_mouse validate
MPLBACKEND=Agg .venv/bin/python -u -m cisreg.phase14_mouse report
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/python -m pip check
.venv-phase5a/bin/python -m pip check
PYTHONPATH=src:data/interim/phase11/python-tools .venv-phase5a/bin/python -m pytest -q -p no:cacheprovider tests/test_phase5a.py tests/test_phase11_access_gate.py
```

The two sealed prediction archives contain 15 model variants and 2,550 gene-specific prediction columns across the two tasks. The preflight and execution commands above record the completed run. The experimental workstreams are complete, including the previously documented negative and feasibility-gated studies. The assembled evidence is ready for the final research report. [Mouse measured-expression figure](../../../results/phase14/qualified_mouse/figures/A_mouse_measured_expression.pdf) · [Expanded-panel distribution](../../../results/phase14/qualified_mouse/figures/B_mouse_panel_distribution.pdf) · [Mouse and human increments](../../../results/phase14/qualified_mouse/figures/C_mouse_human_atac_increments.pdf)
