# Stage 2B: Recovered TAC-1 to Hair-Shaft Inferred Targets

Status: **COMPLETE**. No prediction models were trained. Original raw, Phase 1, failed Phase 2A and recovery artifacts are checksum-protected and unchanged.

## Frozen trajectory and scope

The primary ordering is the saved `tac1_to_hair_shaft` recovery DPT, without refitting, branch-absorption filtering, or root replacement. It contains 3,083 training cells (2,289 TAC-1; 794 hair shaft). Its operational endpoint separation is 0.367001, median stability 0.921986 and minimum stability 0.726302. Separation is hair-shaft minus TAC-1 median normalized DPT; stability is Spearman agreement on common finite training cells across recovery roots and k=15/30/50. The original gates remain >=0.15, >=0.80 and >=0.60.

The unchanged primary root is `R1.05.R2.28.R3.77.P1.55__skin.late.anagen`. Saved numeric PCA reconstruction maximum absolute error: 2.86e-06. Primary k=30 Gaussian exact-neighbor graph, ten diffusion/DPT components, seed 42. The [SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/) motivates separate TAC and differentiation branches; this annotation-conditioned ordering is inferred, not lineage tracing.

| partition | cell_type | n_cells |
| --- | --- | --- |
| test | Hair Shaft-cuticle.cortex | 171 |
| test | TAC-1 | 491 |
| train | Hair Shaft-cuticle.cortex | 794 |
| train | TAC-1 | 2,289 |
| validation | Hair Shaft-cuticle.cortex | 170 |
| validation | TAC-1 | 490 |

TAC-2, IRS, medulla and all other cells are outside this experiment. Frozen partition membership is unchanged. No biological replicates are inferred from barcode plates.

## Training-only selection and normalization

Counts are read through backed sparse row access. Every cell is normalized using all 23,296 measured genes to 10,000 counts and log1p exactly once, before gene selection or PCA projection. Feature identities/order are checked. Dataset feature IDs and symbols coincide; no Ensembl mappings are invented.

Eligibility requires detection >=5%, >=50 expressing training cells, nonconstant expression (variance >1e-8), 20 equal-count-bin amplitude >=0.25 log units, absolute binned Spearman >=0.30, cross-fitted main-horizon support >=50%, and supported inferred-future variance >=0.0001. Mitochondrial/ribosomal prefixes are excluded. Rank by absolute binned association, ties by gene ID; prefer up to four qualifying prespecified literature-panel genes, then fill the top ten from a 50-gene shortlist. All selection uses training RNA only; no ATAC, held-out trends or model performance enters selection.

| gene_id | detection_rate | expression_variance | binned_trend_amplitude | pseudotime_association | training_coverage | literature_supported | selection_rationale |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Hoxc13 | 0.09504 | 0.3958 | 0.6672 | 0.9083 | 0.9731 | True | qualifying literature panel; training trend and support |
| Krt35 | 0.1537 | 0.9184 | 2.053 | 0.8797 | 0.9731 | True | qualifying literature panel; training trend and support |
| Lef1 | 0.5089 | 2.307 | 2.463 | 0.8752 | 0.9731 | True | qualifying literature panel; training trend and support |
| Dlx3 | 0.1638 | 0.6954 | 0.2937 | 0.5158 | 0.9731 | True | qualifying literature panel; training trend and support |
| Dsp | 0.7729 | 1.98 | 1.628 | 0.9774 | 0.9731 | False | ranked absolute training binned association; training trend and support |
| Pawr | 0.2261 | 0.9303 | 1.004 | 0.9759 | 0.9731 | False | ranked absolute training binned association; training trend and support |
| Trps1 | 0.3996 | 2.112 | 2.689 | 0.9684 | 0.9731 | False | ranked absolute training binned association; training trend and support |
| Ammecr1 | 0.3114 | 1.441 | 2.249 | 0.9639 | 0.9731 | False | ranked absolute training binned association; training trend and support |
| Slc7a8 | 0.1116 | 0.5024 | 0.6388 | 0.9639 | 0.9731 | False | ranked absolute training binned association; training trend and support |
| Kcnh1 | 0.2238 | 1.183 | 2.114 | 0.9519 | 0.9731 | False | ranked absolute training binned association; training trend and support |

Literature preference is contextual, not proof of exclusive hair-shaft specificity: Lef1/Hoxc13/Wnt3, Dlx3/Shh, Tchh and measured hair keratins are the prespecified panel. [Yang et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5510744/) supports heterogeneous TAC programs. Other ranked genes are statistical differentiation/cycling candidates without invented functional annotation. Sparse or weakly trending literature genes receive no exemption; complete measured-gene and candidate statistics are stored under the ignored data directory.
Dlx3 meets the fixed thresholds but has a modest, nonmonotonic signal and low future-curve variance compared with the strongest targets. Its retention reflects the prespecified panel preference; it is a weaker target and is not presented as a strong terminal marker. The method was not changed after inspecting its plot.

## Reference curves, cross-fitting and projection

The compact Epanechnikov kernel has fixed bandwidth 0.05. Query q=t+delta must lie inside reference coverage, with >=30 positive-weight references, effective sample size >=20, and >=5 references strictly on each side. Observed zero expression is valid; expressing-reference counts are recorded separately. Unsupported queries retain current expression and explicit reasons with null future/change labels. No extrapolation or terminal clamping occurs. Standard errors describe local weighted reference variability; they do not include trajectory or biological-fate uncertainty.

Five seed-42 population-stratified reference folds exclude the query's entire training fold. The full-training curve is separately fitted for validation/test. The trajectory and gene selection still use all training cells: this is cross-fitting reference observations, not the full pipeline.

Held-out cells use saved training PCA plus inverse-distance 15-neighbor training pseudotime projection. Reliability requires weighted pseudotime SD <=0.15 and mean distance <=training leave-one-out 99th percentile (9.44172). Validation reliable: 648/660. Unreliable cells remain in exports with null targets. RNA is explicitly used for projection and current expression; these are not ATAC-only labels.

## Main-horizon support and horizon sensitivity

| partition | gene_id | horizon | n_queries | n_valid | valid_fraction | median_reference_count | median_effective_reference_count | future_variance | delta_variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ammecr1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3392 | 1.08 |
| train | Dlx3 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.006305 | 0.7113 |
| train | Dsp | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.117 | 1.822 |
| train | Hoxc13 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.02561 | 0.3645 |
| train | Kcnh1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3259 | 0.8261 |
| train | Krt35 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.385 | 0.5329 |
| train | Lef1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3953 | 1.875 |
| train | Pawr | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.04508 | 0.8775 |
| train | Slc7a8 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.01697 | 0.4755 |
| train | Trps1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.4101 | 1.607 |
| validation | Ammecr1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3359 | 1.066 |
| validation | Dlx3 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.005461 | 0.7137 |
| validation | Dsp | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.101 | 1.627 |
| validation | Hoxc13 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.02566 | 0.2882 |
| validation | Kcnh1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3149 | 0.7029 |
| validation | Krt35 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3848 | 0.5808 |
| validation | Lef1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3485 | 1.779 |
| validation | Pawr | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.04272 | 1.086 |
| validation | Slc7a8 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.0182 | 0.3786 |
| validation | Trps1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3726 | 1.437 |

| partition | gene_id | horizon | n_queries | n_valid | valid_fraction | median_reference_count | median_effective_reference_count | future_variance | delta_variance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | Ammecr1 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.3658 | 1.07 |
| train | Ammecr1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3392 | 1.08 |
| train | Ammecr1 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.3023 | 1.077 |
| train | Dlx3 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.005638 | 0.7056 |
| train | Dlx3 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.006305 | 0.7113 |
| train | Dlx3 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.005992 | 0.7161 |
| train | Dsp | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.1582 | 1.8 |
| train | Dsp | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.117 | 1.822 |
| train | Dsp | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.08423 | 1.858 |
| train | Hoxc13 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.02627 | 0.3684 |
| train | Hoxc13 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.02561 | 0.3645 |
| train | Hoxc13 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.02419 | 0.3578 |
| train | Kcnh1 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.3489 | 0.822 |
| train | Kcnh1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3259 | 0.8261 |
| train | Kcnh1 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.2805 | 0.8188 |
| train | Krt35 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.3949 | 0.5319 |
| train | Krt35 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.385 | 0.5329 |
| train | Krt35 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.3509 | 0.5318 |
| train | Lef1 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.4778 | 1.825 |
| train | Lef1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.3953 | 1.875 |
| train | Lef1 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.328 | 1.889 |
| train | Pawr | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.05123 | 0.8756 |
| train | Pawr | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.04508 | 0.8775 |
| train | Pawr | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.03921 | 0.8778 |
| train | Slc7a8 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.01891 | 0.4765 |
| train | Slc7a8 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.01697 | 0.4755 |
| train | Slc7a8 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.01585 | 0.4709 |
| train | Trps1 | 0.05 | 3,083 | 3,041 | 0.9864 | 562 | 462 | 0.5063 | 1.559 |
| train | Trps1 | 0.1 | 3,083 | 3,000 | 0.9731 | 334.5 | 276.4 | 0.4101 | 1.607 |
| train | Trps1 | 0.15 | 3,083 | 2,948 | 0.9562 | 214 | 178.8 | 0.3037 | 1.628 |
| validation | Ammecr1 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.384 | 1.07 |
| validation | Ammecr1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3359 | 1.066 |
| validation | Ammecr1 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.3065 | 1.054 |
| validation | Dlx3 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.005506 | 0.6976 |
| validation | Dlx3 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.005461 | 0.7137 |
| validation | Dlx3 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.005308 | 0.735 |
| validation | Dsp | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.139 | 1.594 |
| validation | Dsp | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.101 | 1.627 |
| validation | Dsp | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.07004 | 1.656 |
| validation | Hoxc13 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.02596 | 0.2928 |
| validation | Hoxc13 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.02566 | 0.2882 |
| validation | Hoxc13 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.02333 | 0.2816 |
| validation | Kcnh1 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.3579 | 0.7006 |
| validation | Kcnh1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3149 | 0.7029 |
| validation | Kcnh1 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.2745 | 0.7073 |
| validation | Krt35 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.4093 | 0.6148 |
| validation | Krt35 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3848 | 0.5808 |
| validation | Krt35 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.3363 | 0.5592 |
| validation | Lef1 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.4651 | 1.736 |
| validation | Lef1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3485 | 1.779 |
| validation | Lef1 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.293 | 1.797 |
| validation | Pawr | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.05103 | 1.083 |
| validation | Pawr | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.04272 | 1.086 |
| validation | Pawr | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.04003 | 1.09 |
| validation | Slc7a8 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.02078 | 0.3915 |
| validation | Slc7a8 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.0182 | 0.3786 |
| validation | Slc7a8 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.01996 | 0.3871 |
| validation | Trps1 | 0.05 | 660 | 644 | 0.9758 | 669 | 544.6 | 0.5078 | 1.37 |
| validation | Trps1 | 0.1 | 660 | 633 | 0.9591 | 404 | 325.7 | 0.3726 | 1.437 |
| validation | Trps1 | 0.15 | 660 | 623 | 0.9439 | 256 | 208.7 | 0.279 | 1.464 |

Boundary and support reasons are in `support_reasons.csv`. Main horizon stays 0.10; 0.05/0.15 are sensitivity analyses. Support depends on pseudotime geometry, so it is common across genes; zero expression does not remove support. Reference-curve stability at identical training queries:

| gene_id | horizon | n_common_supported | support_disagreements | mean_absolute_difference | root_mean_square_difference | max_absolute_difference |
| --- | --- | --- | --- | --- | --- | --- |
| Ammecr1 | 0.05 | 3,041 | 7 | 0.02322 | 0.0355 | 0.1894 |
| Ammecr1 | 0.1 | 3,000 | 8 | 0.02791 | 0.04032 | 0.1893 |
| Ammecr1 | 0.15 | 2,948 | 17 | 0.03436 | 0.04918 | 0.1913 |
| Dlx3 | 0.05 | 3,041 | 7 | 0.01818 | 0.02653 | 0.1194 |
| Dlx3 | 0.1 | 3,000 | 8 | 0.02143 | 0.03003 | 0.1169 |
| Dlx3 | 0.15 | 2,948 | 17 | 0.02543 | 0.03362 | 0.1184 |
| Dsp | 0.05 | 3,041 | 7 | 0.02311 | 0.03101 | 0.1171 |
| Dsp | 0.1 | 3,000 | 8 | 0.02673 | 0.03499 | 0.1172 |
| Dsp | 0.15 | 2,948 | 17 | 0.03053 | 0.03901 | 0.1175 |
| Hoxc13 | 0.05 | 3,041 | 7 | 0.01684 | 0.02917 | 0.1665 |
| Hoxc13 | 0.1 | 3,000 | 8 | 0.01966 | 0.03174 | 0.1665 |
| Hoxc13 | 0.15 | 2,948 | 17 | 0.02407 | 0.03584 | 0.1636 |
| Kcnh1 | 0.05 | 3,041 | 7 | 0.02433 | 0.03987 | 0.2298 |
| Kcnh1 | 0.1 | 3,000 | 8 | 0.02867 | 0.04377 | 0.2313 |
| Kcnh1 | 0.15 | 2,948 | 17 | 0.0349 | 0.04967 | 0.2298 |
| Krt35 | 0.05 | 3,041 | 7 | 0.01874 | 0.03226 | 0.2281 |
| Krt35 | 0.1 | 3,000 | 8 | 0.02376 | 0.03777 | 0.2352 |
| Krt35 | 0.15 | 2,948 | 17 | 0.03165 | 0.0462 | 0.2315 |
| Lef1 | 0.05 | 3,041 | 7 | 0.03042 | 0.03958 | 0.1712 |
| Lef1 | 0.1 | 3,000 | 8 | 0.03444 | 0.04344 | 0.1712 |
| Lef1 | 0.15 | 2,948 | 17 | 0.04078 | 0.04989 | 0.1707 |
| Pawr | 0.05 | 3,041 | 7 | 0.01989 | 0.03014 | 0.1193 |
| Pawr | 0.1 | 3,000 | 8 | 0.0264 | 0.03625 | 0.1193 |
| Pawr | 0.15 | 2,948 | 17 | 0.03245 | 0.04197 | 0.1666 |
| Slc7a8 | 0.05 | 3,041 | 7 | 0.02001 | 0.03121 | 0.2229 |
| Slc7a8 | 0.1 | 3,000 | 8 | 0.02383 | 0.03448 | 0.2109 |
| Slc7a8 | 0.15 | 2,948 | 17 | 0.0265 | 0.03645 | 0.2414 |
| Trps1 | 0.05 | 3,041 | 7 | 0.02287 | 0.03224 | 0.1617 |
| Trps1 | 0.1 | 3,000 | 8 | 0.02731 | 0.037 | 0.1617 |
| Trps1 | 0.15 | 2,948 | 17 | 0.03405 | 0.04474 | 0.1617 |

## Excluding target genes from trajectory features

The diagnostic refits full-library-normalized RNA HVGs/PCA excluding all selected genes, on the same 3,083 training cells, k=30, ten diffusion/DPT components and the same population PCA-medoid root principle. This can produce a different root cell because geometry changes; it never replaces the frozen primary trajectory. Direction is reversed only if the diagnostic training hair-shaft median lies below TAC-1, not to maximize agreement.

Raw/aligned Spearman: 0.970371/0.970371; orientation reversed: False. Kendall tau-b: 0.860826 (pairwise concordance derived from tau: 0.9304; ties use tau-b). Diagnostic endpoint separation: 0.308706; root component fraction: 1.0000. Terminal-module binned rho: 0.8767 primary, 0.8917 excluded. Substantial-change flag (aligned |rho|<0.80): False. Diagnostic root: `R1.05.R2.28.R3.77.P1.55__skin.late.anagen`. Per-marker trends, population quantiles, support changes and inferred-label mean absolute changes are saved. This sensitivity analysis does not independently validate biological time or remove all shared RNA information.

| gene_id | horizon | common_supported | primary_supported | excluded_supported | future_mean_absolute_change |
| --- | --- | --- | --- | --- | --- |
| Ammecr1 | 0.05 | 3,036 | 3,041 | 3,042 | 0.1078 |
| Ammecr1 | 0.1 | 2,994 | 3,000 | 3,015 | 0.1254 |
| Ammecr1 | 0.15 | 2,942 | 2,948 | 2,969 | 0.1445 |
| Dlx3 | 0.05 | 3,036 | 3,041 | 3,042 | 0.04808 |
| Dlx3 | 0.1 | 2,994 | 3,000 | 3,015 | 0.05886 |
| Dlx3 | 0.15 | 2,942 | 2,948 | 2,969 | 0.06835 |
| Dsp | 0.05 | 3,036 | 3,041 | 3,042 | 0.07655 |
| Dsp | 0.1 | 2,994 | 3,000 | 3,015 | 0.0717 |
| Dsp | 0.15 | 2,942 | 2,948 | 2,969 | 0.07541 |
| Hoxc13 | 0.05 | 3,036 | 3,041 | 3,042 | 0.03936 |
| Hoxc13 | 0.1 | 2,994 | 3,000 | 3,015 | 0.04731 |
| Hoxc13 | 0.15 | 2,942 | 2,948 | 2,969 | 0.06236 |
| Kcnh1 | 0.05 | 3,036 | 3,041 | 3,042 | 0.1045 |
| Kcnh1 | 0.1 | 2,994 | 3,000 | 3,015 | 0.1087 |
| Kcnh1 | 0.15 | 2,942 | 2,948 | 2,969 | 0.1139 |
| Krt35 | 0.05 | 3,036 | 3,041 | 3,042 | 0.1052 |
| Krt35 | 0.1 | 2,994 | 3,000 | 3,015 | 0.118 |
| Krt35 | 0.15 | 2,942 | 2,948 | 2,969 | 0.1306 |
| Lef1 | 0.05 | 3,036 | 3,041 | 3,042 | 0.1532 |
| Lef1 | 0.1 | 2,994 | 3,000 | 3,015 | 0.1449 |
| Lef1 | 0.15 | 2,942 | 2,948 | 2,969 | 0.1409 |
| Pawr | 0.05 | 3,036 | 3,041 | 3,042 | 0.04942 |
| Pawr | 0.1 | 2,994 | 3,000 | 3,015 | 0.05624 |
| Pawr | 0.15 | 2,942 | 2,948 | 2,969 | 0.06474 |
| Slc7a8 | 0.05 | 3,036 | 3,041 | 3,042 | 0.0509 |
| Slc7a8 | 0.1 | 2,994 | 3,000 | 3,015 | 0.05487 |
| Slc7a8 | 0.15 | 2,942 | 2,948 | 2,969 | 0.06117 |
| Trps1 | 0.05 | 3,036 | 3,041 | 3,042 | 0.1478 |
| Trps1 | 0.1 | 2,994 | 3,000 | 3,015 | 0.1594 |
| Trps1 | 0.15 | 2,942 | 2,948 | 2,969 | 0.1794 |

## Circularity and Phase 3 boundaries

For known reference curve/fold and branch, future_expression=mu(t+delta); delta_expression=mu(t+delta)-current_expression. They are deterministically constructed labels. Exact reconstruction below is a construction identity, not learned predictive success. Narrow-bin residual variation reflects within-bin pseudotime and fold differences, not independent future measurement. Within-bin widths 0.01/0.02/0.05, total future/change variance, curve smoothness on a 0.005 grid and OOF/full discrepancies are quantified in JSON/CSV outputs.

| gene_id | current_change_rho | fold_curve_mean_sd | mean_abs_grid_increment | identity_future_max_error | identity_change_max_error |
| --- | --- | --- | --- | --- | --- |
| Ammecr1 | -0.7707 | 0.03685 | 0.01786 | 0 | 0 |
| Dlx3 | -0.6466 | 0.02578 | 0.009149 | 0 | 0 |
| Dsp | -0.9214 | 0.03082 | 0.0128 | 0 | 0 |
| Hoxc13 | -0.4787 | 0.03269 | 0.009698 | 0 | 0 |
| Kcnh1 | -0.6779 | 0.04324 | 0.01528 | 0 | 0 |
| Krt35 | -0.554 | 0.03942 | 0.01664 | 0 | 0 |
| Lef1 | -0.8696 | 0.04142 | 0.02158 | 0 | 0 |
| Pawr | -0.7276 | 0.03311 | 0.01024 | 0 | 0 |
| Slc7a8 | -0.5099 | 0.0367 | 0.008675 | 0 | 0 |
| Trps1 | -0.8312 | 0.03416 | 0.02119 | 0 | 0 |

| gene_id | width | partition | within_bin_variance | total_variance | within_total_ratio |
| --- | --- | --- | --- | --- | --- |
| Ammecr1 | 0.01 | train | 0.0017 | 0.3391 | 0.005015 |
| Ammecr1 | 0.01 | validation | 0.0001532 | 0.3354 | 0.0004568 |
| Ammecr1 | 0.02 | train | 0.002112 | 0.3391 | 0.006229 |
| Ammecr1 | 0.02 | validation | 0.0006469 | 0.3354 | 0.001929 |
| Ammecr1 | 0.05 | train | 0.005084 | 0.3391 | 0.01499 |
| Ammecr1 | 0.05 | validation | 0.003549 | 0.3354 | 0.01058 |
| Dlx3 | 0.01 | train | 0.0009203 | 0.006303 | 0.146 |
| Dlx3 | 0.01 | validation | 4.402e-05 | 0.005453 | 0.008073 |
| Dlx3 | 0.02 | train | 0.00104 | 0.006303 | 0.1649 |
| Dlx3 | 0.02 | validation | 0.0002059 | 0.005453 | 0.03776 |
| Dlx3 | 0.05 | train | 0.001905 | 0.006303 | 0.3023 |
| Dlx3 | 0.05 | validation | 0.001053 | 0.005453 | 0.1932 |
| Dsp | 0.01 | train | 0.001295 | 0.117 | 0.01107 |
| Dsp | 0.01 | validation | 8.942e-05 | 0.1008 | 0.0008867 |
| Dsp | 0.02 | train | 0.001571 | 0.117 | 0.01342 |
| Dsp | 0.02 | validation | 0.000374 | 0.1008 | 0.003709 |
| Dsp | 0.05 | train | 0.003094 | 0.117 | 0.02644 |
| Dsp | 0.05 | validation | 0.002116 | 0.1008 | 0.02098 |
| Hoxc13 | 0.01 | train | 0.0009924 | 0.0256 | 0.03877 |
| Hoxc13 | 0.01 | validation | 3.104e-05 | 0.02562 | 0.001212 |
| Hoxc13 | 0.02 | train | 0.001082 | 0.0256 | 0.04227 |
| Hoxc13 | 0.02 | validation | 0.0001216 | 0.02562 | 0.004748 |
| Hoxc13 | 0.05 | train | 0.001844 | 0.0256 | 0.07204 |
| Hoxc13 | 0.05 | validation | 0.0007205 | 0.02562 | 0.02812 |
| Kcnh1 | 0.01 | train | 0.00196 | 0.3258 | 0.006015 |
| Kcnh1 | 0.01 | validation | 0.0001224 | 0.3144 | 0.0003894 |
| Kcnh1 | 0.02 | train | 0.002358 | 0.3258 | 0.007237 |
| Kcnh1 | 0.02 | validation | 0.0004611 | 0.3144 | 0.001467 |
| Kcnh1 | 0.05 | train | 0.004565 | 0.3258 | 0.01401 |
| Kcnh1 | 0.05 | validation | 0.002831 | 0.3144 | 0.009005 |
| Krt35 | 0.01 | train | 0.001529 | 0.3849 | 0.003972 |
| Krt35 | 0.01 | validation | 0.0001028 | 0.3842 | 0.0002674 |
| Krt35 | 0.02 | train | 0.001965 | 0.3849 | 0.005106 |
| Krt35 | 0.02 | validation | 0.0004765 | 0.3842 | 0.00124 |
| Krt35 | 0.05 | train | 0.004631 | 0.3849 | 0.01203 |
| Krt35 | 0.05 | validation | 0.002994 | 0.3842 | 0.007791 |
| Lef1 | 0.01 | train | 0.002061 | 0.3952 | 0.005215 |
| Lef1 | 0.01 | validation | 0.0001821 | 0.348 | 0.0005234 |
| Lef1 | 0.02 | train | 0.002758 | 0.3952 | 0.00698 |
| Lef1 | 0.02 | validation | 0.0008134 | 0.348 | 0.002337 |
| Lef1 | 0.05 | train | 0.007436 | 0.3952 | 0.01882 |
| Lef1 | 0.05 | validation | 0.004419 | 0.348 | 0.0127 |
| Pawr | 0.01 | train | 0.001309 | 0.04507 | 0.02904 |
| Pawr | 0.01 | validation | 4.928e-05 | 0.04265 | 0.001155 |
| Pawr | 0.02 | train | 0.00148 | 0.04507 | 0.03285 |
| Pawr | 0.02 | validation | 0.0002144 | 0.04265 | 0.005026 |
| Pawr | 0.05 | train | 0.002275 | 0.04507 | 0.05047 |
| Pawr | 0.05 | validation | 0.001109 | 0.04265 | 0.02601 |
| Slc7a8 | 0.01 | train | 0.001146 | 0.01697 | 0.06756 |
| Slc7a8 | 0.01 | validation | 1.589e-05 | 0.01817 | 0.0008743 |
| Slc7a8 | 0.02 | train | 0.001241 | 0.01697 | 0.07315 |
| Slc7a8 | 0.02 | validation | 9.932e-05 | 0.01817 | 0.005465 |
| Slc7a8 | 0.05 | train | 0.001791 | 0.01697 | 0.1056 |
| Slc7a8 | 0.05 | validation | 0.0004098 | 0.01817 | 0.02255 |
| Trps1 | 0.01 | train | 0.001634 | 0.4099 | 0.003987 |
| Trps1 | 0.01 | validation | 0.0003085 | 0.372 | 0.0008294 |
| Trps1 | 0.02 | train | 0.002488 | 0.4099 | 0.00607 |
| Trps1 | 0.02 | validation | 0.001312 | 0.372 | 0.003527 |
| Trps1 | 0.05 | train | 0.008227 | 0.4099 | 0.02007 |
| Trps1 | 0.05 | validation | 0.007265 | 0.372 | 0.01953 |

Cross-fitting removes direct query-fold contribution to its reference curve, but not influence through trajectory fitting or gene selection. Deterministic RNA-derived labels cannot establish independent ATAC information conditional on exact RNA pseudotime, branch, curve/fold and current expression. Phase 3 must compare training-mean, pseudotime-only, current-expression-only, pseudotime+current-expression, and exact-construction baselines before RNA/ATAC comparisons using equal available information. For an independent biological prediction claim, use observed time/perturbation outcomes or another externally measured target. No model is trained here.

## Freeze, test isolation and validation

After independent development checks passed, a hash-based freeze manifest locked config, gene list, training IDs, transforms, reference folds/curves, projector, recovery state and software/code. One journaled test RNA read projected 662 cells; 652 met reliability rules. Targets were generated once and stored separately. Only technical integrity and support counts were inspected; test outcome distributions and prediction performance were not evaluated. Reruns verify and reuse test files.

| partition | gene_id | horizon | n_queries | n_valid | valid_fraction | median_reference_count | median_effective_reference_count |
| --- | --- | --- | --- | --- | --- | --- | --- |
| test | Ammecr1 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Ammecr1 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Ammecr1 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Dlx3 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Dlx3 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Dlx3 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Dsp | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Dsp | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Dsp | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Hoxc13 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Hoxc13 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Hoxc13 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Kcnh1 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Kcnh1 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Kcnh1 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Krt35 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Krt35 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Krt35 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Lef1 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Lef1 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Lef1 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Pawr | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Pawr | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Pawr | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Slc7a8 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Slc7a8 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Slc7a8 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |
| test | Trps1 | 0.05 | 662 | 648 | 0.9789 | 695.5 | 561 |
| test | Trps1 | 0.1 | 662 | 637 | 0.9622 | 413 | 333.1 |
| test | Trps1 | 0.15 | 662 | 628 | 0.9486 | 259 | 211.9 |

Independent validation status: `passed`. Checks: python -m ruff check . (exit 0), python -m ruff format --check . (exit 0), python -m pytest (exit 0), python -m pip check (exit 0)

The validator reopens Parquet/NPZ artifacts, verifies frozen partitions, query/reference disjointness, arithmetic, support, full-library normalization, training-only state, curve reconstruction, source preservation and lightweight artifact size. Synthetic adversarial tests perturb held-out RNA and check training fits, selection and references. Scientific limitations include annotation-conditioned lineage, approximate held-out DPT, no verified replicate grouping, cross-sectional inferred states, and training-conditioned gene selection.

## Figures

![01 recovered trajectory](../../results/phase2b/figures/01_recovered_trajectory.png)

![02 gene trends](../../results/phase2b/figures/02_gene_trends.png)

![03 reference curves](../../results/phase2b/figures/03_reference_curves.png)

![04 current future](../../results/phase2b/figures/04_current_future.png)

![05 change distributions](../../results/phase2b/figures/05_change_distributions.png)

![06 reference support](../../results/phase2b/figures/06_reference_support.png)

![07 exclusion sensitivity](../../results/phase2b/figures/07_exclusion_sensitivity.png)

![08 circularity](../../results/phase2b/figures/08_circularity.png)

![09 horizons](../../results/phase2b/figures/09_horizons.png)

## Reproduction and artifacts

```bash
source .venv/bin/activate
python -m cisreg.phase2b --stage all
python scripts/validate_phase2b_outputs.py --checks
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

`--stage develop` stops before freezing/test. `--stage all` validates development, freezes, generates test once, then validates outputs. `--stage finalize-test` requires a preexisting validated freeze. A partial test-generation journal blocks automatic retries. Frozen code changes require an explicitly separate protocol rather than automatic regeneration.

Large per-cell Parquet, fitted NPZ state, folds, access logs and provenance are ignored under `data/interim/mouse_skin/phase2b/`. Lightweight tables, metrics and PNG/PDF figures are under `results/phase2b/`. Each version-control-ready artifact is <=5 MiB.

Readiness: ready for initial baseline regression experiments under the circularity controls above; these labels are inferred reference means, not observed futures.
