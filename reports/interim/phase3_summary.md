# Phase 3: RNA Baselines and Circularity Controls

Status: **COMPLETE**. All reported model results are held-out **validation** agreement with constructed labels. No Phase 3 test-content reads or final test metrics occurred.

## Experimental setup

The unchanged recovered TAC-1 to Hair Shaft-cuticle.cortex trajectory defines the ten-gene experiment at horizon 0.10. Regression uses exactly 3,000 supported training and 633 supported validation cells per gene for each task and every model. All 3,083 training cells contribute to final unsupervised RNA PCA, including 83 cells without supported regression labels. No cells or difficult genes were removed based on performance. No trajectory, target-gene list, frozen partitions or primary targets were regenerated.

Genes: Hoxc13, Krt35, Lef1, Dlx3, Dsp, Pawr, Trps1, Ammecr1, Slc7a8, Kcnh1.

Targets retain their full-library-normalized log-expression scale: future_expression=mu_g(t+0.10), and delta_expression=mu_g(t+0.10)-current_expression. Counts are normalized over all 23,296 measured genes to 10,000 and log1p once, before feature exclusion. Current expression was checked against Stage 2B values.

## Models and training-only selection

M0 predicts the training target mean. M1 is current-gene-expression ridge. Primary M2 adds 30 RNA PCs excluding all ten targets from HVG/PCA features. M3-linear uses pseudotime; M3-spline uses a cubic pseudotime spline. M4 adds current expression to that spline. Branch identity is constant and omitted as a redundant column. M5 reconstructs the known reference/fold identity and is excluded from learned rankings.

Five saved population-stratified reference folds are shared across genes and tasks. Each inner PCA excludes the fold's query expression, using the remaining training cells and the same 2,000-HVG/30-PC protocol. Unsupported training cells remain eligible for unsupervised PCA. Scalers and quantile spline knots fit only fold training rows. Final PCA reconstructs the saved numeric states; no whole-dataset exploratory embedding is used.

Ridge alpha grid: 0.01, 0.1, 1, 10, 100, 1000. Cubic spline knot counts: 3, 5, 7, 9; bias basis omitted; linear feature extrapolation. Selection minimizes pooled training-CV MSE separately for each gene/model/task, with numerical ties favoring fewer knots then larger alpha. Labels are not standardized. Scikit-learn Ridge uses deterministic SVD. All fitted models, configurations and preprocessing are hashed before validation access. M3 variants are both retained; no validation winner replaces a prespecified model.

CV is conditional on the frozen Stage 2B trajectory, gene selection and constructed labels. Refitting inner-fold predictors does not cross-fit those earlier decisions or remove cross-fold dependence already present in Stage 2B reference labels.

| gene_id | task | model | experiment | alpha | knots |
| --- | --- | --- | --- | --- | --- |
| Hoxc13 | delta_expression | M0 | primary | 0 | 0 |
| Hoxc13 | delta_expression | M1 | primary | 0.01 | 0 |
| Hoxc13 | delta_expression | M2 | primary | 0.01 | 0 |
| Hoxc13 | delta_expression | M3-linear | primary | 1,000 | 0 |
| Hoxc13 | delta_expression | M3-spline | primary | 1,000 | 3 |
| Hoxc13 | delta_expression | M4 | primary | 0.01 | 7 |
| Hoxc13 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Hoxc13 | future_expression | M0 | primary | 0 | 0 |
| Hoxc13 | future_expression | M1 | primary | 100 | 0 |
| Hoxc13 | future_expression | M2 | primary | 0.01 | 0 |
| Hoxc13 | future_expression | M3-linear | primary | 10 | 0 |
| Hoxc13 | future_expression | M3-spline | primary | 0.01 | 7 |
| Hoxc13 | future_expression | M4 | primary | 0.01 | 7 |
| Hoxc13 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Krt35 | delta_expression | M0 | primary | 0 | 0 |
| Krt35 | delta_expression | M1 | primary | 0.01 | 0 |
| Krt35 | delta_expression | M2 | primary | 0.01 | 0 |
| Krt35 | delta_expression | M3-linear | primary | 100 | 0 |
| Krt35 | delta_expression | M3-spline | primary | 10 | 3 |
| Krt35 | delta_expression | M4 | primary | 0.01 | 9 |
| Krt35 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Krt35 | future_expression | M0 | primary | 0 | 0 |
| Krt35 | future_expression | M1 | primary | 10 | 0 |
| Krt35 | future_expression | M2 | primary | 0.01 | 0 |
| Krt35 | future_expression | M3-linear | primary | 1 | 0 |
| Krt35 | future_expression | M3-spline | primary | 0.01 | 9 |
| Krt35 | future_expression | M4 | primary | 0.01 | 9 |
| Krt35 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Lef1 | delta_expression | M0 | primary | 0 | 0 |
| Lef1 | delta_expression | M1 | primary | 0.01 | 0 |
| Lef1 | delta_expression | M2 | primary | 0.01 | 0 |
| Lef1 | delta_expression | M3-linear | primary | 1,000 | 0 |
| Lef1 | delta_expression | M3-spline | primary | 10 | 9 |
| Lef1 | delta_expression | M4 | primary | 0.01 | 9 |
| Lef1 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Lef1 | future_expression | M0 | primary | 0 | 0 |
| Lef1 | future_expression | M1 | primary | 10 | 0 |
| Lef1 | future_expression | M2 | primary | 0.01 | 0 |
| Lef1 | future_expression | M3-linear | primary | 1 | 0 |
| Lef1 | future_expression | M3-spline | primary | 0.01 | 9 |
| Lef1 | future_expression | M4 | primary | 0.01 | 9 |
| Lef1 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Dlx3 | delta_expression | M0 | primary | 0 | 0 |
| Dlx3 | delta_expression | M1 | primary | 0.01 | 0 |
| Dlx3 | delta_expression | M2 | primary | 0.01 | 0 |
| Dlx3 | delta_expression | M3-linear | primary | 100 | 0 |
| Dlx3 | delta_expression | M3-spline | primary | 1,000 | 9 |
| Dlx3 | delta_expression | M4 | primary | 1 | 7 |
| Dlx3 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Dlx3 | future_expression | M0 | primary | 0 | 0 |
| Dlx3 | future_expression | M1 | primary | 1,000 | 0 |
| Dlx3 | future_expression | M2 | primary | 100 | 0 |
| Dlx3 | future_expression | M3-linear | primary | 100 | 0 |
| Dlx3 | future_expression | M3-spline | primary | 10 | 7 |
| Dlx3 | future_expression | M4 | primary | 10 | 7 |
| Dlx3 | future_expression | M2 | recovered_PCA | 100 | 0 |
| Dsp | delta_expression | M0 | primary | 0 | 0 |
| Dsp | delta_expression | M1 | primary | 0.01 | 0 |
| Dsp | delta_expression | M2 | primary | 0.01 | 0 |
| Dsp | delta_expression | M3-linear | primary | 100 | 0 |
| Dsp | delta_expression | M3-spline | primary | 1,000 | 3 |
| Dsp | delta_expression | M4 | primary | 0.1 | 7 |
| Dsp | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Dsp | future_expression | M0 | primary | 0 | 0 |
| Dsp | future_expression | M1 | primary | 10 | 0 |
| Dsp | future_expression | M2 | primary | 0.01 | 0 |
| Dsp | future_expression | M3-linear | primary | 1 | 0 |
| Dsp | future_expression | M3-spline | primary | 0.1 | 7 |
| Dsp | future_expression | M4 | primary | 0.1 | 7 |
| Dsp | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Pawr | delta_expression | M0 | primary | 0 | 0 |
| Pawr | delta_expression | M1 | primary | 0.01 | 0 |
| Pawr | delta_expression | M2 | primary | 0.01 | 0 |
| Pawr | delta_expression | M3-linear | primary | 1,000 | 0 |
| Pawr | delta_expression | M3-spline | primary | 1,000 | 7 |
| Pawr | delta_expression | M4 | primary | 0.01 | 9 |
| Pawr | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Pawr | future_expression | M0 | primary | 0 | 0 |
| Pawr | future_expression | M1 | primary | 10 | 0 |
| Pawr | future_expression | M2 | primary | 0.01 | 0 |
| Pawr | future_expression | M3-linear | primary | 1 | 0 |
| Pawr | future_expression | M3-spline | primary | 0.01 | 9 |
| Pawr | future_expression | M4 | primary | 0.01 | 9 |
| Pawr | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Trps1 | delta_expression | M0 | primary | 0 | 0 |
| Trps1 | delta_expression | M1 | primary | 0.01 | 0 |
| Trps1 | delta_expression | M2 | primary | 0.01 | 0 |
| Trps1 | delta_expression | M3-linear | primary | 100 | 0 |
| Trps1 | delta_expression | M3-spline | primary | 0.01 | 7 |
| Trps1 | delta_expression | M4 | primary | 0.01 | 7 |
| Trps1 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Trps1 | future_expression | M0 | primary | 0 | 0 |
| Trps1 | future_expression | M1 | primary | 1 | 0 |
| Trps1 | future_expression | M2 | primary | 0.01 | 0 |
| Trps1 | future_expression | M3-linear | primary | 0.01 | 0 |
| Trps1 | future_expression | M3-spline | primary | 0.01 | 7 |
| Trps1 | future_expression | M4 | primary | 0.01 | 7 |
| Trps1 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Ammecr1 | delta_expression | M0 | primary | 0 | 0 |
| Ammecr1 | delta_expression | M1 | primary | 0.01 | 0 |
| Ammecr1 | delta_expression | M2 | primary | 0.01 | 0 |
| Ammecr1 | delta_expression | M3-linear | primary | 1,000 | 0 |
| Ammecr1 | delta_expression | M3-spline | primary | 1,000 | 3 |
| Ammecr1 | delta_expression | M4 | primary | 1 | 9 |
| Ammecr1 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Ammecr1 | future_expression | M0 | primary | 0 | 0 |
| Ammecr1 | future_expression | M1 | primary | 1 | 0 |
| Ammecr1 | future_expression | M2 | primary | 0.01 | 0 |
| Ammecr1 | future_expression | M3-linear | primary | 0.01 | 0 |
| Ammecr1 | future_expression | M3-spline | primary | 1 | 9 |
| Ammecr1 | future_expression | M4 | primary | 1 | 9 |
| Ammecr1 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Slc7a8 | delta_expression | M0 | primary | 0 | 0 |
| Slc7a8 | delta_expression | M1 | primary | 0.01 | 0 |
| Slc7a8 | delta_expression | M2 | primary | 0.01 | 0 |
| Slc7a8 | delta_expression | M3-linear | primary | 1,000 | 0 |
| Slc7a8 | delta_expression | M3-spline | primary | 0.01 | 5 |
| Slc7a8 | delta_expression | M4 | primary | 0.01 | 9 |
| Slc7a8 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Slc7a8 | future_expression | M0 | primary | 0 | 0 |
| Slc7a8 | future_expression | M1 | primary | 100 | 0 |
| Slc7a8 | future_expression | M2 | primary | 0.01 | 0 |
| Slc7a8 | future_expression | M3-linear | primary | 1 | 0 |
| Slc7a8 | future_expression | M3-spline | primary | 0.01 | 9 |
| Slc7a8 | future_expression | M4 | primary | 0.01 | 9 |
| Slc7a8 | future_expression | M2 | recovered_PCA | 0.01 | 0 |
| Kcnh1 | delta_expression | M0 | primary | 0 | 0 |
| Kcnh1 | delta_expression | M1 | primary | 0.01 | 0 |
| Kcnh1 | delta_expression | M2 | primary | 0.01 | 0 |
| Kcnh1 | delta_expression | M3-linear | primary | 1,000 | 0 |
| Kcnh1 | delta_expression | M3-spline | primary | 1,000 | 7 |
| Kcnh1 | delta_expression | M4 | primary | 0.01 | 5 |
| Kcnh1 | delta_expression | M2 | recovered_PCA | 0.01 | 0 |
| Kcnh1 | future_expression | M0 | primary | 0 | 0 |
| Kcnh1 | future_expression | M1 | primary | 10 | 0 |
| Kcnh1 | future_expression | M2 | primary | 0.01 | 0 |
| Kcnh1 | future_expression | M3-linear | primary | 0.1 | 0 |
| Kcnh1 | future_expression | M3-spline | primary | 0.01 | 5 |
| Kcnh1 | future_expression | M4 | primary | 0.01 | 5 |
| Kcnh1 | future_expression | M2 | recovered_PCA | 0.01 | 0 |

## Executed validation results

R² uses the validation target mean in its denominator. A training-mean M0 prediction therefore need not score exactly zero. Negative R² is preserved. Undefined correlations for constant M0 predictions remain null with explicit reasons. Gene-wise metrics are aggregated with equal gene weight, separately by target and experiment; no pooled-gene R² is used.

| experiment | task | model | n_genes | n_defined_r2 | mean_r2 | median_r2 | mean_mse | mean_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_reference | delta_expression | M0 | 10 | 10 | -0.005321 | -0.004285 | 0.9699 | 0.7237 |
| full_reference | delta_expression | M1 | 10 | 10 | 0.8397 | 0.8801 | 0.1488 | 0.2463 |
| full_reference | delta_expression | M2 | 10 | 10 | 0.9522 | 0.9641 | 0.04442 | 0.1481 |
| full_reference | delta_expression | M3-linear | 10 | 10 | -0.00131 | -0.002564 | 0.9657 | 0.7224 |
| full_reference | delta_expression | M3-spline | 10 | 10 | 0.007523 | 0.00436 | 0.9544 | 0.7058 |
| full_reference | delta_expression | M4 | 10 | 10 | 0.9981 | 0.9987 | 0.001456 | 0.02225 |
| full_reference | future_expression | M0 | 10 | 10 | -0.009503 | -0.006171 | 0.1958 | 0.2827 |
| full_reference | future_expression | M1 | 10 | 10 | 0.1369 | 0.1316 | 0.1488 | 0.2463 |
| full_reference | future_expression | M2 | 10 | 10 | 0.6801 | 0.7411 | 0.04442 | 0.1481 |
| full_reference | future_expression | M3-linear | 10 | 10 | 0.8252 | 0.9329 | 0.009404 | 0.06533 |
| full_reference | future_expression | M3-spline | 10 | 10 | 0.9745 | 0.9914 | 0.001461 | 0.02225 |
| full_reference | future_expression | M4 | 10 | 10 | 0.9745 | 0.9914 | 0.00146 | 0.02227 |
| primary | delta_expression | M0 | 10 | 10 | -0.005333 | -0.00429 | 0.9699 | 0.7237 |
| primary | delta_expression | M1 | 10 | 10 | 0.8397 | 0.88 | 0.1488 | 0.2462 |
| primary | delta_expression | M2 | 10 | 10 | 0.9521 | 0.9641 | 0.04442 | 0.1481 |
| primary | delta_expression | M3-linear | 10 | 10 | -0.001285 | -0.002521 | 0.9657 | 0.7223 |
| primary | delta_expression | M3-spline | 10 | 10 | 0.007579 | 0.004232 | 0.9543 | 0.7057 |
| primary | delta_expression | M4 | 10 | 10 | 0.9981 | 0.9987 | 0.001462 | 0.02236 |
| primary | future_expression | M0 | 10 | 10 | -0.009423 | -0.006158 | 0.1958 | 0.2826 |
| primary | future_expression | M1 | 10 | 10 | 0.1369 | 0.1313 | 0.1488 | 0.2463 |
| primary | future_expression | M2 | 10 | 10 | 0.6797 | 0.7409 | 0.04442 | 0.1481 |
| primary | future_expression | M3-linear | 10 | 10 | 0.825 | 0.9332 | 0.009383 | 0.0653 |
| primary | future_expression | M3-spline | 10 | 10 | 0.9743 | 0.9917 | 0.001466 | 0.02235 |
| primary | future_expression | M4 | 10 | 10 | 0.9743 | 0.9916 | 0.001466 | 0.02237 |
| recovered_PCA | delta_expression | M2 | 10 | 10 | 0.9573 | 0.9679 | 0.03964 | 0.1406 |
| recovered_PCA | future_expression | M2 | 10 | 10 | 0.7018 | 0.767 | 0.03965 | 0.1406 |

For delta_expression, mean gene-wise R² is 0.839694 for M1, 0.952134 for M2 (mean gain 0.112440), 0.007579 for M3-spline and 0.998103 for M4. The lowest M2 gene is Krt35 (0.860785); the highest is Dlx3 (0.993392).
For future_expression, mean gene-wise R² is 0.136940 for M1, 0.679739 for M2 (mean gain 0.542798), 0.974292 for M3-spline and 0.974318 for M4. The lowest M2 gene is Dlx3 (0.133396); the highest is Ammecr1 (0.807289).

### delta expression

| gene_id | M0 | M1 | M2 | M3-linear | M3-spline | M4 |
| --- | --- | --- | --- | --- | --- | --- |
| Ammecr1 | -0.003234 | 0.7389 | 0.9393 | 0.0009567 | 0.0004643 | 0.9973 |
| Dlx3 | -7.532e-05 | 0.9921 | 0.9934 | 0.00164 | 0.00464 | 0.9991 |
| Dsp | -0.002742 | 0.9436 | 0.9831 | 0.003897 | 0.005109 | 0.9994 |
| Hoxc13 | -0.005944 | 0.9144 | 0.976 | -0.004495 | -0.004518 | 0.9938 |
| Kcnh1 | -0.0005097 | 0.7166 | 0.9121 | -0.00899 | -0.0005857 | 0.9986 |
| Krt35 | -0.001612 | 0.5295 | 0.8608 | 0.02005 | 0.003825 | 0.9967 |
| Lef1 | -0.005347 | 0.8457 | 0.9522 | -0.0005473 | 0.03065 | 0.9984 |
| Pawr | -0.01066 | 0.9602 | 0.9874 | -0.01041 | -0.002225 | 0.9993 |
| Slc7a8 | -0.009439 | 0.952 | 0.9817 | -0.00785 | 0.01782 | 0.9996 |
| Trps1 | -0.01377 | 0.804 | 0.9356 | -0.007099 | 0.02061 | 0.9987 |

### future expression

| gene_id | M0 | M1 | M2 | M3-linear | M3-spline | M4 |
| --- | --- | --- | --- | --- | --- | --- |
| Ammecr1 | -0.003245 | 0.1718 | 0.8073 | 0.985 | 0.9915 | 0.9915 |
| Dlx3 | -0.03296 | -0.03411 | 0.1334 | 0.0256 | 0.8774 | 0.8774 |
| Dsp | -0.01247 | 0.09082 | 0.7271 | 0.9296 | 0.9902 | 0.9902 |
| Hoxc13 | -0.005575 | 0.03778 | 0.7303 | 0.8891 | 0.9299 | 0.9302 |
| Kcnh1 | -0.002616 | 0.3669 | 0.8037 | 0.9832 | 0.9968 | 0.9968 |
| Krt35 | -0.0007394 | 0.2901 | 0.7899 | 0.9604 | 0.995 | 0.995 |
| Lef1 | -0.005941 | 0.2122 | 0.7557 | 0.9367 | 0.992 | 0.992 |
| Pawr | -0.01087 | -0.01242 | 0.6798 | 0.8547 | 0.983 | 0.983 |
| Slc7a8 | -0.006375 | 0.001917 | 0.6186 | 0.7402 | 0.9918 | 0.9918 |
| Trps1 | -0.01345 | 0.2445 | 0.7516 | 0.9459 | 0.9951 | 0.9951 |

Incremental RNA context beyond current expression:

| task | gene_id | r2_gain_vs_M1 | mse_reduction_vs_M1 |
| --- | --- | --- | --- |
| delta_expression | Hoxc13 | 0.06161 | 0.01773 |
| future_expression | Hoxc13 | 0.6925 | 0.01774 |
| delta_expression | Krt35 | 0.3313 | 0.1921 |
| future_expression | Krt35 | 0.4998 | 0.192 |
| delta_expression | Lef1 | 0.1064 | 0.1891 |
| future_expression | Lef1 | 0.5435 | 0.1892 |
| delta_expression | Dlx3 | 0.001308 | 0.000932 |
| future_expression | Dlx3 | 0.1675 | 0.0009134 |
| delta_expression | Dsp | 0.0395 | 0.06416 |
| future_expression | Dsp | 0.6363 | 0.06416 |
| delta_expression | Pawr | 0.02723 | 0.02953 |
| future_expression | Pawr | 0.6922 | 0.02953 |
| delta_expression | Trps1 | 0.1315 | 0.1886 |
| future_expression | Trps1 | 0.5071 | 0.1886 |
| delta_expression | Ammecr1 | 0.2003 | 0.2131 |
| future_expression | Ammecr1 | 0.6355 | 0.2131 |
| delta_expression | Slc7a8 | 0.02966 | 0.01121 |
| future_expression | Slc7a8 | 0.6167 | 0.01121 |
| delta_expression | Kcnh1 | 0.1955 | 0.1372 |
| future_expression | Kcnh1 | 0.4368 | 0.1373 |

Full per-gene R²/MSE/MAE/Pearson/Spearman, denominators, current-expression coefficients and paired improvements against primary M1/M2 are in the tables. Models were fitted separately for each gene and target; regularization and spline complexity may differ.

## Circularity and interpretation

For a known saved reference/fold, pseudotime and branch determine inferred future means. Current expression then determines change by subtraction. M4 approximates this mathematical construction with a spline and learned current-expression coefficient. High agreement is therefore compatible with target construction and cannot establish biological forecasting or independent ATAC information conditional on those RNA-derived variables.

| gene_id | task | model | current_expression_coefficient |
| --- | --- | --- | --- |
| Hoxc13 | delta_expression | M1 | -0.9496 |
| Hoxc13 | delta_expression | M2 | -1.001 |
| Hoxc13 | delta_expression | M4 | -1.004 |
| Hoxc13 | future_expression | M1 | 0.04877 |
| Hoxc13 | future_expression | M2 | -0.0005599 |
| Hoxc13 | future_expression | M4 | -0.003988 |
| Krt35 | delta_expression | M1 | -0.5898 |
| Krt35 | delta_expression | M2 | -0.8959 |
| Krt35 | delta_expression | M4 | -1.001 |
| Krt35 | future_expression | M1 | 0.4089 |
| Krt35 | future_expression | M2 | 0.1041 |
| Krt35 | future_expression | M4 | -0.000622 |
| Lef1 | delta_expression | M1 | -0.8273 |
| Lef1 | delta_expression | M2 | -0.9542 |
| Lef1 | delta_expression | M4 | -1.001 |
| Lef1 | future_expression | M1 | 0.1721 |
| Lef1 | future_expression | M2 | 0.04576 |
| Lef1 | future_expression | M4 | -0.0008907 |
| Dlx3 | delta_expression | M1 | -1.001 |
| Dlx3 | delta_expression | M2 | -0.999 |
| Dlx3 | delta_expression | M4 | -0.9991 |
| Dlx3 | future_expression | M1 | -0.0009109 |
| Dlx3 | future_expression | M2 | 0.0009103 |
| Dlx3 | future_expression | M4 | 0.0005844 |
| Dsp | delta_expression | M1 | -0.9268 |
| Dsp | delta_expression | M2 | -0.9898 |
| Dsp | delta_expression | M4 | -0.9996 |
| Dsp | future_expression | M1 | 0.07298 |
| Dsp | future_expression | M2 | 0.01023 |
| Dsp | future_expression | M4 | 0.000352 |
| Pawr | delta_expression | M1 | -0.9589 |
| Pawr | delta_expression | M2 | -0.9964 |
| Pawr | delta_expression | M4 | -1.001 |
| Pawr | future_expression | M1 | 0.04099 |
| Pawr | future_expression | M2 | 0.003622 |
| Pawr | future_expression | M4 | -0.001144 |
| Trps1 | delta_expression | M1 | -0.797 |
| Trps1 | delta_expression | M2 | -0.9506 |
| Trps1 | delta_expression | M4 | -0.9997 |
| Trps1 | future_expression | M1 | 0.203 |
| Trps1 | future_expression | M2 | 0.0494 |
| Trps1 | future_expression | M4 | 0.0002596 |
| Ammecr1 | delta_expression | M1 | -0.7725 |
| Ammecr1 | delta_expression | M2 | -0.9617 |
| Ammecr1 | delta_expression | M4 | -1.001 |
| Ammecr1 | future_expression | M1 | 0.2275 |
| Ammecr1 | future_expression | M2 | 0.03828 |
| Ammecr1 | future_expression | M4 | -0.001478 |
| Slc7a8 | delta_expression | M1 | -0.976 |
| Slc7a8 | delta_expression | M2 | -0.9952 |
| Slc7a8 | delta_expression | M4 | -0.9987 |
| Slc7a8 | future_expression | M1 | 0.02322 |
| Slc7a8 | future_expression | M2 | 0.004842 |
| Slc7a8 | future_expression | M4 | 0.001312 |
| Kcnh1 | delta_expression | M1 | -0.728 |
| Kcnh1 | delta_expression | M2 | -0.9479 |
| Kcnh1 | delta_expression | M4 | -1.001 |
| Kcnh1 | future_expression | M1 | 0.2711 |
| Kcnh1 | future_expression | M2 | 0.05212 |
| Kcnh1 | future_expression | M4 | -0.001084 |

The executed comparison shows a strong arithmetic contribution: current-expression-only regression agrees much more closely with change than with future-expression labels. Pseudotime splines show the opposite pattern. Combining pseudotime and current expression in M4 nearly reconstructs change labels, as expected from their definition. These are properties of the constructed task, not evidence for forecasted observed futures.
Dlx3 illustrates the distinction: its high change-target agreement coexists with much weaker RNA-context future-expression agreement. Its modest, uneven reference trend was already flagged in Stage 2B. Differences in R² between the two tasks also reflect different target variances; M2's mean squared errors are similar across the two tasks.

In the change task, M1 can benefit directly from the negative-current-expression term; compare its coefficient and performance with the future task rather than interpreting that advantage as recovered dynamic regulation. M3-spline measures pseudotime-only agreement; M2-minus-M1 quantifies added RNA context. Poor M2 performance is not evidence that ATAC contains the missing information.

M5 maximum absolute reconstruction errors (construction identity, not generalization):

| partition | gene_id | future_max_absolute_error | change_max_absolute_error |
| --- | --- | --- | --- |
| train | Ammecr1 | 0 | 0 |
| train | Dlx3 | 0 | 0 |
| train | Dsp | 0 | 0 |
| train | Hoxc13 | 0 | 0 |
| train | Kcnh1 | 0 | 0 |
| train | Krt35 | 0 | 0 |
| train | Lef1 | 0 | 0 |
| train | Pawr | 0 | 0 |
| train | Slc7a8 | 0 | 0 |
| train | Trps1 | 0 | 0 |
| validation | Ammecr1 | 0 | 0 |
| validation | Dlx3 | 0 | 0 |
| validation | Dsp | 0 | 0 |
| validation | Hoxc13 | 0 | 0 |
| validation | Kcnh1 | 0 | 0 |
| validation | Krt35 | 0 | 0 |
| validation | Lef1 | 0 | 0 |
| validation | Pawr | 0 | 0 |
| validation | Slc7a8 | 0 | 0 |
| validation | Trps1 | 0 | 0 |

## Reference and PCA sensitivities

The primary model uses Stage 2B out-of-fold training reference labels; validation labels use its frozen full-training reference. The full-reference sensitivity substitutes full-training-reference labels on exactly the same 3,000 training cells, preserving features and primary hyperparameters. Validation labels remain unchanged. These sensitivity labels are separate derived artifacts and do not overwrite primary targets.

| gene_id | n_training | mean_absolute_difference | root_mean_squared_difference | max_absolute_difference |
| --- | --- | --- | --- | --- |
| Hoxc13 | 3,000 | 0.01966 | 0.03174 | 0.1665 |
| Krt35 | 3,000 | 0.02376 | 0.03777 | 0.2352 |
| Lef1 | 3,000 | 0.03444 | 0.04344 | 0.1712 |
| Dlx3 | 3,000 | 0.02143 | 0.03003 | 0.1169 |
| Dsp | 3,000 | 0.02673 | 0.03499 | 0.1172 |
| Pawr | 3,000 | 0.0264 | 0.03625 | 0.1193 |
| Trps1 | 3,000 | 0.02731 | 0.037 | 0.1617 |
| Ammecr1 | 3,000 | 0.02791 | 0.04032 | 0.1893 |
| Slc7a8 | 3,000 | 0.02383 | 0.03448 | 0.2109 |
| Kcnh1 | 3,000 | 0.02867 | 0.04377 | 0.2313 |

The recovered-PCA sensitivity uses its original saved 30-PC state, with equivalent inner-fold refitting and separate alpha selection. Target contributions:

| context | gene_id | contributes_to_PCA |
| --- | --- | --- |
| excluded | Hoxc13 | False |
| excluded | Krt35 | False |
| excluded | Lef1 | False |
| excluded | Dlx3 | False |
| excluded | Dsp | False |
| excluded | Pawr | False |
| excluded | Trps1 | False |
| excluded | Ammecr1 | False |
| excluded | Slc7a8 | False |
| excluded | Kcnh1 | False |
| recovered | Hoxc13 | False |
| recovered | Krt35 | True |
| recovered | Lef1 | True |
| recovered | Dlx3 | False |
| recovered | Dsp | False |
| recovered | Pawr | False |
| recovered | Trps1 | True |
| recovered | Ammecr1 | True |
| recovered | Slc7a8 | True |
| recovered | Kcnh1 | True |

The aggregate sensitivity results above separate label-reference mismatch and direct target-gene inclusion in RNA context. Differences are descriptive validation results; they do not revise the frozen primary experiment.

| experiment | task | model | mean_r2_change | mean_mse_change |
| --- | --- | --- | --- | --- |
| full_reference | delta_expression | M0 | 1.258e-05 | -3.892e-06 |
| full_reference | delta_expression | M1 | 2.372e-05 | -1.685e-05 |
| full_reference | delta_expression | M2 | 1.971e-05 | -6.956e-07 |
| full_reference | delta_expression | M3-linear | -2.582e-05 | 4.957e-05 |
| full_reference | delta_expression | M3-spline | -5.631e-05 | 5.758e-05 |
| full_reference | delta_expression | M4 | 5.479e-06 | -5.806e-06 |
| full_reference | future_expression | M0 | -7.944e-05 | -6.815e-06 |
| full_reference | future_expression | M1 | -5.398e-05 | -1.722e-05 |
| full_reference | future_expression | M2 | 0.0003425 | -7.032e-07 |
| full_reference | future_expression | M3-linear | 0.0001507 | 2.191e-05 |
| full_reference | future_expression | M3-spline | 0.000186 | -5.434e-06 |
| full_reference | future_expression | M4 | 0.0001839 | -5.483e-06 |
| recovered_PCA | delta_expression | M2 | 0.005211 | -0.004778 |
| recovered_PCA | future_expression | M2 | 0.02201 | -0.004778 |

Full-reference label fitting changes the aggregate results only slightly here; it does not explain the main RNA-versus-pseudotime differences. Retaining target genes in the recovered PCA improves M2 modestly, so direct target inclusion is reported as a representation sensitivity rather than a new primary result. Neither comparison isolates a causal source of model error.

## Test isolation, preservation and validation

Before implementation, planning inspected the saved test Parquet schema and support counts; no test outcome distributions or prediction metrics were examined. Phase 3 execution permits zero test-content reads. This exception is not described as an untouched test-file history.

During implementation/execution the allowlisted loader admits training and validation only. An additional audit guard rejects opens of actual test payloads; test metadata manifests may be read for preservation. Test payload sizes, inode/device, modification and change times were unchanged; their recorded historical hashes were carried forward without reading payload bytes. Prior raw/Phase 1/failed Phase 2/recovery/Stage 2B content checksums and recorded historical code hashes were verified. Old phase runners/validators were not rerun because they reopen test targets or compare the expanded code inventory.

Fitted final baseline instances: 260 (120 primary, 120 full-reference sensitivity, 20 recovered-PCA sensitivity), plus inner-CV fits. Independent validation: `passed`.

- `python -m ruff check .`: exit 0.
- `python -m ruff format --check .`: exit 0.
- `python -m pytest`: exit 0.
- `python -m pip check`: exit 0.

Synthetic tests cover adversarial held-out mutations, fitting/scaling/PCA isolation, metric definitions and negative R², identity alignment, support arithmetic, and denied test access. The independent validator reopens saved trusted models and reproduces predictions, CV selections, metrics, exact identities and preservation. Figure review and cache evidence are recorded separately. Artifacts are capped at 5 MiB each for version control.

## Figures

![01 per gene change r2](../../results/phase3/figures/01_per_gene_change_r2.png)

![02 aggregate r2](../../results/phase3/figures/02_aggregate_r2.png)

![03 per gene change mse](../../results/phase3/figures/03_per_gene_change_mse.png)

![04 target prediction scatter](../../results/phase3/figures/04_target_prediction_scatter.png)

![05 rna increment](../../results/phase3/figures/05_rna_increment.png)

![06 pseudotime rna](../../results/phase3/figures/06_pseudotime_rna.png)

![07 circularity controls](../../results/phase3/figures/07_circularity_controls.png)

![08 residual pseudotime](../../results/phase3/figures/08_residual_pseudotime.png)

![09 future expression](../../results/phase3/figures/09_future_expression.png)

## Limitations and final-project direction

These cross-sectional cells have inferred RNA pseudotime, annotation-conditioned lineage membership and deterministic reference-mean targets. Validation projection is approximate, gene/trajectory decisions use training RNA, and no verified biological replicate field supports replicate-held-out inference. Reference cross-fitting does not make the full pipeline independent. Validation performance is preliminary and no confirmatory test evaluation has occurred.

Promoter ATAC is **deferred** because no local validated TSS annotation/assembly mapping exists. Later work should verify assembly and ±2 kb promoters, evaluate distal associations and training-fitted global ATAC context under matched RNA baselines, then consider donor-held-out bone marrow using verified donors. Joint trajectory sensitivity or observed time/perturbation outcomes are needed to assess independent dynamic biology. These are future analyses, not results from this phase.

## Reproduction and artifacts

```bash
source .venv/bin/activate
python -m cisreg.phase3
python scripts/validate_phase3_outputs.py --checks
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

Valid fingerprinted reruns reuse completed Phase 3 outputs. `--rebuild` rebuilds Phase 3 only; earlier phases remain immutable. Numeric preprocessing state, trusted fitted pickle models, CV tables, predictions and manifests live under ignored `data/interim/mouse_skin/phase3/`. Small tables, metrics and PNG/PDF figures live under `results/phase3/`. No dataset/annotation download, MLP, ATAC model, Git commit or push occurs.
