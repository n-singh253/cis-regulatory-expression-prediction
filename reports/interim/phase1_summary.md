# Phase 1: Dataset Validation, Quality Control, and Exploratory Analysis


## Execution status


This report is generated from executed analysis records. Completed datasets: mouse_skin, bone_marrow.

All raw files were validated in chunks, moved without content changes, and SHA-256 checked after execution. No datasets were downloaded. No trajectories, prediction targets, models, or regulatory associations were fitted.


## Dataset overview


| dataset | role | original_file | size_bytes | final_path | opened | fully_validated |
| --- | --- | --- | --- | --- | --- | --- |
| mouse_skin | rna | shareseq_mouse_skin_rna.h5ad | 46,572,270 | data/raw/mouse_skin/shareseq_mouse_skin_rna.h5ad | True | True |
| mouse_skin | atac | shareseq_mouse_skin_atac.h5ad | 246,037,458 | data/raw/mouse_skin/shareseq_mouse_skin_atac.h5ad | True | True |
| bone_marrow | multiome | GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad | 3,116,868,580 | data/raw/bone_marrow/GSE194122_openproblems_neurips2021_multiome_BMMC_processed.h5ad | True | True |



| dataset | modality | original_cells | retained_cells | features | matched_cells | sparsity | annotated_cell_types | n_donors | n_sites | embedding_source | median_retained_feature_counts | median_detected_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mouse_skin | rna | 31,220 | 31,220 | 23,296 | 31,220 | 0.9743 | 22 | N/A | N/A | new | 877 | 485 |
| mouse_skin | atac | 31,220 | 31,220 | 340,341 | 31,220 | 0.9896 | 22 | N/A | N/A | new | 3096 | 3,012 |
| bone_marrow | rna | 69,249 | 69,249 | 13,431 | 69,249 | 0.9172 | 22 | 10 | 4 | inherited | 1,554 | 1,015 |
| bone_marrow | atac | 69,249 | 69,249 | 116,490 | 69,249 | 0.9692 | 22 | 10 | 4 | inherited | 6,887 | 3,325 |


Sources: mouse SHARE-seq [GSE140203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140203); human Multiome [GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122). They are analyzed separately. Counts here refer to measured/retained features, not unfiltered sequencing libraries.


## Preprocessing and quality control


No additional biological QC filters were applied. Every input cell and feature was retained. Zero-library cells, if present, are explicitly flagged and excluded only from new embedding fitting. Count-like values do not establish raw-data provenance: these are already curated files, and their earlier gene/peak selection and cell filtering are incompletely documented. No raw counts were reconstructed.


### Mouse skin

Exact one-to-one pairing verified for **31,220 cells**, including identical cell types, stage and existing split labels. Matrices are nonnegative integer-valued count-like CSR data in float32 storage. No raw layer, normalization metadata, HVG flags, or embeddings were present.

New RNA processing uses per-cell normalization to 10,000 counts, one log1p transform, up to 2,000 Seurat HVGs, and up to 50 centered ARPACK PCA components without gene scaling. Every gene remains available, with counts in a layer. ATAC uses TF=count/row sum and IDF=log1p(n_cells/(1+detection_count)), followed by 50-component randomized SVD with seven iterations. All LSI components were retained and their depth correlations reported. UMAP uses seed 42, 15 neighbors, min_dist 0.3; RNA uses Euclidean distance and ATAC uses cosine distance.

Existing ATAC totals match the current retained-feature matrix for **0 / 31,220** cells. The median inherited-minus-current difference is **59.0**. Existing annotations were preserved; fresh QC uses phase1-prefixed fields. A different earlier peak universe is possible but unverified. Mouse mitochondrial percentages use the supplied boolean gene annotation.

Existing splits were retained without adoption as final evaluation partitions: {'train': 21845, 'test': 6263, 'val': 3112}.


![Mouse RNA QC](../../results/figures/qc/mouse_skin_rna.png)
![Mouse ATAC QC](../../results/figures/qc/mouse_skin_atac.png)
![Mouse RNA UMAP](../../results/figures/embeddings/mouse_skin_rna_umap.png)
![Mouse ATAC UMAP](../../results/figures/embeddings/mouse_skin_atac_umap.png)


### Candidate hair-follicle populations


| Population | Cells |
| --- | --- |
| TAC-1 | 3,270 |
| TAC-2 | 968 |
| Hair Shaft-cuticle.cortex | 1,135 |
| IRS | 643 |
| Medulla | 908 |


The strongest starting candidate is TAC-1/TAC-2 with hair-shaft cells; IRS and medulla provide candidate alternative branches. This is a literature-supported hypothesis from the [original SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/), not a trajectory fitted here. TAC-1 and TAC-2 are not assumed to form a simple ordered chain. Validate roots, branch-specific markers, replicate structure and lineage membership before Phase 2. The single late-anagen stage is not a time series. UMAP distances do not establish differentiation order.


![RNA candidates](../../results/figures/embeddings/mouse_skin_rna_candidates.png)
![ATAC candidates](../../results/figures/embeddings/mouse_skin_atac_candidates.png)


### Human bone marrow

**10 donors, 4 sites, 22 annotated cell types.** DonorNumber and DonorID map one-to-one. Donors spanning sites: {'donor1': 3, 'donor3': 2}. Donor and site are therefore not interchangeable. Missingness is explicitly tabulated for each donor/site/batch/cell-type field.

Full streaming comparison verifies RNA X as counts/GEX_size_factors (not log1p), and ATAC X as binary accessibility of the count-layer matrix. RNA processed X uses log1p of this verified normalized expression; the count layer is preserved. ATAC processed X preserves peak counts. Feature masks come from GEX/ATAC metadata, not column positions or name guessing. Mitochondrial QC uses MT- symbols among retained genes; it is not an estimate over unmeasured genes.

RNA PCA/UMAP and full ATAC LSI/UMAP were inherited, validated and exported, not recomputed. Their original fitting provenance is incomplete. Existing gene-activity and pseudotime fields were neither used to create features nor analyzed for ordering. The original file preserves those fields unchanged.

Inherited embedding validation:

| Embedding | Components | Invalid rows | Nonfinite values | Reused |
| --- | --- | --- | --- | --- |
| rna/X_pca | 50 | 0 | 0 | True |
| rna/X_umap | 2 | 0 | 0 | True |
| atac/X_lsi | 50 | 0 | 0 | True |
| atac/X_lsi_red | 39 | 36,147 | 44,170 | False |
| atac/X_umap | 2 | 0 | 0 | True |

The optional reduced ATAC LSI was omitted; affected cell IDs are recorded under data/interim/bone_marrow. Missing coordinates are not imputed.

Candidate erythroid, myeloid and B-cell groups are coverage screens, not inferred lineages. The candidate table ranks donor coverage using presence, minimum per-population cell count, and total cells; it sets no biological adequacy cutoff. No held-out donors or train/validation/test partitions were selected.


![Donor composition](../../results/figures/qc/bone_marrow_donor_celltypes.png)
![Bone RNA UMAP](../../results/figures/embeddings/bone_marrow_rna_umap.png)
![Bone ATAC UMAP](../../results/figures/embeddings/bone_marrow_atac_umap.png)


## Methodological considerations


All new embeddings were fit on the full eligible exploratory mouse population. They must not be reused as held-out prediction features. Future splits must precede gene selection, scaling, PCA, IDF/LSI and any learned regulatory links. Reusable transformers support fit on training cells and transform on validation/test cells, requiring identical feature identities and order. Exploratory-fitted instances reject supervised transforms.

The future task is per-gene downstream expression-change prediction, comparing RNA-only against added genome-wide, promoter, and promoter/distal ATAC representations. Downstream targets inferred from RNA-derived pseudotime can be circular; include pseudotime/branch controls, target-gene exclusion sensitivity, train-fitted trajectory mapping and leakage-aware smoothing. These proxy targets do not observe future states of the same cells. Donor-held-out human evaluation is essential, with site confounding and lineage coverage reported separately.


## Reproduction and validation


```bash
source .venv/bin/activate
python -m cisreg.phase1 --dataset all
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

Use --dataset mouse_skin or --dataset bone_marrow for one dataset; --force recomputes derived analysis. Completed stages are reused only when input checksums, source code, resolved configuration, package versions and output artifact checksums agree. Raw checksums are checked again after execution. Saved outputs were reopened and checked for dimensions, identifiers, feature retention, exploratory provenance and finite coordinates. Tests and visual review are recorded separately in results/metrics/phase1_validation.json when performed.


## Next steps


Validate a candidate differentiation trajectory and biological root; establish leakage-resistant partitions; fit trajectories on training cells and map held-out cells; select initial differentiation-associated genes on training data; construct per-gene change targets; implement regression baselines. Do not finalize these steps from Phase 1 UMAP geometry alone.
