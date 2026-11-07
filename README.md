# Predicting Downstream Gene Expression with Cis-Regulatory-Aware Multimodal Models

Research scaffold for the Columbia University **COMS W4762: Machine Learning for
Functional Genomics** final project.

## Biological question

Does chromatin accessibility provide additional predictive information about
inferred downstream gene expression changes beyond a cell's current RNA expression?
The primary analysis will compare **per-gene expression-change prediction** using
RNA-only, RNA plus genome-wide ATAC, and RNA plus gene-specific cis-regulatory
accessibility representations.

Phase 1 implements local data validation, exact RNA/ATAC pairing, sparse QC,
exploratory RNA PCA/UMAP and ATAC LSI/UMAP, donor/site summaries, and report
generation. Prediction models, trajectory inference, downstream targets, and
regulatory-link estimation remain reserved for later phases.

## Datasets

| Analysis | Paired modalities | Source |
| --- | --- | --- |
| Mouse skin | SHARE-seq RNA and ATAC | [GSE140203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140203) |
| Human bone marrow | 10x Multiome RNA and ATAC | [GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122) |

Mouse and human datasets will be analyzed separately. For GSE194122, select the
paired RNA/ATAC subset rather than treating all assay types in the accession as
Multiome data. Verify file provenance, paired cell identifiers, donor metadata,
genome builds, and gene annotations before analysis. No datasets are bundled or
downloaded by installation or tests.

## Planned analysis and models

1. Establish data partitions and a documented evaluation protocol before fitting
   learned preprocessing or prediction components.
2. Review dataset-specific RNA and ATAC quality metrics, then document justified QC
   criteria. Configuration values remain `null` until those choices are made.
3. Compare RNA-only features (including RNA PCA), RNA plus genome-wide ATAC
   features (such as TF-IDF/LSI), and RNA plus gene-linked cis-regulatory
   accessibility features. Regulatory links and genomic windows remain undecided.
4. Construct inferred downstream expression-change targets along a documented
   trajectory and branch definition. Define the prediction horizon and smoothing
   procedure before interpreting these targets.
5. Begin with simple controls and ridge regression; consider small scikit-learn
   MLPs after establishing baselines. Scanpy, AnnData, SciPy, and scikit-learn
   provide the initial toolset; deep-learning frameworks are not required.

## Evaluation and leakage controls

- **Partition first.** Establish train, validation, and test partitions before
  fitting learned preprocessing or prediction components. Use validation data for
  model selection and reserve the test set for final comparisons.
- **Fit on training data only.** Gene selection, feature transformations
  (including scaling, PCA, TF-IDF/LSI), imputation, and learned regulatory
  associations must use training data only. Apply fitted transformations to held-out
  data. Any external regulatory annotations must have recorded provenance and be
  fixed independently of evaluation outcomes.
- **Interpret the target carefully.** Downstream expression is inferred from
  pseudotime, not directly observed future states of the same cells. Predictive
  accuracy against this proxy does not establish temporal or causal effects.
- **Address pseudotime circularity.** RNA-derived pseudotime can encode the very
  expression patterns being predicted. Predefine train-fitted trajectory and
  held-out mapping procedures. Evaluate pseudotime-only and pseudotime-plus-branch
  controls, branch-stratified performance, and sensitivity to trajectory/root
  choices. Consider excluding target genes from trajectory construction as a
  sensitivity analysis. Prevent held-out expression from shaping training targets
  through shared graphs, neighborhoods, or smoothing.
- **Prioritize donor-held-out evaluation for human bone marrow.** Keep each donor
  entirely within one partition, including during hyperparameter selection; consider
  leave-one-donor-out evaluation when metadata and donor counts permit it. Confirm
  the donor field before splitting. Account for batch/site effects and report
  performance by donor. Mouse split units will be specified after metadata review;
  correlated cells must not be treated as independent replicates without justification.
- **Measure the incremental value of linked accessibility.** Compare all models
  on identical partitions, target genes, targets, and metrics with comparable tuning
  budgets. Report per-gene errors (for example MAE/MSE), correlations where defined,
  and paired changes relative to RNA-only baselines. Prespecify handling of constant
  targets and small groups. Summarize variation across genes, donors, and seeds;
  avoid hiding gene-level effects behind a single pooled score.

## Repository layout

```text
.
├── configs/                    # Dataset identifiers, paths, seeds, unset parameters
│   ├── mouse_skin.yaml
│   └── bone_marrow.yaml
├── data/{raw,interim,processed}/ # Local data, ignored by Git
├── notebooks/                  # Exploratory work, calling reusable package code
├── src/cisreg/
│   ├── data/                   # download.py, preprocess.py, qc.py
│   ├── analysis/               # embeddings.py, trajectory.py, targets.py
│   ├── features/               # atac.py
│   ├── models/                 # baselines.py
│   └── evaluation/             # metrics.py
├── scripts/                    # Future reproducible entry points
├── tests/                      # Package import smoke test
├── results/{figures,tables,metrics}/
├── reports/interim/
├── pyproject.toml              # Package, dependencies, Ruff, and pytest settings
├── requirements-lock.txt       # Exact installed runtime/development versions
└── .python-version             # Python 3.11
```

All package directories contain `__init__.py`; empty working directories are retained
with `.gitkeep`. Reusable data validation and preprocessing live in `cisreg.data`,
ATAC TF-IDF/LSI in `cisreg.features.atac`, and embedding/plot utilities in
`cisreg.analysis`. `python -m cisreg.phase1` coordinates the analysis.

## Installation

Use **Python 3.11**. On macOS with Homebrew, install it if needed:

```bash
brew install python@3.11
```

From a fresh checkout:

```bash
git clone https://github.com/n-singh253/cis-regulatory-expression-prediction.git
cd cis-regulatory-expression-prediction
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e '.[dev]'
python -m pip check
```

The lock records exact runtime and development dependencies from the validated
Python 3.11 macOS ARM64 environment. It is a pip freeze snapshot, not a universal
cross-platform lock or a hash-verified archive. Other platforms may need a fresh
resolution, particularly for compiled scientific packages. To resolve within the
compatible ranges in `pyproject.toml` instead:

```bash
python -m pip install -e '.[dev]'
```

The core environment includes Scanpy, AnnData, NumPy, SciPy, pandas, scikit-learn,
h5py, Matplotlib, Seaborn, and PyYAML. Development extras add Ruff and pytest.
Scanpy is constrained to the 1.11 series and AnnData below 0.13 for Python 3.11
compatibility; see their [Scanpy](https://pypi.org/project/scanpy/) and
[AnnData](https://pypi.org/project/anndata/) package metadata for current Python requirements.
Notebook tools are optional and are not included in the core/development snapshot:

```bash
python -m pip install -e '.[dev,notebooks]'
python -m jupyterlab
```

Reactivate the environment in each new shell with `source .venv/bin/activate`.
Exit it with `deactivate`. Editable installation makes changes under `src/`
available without reinstalling the package.

## Validation and development

From the repository root with `.venv` activated:

```bash
python -c "import cisreg; print(cisreg.__version__)"
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

To format code, run `python -m ruff format .`. Run linting and tests after changes.
Tests cover pairing, duplicate IDs, sparse/count validation, synthetic QC, explicit
representation handling, training-only fitting, deterministic embeddings, safe
relocation, and both dataset workflows on synthetic fixtures. Actual-data validation
is recorded separately; passing unit tests does not establish dataset correctness.

The YAML files supply explicit exploratory defaults, with biological QC thresholds
left unset. Phase 1 applies no new biological QC cutoffs. Paths are relative to the
repository root. Run from that root, or supply it with `--root`. Local data, per-cell
exports, and large generated artifacts are ignored. Lightweight summary tables,
JSON metrics, figures, and interim Markdown are eligible for version control;
the runner enforces a 5 MiB limit for summary artifacts. Review outputs before
committing, and keep individual donor metadata in ignored data directories.

To refresh the version snapshot deliberately after dependency updates, use the
project environment, rerun validation, and review the diff:

```bash
python -m pip freeze --exclude-editable > requirements-lock.txt
```

## Run Phase 1 on the local files

No network data access is performed. The initial run discovers the downloaded mouse
RNA/ATAC and GSE194122 Multiome `.h5ad` files in the repository root, validates them,
and atomically relocates them into `data/raw/{mouse_skin,bone_marrow}/` without
changing their contents. It also accepts files already in those raw directories.
The current bone marrow input is already decompressed. Original filenames and
SHA-256 checksums are recorded in `results/metrics/dataset_inventory.json`.

```bash
source .venv/bin/activate
NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 \
  python -m cisreg.phase1 --dataset all
python scripts/validate_phase1_outputs.py
```

Use `--dataset mouse_skin` or `--dataset bone_marrow` to run one dataset. The default
`all` runs mouse first. `--force` recomputes derived analyses; raw input bytes remain
unchanged. Completed stages are reused only when input checksums, source,
configuration, dependency versions, and output checksums match. Interrupted runs
can resume from completed mouse modality stages.

Mouse RNA is library-size normalized to 10,000 and log1p transformed once, then
up to 2,000 Seurat HVGs and 50 centered PCA components are fit without gene
variance scaling. All genes remain in the processed object and original counts
remain in a layer. Mouse ATAC uses sparse TF=count/row sum and
IDF=log1p(n_cells/(1+detection_count)), followed by 50-component randomized SVD
with seven iterations. All LSI components are retained, with depth correlations
reported rather than using automatic component removal. UMAP uses seed 42,
15 neighbors and min_dist 0.3, with Euclidean distance for RNA and cosine for ATAC.

Bone marrow feature types are split using the stored GEX/ATAC annotation. Its
counts are processed in 1,024-cell chunks. RNA `.X` is checked against counts
and supplied size factors before applying a single log1p transform; ATAC `.X`
is checked against binary counts. Its inherited PCA/LSI/UMAP coordinates are
validated and plotted, with their incomplete original fitting provenance stated.
No expensive bone marrow embeddings are recomputed by default.

Outputs include:

- `data/interim/<dataset>/`: inventories, QC, alignment/masks, coordinates and cache manifests.
- `data/processed/<dataset>/{rna,atac}_exploratory.h5ad`: retained feature matrices and embeddings.
- `results/figures/{qc,embeddings}/`: QC, population, donor, and embedding figures.
- `results/tables/`: dataset statistics, populations, candidate groups and donor/site cross-tabs.
- `results/metrics/`: structural inventory, QC, execution status, and separate validation evidence.
- `reports/interim/phase1_summary.md`: findings and limitations generated from completed analyses.

**Exploratory embeddings are unsuitable for direct supervised held-out use.**
`RNATransformer` and `ATACTransformer` expose `fit` and `transform`, require explicit
input representation and fitted feature order, and reject supervised transforms
from an exploratory fit. Future prediction work must establish partitions before
fitting HVG selection, PCA, IDF/LSI, or any learned associations. An existing mouse
split column is preserved without adopting it as the final evaluation protocol.
Existing bone marrow pseudotime fields are preserved but never analyzed or used
for target construction in Phase 1.

Biological interpretation requires review: integer-valued matrices demonstrate
count-like representations, not complete preprocessing provenance. Recomputed QC
uses `phase1_` fields and preserves inherited annotations. Candidate hair-follicle
populations are motivated by the [original SHARE-seq study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/),
not UMAP distances. Bone marrow donor coverage screens do not finalize partitions
or prove a differentiation ordering.

## GitHub

The origin is `https://github.com/n-singh253/cis-regulatory-expression-prediction.git`.
Keep this research repository private. Normal updates use:

```bash
git add README.md pyproject.toml configs src tests
git commit -m "Describe the research change"
git push origin main
```
