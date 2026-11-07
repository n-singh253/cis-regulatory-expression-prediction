# Predicting Downstream Gene Expression with Cis-Regulatory-Aware Multimodal Models

Research scaffold for the Columbia University **COMS W4762: Machine Learning for
Functional Genomics** final project.

## Biological question

Does chromatin accessibility provide additional predictive information about
inferred downstream gene expression changes beyond a cell's current RNA expression?
The primary analysis will compare **per-gene expression-change prediction** using
RNA-only, RNA plus genome-wide ATAC, and RNA plus gene-specific cis-regulatory
accessibility representations.

This repository currently contains configuration templates and importable module
placeholders. Dataset acquisition, preprocessing, trajectories, target construction,
model fitting, and scientific results are not implemented.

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
with `.gitkeep`. Module docstrings describe future responsibilities without executing
scientific work.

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
The smoke test verifies package import; it does not validate a scientific pipeline.

The YAML files are templates, with paths interpreted relative to the repository root.
No loader or runner is implemented yet. A future runner should validate required
fields and reject unresolved `null` values rather than silently choosing biological
thresholds. Record resolved configuration, seed, split identifiers, package versions,
and Git commit alongside each future experiment. Store data locally under `data/`
and generated outputs under `results/` or `reports/interim/`; these contents are
ignored by Git. Do not commit sensitive metadata or large artifacts.

To refresh the version snapshot deliberately after dependency updates, use the
project environment, rerun validation, and review the diff:

```bash
python -m pip freeze --exclude-editable > requirements-lock.txt
```

## GitHub

The origin is `https://github.com/n-singh253/cis-regulatory-expression-prediction.git`.
Keep this research repository private. Normal updates use:

```bash
git add README.md pyproject.toml configs src tests
git commit -m "Describe the research change"
git push origin main
```
