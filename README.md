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
generation. Phase 2 adds training-only trajectory validation and gated reference-target
construction. The original mouse run failed the trajectory gate, so downstream targets
were not generated. Prediction models and regulatory-link estimation remain for later phases.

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

## Phase 2: training-only trajectory validation and target construction

Run the mouse-only pipeline after Phase 1:

```bash
source .venv/bin/activate
python -m cisreg.phase2 --stage all
python scripts/validate_phase2_outputs.py
python -m ruff check .
python -m ruff format --check .
python -m pytest
python -m pip check
```

`--stage trajectory` executes Stage 2A; `--stage targets` requires a previously
passing Stage 2A with matching provenance. `--force` recomputes derived Phase 2
analysis while preserving frozen partitions and all raw/Phase 1 artifacts. Cache
reuse verifies inputs, code, configuration, versions and output checksums.
A completed target protocol cannot be silently replaced with changed provenance.

Phase 2 freezes fresh 70/15/15 population-stratified partitions of the five
candidate hair-follicle populations before expression-based analysis. Inherited
split labels remain separate. The files have no verified biological replicate
field; barcode plates are not treated as replicates. Cell-level splits can
therefore overstate generalization across biological samples.

Training-only Gaussian kNN graphs at k=15/30/50 provide terminal-anchor absorption
support for hair shaft, IRS and medulla. This support is an RNA graph diagnostic,
not an observed fate. The primary analysis keeps annotated hair-shaft cells and
TACs consistently supported toward that endpoint. RNA normalization uses all
measured genes before training HVG selection and centered PCA. Phase 1 whole-data
embeddings and ATAC measurements are not used to fit trajectories or choose genes.
Roots are chosen by the prespecified marker/medoid rule, with alternative roots
and graph parameters evaluated for stability. DPT uses ten diffusion components.

The Stage 2A gate in `configs/mouse_skin.yaml` requires adequate population and
root-component coverage, marker trends, endpoint separation, root direction
agreement, and pseudotime stability. These are explicit operational criteria,
not biological truths. Failed checks produce a scientific blocker and a report;
they are never automatically relaxed to create targets. The process can finish
successfully as a diagnostic run while Stage 2B remains scientifically blocked.
Read `phase2_execution.json` and the Phase 2 report rather than treating a zero
shell exit status as approval for regression experiments.

If Stage 2A passes, Stage 2B selects 5–8 training-supported genes and constructs
same-branch Epanechnikov reference estimates. Five-fold cross-fitting excludes
each training query fold; held-out cells use frozen training references. Zeros
remain observed expression. Estimates require two-sided local support and do not
extrapolate or clamp pseudotime horizons. The main horizon is 0.10, with 0.05 and
0.15 sensitivity checks. Test expression is opened only after training/target
choices, including the target-gene-exclusion sensitivity, are frozen. Test labels
receive arithmetic/support validation without outcome-distribution inspection.

**These labels remain RNA-derived population proxies.** With frozen references,
future expression is determined by pseudotime, branch and reference-fold identity;
expression change additionally subtracts current expression. Cross-fitting
reference observations does not cross-fit the trajectory or gene selection.
Excluding target genes from a sensitivity trajectory does not remove correlated
RNA information or this construction identity. Such targets cannot demonstrate
independent ATAC information conditional on pseudotime and current expression.

Phase 2 artifacts are stored separately:

- `data/interim/mouse_skin/phase2/`: frozen partitions, training-only fitted state,
  branch/root evidence, assignments, reference membership and optional Parquet targets.
- `results/figures/trajectory/` and `results/figures/targets/`: training diagnostics
  and, only after the gate passes, non-test target outcome plots.
- `results/tables/trajectory_diagnostics.csv` and `phase2_*.csv`: root, branch,
  marker and projection summaries; target selection/support tables are conditional.
- `results/metrics/phase2_execution.json`, `phase2_validation.json`, and
  `phase2_circularity_diagnostics.json`: separate execution, artifact verification,
  and scientific statuses. Unexecuted circularity diagnostics are marked `not_run`.
- `reports/interim/phase2_summary.md`: executed findings, limitations and next steps.

The initial real-data run failed the prespecified trajectory gate. Stage 2B is
blocked; no target genes, downstream labels, horizon results or target-exclusion
trajectory results were fabricated. Review the report's root/stability evidence
before defining a new root-specific protocol or proceeding to Phase 3.

## Phase 2A recovery: isolated selection audit and alternative lineages

The original Phase 2A experiment remains failed and unchanged. Recovery uses the
same frozen partitions and gate thresholds in a separate protocol. Run it with:

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,trajectory]'
python -m cisreg.phase2a_recovery
python scripts/validate_phase2a_recovery.py --checks
```

The optional `trajectory` extra adds igraph for PAGA. Recovery reads training RNA
only. It never opens validation/test expression, changes test membership, generates
downstream labels, or runs the original Phase 2 pipeline. `--force` recomputes only
recovery artifacts; verified cache reuse is the default.

The audit reconciles full-population counts with candidate filtering, frozen
splits, graph availability, branch filtering, root components, and original
validation projection eligibility. It replays the original PCA/graphs/absorption
mask and root rule. The reduction to 229 TAC-1 and 82 TAC-2 training cells came from
the explicit RNA branch filter after splitting, not unexplained cell loss.
Population-marker summaries distinguish an unmeasured gene from a measured zero.

The fixed recovery matrix compares each TAC population separately against hair
shaft, IRS, and medulla, plus two combined-TAC hair-shaft controls. It retains all
annotated training cells in each system before graph component analysis, fits fresh
training-only RNA PCA/DPT at k=15/30/50, and evaluates a population medoid and two
seeded central roots. Individual sparse-marker zeros never veto a candidate root.
All eight experiments are reported; graph parameters are not chosen for best fit.

See `reports/interim/phase2a_recovery.md` and
`results/phase2a_recovery/tables/candidate_summary.csv` for the recovery decision.
Large assignments/fitted state live under `data/interim/mouse_skin/phase2a_recovery/`;
lightweight tables, figures, checks and provenance live under
`results/phase2a_recovery/`. Checksums protect the original failed experiment,
raw inputs and Phase 1 artifacts.

A recovery PASS is specific to the newly defined, annotation-conditioned candidate;
it does not turn the original experiment into a pass or establish observed cell
fates. Any later Stage 2B must explicitly adopt the recovery protocol, transform,
root and membership while preserving training-only fitting and circularity controls.
No target stage is enabled automatically.

## Stage 2B: targets from the recovered TAC-1 to hair-shaft trajectory

The separate Stage 2B runner explicitly adopts the passing `tac1_to_hair_shaft`
recovery, preserving its saved root, PCA, DPT and frozen partitions. It selects
5–10 training-supported genes and constructs inferred downstream expression and
change targets with five-fold training reference cross-fitting. These are RNA-derived
reference-mean labels, not observed future measurements. No prediction models run.

```bash
source .venv/bin/activate
python -m cisreg.phase2b --stage all
python scripts/validate_phase2b_outputs.py --checks
```

`--stage develop` runs training/validation analysis only. The default `all` requires
independent development validation, Ruff, pytest and dependency checks before writing
an immutable method/state freeze and generating test targets once. A verified rerun
reuses test artifacts without reopening test expression. A partial test-generation
journal requires an audit rather than automatic retries. Code or method changes after
freezing require a separate experiment. Test outcomes never enter diagnostic plots or
method selection.

Ignored per-cell targets, reference folds/curves, projection state and provenance live
under `data/interim/mouse_skin/phase2b/`. See `reports/interim/phase2b_summary.md` and
`results/phase2b/` for executed support, horizon, target-exclusion and circularity
diagnostics. Phase 3 must include pseudotime-conditioned and current-expression
baselines: exact pseudotime, branch, reference curve/fold and current expression
determine these labels by construction. They cannot establish independent ATAC
information conditional on those RNA inputs.

## Phase 3: validation-only RNA regression and circularity controls

```bash
source .venv/bin/activate
python -m cisreg.phase3
python scripts/validate_phase3_outputs.py --checks
```

The runner compares M0 training means, M1 current-expression ridge, M2 current
expression plus target-excluded RNA PCs, M3 linear/spline pseudotime, and M4
pseudotime plus current expression, separately for inferred change and future
expression. All ten genes use the same frozen supported rows. Five-fold training
CV refits HVGs/PCA, splines and scalers; selected model states are hashed before
validation access. M5 verifies construction identity separately from learned models.

The recovered PCA and full-reference training labels are labeled sensitivities.
Neither replaces the frozen primary targets or trajectory. The loader denies test
targets and test RNA rows, and no final test metrics run. The report records the
planning-only test schema/support-count inspection explicitly. Prior source and
artifact hashes are preserved; adding Phase 3 files does not rewrite historical
freeze manifests. Optional ATAC awaits verified TSS/assembly annotations. No MLP
or additional dataset/annotation download runs.

See `reports/interim/phase3_summary.md` and `results/phase3/` for executed validation
results and figures. Models, numeric preprocessing, CV results, predictions and
provenance are ignored under `data/interim/mouse_skin/phase3/`. Valid caches are
reused; `--rebuild` recomputes only Phase 3 outputs. High agreement measures
constructed labels and does not establish independent future-state forecasting.
## Phase 4: conditional observed-expression learning

```bash
source .venv/bin/activate
python -m cisreg.phase4
python scripts/validate_phase4_outputs.py --checks
```

Phase 4 uses all frozen TAC-1/hair-shaft training and validation cells, with no future-target
support filters. Its measured outcome is full-library-normalized target RNA. A new RNA context
removes all ten frozen targets **before** calculating predictor library totals, HVGs or PCA.
The experiment compares RNA PCs, sparse RNA HVGs, global LSI, promoter/distal accessibility,
honest nested out-of-fold RNA residual corrections, depth/calibration controls, five matched-random
sets and ten state-preserving permutations. Only author peak coordinates, chromosome sizes and
GENCODE M25 annotation may be downloaded. Cis models require complete coordinate compatibility;
RNA/global comparisons continue if annotation is blocked.

All fitting, supervised peak selection and tuning use training rows. Validation measurements are
read only after fitted states, configurations and controls are frozen. Frozen test rows, future
targets and reference payloads are prohibited. Earlier artifacts and source hashes are preserved.
The report is `reports/interim/phase4_summary.md`; lightweight tables/figures are in `results/phase4/`;
per-cell and fitted state stays ignored in `data/interim/mouse_skin/phase4/`. A rerun verifies and
reuses the complete cache; `--rebuild` affects only Phase 4. Outcomes retain full-library normalization
dependence. Any ATAC increment is conditional on the chosen RNA representation and does not
establish temporal prediction, regulatory priming, statistical independence, or causality.
