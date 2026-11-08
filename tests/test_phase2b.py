"""Recovery reuse, full-library scale, held-out adversaries and frozen finalization."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

from cisreg.analysis.lineage import training_graph
from cisreg.analysis.stage2b import (
    BRANCH,
    FrozenRNAProjection,
    frozen_targets,
    load_reference,
    projected_cells,
    select_genes,
    training_cells,
)
from cisreg.analysis.targets import construct_targets
from cisreg.analysis.trajectory import PseudotimeProjector, fit_dpt
from cisreg.data.inventory import sha256
from cisreg.data.preprocess import log_normalize
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.phase1 import artifacts, write_json
from cisreg.phase2b import code_state, finalize_test, locations, verify_freeze


@pytest.fixture
def training():
    rng = np.random.default_rng(42)
    n, p = 400, 60
    time = np.linspace(0, 1, n)
    rate = np.exp(np.outer(time, np.linspace(-2, 2, p)))
    counts = sparse.csr_matrix(rng.poisson(rate).astype(np.float32))
    partitions = pd.DataFrame(
        {
            "partition": "train",
            "cell_type": np.where(time < 0.65, "TAC-1", "Hair Shaft-cuticle.cortex"),
        },
        index=[f"c{i:04}" for i in range(n)],
    )
    cells = training_cells(partitions, partitions.index, time)
    return counts, pd.Index([f"g{i}" for i in range(p)]), cells


def test_frozen_pca_scale_gene_alignment_and_reproducibility(training, tmp_path):
    counts, genes, cells = training
    fitted = TrainingRNAFeatures(n_hvg=30, n_components=5).fit(counts, genes, cells.index)
    path = tmp_path / "features.npz"
    fitted.save(path)
    frozen = FrozenRNAProjection(path)
    np.testing.assert_allclose(
        frozen.transform(counts, genes), fitted.transform(counts, genes), atol=1e-5
    )
    # Same row is invariant to other query rows, and queries cannot mutate fitted state.
    before = frozen.state["pca_components"].copy()
    changed = counts.copy().tolil()
    changed[1:] = changed[1:] * 17
    np.testing.assert_allclose(
        frozen.transform(changed.tocsr(), genes)[0],
        frozen.transform(counts[:1], genes)[0],
        atol=1e-5,
    )
    np.testing.assert_array_equal(before, frozen.state["pca_components"])
    with pytest.raises(ValueError):
        frozen.transform(counts, genes[::-1])
    assert sparse.issparse(log_normalize(counts, state="count_like"))


def test_adversarial_heldout_cannot_change_training_trajectory_selection_or_curves(
    training, tmp_path
):
    counts, genes, cells = training
    config = yaml.safe_load(open("configs/phase2b.yaml"))
    heldout = counts[:10].copy()
    primary = TrainingRNAFeatures(n_hvg=30, n_components=5).fit(counts, genes, cells.index)
    scores = primary.transform(counts, genes)
    time, _, _, _ = fit_dpt(training_graph(scores, n_neighbors=15), 0)
    selected, _, _ = select_genes(counts, genes, cells, config)
    names = selected.gene_id.tolist()
    expression = log_normalize(counts, state="count_like")[:, genes.get_indexer(names)].toarray()
    targets, models, _, _ = construct_targets(cells, expression, names)
    primary.transform(heldout * 1000, genes)
    again = TrainingRNAFeatures(n_hvg=30, n_components=5).fit(counts, genes, cells.index)
    second_time, _, _, _ = fit_dpt(
        training_graph(again.transform(counts, genes), n_neighbors=15), 0
    )
    np.testing.assert_array_equal(primary.transformer_.hvg_mask_, again.transformer_.hvg_mask_)
    np.testing.assert_allclose(
        primary.transformer_.pca_.components_, again.transformer_.pca_.components_, atol=1e-6
    )
    np.testing.assert_allclose(time, second_time, atol=1e-6)
    second, _, _ = select_genes(counts, genes, cells, config)
    assert selected.equals(second)
    for fold, model in models.items():
        path = tmp_path / f"reference_{fold}.npz"
        model.save(path)
        restored = load_reference(path, config["reference"])
        np.testing.assert_array_equal(model.expression_, restored.expression_)
        assert (
            not set(model.cell_ids_) & set(targets.loc[targets.reference_fold.eq(fold), "cell_id"])
            if fold != -1
            else True
        )
    invalid = cells.copy()
    invalid.iloc[0, invalid.columns.get_loc("partition")] = "validation"
    with pytest.raises(ValueError, match="training"):
        select_genes(counts, genes, invalid, config)


def test_projection_frozen_references_branch_isolation_and_null_boundaries(training):
    counts, genes, cells = training
    x = log_normalize(counts, state="count_like")[:, :2].toarray()
    _, models, _, _ = construct_targets(cells, x, genes[:2])
    t = cells.pseudotime.to_numpy()
    projector = PseudotimeProjector().fit(np.column_stack([t, t * t]), t, cells.index)
    partitions = cells[["partition", "cell_type"]].iloc[:10].copy()
    partitions["partition"] = "validation"
    projected = projected_cells(
        partitions, partitions.index, np.column_stack([t[:10], t[:10] ** 2]), projector
    )
    table = frozen_targets(projected, x[:10], models[-1], [0.05, 0.1, 0.15])
    assert table.reference_fold.eq(-1).all() and "projection_dispersion" in table
    supported = table[table.supported]
    np.testing.assert_allclose(
        supported.delta_expression, supported.future_expression - supported.current_expression
    )
    projected["branch"] = "IRS"
    contaminated = frozen_targets(projected, x[:10], models[-1], [0.1])
    assert not contaminated.supported.any()
    assert contaminated.unsupported_reason.eq("incompatible_branch").all()
    projected["branch"] = BRANCH
    projected["pseudotime"] = 0.99
    boundary = frozen_targets(projected, x[:10], models[-1], [0.1])
    assert not boundary.supported.any() and boundary.future_expression.isna().all()


def test_lineage_and_frozen_test_generation_guards(training, tmp_path):
    _, _, cells = training
    broken = cells.copy()
    broken.iloc[0, broken.columns.get_loc("cell_type")] = "TAC-2"
    with pytest.raises(ValueError, match="population"):
        training_cells(broken, broken.index, broken.pseudotime)
    paths = locations(tmp_path)
    # A nonexistent or modified freeze cannot authorize any test read.
    with pytest.raises(FileNotFoundError):
        finalize_test(tmp_path, paths)
    write_json(paths["data"] / "freeze_manifest.json", {"code": {}, "versions": {}})
    with pytest.raises(ValueError, match="changed"):
        verify_freeze(tmp_path, paths)


def test_excluded_gene_fit_and_preservation_hashes(training, tmp_path):
    counts, genes, cells = training
    excluded = list(genes[:10])
    fit = TrainingRNAFeatures(n_hvg=30, n_components=5, excluded_genes=excluded).fit(
        counts, genes, cells.index
    )
    assert not set(genes[fit.keep_]) & set(excluded)
    primary = tmp_path / "original.npz"
    np.savez(primary, values=np.arange(10))
    before = artifacts(tmp_path, [primary])
    fit.save(tmp_path / "diagnostic.npz")
    assert artifacts(tmp_path, [primary]) == before
    # Test journal is exclusive: repeating it cannot silently replace the attempt.
    journal = tmp_path / "journal.json"
    with journal.open("x") as handle:
        json.dump({"frozen": True}, handle)
    with pytest.raises(FileExistsError):
        journal.open("x")


def test_code_snapshot_is_reproducible():
    from pathlib import Path

    root = Path.cwd()
    assert code_state(root) == code_state(root)


def test_finalizer_reuses_test_without_read_and_blocks_partial_retry(tmp_path, monkeypatch):
    import cisreg.phase2b as runner

    paths = locations(tmp_path)
    freeze = paths["data"] / "freeze_manifest.json"
    write_json(freeze, {"config": {}})
    monkeypatch.setattr(runner, "verify_freeze", lambda root, paths: {"config": {}})

    def forbidden_read(*args, **kwargs):
        raise AssertionError("Test RNA must not be read again")

    monkeypatch.setattr(runner, "inputs", forbidden_read)
    artifact = paths["data"] / "test_targets.parquet"
    artifact.write_bytes(b"immutable-test-fixture")
    done = paths["data"] / "test_completion.json"
    write_json(
        done, {"freeze_sha256": sha256(freeze), "artifacts": artifacts(tmp_path, [artifact])}
    )
    finalize_test(tmp_path, paths)
    done.unlink()
    (paths["data"] / "test_generation_started.json").write_text("{}")
    with pytest.raises(FileExistsError):
        finalize_test(tmp_path, paths)


def test_backed_heldout_mutation_leaves_training_derivations_identical(training, tmp_path):
    import anndata as ad
    import h5py

    from cisreg.phase2 import PartitionReader

    counts, genes, cells = training
    n = len(cells)
    path = tmp_path / "source.h5ad"
    obj = ad.AnnData(sparse.vstack([counts, counts[:10]], format="csr"))
    obj.var_names = genes
    obj.obs_names = [*cells.index, *[f"held{i}" for i in range(10)]]
    obj.layers["counts"] = obj.X.copy()
    obj.write_h5ad(path)
    partitions = pd.DataFrame(
        {"partition": ["train"] * n + ["validation"] * 5 + ["test"] * 5}, index=obj.obs_names
    )
    config = yaml.safe_load(open("configs/phase2b.yaml"))

    def derive():
        reader = PartitionReader(path, obj.obs_names, partitions)
        train_counts = reader.read(cells.index, "gene_selection")
        fit = TrainingRNAFeatures(n_hvg=30, n_components=5).fit(train_counts, genes, cells.index)
        scores = fit.transform(train_counts, genes)
        time, _, _, _ = fit_dpt(training_graph(scores, n_neighbors=15), 0)
        selected, _, _ = select_genes(train_counts, genes, cells, config)
        names = selected.gene_id.tolist()
        expression = log_normalize(train_counts, state="count_like")[:, genes.get_indexer(names)]
        _, references, _, _ = construct_targets(cells, expression, names)
        return fit, time, selected, references

    first = derive()
    with h5py.File(path, "r+") as handle:
        layer = handle["layers/counts"]
        offset = int(layer["indptr"][n])
        layer["data"][offset:] = layer["data"][offset:] * 101 + 17
    second = derive()
    np.testing.assert_array_equal(first[0].transformer_.hvg_mask_, second[0].transformer_.hvg_mask_)
    np.testing.assert_allclose(
        first[0].transformer_.pca_.components_, second[0].transformer_.pca_.components_, atol=1e-6
    )
    np.testing.assert_allclose(first[1], second[1], atol=1e-6)
    assert first[2].equals(second[2])
    for fold in first[3]:
        np.testing.assert_array_equal(first[3][fold].times_, second[3][fold].times_)
        np.testing.assert_array_equal(first[3][fold].expression_, second[3][fold].expression_)
