"""Synthetic correctness, leakage, sparse storage and reproducibility tests for Phase 1."""

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from cisreg.analysis.embeddings import depth_correlations, exploratory_umap
from cisreg.data.inventory import _matrix_inventory, inspect_h5ad, organize_input, sha256
from cisreg.data.preprocess import RNATransformer, align_paired, log_normalize
from cisreg.data.qc import calculate_qc, metadata_summary, validate_matrix
from cisreg.features.atac import ATACTransformer
from cisreg.phase1 import (
    _append_csr,
    artifacts,
    artifacts_valid,
    bone_analysis,
    mouse_analysis,
    verify_saved,
)


@pytest.fixture
def counts():
    rng = np.random.default_rng(11)
    x = rng.poisson(0.6, (40, 60)).astype(np.float32)
    x[:, 0] += 1
    return sparse.csr_matrix(x)


def test_pair_alignment_and_annotations():
    rna = pd.DataFrame({"cell_type": ["a", "b", "c"]}, index=["c1", "c2", "c3"])
    atac = rna.iloc[[2, 0, 1]]
    positions = align_paired(rna, atac)
    assert np.array_equal(positions, [1, 2, 0])
    assert atac.iloc[positions].equals(rna)
    with pytest.raises(ValueError, match="Duplicate"):
        align_paired(rna, pd.concat([atac.iloc[:1], atac.iloc[:1]]))
    with pytest.raises(ValueError, match="populations"):
        align_paired(rna, atac.iloc[:2])
    conflicting = atac.copy()
    conflicting.loc["c1", "cell_type"] = "x"
    with pytest.raises(ValueError, match="Conflicting"):
        align_paired(rna, conflicting)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 0.5])
def test_invalid_counts(bad):
    x = sparse.csr_matrix([[bad, 1], [0, 2]], dtype=np.float32)
    with pytest.raises(ValueError):
        validate_matrix(x, counts=True)


def test_orientation_and_sparse_validation(counts):
    with pytest.raises(ValueError, match="dimensions"):
        validate_matrix(counts.T, shape=counts.shape)
    x = sparse.csr_matrix(([1, 2], [0, 0], [0, 2]), shape=(1, 2))
    with pytest.raises(ValueError, match="duplicate"):
        validate_matrix(x, counts=True)


def test_qc_exact_and_normalized_handling():
    x = sparse.csr_matrix([[1, 0, 3], [0, 2, 0], [0, 0, 0]], dtype=np.float32)
    qc = calculate_qc(
        x,
        state="counts",
        cell_ids=["a", "b", "c"],
        feature_ids=["mt", "g1", "g2"],
        mitochondrial=[True, False, False],
    )
    assert qc.cells.phase1_total_counts.tolist() == [4, 2, 0]
    assert qc.cells.phase1_detected_features.tolist() == [2, 1, 0]
    assert qc.cells.phase1_pct_counts_mt.iloc[0] == 25
    assert np.isnan(qc.cells.phase1_pct_counts_mt.iloc[2])
    assert qc.features.phase1_detection_count.tolist() == [1, 1, 1]
    assert qc.summary["zero_library_cells"] == 1
    normalized = log_normalize(x, state="counts")
    assert sparse.isspmatrix_csr(normalized)
    assert np.array_equal(x.data, [1, 3, 2])
    qc2 = calculate_qc(
        normalized, state="log_normalized", cell_ids=["a", "b", "c"], feature_ids=["m", "g", "h"]
    )
    assert "phase1_total_counts" not in qc2.cells
    with pytest.raises(ValueError, match="double normalization"):
        log_normalize(normalized, state="log_normalized")
    with pytest.raises(ValueError, match="unsupported"):
        calculate_qc(x, state="tfidf", cell_ids=["a", "b", "c"], feature_ids=["m", "g", "h"])


def test_missing_metadata():
    result = metadata_summary(pd.DataFrame({"donor": ["d1", None]}), ["donor", "site"])
    assert result["donor"]["missing"] == 1
    assert result["site"] == {"present": False, "missing": 2, "n_unique": 0}


def test_rna_train_only_reproducibility_and_purpose(counts):
    features = [f"g{i}" for i in range(counts.shape[1])]
    a = RNATransformer(n_hvg=30, n_components=5).fit(counts[:30], features, state="counts")
    before = (a.hvg_mask_.copy(), a.pca_.components_.copy())
    heldout = counts[30:].copy()
    a.transform(heldout, features, state="counts")
    heldout.data *= 10
    a.transform(heldout, features, state="counts")
    assert np.array_equal(before[0], a.hvg_mask_)
    assert np.array_equal(before[1], a.pca_.components_)
    b = RNATransformer(n_hvg=30, n_components=5).fit(counts[:30], features, state="counts")
    assert np.allclose(a.pca_.components_, b.pca_.components_, atol=1e-5)
    assert a.transform(counts[30:], features, state="counts").shape == (10, 5)
    with pytest.raises(ValueError, match="identifiers"):
        a.transform(counts, features[::-1], state="counts")
    log = log_normalize(counts, state="counts")
    assert sparse.issparse(a.prepare(log, state="log_normalized"))
    with pytest.raises(ValueError, match="explicitly"):
        a.prepare(log, state="normalized")
    b.fit(counts, features, state="counts", purpose="exploratory")
    with pytest.raises(ValueError, match="Exploratory"):
        b.transform(counts, features, state="counts")


def test_atac_training_weights_reproducibility_and_sparse(counts):
    features = [f"peak{i}" for i in range(counts.shape[1])]
    a = ATACTransformer(n_components=5).fit(counts[:30], features, state="counts")
    idf, loadings = a.idf_.copy(), a.svd_.components_.copy()
    a.transform(counts[30:], features, state="counts")
    changed = counts[30:].copy()
    changed.data *= 50
    a.transform(changed, features, state="counts")
    assert np.array_equal(idf, a.idf_)
    assert np.array_equal(loadings, a.svd_.components_)
    expected_df = np.asarray((counts[:30] > 0).sum(axis=0)).ravel()
    assert np.allclose(a.idf_, np.log1p(30 / (1 + expected_df)))
    assert sparse.issparse(a._tfidf(counts))
    b = ATACTransformer(n_components=5).fit(counts[:30], features, state="counts")
    assert np.allclose(a.svd_.components_, b.svd_.components_)
    with pytest.raises(ValueError, match="repeated TF-IDF"):
        a.transform(counts, features, state="tfidf")
    with pytest.raises(ValueError, match="Binary"):
        a.transform(counts, features, state="binary")
    b.fit(counts, features, state="counts", purpose="exploratory")
    with pytest.raises(ValueError, match="Exploratory"):
        b.transform(counts, features, state="counts")


def test_umap_and_depth_diagnostics():
    scores = np.random.default_rng(2).normal(size=(20, 5)).astype(np.float32)
    a = exploratory_umap(scores, seed=42)
    b = exploratory_umap(scores, seed=42)
    assert np.allclose(a, b, atol=1e-5)
    table = depth_correlations(scores, {"depth": np.arange(20), "constant": np.ones(20)})
    assert len(table) == 10 and table.retained.all()
    assert table.loc[table.depth_metric == "constant", "pearson"].isna().all()


def test_chunked_inventory_and_csr_output(tmp_path, counts):
    path = tmp_path / "example.h5ad"
    obj = ad.AnnData(counts)
    obj.write_h5ad(path)
    inv = inspect_h5ad(path)
    assert inv["matrices"]["X"]["nnz"] == counts.nnz
    assert inv["matrices"]["X"]["integer_valued"]
    with h5py.File(path, "r") as f:
        assert _matrix_inventory(f["X"], chunk_entries=13)["full_validation"]
    empty = ad.AnnData(sparse.csr_matrix(counts.shape, dtype=np.float32))
    target = tmp_path / "output.h5ad"
    empty.write_h5ad(target, compression="gzip")
    with h5py.File(target, "r+") as f:
        for start in range(0, counts.shape[0], 7):
            _append_csr(f["X"], counts[start : start + 7], start)
    result = ad.read_h5ad(target)
    assert (result.X != counts).nnz == 0
    record = artifacts(tmp_path, [target])
    assert artifacts_valid(tmp_path, record)
    with target.open("ab") as handle:
        handle.write(b"changed")
    assert not artifacts_valid(tmp_path, record)


def test_atomic_organization_preserves_bytes(tmp_path, counts):
    source = tmp_path / "shareseq_mouse_skin_rna.h5ad"
    ad.AnnData(counts).write_h5ad(source)
    original_hash = sha256(source)
    destination, inventory = organize_input(source, tmp_path, "mouse_skin")
    assert not source.exists()
    assert sha256(destination) == original_hash == inventory["sha256"]
    again, _ = organize_input(destination, tmp_path, "mouse_skin")
    assert again == destination
    ad.AnnData(counts).write_h5ad(source)
    with pytest.raises(FileExistsError):
        organize_input(source, tmp_path, "mouse_skin")


def _config():
    return {
        "random_seed": 42,
        "preprocessing": {
            "rna": {"n_highly_variable_genes": 30, "n_pcs": 5, "normalization_target_sum": 10000},
            "atac": {"n_lsi_components": 5, "svd_iterations": 7},
        },
        "embedding": {
            "rna": {"n_neighbors": 10, "min_dist": 0.3, "metric": "euclidean"},
            "atac": {"n_neighbors": 10, "min_dist": 0.3, "metric": "cosine"},
        },
        "execution": {"chunk_cells": 7},
    }


def test_mouse_actual_runner_with_shuffled_cells(tmp_path, counts):
    ids = pd.Index(pd.array([f"cell{i}" for i in range(40)], dtype="string"))
    obs = pd.DataFrame(
        {
            "cell_type": ["TAC-1"] * 20 + ["Hair Shaft-cuticle.cortex"] * 20,
            "stage": "anagen",
            "split": "existing",
        },
        index=ids,
    )
    rna = ad.AnnData(
        counts,
        obs=obs.copy(),
        var=pd.DataFrame({"mt": [True] + [False] * 59}, index=[f"g{i}" for i in range(60)]),
    )
    atac = ad.AnnData(
        counts, obs=obs.copy(), var=pd.DataFrame(index=[f"chr1:{i}-{i + 1}" for i in range(60)])
    )
    paths = {"rna": tmp_path / "rna.h5ad", "atac": tmp_path / "atac.h5ad"}
    with ad.settings.override(allow_write_nullable_strings=True):
        rna.write_h5ad(paths["rna"])
        atac[::-1].copy().write_h5ad(paths["atac"])
    stages = {}

    def stage(name, *, check=False, read=False, result=None):
        if check:
            return False
        stages[name] = result

    result = mouse_analysis(tmp_path, paths, _config(), "test", stage)
    assert result["matched_cells"] == 40
    for name in ["rna", "atac"]:
        path = tmp_path / result["embeddings"][name]["processed_path"]
        assert verify_saved(path, ids, rna.var_names if name == "rna" else atac.var_names)
        obj = ad.read_h5ad(path)
        assert obj.n_vars == 60
        original = obj.layers["counts"] if name == "rna" else obj.X
        assert (original != counts).nnz == 0


def test_bone_streaming_runner(tmp_path, counts):
    n = counts.shape[0]
    features = ["MT-X"] + [f"g{i}" for i in range(29)] + [f"chr1:{i}-{i + 1}" for i in range(30)]
    var = pd.DataFrame({"feature_types": ["GEX"] * 30 + ["ATAC"] * 30}, index=features)
    obs = pd.DataFrame(
        {
            "DonorID": np.tile([1, 2], n // 2),
            "DonorNumber": np.tile(["d1", "d2"], n // 2),
            "Site": np.tile(["s1", "s2"], n // 2),
            "batch": "b1",
            "cell_type": "HSC",
            "GEX_size_factors": 2.0,
        },
        index=[f"cell{i}" for i in range(n)],
    )
    x = counts.copy()
    x[:, :30] /= 2
    x.data[x.indices >= 30] = 1
    obj = ad.AnnData(x, obs=obs, var=var)
    obj.layers["counts"] = counts
    rng = np.random.default_rng(2)
    for key in ["GEX_X_pca", "ATAC_lsi_full", "ATAC_lsi_red"]:
        obj.obsm[key] = rng.normal(size=(n, 5)).astype(np.float32)
    for key in ["GEX_X_umap", "ATAC_umap"]:
        obj.obsm[key] = rng.normal(size=(n, 2)).astype(np.float32)
    obj.obsm["ATAC_lsi_red"][:3, -1] = np.nan
    path = tmp_path / "multiome.h5ad"
    obj.write_h5ad(path)
    result = bone_analysis(tmp_path, path, _config(), "test")
    assert result["n_donors"] == 2
    assert result["inherited_embedding_validation"]["atac/X_lsi_red"]["invalid_rows"] == 3
    assert result["qc"]["rna"]["X_representation_verified_all_rows"]
    for modality, sl in [("rna", slice(None, 30)), ("atac", slice(30, None))]:
        saved = ad.read_h5ad(tmp_path / result["embeddings"][modality]["processed_path"])
        saved_counts = saved.layers["counts"] if modality == "rna" else saved.X
        assert (saved_counts != counts[:, sl]).nnz == 0
        assert saved.n_obs == n
        assert saved.uns["phase1"]["purpose"] == "exploratory_only"
        assert "X_lsi_red" not in saved.obsm
    assert not list(tmp_path.rglob("*.tmp"))


def test_nullable_string_identifiers_roundtrip(tmp_path, counts):
    """The downloaded files use nullable pandas string indices, unlike basic fixtures."""
    obs = pd.DataFrame(index=pd.Index(pd.array([f"cell{i}" for i in range(40)], dtype="string")))
    var = pd.DataFrame(index=pd.Index(pd.array([f"gene{i}" for i in range(60)], dtype="string")))
    obj = ad.AnnData(counts, obs=obs, var=var)
    obj.obs["phase1_embedding_eligible"] = True
    obj.uns["phase1"] = {"purpose": "exploratory_only"}
    obj.obsm["X_umap"] = np.zeros((40, 2), dtype=np.float32)
    path = tmp_path / "nullable.h5ad"
    with ad.settings.override(allow_write_nullable_strings=True):
        obj.write_h5ad(path)
    assert verify_saved(path, obs.index, var.index)
