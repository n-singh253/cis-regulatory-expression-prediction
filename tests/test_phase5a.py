"""Splicing provenance, exact kinetics, honest scopes, protected features and scientific stops."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

from cisreg.analysis.phase4_genomics import parse_peaks
from cisreg.analysis.phase5a_learning import VelocityLearning
from cisreg.analysis.phase5a_velocity import RNAOnlyVelocity, linear_normalize, slope, velocity_qc
from cisreg.data.phase5a_inputs import (
    Phase4Guard,
    SplicingInputs,
    alignment_metadata,
    canonical_ids,
    previous_snapshot,
    verify_previous,
)
from cisreg.features.phase4_atac import ATACEngine, CisEngine, technical_depth
from cisreg.features.phase4_rna import RNAEngine, context_log
from cisreg.phase1 import artifacts
from cisreg.phase5a import fit_prediction_models

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("scvelo") is None,
    reason="Phase 5A requires its isolated scVelo 0.3.4 environment",
)


@pytest.fixture
def config():
    result = yaml.safe_load(Path("configs/phase5a.yaml").read_text())
    result["rna"] = {"n_hvg": 20, "n_components": 4}
    result["atac"] = {"n_components": 4, "n_iter": 7}
    result["alpha_grid"] = [0.1, 10.0]
    result["velocity"]["bootstraps"] = 10
    return result


@pytest.fixture
def measurements():
    rng = np.random.default_rng(42)
    s = sparse.csr_matrix(rng.poisson(1.5, (90, 60)))
    u = sparse.csr_matrix(rng.poisson(1.2, (90, 60)))
    return (
        s,
        u,
        pd.Index([f"g{i}" for i in range(60)]),
        ["g0", "g1"],
        np.array([f"c{i:03d}" for i in range(90)]),
    )


def test_barcode_namespaces_are_explicit_and_one_to_one():
    cross = pd.DataFrame(
        {
            "atac.bc": ["R1.01.R2.02.R3.03.P1.07", "R1.01.R2.02.R3.04.P1.08"],
            "rna.bc": ["R1.01.R2.02.R3.03.P1.55", "R1.01.R2.02.R3.04.P1.56"],
        }
    )
    mapped = canonical_ids(["R1.01,R2.02,R3.04,P1.08"], "ATAC", cross)
    assert mapped[0] == "R1.01.R2.02.R3.04.P1.56__skin.late.anagen"
    assert canonical_ids([cross["rna.bc"].iloc[0]], "RNA", cross)[0].startswith(
        "R1.01.R2.02.R3.03.P1.55__"
    )
    with pytest.raises(ValueError, match="Unmatched"):
        canonical_ids(["unknown"], "RNA", cross)
    with pytest.raises(ValueError, match="Duplicated"):
        canonical_ids(["x", "x"], "ATAC", cross)
    duplicated = pd.concat([cross, cross.iloc[[0]]])
    with pytest.raises(ValueError, match="Ambiguous"):
        canonical_ids(cross["atac.bc"], "ATAC", duplicated)


def test_linear_normalization_is_sparse_separate_and_count_validated():
    s = sparse.csr_matrix([[1, 3], [0, 0]])
    actual, total = linear_normalize(s)
    assert sparse.issparse(actual)
    np.testing.assert_allclose(actual.toarray(), [[2500, 7500], [0, 0]])
    np.testing.assert_array_equal(total, [4, 0])
    for bad in [-1, np.nan, np.inf, 0.2]:
        x = s.astype(float).tolil()
        x[0, 0] = bad
        with pytest.raises(ValueError):
            linear_normalize(x.tocsr())


def test_slope_matches_scvelo_and_manual_percentile_semantics():
    from scvelo.core import LinearRegression

    s = np.array([[0.0, 2.0], [1.0, 1.0], [3.0, 2.0], [4.0, 8.0], [9.0, 3.0], [5.0, 4.0]])
    u = np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0], [4.0, 8.0], [3.0, 8.0], [7.0, 3.0]])
    direct = LinearRegression(percentile=[5, 95], fit_intercept=False).fit(s, u).coef_
    normalized = s / np.maximum(s.max(axis=0), 1e-3) + u / np.maximum(u.max(axis=0), 1e-3)
    selected = normalized >= np.percentile(normalized, 95, axis=0)
    expected = (selected * s * u).sum(axis=0) / (selected * s * s).sum(axis=0)
    np.testing.assert_allclose(slope(s, u, [5, 95]), expected, atol=1e-12)
    np.testing.assert_array_equal(slope(s, u, [5, 95]), direct)


def test_velocity_arithmetic_feature_separation_missing_gene_and_order(measurements):
    s, u, genes, targets, ids = measurements
    model = RNAOnlyVelocity().fit(s, u, genes, targets + ["absent"], ids)
    sn, un = model.observations(s, u, genes)
    np.testing.assert_allclose(model.transform(s, u, genes), un - model.gamma_ * sn)
    original = model.spliced_features(s, genes)
    changed = u.toarray()
    changed[:, :2] += 100000
    second = RNAOnlyVelocity().fit(s, sparse.csr_matrix(changed), genes, targets, ids)
    np.testing.assert_array_equal(original, second.spliced_features(s, genes))
    assert not np.allclose(
        model.transform(s, u, genes), second.transform(s, sparse.csr_matrix(changed), genes)
    )
    assert model.genes_ == targets
    assert not model.normalization_["log_transformed"]
    with pytest.raises(ValueError, match="declared raw"):
        model.transform(s, u, genes, state="log_normalized")
    with pytest.raises(ValueError, match="order"):
        model.transform(s[:, ::-1], u[:, ::-1], genes[::-1])
    with pytest.raises(ValueError, match="zero"):
        model.transform(sparse.csr_matrix(s.shape), u, genes)


def test_QC_gate_does_not_relax_missing_detection_or_missing_gene(config, measurements):
    s, u, genes, targets, ids = measurements
    changed = u.toarray()
    changed[:, 0] = 0
    u = sparse.csr_matrix(changed)
    model = RNAOnlyVelocity().fit(s, u, genes, targets + ["missing"], ids)
    first, boot = velocity_qc(model, s, u, genes, config["velocity"], 42)
    second, boot2 = velocity_qc(model, s, u, genes, config["velocity"], 42)
    row = first.set_index("gene_id").loc["g0"]
    assert not row.qualified and "unspliced_detection_below_5_percent" in row.reason
    assert first.set_index("gene_id").loc["missing", "status"] == "unavailable"
    pd.testing.assert_frame_equal(first, second)
    np.testing.assert_array_equal(boot, boot2)


def learning(path, measurements, config, *, changed_u=None):
    s, u, genes, targets, ids = measurements
    if changed_u is not None:
        u = changed_u
    path.mkdir()
    rna = RNAEngine(
        s,
        genes,
        targets,
        ids,
        np.tile(["TAC-1", "Hair Shaft-cuticle.cortex"], 45),
        np.zeros((90, 2)),
        config,
        path,
        np.arange(90) % 5,
    )
    return VelocityLearning(rna, None, None, s, u, genes, targets, config, path, [5, 95])


def test_nested_kinetics_and_regression_ignore_heldout_unspliced_and_labels(
    tmp_path, measurements, config
):
    a = learning(tmp_path / "a", measurements, config)
    altered = measurements[1].toarray()
    altered[60:, :2] += 10000
    b = learning(tmp_path / "b", measurements, config, changed_u=sparse.csr_matrix(altered))
    rows = np.arange(60)
    query = np.arange(60, 90)
    aa, alpha = a.base_fit(rows, 3)
    bb, alpha_b = b.base_fit(rows, 3)
    np.testing.assert_array_equal(alpha, alpha_b)
    for first, second in zip(aa, bb, strict=True):
        np.testing.assert_allclose(first.model_.coef_, second.model_.coef_, atol=1e-12)
    np.testing.assert_allclose(a.kinetic(rows).gamma_, b.kinetic(rows).gamma_)
    np.testing.assert_array_equal(a.current, b.current)
    np.testing.assert_allclose(a.oof(rows, 3)[0], b.oof(rows, 3)[0], atol=1e-12)
    assert not np.allclose(a.labels(rows, query), b.labels(rows, query))
    np.testing.assert_allclose(a.base_predict(rows, query), b.base_predict(rows, query), atol=1e-12)
    scopes = {r["scope"]: set(r["fit_ids"]) for r in a.ledger if r["kind"] == "kinetic_fit"}
    for item in a.ledger:
        assert not set(item["fit_ids"]) & set(a.rna.ids[query])
        for cv in item.get("cv", []):
            assert not scopes[cv["fit_scope"]] & set(cv["query_ids"])
            assert scopes[cv["fit_scope"]] | set(cv["query_ids"]) == set(item["fit_ids"])
    # Supervised cis selection also remains unchanged when held-out expression changes.
    peaks = pd.Index([f"chr1:{i * 1000}-{i * 1000 + 300}" for i in range(120)])
    counts = sparse.csr_matrix(np.random.default_rng(42).poisson(0.8, (90, 120)))
    mapping = {"g0": {"promoter": np.array([0, 1]), "distal": np.arange(2, 60)}}
    ca = CisEngine(counts, peaks, parse_peaks(peaks), mapping, config, RNAEngine.key)
    cb = CisEngine(counts, peaks, parse_peaks(peaks), mapping, config, RNAEngine.key)
    assert ca.select(rows, "g0", a.oof(rows, 3)[0][:, 0]) == cb.select(
        rows, "g0", b.oof(rows, 3)[0][:, 0]
    )


def test_protected_original_RNA_context_excludes_target_counts(measurements):
    s, _, genes, targets, _ = measurements
    changed = s.toarray()
    changed[:, :2] += 99999
    first, _, _ = context_log(s, genes, targets)
    second, _, _ = context_log(sparse.csr_matrix(changed), genes, targets)
    np.testing.assert_array_equal(first.toarray(), second.toarray())


def test_supported_numerical_pipeline_smoke_includes_joint_and_residual_controls(
    tmp_path, measurements, config
):
    learner = learning(tmp_path / "prep", measurements, config)
    config["controls"]["random_sets"] = 1
    peaks = pd.Index([f"chr1:{i * 1000}-{i * 1000 + 300}" for i in range(180)])
    counts = sparse.csr_matrix(np.random.default_rng(42).poisson(1.0, (90, 180)))
    mapping = {
        "g0": {"promoter": np.array([0, 1]), "distal": np.arange(2, 30)},
        "g1": {"promoter": np.array([30, 31]), "distal": np.arange(32, 60)},
    }
    learner.atac = ATACEngine(
        counts, peaks, learner.rna.ids, config, tmp_path / "prep", RNAEngine.key
    )
    learner.cis = CisEngine(counts, peaks, parse_peaks(peaks), mapping, config, RNAEngine.key)
    learner.rna_depth = technical_depth(measurements[0][:, learner.rna.keep])
    (tmp_path / "models").mkdir()
    (tmp_path / "selections").mkdir()
    registry, base = learner.train(tmp_path / "models", tmp_path / "selections")
    assert {"V0", "V1", "V2", "V3", "V4", "V3-random", "V4-random"} <= set(
        r["model"] for r in registry
    )
    assert all(r["status"] == "completed" for r in registry)
    assert len(base) == 2
    saved = np.load(tmp_path / "prep/OOF_vs_final_labels.npz")
    np.testing.assert_allclose(
        saved["honest_residual"], saved["OOF_truth"] - saved["OOF_RNA_prediction"]
    )


def test_analytical_subtraction_control_exposes_current_S_identity():
    s = np.array([0.0, 2.0, 10.0])
    u = np.array([4.0, 1.0, 0.0])
    gamma = 0.7
    mu = 2.0
    outcome = u - gamma * s
    prediction = mu - gamma * s
    np.testing.assert_allclose(outcome - prediction, u - mu, atol=1e-12)
    assert np.mean((outcome - prediction) ** 2) == pytest.approx(np.mean((u - mu) ** 2))


def write_sources(root):
    ids = pd.Index([f"{v}__skin.late.anagen" for v in ["a", "b", "c"]], name="cell_id")
    obs = pd.DataFrame({"cell_type": ["TAC-1"] * 3, "stage": ["skin.late.anagen"] * 3}, index=ids)
    original = root / "data/processed/mouse_skin"
    original.mkdir(parents=True)
    var = pd.DataFrame(index=[f"g{i}" for i in range(12)])
    x = sparse.csr_matrix(np.ones((3, 12), dtype=int))
    rna = ad.AnnData(x, obs=obs, var=var)
    rna.layers["counts"] = x.copy()
    rna.write_h5ad(original / "rna_exploratory.h5ad")
    ad.AnnData(x, obs=obs.copy(), var=var.copy()).write_h5ad(original / "atac_exploratory.h5ad")
    base = root / "data/interim/mouse_skin"
    (base / "phase2").mkdir(parents=True)
    (base / "phase2b").mkdir()
    obs.assign(partition=["train", "validation", "test"]).to_csv(
        base / "phase2/cell_partitions.csv"
    )
    pd.DataFrame({"gene_id": [f"g{i}" for i in range(10)]}).to_csv(
        base / "phase2b/selected_genes.csv", index=False
    )
    raw = root / "data/raw/mouse_skin/phase5a"
    raw.mkdir(parents=True)
    pd.DataFrame({"atac.bc": ["x", "y", "z"], "rna.bc": ["a", "b", "c"]}).to_csv(
        raw / "GSM4156597_skin_celltype.txt.gz", index=False, sep="\t"
    )
    source = ad.AnnData(x, obs=pd.DataFrame(index=["a", "b", "c"]), var=var.copy())
    source.layers["spliced"] = x.copy()
    source.layers["unspliced"] = x.copy()
    source.write_h5ad(raw / "hf_shareseq_rna.h5ad")
    return raw, ids, source


def test_validation_freeze_test_denial_and_test_fixture_adversary(tmp_path):
    raw, ids, source = write_sources(tmp_path)
    reader = SplicingInputs(tmp_path, raw)
    first = reader.read(ids[:1], purpose="fit")
    with pytest.raises(PermissionError):
        reader.read(ids[[2]], purpose="fit")
    with pytest.raises(PermissionError):
        reader.original_rna(ids[[2]], purpose="fit")
    with pytest.raises(PermissionError):
        reader.read(ids[[1]], purpose="frozen_validation")
    reader.frozen = True
    reader.read(ids[[1]], purpose="frozen_validation")
    with pytest.raises(PermissionError):
        reader.read(ids[[1]], purpose="fit")
    changed = source.layers["unspliced"].toarray()
    changed[2] *= 10000
    source.layers["unspliced"] = sparse.csr_matrix(changed)
    source.write_h5ad(raw / "hf_shareseq_rna.h5ad")
    second = SplicingInputs(tmp_path, raw).read(ids[:1], purpose="fit")
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a.toarray(), b.toarray())


def test_source_metadata_reader_ignores_published_QC_and_fitted_states(tmp_path):
    raw, _, source = write_sources(tmp_path)
    source.obs["initial_size_unspliced"] = [1, 2, 999999]
    source.var["fit_gamma"] = 100.0
    source.var["Accession"] = [f"id{i}" for i in range(12)]
    source.write_h5ad(raw / "hf_shareseq_rna.h5ad")
    obs, var = alignment_metadata(raw / "hf_shareseq_rna.h5ad")
    assert "initial_size_unspliced" not in obs and "fit_gamma" not in var
    assert var.Accession.iloc[0] == "id0"


def test_failed_scientific_gate_never_fits_predictive_models(tmp_path, config, monkeypatch):
    reader = SimpleNamespace(
        paired=SimpleNamespace(targets=[f"g{i}" for i in range(10)]),
        genes=pd.Index([f"g{i}" for i in range(9)]),
    )
    paths = {"tables": tmp_path}
    gate = {"status": "scientifically_blocked", "n_qualified": 0, "reason": "fewer_than_five_genes"}

    def prohibited(*args, **kwargs):
        raise AssertionError("Model training must not run")

    monkeypatch.setattr(VelocityLearning, "train", prohibited)
    assert (
        fit_prediction_models(
            reader, (None, None, None, None, None, None, None, gate), config, paths
        )
        is None
    )
    table = pd.read_csv(tmp_path / "per_gene_metrics.csv")
    assert set(table.gene_id) == set(reader.paired.targets)
    assert table.r2.isna().all() and table.mse.isna().all()


def test_prior_preservation_and_future_payload_guard(tmp_path):
    old = tmp_path / "src/old.py"
    old.parent.mkdir()
    old.write_text("# original\n")
    base = tmp_path / "data/interim/mouse_skin"
    for phase in ["phase3", "phase4"]:
        (base / phase).mkdir(parents=True)
        (base / phase / "experiment_manifest.json").write_text(
            json.dumps({"code": artifacts(tmp_path, [old])})
        )
    (base / "phase2b").mkdir()
    payload = base / "phase2b/test_targets.parquet"
    payload.write_bytes(b"synthetic test fixture")
    reference = base / "phase2b/reference_full.npz"
    reference.write_bytes(b"synthetic reference fixture")
    guard = Phase4Guard(tmp_path)
    try:
        before = previous_snapshot(tmp_path)
        verify_previous(tmp_path, before)
        for path in [payload, reference]:
            path.stat()
            with pytest.raises(PermissionError):
                path.read_bytes()
        old.write_text("# changed\n")
        with pytest.raises(ValueError, match="Prior"):
            verify_previous(tmp_path, before)
    finally:
        guard.close()
