"""Protected RNA, honest residual scopes, genomic controls and held-out adversaries."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cisreg.analysis.phase4_genomics import cis_mapping, parse_peaks, tss_coordinate
from cisreg.analysis.phase4_learning import Variant, fit_family
from cisreg.data.phase4_inputs import PairedMeasurements, Phase4Guard, preserve, verify_preservation
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.features.phase4_atac import ATACEngine, CisEngine, conditional_rank, derangement
from cisreg.features.phase4_rna import (
    RidgeFit,
    RNAContext,
    RNAEngine,
    best_alphas,
    context_log,
    measured_outcomes,
    ridge_grid,
)
from cisreg.phase1 import artifacts


@pytest.fixture
def config():
    result = yaml.safe_load(Path("configs/phase4.yaml").read_text())
    result["rna"] |= {"n_hvg": 20, "n_components": 4}
    result["atac"] |= {"n_components": 4}
    result["alpha_grid"] = [0.1, 10.0]
    return result


@pytest.fixture
def measurements():
    rng = np.random.default_rng(42)
    counts = sparse.csr_matrix(rng.poisson(0.8, size=(90, 60)))
    return (
        counts,
        pd.Index([f"g{i}" for i in range(60)]),
        ["g0", "g1"],
        np.array([f"c{i:03d}" for i in range(90)]),
    )


def test_protected_counts_do_not_change_context_pca_or_hvgs(measurements):
    x, genes, targets, ids = measurements
    adversary = x.toarray()
    adversary[:, :2] += np.arange(len(ids))[:, None] * 10000
    adversary = sparse.csr_matrix(adversary)
    a = RNAContext(20, 4).fit(x, genes, targets, ids)
    b = RNAContext(20, 4).fit(adversary, genes, targets, ids)
    np.testing.assert_array_equal(a.model_.hvg_mask_, b.model_.hvg_mask_)
    np.testing.assert_allclose(a.model_.pca_.components_, b.model_.pca_.components_, atol=1e-12)
    np.testing.assert_allclose(a.transform(x, genes), a.transform(adversary, genes), atol=0)
    assert not np.allclose(
        measured_outcomes(x, genes, targets), measured_outcomes(adversary, genes, targets)
    )
    assert sparse.issparse(context_log(x, genes, targets)[0])
    with pytest.raises(ValueError, match="order"):
        a.transform(x[:, ::-1], genes[::-1])


def test_full_library_outcome_scale_and_zero_context():
    x = sparse.csr_matrix([[0, 3, 1], [4, 0, 0], [0, 0, 0]])
    genes = ["a", "b", "c"]
    y = measured_outcomes(x, genes, ["a", "b"])
    np.testing.assert_allclose(y, [[0, np.log1p(7500)], [np.log1p(10000), 0], [0, 0]], atol=8e-7)
    _, keep, eligible = context_log(x, genes, ["a", "b"])
    assert list(keep) == [False, False, True] and list(eligible) == [True, False, False]
    with pytest.raises(ValueError, match="unique and measured"):
        measured_outcomes(x, genes, ["missing"])
    for bad in [-1, np.nan, np.inf, 0.5]:
        changed = x.astype(float).tolil()
        changed[0, 0] = bad
        with pytest.raises(ValueError):
            context_log(changed.tocsr(), genes, ["a"])


def test_ridge_grid_matches_separate_fits_and_training_scaling():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(45, 7))
    y = rng.normal(size=(45, 2))
    query = rng.normal(size=(9, 7))
    alphas = [0.01, 1.0, 100.0]
    batch = ridge_grid(x, y, query, alphas)
    scaler = StandardScaler().fit(x)
    for j in range(2):
        for k, alpha in enumerate(alphas):
            expected = (
                Ridge(alpha=alpha, solver="svd")
                .fit(scaler.transform(x), y[:, j])
                .predict(scaler.transform(query))
            )
            np.testing.assert_allclose(batch[:, j, k], expected, atol=1e-12)
    fit = RidgeFit(1).fit(x, y)
    before = fit.model_.coef_.copy()
    mean = fit.scaler_.mean_.copy()
    fit.predict(query * 1e6)
    np.testing.assert_array_equal(before, fit.model_.coef_)
    np.testing.assert_array_equal(mean, fit.scaler_.mean_)
    sx = sparse.csr_matrix(x)
    sparse_fit = RidgeFit(1, True).fit(sx, y)
    assert sparse.issparse(sparse_fit.scaler_.transform(sx))
    np.testing.assert_allclose(
        sparse_fit.predict(sparse.csr_matrix(query)), fit.predict(query), atol=3e-6
    )
    single = ridge_grid(sx, y[:, 0], sparse.csr_matrix(query), alphas, sparse_input=True)
    assert single.shape == (len(query), 1, len(alphas))
    np.testing.assert_allclose(single[:, 0, 1], fit.predict(query)[:, 0], atol=3e-6)


def test_ties_negative_metrics_and_increment(config):
    assert best_alphas([1, 1 + 1e-13], 1, config)[0] == 10
    score = regression_metrics([0, 1, 2], [10, 10, 10])
    assert score["r2"] < 0
    assert regression_metrics([1, 1, 1], [0, 0, 0])["r2_undefined_reason"] == "constant_target"
    y = np.array([0.0, 1.0, 3.0])
    p = np.array([0.1, 1.1, 2.7])
    q = np.array([0.2, 0.6, 2.9])
    a = regression_metrics(y, p)
    b = regression_metrics(y, q)
    np.testing.assert_allclose(a["r2"] - b["r2"], (b["mse"] - a["mse"]) / np.var(y))


def engine(path, measurements, config, changed=None):
    x, genes, targets, ids = measurements
    if changed is not None:
        x = changed
    path.mkdir()
    return RNAEngine(
        x,
        genes,
        targets,
        ids,
        np.tile(["TAC-1", "Hair Shaft-cuticle.cortex"], 45),
        measured_outcomes(x, genes, targets),
        config,
        path,
        np.arange(90) % 5,
    )


def test_nested_residuals_and_heldout_adversaries(tmp_path, measurements, config):
    a = engine(tmp_path / "a", measurements, config)
    train = np.arange(60)
    query = np.arange(60, 90)
    changed = measurements[0].toarray()
    changed[query] *= 17
    changed[query, 10:20] += 500
    changed[query, :2] += 10000
    b = engine(tmp_path / "b", measurements, config, sparse.csr_matrix(changed))
    fit_a = a.fit(train, 3)
    fit_b = b.fit(train, 3)
    np.testing.assert_allclose(fit_a[0].model_.coef_, fit_b[0].model_.coef_, atol=1e-12)
    np.testing.assert_array_equal(fit_a[1], fit_b[1])
    np.testing.assert_array_equal(a.context(train)[0].hvg_mask_, b.context(train)[0].hvg_mask_)
    residual_a = a.y[train] - a.oof(train, 3)
    residual_b = b.y[train] - b.oof(train, 3)
    np.testing.assert_allclose(residual_a, residual_b, atol=1e-12)
    assert not np.allclose(a.predict(train, query), b.predict(train, query))
    scopes = {
        item["scope"]: set(item["fit_ids"]) for item in a.ledger if item["kind"] == "RNA_context"
    }
    for item in a.ledger:
        assert not set(item["fit_ids"]) & set(a.ids[query])
        if item["kind"] == "RNA_ridge":
            for fold in item["cv"]:
                assert not scopes[fold["fit_scope"]] & set(fold["query_ids"])
                assert scopes[fold["fit_scope"]] | set(fold["query_ids"]) == set(item["fit_ids"])
    # Repeated seeded fits and OOF construction are deterministic and cache-consistent.
    np.testing.assert_array_equal(a.oof(train, 3), a.oof(train, 3))


def test_tss_strands_boundaries_and_unique_alternative_tss():
    assert tss_coordinate(1, 100, "+") == 0 and tss_coordinate(1, 100, "-") == 99
    with pytest.raises(ValueError):
        tss_coordinate(0, 100, "+")
    peaks = parse_peaks(["chr1:0-1", "chr1:2000-2001", "chr1:2001-2002", "chr1:9000-10000"])
    tss = pd.DataFrame(
        {
            "gene_id": ["a", "a"],
            "annotation_gene_id": ["id", "id"],
            "annotation_transcript_id": ["t1", "t2"],
            "chrom": ["chr1"] * 2,
            "strand": ["+"] * 2,
            "tss0": [0, 0],
        }
    )
    mapping, summary, _ = cis_mapping(
        peaks, tss, ["a"], {"chr1": 10000}, {"promoter_flank": 2000, "distal_distance": 250000}
    )
    assert list(mapping["a"]["promoter"]) == [0, 1]
    assert list(mapping["a"]["distal"]) == [2, 3] and summary.n_TSS.iloc[0] == 1
    tss.loc[1, "annotation_gene_id"] = "ambiguous"
    assert not cis_mapping(
        peaks, tss, ["a"], {"chr1": 10000}, {"promoter_flank": 2000, "distal_distance": 250000}
    )[0]
    with pytest.raises(ValueError):
        parse_peaks(["chr1:10-10"])


def test_conditional_peak_selection_ignores_heldout_rows():
    rng = np.random.default_rng(8)
    x = sparse.csr_matrix(rng.normal(size=(70, 8)) ** 2)
    residual = x[:50, 1].toarray().ravel()
    detected = np.full(8, 50)
    selected, _ = conditional_rank(x[:50], residual, detected, [f"p{i}" for i in range(8)], 10, 3)
    assert selected[0] == 1
    changed = x.toarray()
    changed[50:] *= 1e9
    altered, _ = conditional_rank(
        sparse.csr_matrix(changed[:50]), residual, detected, [f"p{i}" for i in range(8)], 10, 3
    )
    np.testing.assert_array_equal(selected, altered)
    zero, _ = conditional_rank(x[:50], np.zeros(50), detected, [f"p{i}" for i in range(8)], 10, 3)
    assert len(zero) == 0


def test_fold_local_cis_and_lsi_fits_reject_heldout_influence(tmp_path, config):
    first = cis_fixture(config)
    altered = first.counts.toarray()
    altered[70:, 10:30] += 10000
    second = CisEngine(
        sparse.csr_matrix(altered), first.peaks, first.frame, first.mapping, config, RNAEngine.key
    )
    rows = np.arange(70)
    residual = np.random.default_rng(7).normal(size=70)
    a = first.select(rows, "a", residual)
    b = second.select(rows, "a", residual)
    assert a == b
    xa = first.build(a, "PD")[rows]
    xb = second.build(b, "PD")[rows]
    fit_a = RidgeFit(10).fit(xa, residual)
    fit_b = RidgeFit(10).fit(xb, residual)
    np.testing.assert_array_equal(fit_a.model_.coef_, fit_b.model_.coef_)
    ids = np.array([f"c{i}" for i in range(90)])
    for name in ["a", "b"]:
        (tmp_path / name).mkdir()
    aa = ATACEngine(first.counts, first.peaks, ids, config, tmp_path / "a", RNAEngine.key).context(
        rows
    )[0]
    bb = ATACEngine(second.counts, first.peaks, ids, config, tmp_path / "b", RNAEngine.key).context(
        rows
    )[0]
    np.testing.assert_array_equal(aa.idf_, bb.idf_)
    np.testing.assert_allclose(aa.svd_.components_, bb.svd_.components_, atol=1e-12)


def test_sparse_hvg_family_executes_all_folds_without_shape_squeeze(tmp_path, measurements, config):
    rna = engine(tmp_path / "prep", measurements, config)
    for name in ["models", "selections", "cv"]:
        (tmp_path / name).mkdir()
    paths = {name: tmp_path / name for name in ["models", "selections", "cv"]}
    rows = np.arange(90)
    outer = rna.splits(rows, 5)
    # Ordinary HVG ridge does not consume nuisance residuals; supply explicit empty placeholders.
    records, cv = fit_family(
        Variant("R0-HVG", "hvg", "HVG"),
        rna,
        None,
        None,
        rows,
        outer,
        {f: None for f in range(-1, 5)},
        {},
        paths,
    )
    assert len(records) == 2 and len(cv) == len(config["alpha_grid"]) * 2
    assert all(row["status"] == "completed" for row in records)
    saved = np.load(paths["cv"] / "R0-HVG__-1.npz")
    assert saved["prediction"].shape == (90, 2) and np.isfinite(saved["prediction"]).all()


def cis_fixture(config):
    rng = np.random.default_rng(42)
    counts = sparse.csr_matrix(rng.poisson(0.6, size=(90, 120)))
    peaks = pd.Index([f"chr{1 if i < 60 else 2}:{1000 * i}-{1000 * i + 300}" for i in range(120)])
    frame = parse_peaks(peaks)
    mapping = {"a": {"promoter": np.array([0, 1, 2]), "distal": np.array([3, 4, 5, 6])}}
    return CisEngine(counts, peaks, frame, mapping, config, RNAEngine.key)


def test_random_counts_frequency_exclusion_and_unmatchable(config):
    cis = cis_fixture(config)
    rows = np.arange(70)
    residual = np.arange(70)
    spec = cis.select(rows, "a", residual)
    first = cis.matched(rows, spec, 42)
    second = cis.matched(rows, spec, 42)
    assert (
        first == second
        and len(first["promoter"]) == 3
        and len(first["distal"]) == len(spec["distal"])
    )
    assert not cis.exclude[first["promoter"] + first["distal"]].any()
    for match in first["matches"]:
        assert (
            match["source_detected"] / 2 <= match["random_detected"] <= match["source_detected"] * 2
        )
    cis.exclude[:] = True
    cis.buckets.clear()
    with pytest.raises(ValueError, match="faithful"):
        cis.matched(rows, spec, 42)


def test_promoter_sum_precedes_log_and_distal_exclusion(config):
    cis = cis_fixture(config)
    spec = cis.select(np.arange(90), "a", np.arange(90))
    actual = cis.build(spec, "P")[:, 0]
    counts = np.asarray(cis.counts[:, [0, 1, 2]].sum(axis=1)).ravel()
    total = np.asarray(cis.counts.sum(axis=1)).ravel()
    np.testing.assert_allclose(actual, np.log1p(10000 * counts / total), atol=1e-12)
    assert not set(spec["promoter"]) & set(spec["distal"])
    assert len(spec["distal"]) <= 50


def test_state_permutation_deranges_without_annotations_or_outcomes(tmp_path, config):
    rows = np.arange(7)
    labels = np.array([0, 0, 0, 1, 1, 1, 2])
    result = derangement(labels, rows, 42)
    np.testing.assert_array_equal(labels[result], labels)
    assert (result[:6] != rows[:6]).all() and result[-1] == 6
    cis = cis_fixture(config)
    ids = np.array([f"c{i}" for i in range(90)])
    engine = ATACEngine(cis.counts, cis.peaks, ids, config, tmp_path, RNAEngine.key)
    scores = np.random.default_rng(42).normal(size=(90, 4))
    first = engine.permute(np.arange(70), scores, 0)
    adversary = scores.copy()
    adversary[70:] *= 1e9
    np.testing.assert_array_equal(first, engine.permute(np.arange(70), adversary, 0))
    assert set(first) == set(range(70))


def write_paired(root, *, shuffle=True):
    source = root / "data/processed/mouse_skin"
    source.mkdir(parents=True)
    base = root / "data/interim/mouse_skin"
    (base / "phase2").mkdir(parents=True)
    (base / "phase2b").mkdir()
    ids = pd.Index(["a", "b", "c", "d"], name="cell_id")
    obs = pd.DataFrame(
        {
            "cell_type": ["TAC-1", "Hair Shaft-cuticle.cortex", "TAC-1", "TAC-1"],
            "stage": ["late"] * 4,
        },
        index=ids,
    )
    rna = ad.AnnData(
        sparse.csr_matrix(np.arange(1, 49).reshape(4, 12)),
        obs=obs,
        var=pd.DataFrame(index=[f"g{i}" for i in range(12)]),
    )
    rna.layers["counts"] = rna.X.copy()
    atac = ad.AnnData(
        sparse.csr_matrix(np.arange(1, 21).reshape(4, 5)),
        obs=obs.copy(),
        var=pd.DataFrame(index=[f"p{i}" for i in range(5)]),
    )
    rna.write_h5ad(source / "rna_exploratory.h5ad")
    if shuffle:
        atac = atac[[2, 0, 3, 1]].copy()
    atac.write_h5ad(source / "atac_exploratory.h5ad")
    obs.assign(partition=["train", "validation", "test", "excluded"]).to_csv(
        base / "phase2/cell_partitions.csv"
    )
    pd.DataFrame({"gene_id": [f"g{i}" for i in range(10)]}).to_csv(
        base / "phase2b/selected_genes.csv", index=False
    )
    return source, base, rna, atac


def test_paired_shuffling_freeze_and_denied_test_access(tmp_path):
    _, _, rna, atac = write_paired(tmp_path)
    loader = PairedMeasurements(tmp_path)
    counts, access = loader.read(["a"], purpose="fit")
    np.testing.assert_array_equal(counts.toarray(), rna.X[[0]].toarray())
    np.testing.assert_array_equal(access.toarray(), atac["a"].X.toarray())
    for ids in [["c"], ["d"]]:
        with pytest.raises(PermissionError):
            loader.read(ids, purpose="fit")
    with pytest.raises(ValueError):
        loader.read(["a", "a"], purpose="fit")
    with pytest.raises(PermissionError):
        loader.selected_ids("test")
    with pytest.raises(PermissionError):
        loader.read(["b"], purpose="frozen_validation")
    loader.frozen = True
    loader.read(["b"], purpose="frozen_validation")
    with pytest.raises(PermissionError):
        loader.read(["b"], purpose="fit")


def test_paired_missing_duplicate_or_conflicting_metadata(tmp_path):
    source, _, _, atac = write_paired(tmp_path)
    bad = atac.copy()
    bad.obs["cell_type"] = bad.obs.cell_type.astype(str)
    bad.obs.loc["a", "cell_type"] = "wrong"
    bad.write_h5ad(source / "atac_exploratory.h5ad")
    with pytest.raises(ValueError, match="Conflicting"):
        PairedMeasurements(tmp_path)
    bad = atac.copy()
    bad.obs_names = ["a"] * 4
    bad.write_h5ad(source / "atac_exploratory.h5ad")
    with pytest.raises(ValueError, match="Duplicate"):
        PairedMeasurements(tmp_path)
    bad = atac.copy()
    del bad.obs["stage"]
    bad.write_h5ad(source / "atac_exploratory.h5ad")
    with pytest.raises(ValueError, match="Missing"):
        PairedMeasurements(tmp_path)


def test_guard_and_prior_artifact_preservation(tmp_path):
    base = tmp_path / "data/interim/mouse_skin/phase2b"
    base.mkdir(parents=True)
    protected = [
        base / "test_targets.parquet",
        base / "training_targets.parquet",
        base / "reference_full.npz",
    ]
    for file in protected:
        file.write_bytes(b"synthetic payload")
    guard = Phase4Guard(tmp_path)
    try:
        for file in protected:
            file.stat()
            with pytest.raises(PermissionError):
                file.read_bytes()
        phase3 = base.parent / "phase3"
        phase3.mkdir()
        source = tmp_path / "src/old.py"
        source.parent.mkdir()
        source.write_text("# preserved code\n")
        (phase3 / "experiment_manifest.json").write_text(
            json.dumps({"code": artifacts(tmp_path, [source])})
        )
        report = tmp_path / "reports/interim/old.md"
        report.parent.mkdir(parents=True)
        report.write_text("original")
        record = preserve(tmp_path)
        verify_preservation(tmp_path, record)
        report.write_text("changed")
        with pytest.raises(ValueError, match="prior code/result/report"):
            verify_preservation(tmp_path, record)
    finally:
        guard.close()


def test_synthetic_test_measurements_cannot_change_permitted_training_reads(tmp_path):
    source, _, rna, atac = write_paired(tmp_path)
    original = PairedMeasurements(tmp_path).read(["a"], purpose="fit")
    values = rna.layers["counts"].toarray()
    values[2] *= 100000
    rna.layers["counts"] = sparse.csr_matrix(values)
    rna.X = rna.layers["counts"].copy()
    rna.write_h5ad(source / "rna_exploratory.h5ad")
    values = atac.X.toarray()
    values[atac.obs_names.get_loc("c")] *= 100000
    atac.X = sparse.csr_matrix(values)
    atac.write_h5ad(source / "atac_exploratory.h5ad")
    changed = PairedMeasurements(tmp_path).read(["a"], purpose="fit")
    for before, after in zip(original, changed, strict=True):
        np.testing.assert_array_equal(before.toarray(), after.toarray())
