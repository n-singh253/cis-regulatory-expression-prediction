"""Ridge correctness, explicit inputs, fold isolation and held-out adversaries."""

import pickle
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from cisreg.analysis.stage2b import BRANCH
from cisreg.analysis.targets import KernelReference
from cisreg.data.phase3_inputs import Phase3Inputs, TestContentGuard, target_arrays
from cisreg.data.phase3_inputs import test_file_stats as file_stats
from cisreg.data.preprocess import log_normalize
from cisreg.evaluation.phase3_metrics import model_comparison, regression_metrics, summarize_metrics
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.models.phase3_baselines import (
    MODELS,
    BaselineRegressor,
    FeatureBatch,
    choose_parameters,
)
from cisreg.phase1 import artifacts


@pytest.fixture
def batch():
    rng = np.random.default_rng(42)
    return FeatureBatch(
        np.array([f"c{i}" for i in range(100)]),
        rng.normal(size=100),
        np.linspace(0, 1, 100),
        rng.normal(size=(100, 5)),
        "train",
    )


def test_ridge_matches_sklearn_and_scaling_is_training_only(batch):
    y = 0.7 * batch.pseudotime - batch.current
    fit = BaselineRegressor("M2", alpha=10).fit(batch, y)
    raw = np.column_stack([batch.current, batch.pcs])
    scaler = StandardScaler().fit(raw)
    expected = Ridge(alpha=10, solver="svd").fit(scaler.transform(raw), y)
    np.testing.assert_allclose(fit.regressor_.coef_, expected.coef_, atol=1e-12)
    np.testing.assert_allclose(
        fit.predict(batch), expected.predict(scaler.transform(raw)), atol=1e-12
    )
    mean = fit.scaler_.mean_.copy()
    validation = FeatureBatch(
        batch.ids, batch.current * 1000, batch.pseudotime, batch.pcs * 30, "validation"
    )
    fit.predict(validation)
    np.testing.assert_array_equal(mean, fit.scaler_.mean_)
    with pytest.raises(ValueError, match="training"):
        fit.fit(validation, y)


@pytest.mark.parametrize("model", MODELS)
def test_model_reproducibility_serialization_and_original_target_scale(batch, model):
    y = np.sin(3 * batch.pseudotime) - batch.current
    fit = BaselineRegressor(model, alpha=0.01, knots=5).fit(batch, y)
    restored = pickle.loads(pickle.dumps(fit))
    np.testing.assert_array_equal(restored.predict(batch), fit.predict(batch))
    if model == "M4":
        assert abs(fit.current_coefficient() + 1) < 0.01
        assert np.mean((fit.predict(batch) - y) ** 2) < 0.0001
    if model == "M0":
        np.testing.assert_array_equal(fit.predict(batch), np.full(100, y.mean()))


def test_cv_pooled_mse_selection_and_ties(batch):
    config = yaml.safe_load(Path("configs/phase3.yaml").read_text())
    folds = np.arange(100) % 5
    fold_pcs = {f: batch.pcs for f in range(5)}
    y = 0.4 * batch.current + np.sin(batch.pseudotime * 5)
    chosen, scores = choose_parameters("M1", batch, y, folds, fold_pcs, config)
    manual = []
    for alpha in config["alpha_grid"]:
        sse = 0
        for fold in range(5):
            train, query = folds != fold, folds == fold
            fit = BaselineRegressor("M1", alpha=alpha).fit(batch.subset(train), y[train])
            residual = fit.predict(batch.subset(query)) - y[query]
            sse += residual @ residual
        manual.append((sse / 100, alpha))
    assert chosen["alpha"] == min(manual)[1]
    assert set(scores.fold) == {-1, 0, 1, 2, 3, 4}
    tied, _ = choose_parameters("M3-spline", batch, np.zeros(100), folds, fold_pcs, config)
    assert tied == {"alpha": 1000.0, "knots": 3}


def test_predictor_contract_rejects_labels_test_and_duplicate_ids(batch):
    with pytest.raises(TypeError):
        FeatureBatch(
            batch.ids,
            batch.current,
            batch.pseudotime,
            batch.pcs,
            "train",
            future_expression=np.zeros(100),
        )
    with pytest.raises(ValueError, match="Test"):
        FeatureBatch(batch.ids, batch.current, batch.pseudotime, batch.pcs, "test")
    with pytest.raises(ValueError, match="identities"):
        FeatureBatch(np.repeat("a", 100), batch.current, batch.pseudotime, batch.pcs, "train")
    validation = FeatureBatch(batch.ids, batch.current, batch.pseudotime, batch.pcs, "validation")
    with pytest.raises(ValueError, match="training"):
        choose_parameters("M1", validation, np.zeros(100), np.arange(100) % 5, {}, {})


def test_metrics_negative_r2_and_undefined_reasons():
    y, p = np.array([1.0, 2.0, 4.0, 5.0]), np.array([-10.0, -20.0, -30.0, -40.0])
    values = regression_metrics(y, p)
    assert values["r2"] < 0 and values["r2"] == r2_score(y, p)
    assert values["mse"] == np.mean((y - p) ** 2) and values["mae"] == np.mean(np.abs(y - p))
    constant = regression_metrics(y, np.zeros(4))
    assert (
        constant["pearson"] is None
        and constant["correlation_undefined_reason"] == "constant_prediction"
    )
    constant = regression_metrics(np.ones(4), np.zeros(4))
    assert constant["r2"] is None and constant["r2_undefined_reason"] == "constant_target"


def small_targets():
    return pd.DataFrame(
        [
            {
                "cell_id": f"c{i}",
                "gene_id": gene,
                "partition": "train",
                "cell_type": "TAC-1",
                "horizon": 0.1,
                "supported": True,
                "eligible": True,
                "branch": BRANCH,
                "reference_fold": i % 5,
                "pseudotime": i / 10,
                "current_expression": float(i),
                "future_expression": float(i) + 0.2,
                "delta_expression": 0.2,
            }
            for i in range(10)
            for gene in ["a", "b"]
        ]
    )


def test_target_identity_alignment_support_and_arithmetic():
    table = small_targets()
    ids, arrays = target_arrays(
        table.sample(frac=1, random_state=42), ["b", "a"], "train", expected_cells=10
    )
    assert list(ids) == [f"c{i}" for i in range(10)]
    np.testing.assert_allclose(
        arrays["future_expression"] - arrays["current_expression"], arrays["delta_expression"]
    )
    with pytest.raises(ValueError, match="Duplicate"):
        target_arrays(pd.concat([table, table.iloc[:1]]), ["a", "b"], "train", expected_cells=10)
    changed = table.copy()
    changed.loc[0, "supported"] = False
    with pytest.raises(ValueError, match="Support"):
        target_arrays(changed, ["a", "b"], "train", expected_cells=10)
    with pytest.raises(ValueError, match="partition"):
        target_arrays(table, ["a", "b"], "validation", expected_cells=10)


def test_test_payload_open_denied_and_metadata_stat_allowed(tmp_path):
    base = tmp_path / "data/interim/mouse_skin/phase2b"
    base.mkdir(parents=True)
    target = base / "test_targets.parquet"
    target.write_bytes(b"sentinel")
    metadata = base / "test_completion.json"
    metadata.write_text("{}")
    guard = TestContentGuard(tmp_path)
    try:
        with pytest.raises(PermissionError, match="test artifact"):
            target.read_bytes()
        assert file_stats(tmp_path)[str(target.relative_to(tmp_path))]["bytes"] == 8
        assert metadata.read_text() == "{}"
        reader = Phase3Inputs.__new__(Phase3Inputs)
        with pytest.raises(PermissionError, match="Test"):
            reader.targets("test")
        reader.frozen = False
        with pytest.raises(PermissionError, match="Freeze"):
            reader.targets("validation")
    finally:
        guard.close()
    assert len(guard.blocked) == 1


def test_matched_metric_comparisons_and_aggregation():
    rows = [
        {
            "experiment": "primary",
            "task": task,
            "gene_id": gene,
            "model": model,
            "r2": value,
            "mse": 1 - value,
            "mae": 0.5,
        }
        for task in ["future_expression", "delta_expression"]
        for gene in ["a", "b"]
        for model, value in [("M1", -0.3), ("M2", 0.1), ("M4", 0.9)]
    ]
    comparison = model_comparison(pd.DataFrame(rows))
    np.testing.assert_allclose(comparison.loc[comparison.model.eq("M2"), "r2_gain_vs_M1"], 0.4)
    summary = summarize_metrics(pd.DataFrame(rows))
    assert len(summary) == 6 and summary.n_genes.eq(2).all()
    assert summary[summary.model.eq("M1")].mean_r2.eq(-0.3).all()


def test_heldout_expression_and_label_mutations_leave_training_fits_unchanged(tmp_path):
    rng = np.random.default_rng(2)
    source = tmp_path / "data/processed/mouse_skin/rna_exploratory.h5ad"
    source.parent.mkdir(parents=True)
    obj = ad.AnnData(sparse.csr_matrix(rng.poisson(1, (110, 80)).astype(np.float32)))
    obj.obs_names = [f"c{i:03}" for i in range(110)]
    obj.var_names = [f"g{i}" for i in range(80)]
    obj.obs["cell_type"] = "TAC-1"
    obj.layers["counts"] = obj.X.copy()
    obj.write_h5ad(source)
    split = tmp_path / "data/interim/mouse_skin/phase2/cell_partitions.csv"
    split.parent.mkdir(parents=True)
    partitions = pd.DataFrame(
        {"partition": ["train"] * 80 + ["validation"] * 20 + ["test"] * 10, "cell_type": "TAC-1"},
        index=obj.obs_names,
    )
    partitions.to_csv(split, index_label="cell_id")
    config = yaml.safe_load(Path("configs/phase3.yaml").read_text())
    ids = obj.obs_names[:80]
    heldout_labels = rng.normal(size=30)

    def derive():
        reader = Phase3Inputs(tmp_path)
        counts = reader.counts(ids, "fit")
        fit = TrainingRNAFeatures(n_hvg=40, n_components=5, excluded_genes=["g0", "g1"]).fit(
            counts, obj.var_names, ids
        )
        current = log_normalize(counts, state="count_like")[:, :2].toarray()
        time = np.linspace(0, 1, 80)
        batch = FeatureBatch(
            ids, current[:, 0], time, fit.transform(counts, obj.var_names), "train"
        )
        folds, local = np.arange(80) % 5, {}
        for fold in range(5):
            keep = folds != fold
            fitted = TrainingRNAFeatures(n_hvg=40, n_components=5, excluded_genes=["g0", "g1"]).fit(
                counts[keep], obj.var_names, ids[keep]
            )
            local[fold] = fitted.transform(counts, obj.var_names)
        y = time - current[:, 0]
        chosen, _ = choose_parameters("M2", batch, y, folds, local, config)
        model = BaselineRegressor("M2", **chosen).fit(batch, y)
        cells = pd.DataFrame(
            {"partition": "train", "branch": BRANCH, "pseudotime": time}, index=ids
        )
        reference = KernelReference().fit(cells, current, ["g0", "g1"])
        return fit, chosen, model, reference

    first = derive()
    with h5py.File(source, "r+") as handle:
        matrix = handle["layers/counts"]
        start = int(matrix["indptr"][80])
        matrix["data"][start:] = matrix["data"][start:] * 100 + 37
    heldout_labels[:] = 10000
    second = derive()
    np.testing.assert_array_equal(first[0].transformer_.hvg_mask_, second[0].transformer_.hvg_mask_)
    np.testing.assert_allclose(
        first[0].transformer_.pca_.components_, second[0].transformer_.pca_.components_, atol=1e-6
    )
    assert first[1] == second[1]
    np.testing.assert_allclose(first[2].regressor_.coef_, second[2].regressor_.coef_, atol=1e-10)
    np.testing.assert_array_equal(first[2].scaler_.mean_, second[2].scaler_.mean_)
    np.testing.assert_array_equal(first[3].expression_, second[3].expression_)
    reader = Phase3Inputs(tmp_path)
    with pytest.raises(PermissionError, match="Test"):
        reader.counts(obj.obs_names[-1:], "fit")


def test_frozen_reference_sensitivity_and_prior_artifact_preservation(tmp_path, batch):
    time = batch.pseudotime
    cells = pd.DataFrame(
        {"partition": "train", "branch": BRANCH, "pseudotime": time}, index=batch.ids
    )
    expression = np.column_stack([np.sin(time) + 1, np.cos(time) + 1])
    reference = KernelReference(minimum_cells=2, minimum_effective=1, minimum_each_side=1).fit(
        cells, expression, ["a", "b"]
    )
    before = reference.expression_.copy()
    support, future, _, _ = reference.predict(time, [BRANCH] * len(time), delta=0.1)
    valid = support.supported.to_numpy()
    np.testing.assert_allclose((future - expression)[valid], future[valid] - expression[valid])
    np.testing.assert_array_equal(reference.expression_, before)
    assert not support.supported.iloc[-1]
    original = tmp_path / "prior.txt"
    original.write_text("frozen")
    snapshot = artifacts(tmp_path, [original])
    fit = BaselineRegressor("M1").fit(batch, -batch.current)
    with (tmp_path / "model.pkl").open("wb") as handle:
        pickle.dump(fit, handle)
    assert artifacts(tmp_path, [original]) == snapshot
