"""Regression checks for final-tuning selection, scoring, and checkpoint replay."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cisreg.final_tuning.ridge import SparseATAC, metric, one_se
from cisreg.models.phase13_ridge import RidgePath


def test_block_ridge_infinite_atac_is_exact_rna_ridge():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(45, 8))
    y = rng.normal(size=(45, 3)) + 7
    path = RidgePath(x, y, 4)
    beta, _ = path.path([(0.05, np.inf)], "block")[0.05, np.inf]
    baseline = Ridge(alpha=0.05 * len(y)).fit(StandardScaler().fit_transform(x[:, :4]), y)
    np.testing.assert_allclose(beta[:4].T, baseline.coef_, atol=1e-12)
    np.testing.assert_array_equal(beta[4:], 0)
    np.testing.assert_allclose(path.mean, baseline.intercept_)


def test_elastic_net_with_large_alpha_preserves_profiled_rna():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 7))
    y = x[:, [0]] * 2 + x[:, [5]] + 4
    profile = SparseATAC(x, y, 4)
    coef = profile.coefficients(100, 0.9)
    baseline = Ridge(alpha=0.05 * len(y)).fit(StandardScaler().fit_transform(x[:, :4]), y)
    np.testing.assert_allclose(coef[:4, 0], baseline.coef_.reshape(-1), atol=1e-12)
    np.testing.assert_array_equal(coef[4:], 0)


def test_fold_metric_preserves_negative_values_and_gene_variance_floor():
    y = np.array([[0, 1], [1, 1], [2, 1]], dtype=float)
    pred = np.stack([y + 2, y])
    r2, mse = metric(y, pred, 1e-6)
    np.testing.assert_allclose(r2, [[-5, np.nan], [1, np.nan]])
    np.testing.assert_allclose(mse, [[4, 4], [0, 0]])


def test_one_se_prefers_simpler_candidate_inside_best_fold_error():
    scores = np.array([[0.29, 0.31, 0.40], [0.31, 0.35, 0.28], [0.30, 0.33, 0.37]])
    assert one_se(scores, [0, 1, 2]) == 1


def test_structured_checkpoint_replays_using_fold_fitted_scalers():
    pytest.importorskip("torch")
    from cisreg.final_tuning.neural import candidate_space, fit, predict

    rng = np.random.default_rng(42)

    def data(n):
        x = rng.normal(size=(n, 30)).astype(np.float32)
        local = [
            {"promoter": x[:, [1]], "distal": x[:, [2, 3]], "weights": np.array([0.3, 0.7])}
            for _ in range(2)
        ]
        return {"rna": x, "depth": x[:, 4:8], "local": local, "y": x[:, :2].astype(float)}

    train, query = data(64), data(32)
    cfg = candidate_space("structured", {"seed": 42, "neural": {"structured_random": 0}})[0]
    args = ("struct-gate", "aggregate", cfg, 17, 3)
    replay = fit(train, None, *args, keep=True)["checkpoint"]
    teacher = fit(train, query, *args, keep=True)["metrics"]["prediction"]
    np.testing.assert_array_equal(predict(replay, query), teacher)
