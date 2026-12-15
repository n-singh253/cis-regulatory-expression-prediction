"""Cross-fitting and null-correction regressions."""

from types import SimpleNamespace

import numpy as np
import pytest

from cisreg.final_residual.baselines import Archives
from cisreg.final_residual.correction import NULL, candidate_delta, linear_path, select
from cisreg.final_residual.experiment import predict


def test_outer_correction_receives_only_cross_fitted_targets_and_correct_order():
    fit = {"ids": np.array(["c", "b"]), "y": np.array([[10.0], [20.0]])}
    forecasts = {
        ("a", "b"): {
            "fit_ids": ["c"],
            "fit_groups": ["c"],
            "held_ids": {"b": ["b"]},
            "predictions": {"ridge": {"b": np.array([[2.0]])}},
        },
        ("a", "c"): {
            "fit_ids": ["b"],
            "fit_groups": ["b"],
            "held_ids": {"c": ["c"]},
            "predictions": {"ridge": {"c": np.array([[1.0]])}},
        },
    }
    archive = SimpleNamespace(
        block=lambda _: {"fit": fit},
        forecasts=forecasts.__getitem__,
        folds=("a", "b", "c"),
        fold_ids={"a": {"a"}, "b": {"b"}, "c": {"c"}},
    )
    residuals, checks = Archives.residuals(archive, ("a",), "ridge")
    np.testing.assert_array_equal(residuals, [[9.0], [18.0]])
    assert [row["fit_groups"] for row in checks] == [["c"], ["b"]]
    forecasts[("a", "c")]["fit_ids"].append("c")
    with pytest.raises(ValueError, match="leaks"):
        Archives.residuals(archive, ("a",), "ridge")


def test_centered_atac_does_not_credit_constant_residual_shift():
    rng = np.random.default_rng(17)
    x = rng.normal(size=(55, 4))
    key = ("ridge", 0.1, 0.0)
    _, result = linear_path(x, np.full(len(x), 4.0), [key])
    np.testing.assert_allclose(result[key], 0, atol=1e-12)


def test_paired_delta_and_null_selection():
    y = np.array([2.0, 1.0, 3.0, 0.0])
    z = y - 0.6
    c = np.full((4, 2), 0.6)
    score = candidate_delta(y, z, c, np.array([0.0, 1.0]), 0.0)
    np.testing.assert_allclose(score, [0.0, 0.36 / np.var(y)])
    assert (
        select(np.array([[0.0, 0.02], [0.0, -0.01], [0.0, 0.02]]), [NULL, ("ridge", 0.1, 0.0, 1.0)])
        == 0
    )


def test_zero_strength_preserves_exact_baseline_in_both_families():
    base = np.array([[0.1], [0.7]])
    query = {"ids": np.array(["a", "b"]), "labels": np.array(["t", "t"]), "y": base}
    keys = [("ridge", family, "revised", "observed") for family in ("linear", "nonlinear")]
    settings = {k: {"candidate": NULL} for k in keys}
    pred = predict(settings, {k: {} for k in keys}, query, {"ridge": base}, 30, [17, 42, 73])
    for array in pred["predictions"].values():
        np.testing.assert_array_equal(array, base)
