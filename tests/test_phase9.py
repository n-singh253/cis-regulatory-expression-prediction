"""Downstream CV leakage and matched feature construction checks."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from cisreg.analysis.stage2b import BRANCH
from cisreg.analysis.targets import KernelReference
from cisreg.data.phase6_inputs import GENES
from cisreg.data.phase9_features import design
from cisreg.data.phase9_targets import DownstreamGuard, nested_targets


def test_outer_query_expression_cannot_modify_nested_fit_labels(tmp_path):
    n = 250
    ids = np.array([f"cell{i}" for i in range(n)])
    time = np.linspace(0, 1, n)
    folds = np.arange(n) % 5
    cells = pd.DataFrame({"partition": "train", "pseudotime": time, "branch": BRANCH}, index=ids)
    y = np.tile(time[:, None], (1, len(GENES)))
    ref_params = {
        "bandwidth": 0.15,
        "minimum_cells": 6,
        "minimum_effective": 3,
        "minimum_each_side": 2,
    }
    support = time < 0.85
    labels = {0.1: {"cells": cells, "mask": support}}
    run = []
    for k in range(2):
        current = y.copy()
        if k:
            current[folds == 0] += 100
        work = tmp_path / str(k)
        work.mkdir()
        np.savez(work / "training_expression.npz", ids=ids, expression=current)
        archive = SimpleNamespace(
            data=work,
            training_ids=ids,
            config={"reference": ref_params},
            reference=lambda f, current=current: KernelReference(**ref_params).fit(
                cells[folds != f], current[folds != f], GENES
            ),
        )
        result, _ = nested_targets(archive, labels, ids, current, folds, [0.1], work)
        run.append(result[0.1][0])
    for key in run[0]:
        np.testing.assert_array_equal(run[0][key], run[1][key])
    assert not (run[0]["fit"] & run[0]["query"]).any()
    assert run[0]["fit"].sum() > 100


def test_control_shuffles_only_atac_with_same_current_input():
    pcs = np.arange(120).reshape(4, 30)
    x = np.column_stack([pcs, [1, 2, 3, 4], [5, 6, 7, 8]])
    current = np.arange(40).reshape(4, 10)
    state = np.array([0, 0, 1, 1])
    inputs = {"RNA": pcs, "PD": x}
    expected = design("D-R0", ("RNA", None, -1), inputs, 2, current, state, 0)
    observed = design("PD-perm", ("PD", "distal_permuted", 503), inputs, 2, current, state, 0)
    np.testing.assert_array_equal(observed[:, :31], expected)
    np.testing.assert_array_equal(observed[:, 31], x[:, 30])
    np.testing.assert_array_equal(observed[:, -1], [6, 5, 8, 7])
    np.testing.assert_array_equal(
        design("D-R0-no-current", ("RNA", None, -1), inputs, 2, current, state, 0), pcs
    )


def test_downstream_obeys_frozen_test_and_validation_boundaries(tmp_path):
    d = tmp_path / "data/interim/mouse_skin/phase2b"
    d.mkdir(parents=True)
    test_file, val_file = d / "test_targets.parquet", d / "validation_targets.parquet"
    for f in [test_file, val_file]:
        f.write_text("fixture")
    guard = DownstreamGuard(tmp_path)
    try:
        with pytest.raises(PermissionError):
            val_file.read_bytes()
        guard.frozen = True
        assert val_file.read_text() == "fixture"
        with pytest.raises(PermissionError):
            test_file.read_text()
    finally:
        guard.close()
