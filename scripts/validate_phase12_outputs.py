"""Replay frozen Workstream 7 projection and independently verify cohort and gate evidence."""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from cisreg.data.phase3_inputs import test_file_stats
from cisreg.data.phase4_inputs import POPULATIONS, PairedMeasurements
from cisreg.data.phase9_targets import DownstreamGuard
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase12 import HIST, OUT, PHASE2B, WORK, projected


def validate(root):
    guard = DownstreamGuard(root)
    protected = test_file_stats(root)
    freeze = json.loads((WORK / "trajectory_freeze.json").read_text())
    manifest = json.loads((WORK / "experiment_manifest.json").read_text())
    assert artifacts_valid(root, manifest["inputs"] | manifest["code"] | freeze["artifacts"])
    for key, saved in manifest["paired_matrix_file_stats"].items():
        s = (root / key).stat()
        assert [s.st_size, s.st_mtime_ns, s.st_ino] == saved
    reader = PairedMeasurements(root)
    train = reader.selected_ids("train")
    val = reader.selected_ids("validation")
    assert list(train) == freeze["train_ids"] and list(val) == freeze["validation_ids"]
    assert len(train.intersection(val)) == 0 and (len(train), len(val)) == (3083, 660)
    with (WORK / "projection_state.pkl").open("rb") as f:
        embeddings, models = pickle.load(f)
    np.testing.assert_array_equal(embeddings.ids, train)
    rna_fit = embeddings.rna.model_
    assert not rna_fit.feature_ids_.isin(reader.targets).any()
    cfg = freeze["config"]
    assert 0 < rna_fit.hvg_mask_.sum() <= cfg["rna_hvgs"]
    table = pd.read_csv(OUT / "training_pseudotime.csv", index_col="cell_id")
    assert table.index.equals(train) and table.partition.eq("train").all()
    np.testing.assert_array_equal(table.cell_type, reader.partitions.loc[train].cell_type)
    result = json.loads((OUT / "trajectory_result.json").read_text())
    np.testing.assert_allclose(
        spearmanr(table.matched_rna, table.joint).statistic, result["rho_matched_joint"]
    )
    with np.load(HIST / "trajectory.npz") as historic:
        np.testing.assert_allclose(
            pd.Series(historic["pseudotime"], index=historic["ids"]).loc[train], table.historical
        )
    assert result["counts_access"][-2:] == [
        dict(
            operation="paired_counts",
            purpose="fit",
            n_cells=3083,
            partitions={"train": 3083},
            training_frozen=False,
        ),
        dict(
            operation="paired_counts",
            purpose="frozen_validation_projection",
            n_cells=660,
            partitions={"validation": 660},
            training_frozen=True,
        ),
    ]
    reader.frozen = guard.frozen = True
    rna, atac = reader.read(val, purpose="validation_projection_replay")
    geometry = embeddings.geometry(embeddings.scores(rna, atac, reader))
    replay = {}
    sensitivity = pd.read_csv(OUT / "trajectory_sensitivity.csv")
    held = pd.read_csv(OUT / "held_out_projection.csv")
    folds = pd.read_csv(PHASE2B / "reference_folds.csv", index_col="cell_id").reference_fold
    max_errors = {}
    root_id = result["root"]
    root_index = train.get_loc(root_id)
    for name, (model, t, _) in models.items():
        assert model.graph.shape == (len(train), len(train))
        assert (model.graph != model.graph.T).nnz == 0 and np.all(model.graph.diagonal() == 0)
        assert connected_components(model.graph)[0] == 1
        assert t[root_index] == 0 and np.isfinite(t).all()
        np.testing.assert_allclose(t, table[name])
        dpt, _, _, _ = model.time(root_index, cfg["seed"])
        np.testing.assert_allclose(t, dpt, atol=1e-6)
        expected = pd.read_csv(OUT / f"{name}_validation_pseudotime.csv", index_col="cell_id")
        query = projected(model, geometry, t, cfg, val)
        pd.testing.assert_frame_equal(expected[query.columns], query, rtol=1e-6, atol=1e-7)
        subset = projected(model, tuple(x[::3] for x in geometry), t, cfg, val[::3])
        pd.testing.assert_frame_equal(query.iloc[::3], subset, rtol=1e-6, atol=1e-7)
        assert query.pseudotime.between(0, 1).all()
        max_errors[name] = float(np.max(abs(expected.pseudotime - query.pseudotime)))
        replay[name] = {}
        for fold, group in held[held.method.eq(name)].groupby("fold"):
            assert group.cell_id.is_unique and set(group.cell_id) == set(folds.index[folds == fold])
            np.testing.assert_allclose(group.full_training_dpt, table.loc[group.cell_id, name])
            replay[name][int(fold)] = dict(
                rho=float(spearmanr(group.full_training_dpt, group.pseudotime).statistic),
                mae=float(np.mean(abs(group.full_training_dpt - group.pseudotime))),
                relative_support=float(group.reliable.mean()),
            )
        saved_sensitivity = sensitivity[sensitivity.method.eq(name)]
        assert len(saved_sensitivity) == 4 and saved_sensitivity.finite.eq(len(train)).all()
    joint_weights = models["joint"][0].atac_weight
    lower, upper = cfg["modality_atac_weight_bounds"]
    assert np.all((joint_weights >= lower) & (joint_weights <= upper))
    np.testing.assert_allclose(joint_weights, table.atac_weight)
    perm = pd.read_csv(WORK / "trajectory_permutation.csv").set_index("cell_id")
    assert perm.index.equals(train) and set(perm.permuted_atac_cell_id) == set(train)
    np.testing.assert_array_equal(perm.rna_state, perm.loc[perm.permuted_atac_cell_id].rna_state)
    limits = cfg["suitability"]
    stable = sensitivity.loc[sensitivity.method.eq("joint"), "rho_to_primary"]
    by_state = table.groupby("cell_type").joint.median()
    checks = {
        "root_component": np.isfinite(table.joint).mean() >= limits["minimum_root_component"],
        "separation": by_state[POPULATIONS[1]] - by_state[POPULATIONS[0]]
        >= limits["minimum_endpoint_separation"],
        "stability": stable.median() >= limits["minimum_median_stability"]
        and stable.min() >= limits["minimum_worst_stability"],
        "heldout_accuracy": all(
            f["rho"] >= limits["minimum_projection_rho"]
            and f["mae"] <= limits["maximum_projection_mae"]
            for f in replay["joint"].values()
        ),
        "neighbor_support": all(
            f["relative_support"] >= limits["minimum_reliable_fraction"]
            for f in replay["joint"].values()
        )
        and result["validation"]["joint"]["reliable"] / len(val)
        >= limits["minimum_reliable_fraction"],
        "finite_validation": result["validation"]["joint"]["finite"] == len(val),
    }
    assert checks == result["checks"] and all(checks.values()) == result["trajectory_gate"]
    downstream = json.loads((OUT / "downstream_status.json").read_text())
    if not result["trajectory_gate"]:
        assert downstream["status"] == "skipped_trajectory_gate"
        assert not downstream["joint_targets_created"] and downstream["models_fit"] == 0
    assert (
        not guard.blocked
        and not result["blocked_test_opens"]
        and protected == test_file_stats(root)
    )
    write_json(
        OUT / "verification.json",
        dict(
            status="passed",
            replay_max_abs_error=max_errors,
            independently_scored_projection=replay,
            graph_connectivity_and_frozen_alignment="passed",
            training_only_fit=True,
            protected_test_metadata_unchanged=True,
            protected_test_measurements_accessed=0,
            verified_preserved_file_count=manifest["historical_files_stat_checked"],
            gate_checks=checks,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        validate(Path.cwd())
