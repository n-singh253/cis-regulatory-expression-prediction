"""Independent Workstream 8A validation and frozen exploratory provenance."""

import json
import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import ReadGuard
from cisreg.data.phase10_inputs import HumanMeasurements, sha
from cisreg.features.phase4_rna import measured_outcomes
from cisreg.models.phase13_ridge import RidgePath
from cisreg.phase1 import artifacts, artifacts_valid, versions, write_json
from cisreg.phase13_mouse import read_json_file

ROOT = Path.cwd()
OUT = ROOT / "results/phase13"
WORK = ROOT / "data/interim/phase13"


def check_solver():
    rng = np.random.default_rng(731)
    features = rng.normal(size=(71, 13))
    features[:, 6] = 1
    features[:, 7] = features[:, 8]  # rank deficiency
    y = rng.normal(size=(71, 3))
    test = rng.normal(size=(19, 13))
    model = RidgePath(features, y, 7)
    scaler = StandardScaler().fit(features)
    x = scaler.transform(features)
    q = scaler.transform(test)
    for mode, pair in [
        ("extended", (1000.0, 1.0)),
        ("block", (0.01, 10.0)),
        ("block", (0.01, np.inf)),
        ("block", (0.01, 1.0)),
    ]:
        penalty, ratio = pair
        alpha = penalty * len(features) if mode == "block" else penalty
        scale = np.r_[np.ones(7), np.full(6, 1 / np.sqrt(ratio))]
        original = Ridge(alpha=alpha, solver="svd").fit(x * scale, y).predict(q * scale)
        coef = model.path([pair], mode)[pair][0]
        np.testing.assert_allclose(q @ coef + y.mean(axis=0), original, atol=1e-12)
        if np.isinf(ratio):
            assert not coef[7:].any()


def predictions(state, table):
    with np.load(state / "validation_predictions.npz", allow_pickle=False) as p:
        ids, genes, obs, fitted, keys = (p[k] for k in ("ids", "genes", "y", "predictions", "keys"))
    assert len(ids) == len(set(ids)) and np.isfinite(fitted).all()
    order = pd.MultiIndex.from_arrays(keys.T, names=["model", "strategy", "gene"])
    index = pd.Index(genes).get_indexer(keys[:, -1])
    y = obs[:, index]
    mse, variance = np.mean((fitted - y) ** 2, axis=0), np.var(y, axis=0)
    existing = table.set_index(order.names, verify_integrity=True).loc[order]
    np.testing.assert_allclose(existing.mse, mse, atol=1e-12)
    r2 = 1 - mse / np.where(variance > 1e-12, variance, np.nan)
    np.testing.assert_allclose(existing.r2, r2, atol=1e-12)
    return ids, genes, obs, order, fitted


def membership(state, path, reader):
    train, val = (reader.selected_ids(split) for split in ("train", "validation"))
    train_members = pd.read_csv(path / "train_membership.csv")
    val_members = pd.read_csv(path / "validation_membership.csv")
    for partition, table, roster in (
        ("train", train_members, train),
        ("validation", val_members, val),
    ):
        assert table.cell.is_unique and set(table.cell) == set(roster)
        assert (
            table.partition.eq(partition).all()
            and table.groupby("metacell").cell_type.nunique().max() == 1
        )
        np.testing.assert_array_equal(table.cell_type, reader.partitions.loc[table.cell].cell_type)
    train_units = set(train_members.metacell)
    assert train_units.isdisjoint(val_members.metacell)
    scope = read_json_file(state / "training_freeze.json")
    assert set(scope["fit_ids"]) == train_units
    return val_members


def independent_aggregate(member, ids, rna, atac, units):
    col = pd.Index(ids).get_indexer(member.cell)
    row = pd.Index(units).get_indexer(member.metacell)
    assert min(row) >= 0 and min(col) >= 0
    reducer = sparse.csr_matrix(
        (np.ones(len(member), dtype=np.int32), (row, col)), shape=(len(units), len(ids))
    )
    sums = [reducer @ layer for layer in (rna, atac)]
    for layer in sums:
        layer.sum_duplicates()
        layer.sort_indices()
    return sums


def check_mouse(path, state, reader, config, stage):
    table = pd.read_csv(path / "per_gene.csv")
    ids, genes, outcomes, keys, values = predictions(state, table)
    freeze = read_json_file(state / "training_freeze.json")
    if stage == "ridge":
        assert set(ids) == set(reader.selected_ids("validation"))
        assert artifacts_valid(ROOT, freeze["fitted"])
        record = read_json_file(path / "verification.json")
        assert record["phase4_original_max_r2_error"] <= 2e-6 and record["test_opens"] == []
        return {"phase4_original_within_tolerance": True, "validation_cells": len(ids)}
    assert artifacts_valid(ROOT, freeze["checkpoints"])
    assert freeze["training_measurements"][-1]["partitions"] == {"train": 3083}
    expected = set(freeze["fit_ids"])
    val = reader.selected_ids("validation")
    if stage == "panel":
        assert set(ids) == set(val)
        assert expected == set(reader.selected_ids("train"))
        panel = pd.read_csv(path / "frozen_panel.csv")
        np.testing.assert_array_equal(panel.gene, genes)
        assert len(genes) == config["panel_size"] and panel.gene.is_unique
        assert panel.unambiguous_annotation.all()
        assert panel.detection_hair_shaft.ge(config["panel_minimum_detection_each_state"]).all()
        assert panel.detection_tac1.ge(config["panel_minimum_detection_each_state"]).all()
    else:
        member = membership(state, path, reader)
        assert set(ids) == set(member.metacell)
    across = set()
    for f in freeze["folds"]:
        fit, query = set(f["fit_ids"]), set(f["query_ids"])
        assert fit.isdisjoint(query) and fit | query == expected and across.isdisjoint(query)
        across |= query
    assert across == expected
    for name, p in (
        ("train", state / "training_permutations.csv.gz"),
        ("validation", path / "validation_permutations.csv.gz"),
    ):
        frame = pd.read_csv(p)
        assert frame.rna_state.eq(frame.source_state).all()
        scope_ids = expected if name == "train" else set(ids)
        assert set(frame.cell) == scope_ids and set(frame.source_cell) == scope_ids
        by = ["scope", "block", "seed"] if name == "train" else ["seed"]
        for _, group in frame.groupby(by):
            assert group.cell.is_unique and set(group.cell) == set(group.source_cell)
    # Replay held-out feature construction and every saved linear checkpoint.
    from cisreg.phase13_aggregation import build

    a, b = reader.read(val, purpose="frozen_validation_replay")
    if stage != "panel":
        a, b = independent_aggregate(member, val, a, b, ids)
    else:
        np.testing.assert_array_equal(val, ids)
    np.testing.assert_allclose(
        measured_outcomes(a, reader.genes, genes.tolist()), outcomes, atol=1e-12
    )
    with (state / "preprocessing.pkl").open("rb") as f:
        model = pickle.load(f)
    assert not model[0].model_.feature_ids_.isin(genes).any()
    np.testing.assert_array_equal(model[0].ids_, freeze["fit_ids"])
    family = set()
    for model_name, _, gene in keys:
        family.add(
            (model_name, gene if model_name == "P" or model_name.startswith("PD-") else None)
        )
    projected, _ = build(model, a, b, ids, reader, genes.tolist(), config, 209458, family)
    maximum = 0.0
    for f in sorted((state / "checkpoints").glob("*.npz")):
        with np.load(f, allow_pickle=False) as ck:
            design = projected[str(ck["model"]), str(ck["model_gene"]) or None]
            yhat = ((design - ck["mean"]) / ck["scale"]) @ ck["coef"] + ck["intercept"]
            j = keys.get_indexer([(str(ck["model"]), str(ck["strategy"]), g) for g in ck["genes"]])
            assert min(j) >= 0
            maximum = max(maximum, float(np.max(abs(values[:, j] - yhat))))
    assert maximum < 1e-5, (stage, maximum)
    return {
        "max_checkpoint_replay_error": maximum,
        "prediction_units": len(ids),
        "training_fold_alignment": "passed",
        "aggregation_isolation": stage != "panel",
    }


def check_human():
    p = WORK / "human"
    out = OUT / "human"
    reader = HumanMeasurements(ROOT, p)
    split = read_json_file(p / "split.json")
    freeze = read_json_file(p / "freeze.json")
    assert sha(p / "model_registry.csv") == freeze["new_registry_sha256"]
    assert sha(p / "training_designs.joblib") == freeze["new_design_sha256"]
    old = ROOT / "data/interim/bone_marrow/phase10"
    original = joblib.load(old / "training_designs.joblib", mmap_mode="r")
    new = joblib.load(p / "training_designs.joblib", mmap_mode="r")
    for name, block in new["blocks"].items():
        for side in ("fit", "query"):
            for gene, designs in block[side].items():
                archived = original["blocks"][name][side][gene]
                for model, values in designs.items():
                    seed = model.rsplit("-", 1)[-1]
                    n_rna_depth = archived["H-depth"].shape[1]
                    np.testing.assert_array_equal(values[:, :n_rna_depth], archived["H-depth"])
                    np.testing.assert_array_equal(
                        values[:, n_rna_depth:], archived[f"H-global-perm-{seed}"][:, 30:]
                    )
    training_perm = pd.read_csv(old / "train_permutations.csv.gz")
    assert training_perm.state.eq(training_perm.source_state).all()
    np.testing.assert_array_equal(
        training_perm.donor, reader.meta.loc[training_perm.source_cell].DonorNumber
    )
    for line in (p / "measurement_access.jsonl").read_text().splitlines():
        access = json.loads(line)
        assert access["partition"] == "validation"
        assert set(access["ids"]) == set(split["cells"]["validation"])
    perm = pd.read_csv(out / "validation_permutation.csv.gz")
    np.testing.assert_array_equal(perm.donor, reader.meta.loc[perm.source_cell].DonorNumber)
    assert perm.state.eq(perm.source_state).all()
    cv = pd.read_csv(out / "donor_cv.csv")
    assert set(cv.fold) == set(split["donors"]["train"])
    assert set(cv.seed) == {17, 42, 73} and set(cv.candidate) == {"baseline", "faster_lr"}
    assert cv.groupby(["model", "gene"]).size().eq(36).all()
    with np.load(p / "predictions.npz", allow_pickle=False) as saved:
        ids = saved["cell_ids"]
        assert set(ids) == set(split["cells"]["validation"])
        assert set(reader.meta.loc[ids].DonorNumber) == {"donor4", "donor8"}
        per_gene = pd.read_csv(out / "per_gene.csv")
        model_gene = per_gene[per_gene.axis.eq("pooled")]
        y = saved["outcomes"][:, pd.Index(saved["genes"]).get_indexer(model_gene.gene)]
        diff = np.mean((y - saved["predictions"]) ** 2, axis=0)
        np.testing.assert_allclose(model_gene.mse, diff, atol=1e-12)
    return {
        "donor_boundary_and_preserved_depth": "passed",
        "validation_donors": ["donor4", "donor8"],
        "n_matched_control_refits": len(pd.read_csv(p / "model_registry.csv")),
    }


def main():
    check_solver()
    config_path = ROOT / "configs/phase13.yaml"
    config = yaml.safe_load(config_path.read_text())
    guard = ReadGuard(ROOT)
    reader = PairedMeasurements(ROOT)
    for name in ("ridge", "panel", "metacells", "human"):
        record = read_json_file(OUT / name / "stage_complete.json")
        assert record["config"] == config and record["protected_test_measurements_read"] == 0
    reader.frozen = guard.training_frozen = True
    result = {
        name: check_mouse(OUT / name, WORK / name, reader, config, name)
        for name in ("ridge", "panel")
    }
    result["metacells"] = {
        str(n): check_mouse(
            OUT / "metacells" / str(n), WORK / "metacells" / str(n), reader, config, "metacells"
        )
        for n in config["metacell_sizes"]
    }
    result["human"] = check_human()
    assert not guard.blocked
    write_json(
        OUT / "validation.json",
        dict(
            status="passed",
            stages=result,
            ridge_solver_reference="sklearn Ridge SVD with independent feature rescaling",
            protected_test_measurements_accessed=0,
        ),
    )
    sources = [
        config_path,
        ROOT / "src/cisreg/phase13.py",
        ROOT / "src/cisreg/models/phase13_ridge.py",
    ]
    sources.extend((ROOT / "src/cisreg").glob("phase13_*.py"))
    sources.extend((ROOT / "scripts").glob("*phase13*.py"))
    write_json(
        OUT / "manifest.json",
        dict(
            scope="exploratory measured expression only",
            config=config,
            versions=versions(),
            code_and_configuration=artifacts(ROOT, sources),
            frozen_inputs=artifacts(
                ROOT, [OUT / "panel/frozen_panel.csv", *WORK.rglob("*freeze.json")]
            ),
            development_measurement_files="frozen row and donor allowlists",
            stages_verified=list(result),
        ),
    )


if __name__ == "__main__":
    main()
