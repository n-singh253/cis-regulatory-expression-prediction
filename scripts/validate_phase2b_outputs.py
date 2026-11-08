"""Independent read-only scientific/artifact checks, with optional repository checks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset
from scipy.stats import spearmanr

from cisreg.analysis.stage2b import FrozenRNAProjection, load_reference, select_genes
from cisreg.analysis.trajectory import PseudotimeProjector
from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import log_normalize
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase2b import code_state


def validate(root, development=False):
    data = root / "data/interim/mouse_skin/phase2b"
    results = root / "results/phase2b"
    metadata = json.loads((data / "target_metadata.json").read_text())
    config = metadata["config"]
    preserved = json.loads((data / "preservation.json").read_text())
    assert artifacts_valid(root, preserved), "Protected raw/prior artifacts changed"
    partitions = pd.read_csv(
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id"
    )
    assignments = pd.read_csv(data / "development_assignments.csv", index_col="cell_id")
    selected = pd.read_csv(data / "selected_genes.csv")
    names = selected.gene_id.tolist()
    assert 5 <= len(names) <= 10 and len(set(names)) == len(names)
    assert (selected.detection_rate >= 0.05).all() and (selected.detection_count >= 50).all()
    assert (selected.binned_trend_amplitude >= 0.25).all()
    assert (selected.absolute_association >= 0.3).all()
    assert (selected.training_coverage >= 0.5).all()
    assert (selected.future_curve_variance >= 0.0001).all()
    assert assignments.index.is_unique and assignments.cell_type.isin(config["populations"]).all()
    assert set(metadata["training_ids"]) == set(
        assignments.index[assignments.partition.eq("train")]
    )
    assert not any("test" in entry["partitions"] for entry in metadata["access_log"])
    assert metadata["test_expression_accesses"] == 0
    recovery = root / "data/interim/mouse_skin/phase2a_recovery/tac1_to_hair_shaft"
    trajectory = np.load(recovery / "trajectory.npz", allow_pickle=False)
    training = assignments.loc[trajectory["ids"]]
    np.testing.assert_allclose(training.pseudotime, trajectory["pseudotime"], atol=1e-12)
    assert (
        metadata["primary_root_unchanged"]
        == json.loads((recovery / "result.json").read_text())["root"]
    )
    folds = pd.read_csv(data / "reference_folds.csv", index_col="cell_id").reference_fold
    assert folds.index.is_unique and set(folds.index) == set(training.index)
    assert set(folds) == set(range(5))
    models = {
        fold: load_reference(data / f"reference_{fold}.npz", config["reference"])
        for fold in [-1, 0, 1, 2, 3, 4]
    }
    ledger = json.loads((data / "reference_ledger.json").read_text())
    for entry in ledger:
        fold = entry["reference_fold"]
        expected = set(training.index if fold == -1 else folds.index[folds.ne(fold)])
        assert set(models[fold].cell_ids_) == set(entry["reference_ids"]) == expected
        assert not set(entry["excluded_query_ids"]) & expected
        assert np.array_equal(models[fold].gene_ids_, names)
        assert partitions.loc[list(expected)].partition.eq("train").all()
    source = root / "data/processed/mouse_skin/rna_exploratory.h5ad"
    obs, var = read_metadata(source)
    genes = pd.Index(var.index.to_numpy(dtype=str))
    # Re-read training counts only; test RNA is never reopened by this validator.
    with h5py.File(source, "r") as handle:
        counts = sparse_dataset(handle["layers/counts"])[obs.index.get_indexer(training.index)]
    actual_expression = log_normalize(counts, state="count_like")[
        :, genes.get_indexer(names)
    ].toarray()
    saved_expression = np.load(data / "training_expression.npz", allow_pickle=False)
    assert np.array_equal(saved_expression["genes"], names)
    np.testing.assert_array_equal(actual_expression, saved_expression["expression"])
    reproduced_selection, _, _ = select_genes(counts, genes, training, config)
    assert reproduced_selection.gene_id.tolist() == names
    np.testing.assert_allclose(
        reproduced_selection.pseudotime_association, selected.pseudotime_association, atol=1e-12
    )
    for model in models.values():
        positions = training.index.get_indexer(model.cell_ids_)
        np.testing.assert_array_equal(actual_expression[positions], model.expression_)
        np.testing.assert_allclose(
            training.pseudotime.to_numpy()[positions], model.times_, atol=1e-12
        )
    projected = FrozenRNAProjection(recovery / "training_features.npz").transform(counts, genes)
    np.testing.assert_allclose(projected, trajectory["scores"], atol=1e-5)
    projection_state = np.load(data / "projection_state.npz", allow_pickle=False)
    projector = PseudotimeProjector().fit(
        projection_state["scores"], projection_state["times"], projection_state["ids"]
    )
    assert projector.distance_threshold_ == float(projection_state["distance_threshold"])
    exclusion_state = np.load(data / "exclusion_features.npz", allow_pickle=False)
    assert not set(genes[exclusion_state["keep"]]) & set(names)
    assert np.array_equal(exclusion_state["training_ids"], training.index)
    diagnostic = pd.read_csv(data / "exclusion_assignments.csv", index_col="cell_id")
    assert diagnostic.index.equals(training.index)
    sensitivity = metadata["exclusion_sensitivity"]
    common = np.isfinite(diagnostic.exclusion_pseudotime_aligned)
    rho = spearmanr(
        diagnostic.pseudotime[common], diagnostic.exclusion_pseudotime_aligned[common]
    ).statistic
    assert np.isclose(rho, sensitivity["aligned_spearman"])
    assert sensitivity["root"]["root_rule"] == config["exclusion"]["root_rule"]
    partitions_to_check = ["train", "validation"] + ([] if development else ["test"])
    tables = []
    record = {}
    for partition in partitions_to_check:
        filename = "training" if partition == "train" else partition
        table = pd.read_parquet(data / f"{filename}_targets.parquet")
        expected = set(
            partitions.index[
                partitions.partition.eq(partition)
                & partitions.cell_type.isin(config["populations"])
            ]
        )
        assert set(table.cell_id) == expected
        assert (
            table.partition.eq(partition).all()
            and table.cell_type.isin(config["populations"]).all()
        )
        assert set(table.gene_id) == set(names)
        assert set(table.horizon) == set(config["horizons"])
        assert not table.duplicated(["cell_id", "gene_id", "horizon"]).any()
        assert len(table) == len(expected) * len(names) * len(config["horizons"])
        assert np.isfinite(table.current_expression).all()
        supported = table[table.supported]
        assert supported.eligible.all() and supported.projection_reliable.all()
        assert np.isfinite(supported[["future_expression", "delta_expression"]]).all().all()
        assert (supported.reference_count >= 30).all()
        assert (supported.effective_reference_count >= 20).all()
        assert (supported.left_reference_count >= 5).all() and (
            supported.right_reference_count >= 5
        ).all()
        assert (
            table.loc[~table.supported, ["future_expression", "delta_expression"]]
            .isna()
            .all()
            .all()
        )
        assert table.loc[~table.supported, "unsupported_reason"].str.len().gt(0).all()
        np.testing.assert_allclose(
            supported.delta_expression,
            supported.future_expression - supported.current_expression,
            atol=1e-12,
            rtol=0,
        )
        if partition == "train":
            assert np.array_equal(table.reference_fold, folds.loc[table.cell_id])
        else:
            assert table.reference_fold.eq(-1).all()
            query = np.load(data / f"{partition}_query_inputs.npz", allow_pickle=False)
            projected_query = projector.transform(query["scores"])
            expected_current = np.log1p(
                query["target_gene_counts"] * (10000 / query["library_totals"])[:, None]
            )
            unique = table.drop_duplicates("cell_id").set_index("cell_id").loc[query["ids"]]
            for column in ["pseudotime", "projection_distance", "projection_dispersion"]:
                np.testing.assert_allclose(unique[column], projected_query[column], atol=1e-12)
            assert np.array_equal(unique.eligible, projected_query.projection_reliable)
            for j, gene in enumerate(names):
                rows = table[table.gene_id.eq(gene) & np.isclose(table.horizon, 0.1)]
                rows = rows.set_index("cell_id").loc[query["ids"]]
                np.testing.assert_allclose(
                    rows.current_expression, expected_current[:, j], atol=1e-6
                )
        # Validate every frozen-reference prediction, including support and boundary decisions.
        for (fold, horizon), group in table.groupby(["reference_fold", "horizon"]):
            model = models[int(fold)]
            unique = group.drop_duplicates("cell_id").set_index("cell_id")
            support, future, _, _ = model.predict(unique.pseudotime, unique.branch, delta=horizon)
            expected_valid = support.supported.to_numpy() & unique.eligible.to_numpy()
            assert np.array_equal(unique.supported, expected_valid)
            for j, gene in enumerate(model.gene_ids_):
                rows = group[group.gene_id.eq(gene)].set_index("cell_id").loc[unique.index]
                np.testing.assert_allclose(
                    rows.future_expression[expected_valid],
                    future[expected_valid, j],
                    atol=1e-12,
                    rtol=0,
                )
        record[partition] = {
            "cells": len(expected),
            "gene_cell_horizon_rows": len(table),
            "supported_rows": len(supported),
        }
        tables.append(table)
    combined = pd.concat(tables)
    summary = pd.read_csv(results / "tables/target_support.csv")
    if not development:
        freeze = json.loads((data / "freeze_manifest.json").read_text())
        assert freeze["code"] == code_state(root)
        assert artifacts_valid(root, freeze["fitted_state"] | freeze["development_validation"])
        assert freeze["preservation"] == sha256(data / "preservation.json")
        completion = json.loads((data / "test_completion.json").read_text())
        assert completion["freeze_sha256"] == sha256(data / "freeze_manifest.json")
        assert artifacts_valid(root, completion["artifacts"])
        assert len(completion["access_log"]) == 1
        assert completion["access_log"][0]["training_frozen"]
        assert completion["access_log"][0]["partitions"] == {"test": len(expected)}
        summary = pd.concat([summary, pd.read_csv(results / "tables/test_support.csv")])
        assert (
            summary[summary.partition.eq("test")][["future_variance", "delta_variance"]]
            .isna()
            .all()
            .all()
        )
    for row in summary.itertuples():
        group = combined[
            combined.partition.eq(row.partition)
            & combined.gene_id.eq(row.gene_id)
            & np.isclose(combined.horizon, row.horizon)
        ]
        assert row.n_queries == len(group) and row.n_valid == group.supported.sum()
    figures = list((results / "figures").glob("*.png"))
    assert len(figures) == 9
    assert all(p.stat().st_size <= 5 * 1024**2 for p in results.rglob("*") if p.is_file())
    return {
        "status": "passed",
        "scope": "development" if development else "complete",
        "technical_counts": record,
        "preserved_artifacts": len(preserved),
        "figures": len(figures),
        "test_outcome_distributions_inspected": False,
        "models_trained": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    result = validate(root, development=args.development)
    output = (
        root
        / "results/phase2b/metrics"
        / ("development_validation.json" if args.development else "validation.json")
    )
    prior = json.loads(output.read_text()) if output.exists() else {}
    # Carry pre-test check evidence into final technical validation without rerunning fitting/test.
    development_path = output.parent / "development_validation.json"
    if not args.development and development_path.exists():
        prior = json.loads(development_path.read_text())
    result["checks"] = prior.get("checks", [])
    if args.checks:
        result["checks"] = []
        for command in [
            ["ruff", "check", "."],
            ["ruff", "format", "--check", "."],
            ["pytest"],
            ["pip", "check"],
        ]:
            completed = subprocess.run(
                [sys.executable, "-m", *command],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            result["checks"].append(
                {
                    "command": "python -m " + " ".join(command),
                    "returncode": completed.returncode,
                    "output": (completed.stdout + completed.stderr)[-14000:],
                }
            )
        if any(check["returncode"] for check in result["checks"]):
            result["status"] = "failed"
    write_json(output, result)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
