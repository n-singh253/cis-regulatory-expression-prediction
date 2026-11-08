"""Independently validate recovery selection accounting, gates, identifiers and preservation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.analysis.recovery import population_roots
from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import log_normalize
from cisreg.phase1 import artifacts_valid, write_json


def validate(root):
    data = root / "data/interim/mouse_skin/phase2a_recovery"
    results = root / "results/phase2a_recovery"
    protocol = json.loads((data / "protocol.json").read_text())
    result = json.loads((results / "metrics/recovery_results.json").read_text())
    snapshot = json.loads((data / "preservation.json").read_text())
    assert artifacts_valid(root, snapshot), "An original experiment or source artifact changed"
    config = protocol["config"]
    original = root / "data/interim/mouse_skin/phase2"
    old_config = json.loads((original / "protocol.json").read_text())["config"]
    assert config["gate"] == old_config["gate"]
    assert config["gate"]["minimum_population_separation"] == 0.15
    assert config["gate"]["minimum_median_stability"] == 0.8
    assert config["gate"]["minimum_stability"] == 0.6
    assert len(config["experiments"]) == len(result["experiments"]) == 8
    assert [e["name"] for e in config["experiments"]] == [
        e["experiment"] for e in result["experiments"]
    ]
    partitions = pd.read_csv(original / "cell_partitions.csv", index_col="cell_id")
    assert sha256(original / "cell_partitions.csv") == result["test_partition_sha256"]
    assert all(set(entry["partitions"]) == {"train"} for entry in result["access_log"])
    assert not result["targets_generated"]
    assert not list(data.rglob("*target*.parquet"))
    assert all(
        result["audit"][key]
        for key in [
            "branch_mask_exactly_reproduced",
            "absorption_probabilities_reproduced",
            "all_primary_ids_reconciled",
            "original_root_ids_reproduced",
        ]
    )
    audit = pd.read_csv(results / "tables/cell_selection_audit.csv")
    for population in ["TAC-1", "TAC-2", "Hair Shaft-cuticle.cortex", "IRS", "Medulla"]:
        original_count = audit[
            (audit.population.eq(population)) & audit.stage.eq("available")
        ].n_cells.iloc[0]
        assert partitions.cell_type.eq(population).sum() == original_count
        split_counts = audit[
            (audit.population.eq(population))
            & audit.stage.isin(["training_split", "validation_split", "test_split"])
        ]
        assert split_counts.n_cells.sum() == original_count
    test_audit = audit[
        audit.partition.eq("test")
        & audit.stage.isin(
            [
                "joint_graph_available",
                "branch_filter",
                "root_component",
                "projection_eligibility",
                "final_trajectory",
            ]
        )
    ]
    assert test_audit.n_cells.isna().all() and not test_audit.operation_applied.any()
    removed = pd.read_csv(data / "original_cell_selection_reasons.csv.gz", index_col="cell_id")
    primary = pd.read_csv(original / "training_trajectory_assignments.csv", index_col="cell_id")
    assert set(removed.index[removed.retained]) == set(primary.index)
    assert len(primary) == 1105
    phase1 = json.loads((root / "data/interim/mouse_skin/phase1_result.json").read_text())
    source = root / phase1["embeddings"]["rna"]["processed_path"]
    obs, genes = read_metadata(source)
    checks = []
    for definition, summary in zip(config["experiments"], result["experiments"], strict=True):
        name = definition["name"]
        directory = data / name
        assignment = pd.read_csv(directory / "assignments.csv", index_col="cell_id")
        expected_ids = partitions.index[
            partitions.partition.eq("train") & partitions.cell_type.isin(definition["populations"])
        ]
        assert assignment.index.equals(expected_ids), (
            f"Unexpected prefilter or lost cells in {name}"
        )
        assert assignment.partition.eq("train").all()
        state = np.load(directory / "trajectory.npz")
        assert np.array_equal(state["ids"], assignment.index.to_numpy(dtype=str))
        assert np.allclose(state["pseudotime"], assignment.pseudotime, equal_nan=True)
        assert np.isfinite(state["diffusion"][assignment.assigned]).all()
        assert assignment.loc[assignment.assigned, "pseudotime"].between(0, 1).all()
        fitted = np.load(directory / "training_features.npz")
        assert np.array_equal(fitted["training_ids"], assignment.index.to_numpy(dtype=str))
        assert np.array_equal(fitted["feature_ids"], genes.index.to_numpy(dtype=str))
        with h5py.File(source, "r") as f:
            counts = sparse_dataset(f["layers/counts"])[obs.index.get_indexer(assignment.index)]
        normalized = log_normalize(counts, state="count_like")
        x = normalized[:, fitted["keep"]][:, fitted["hvg_mask"]]
        projected = np.asarray(x @ fitted["pca_components"].T)
        projected -= fitted["pca_mean"] @ fitted["pca_components"].T
        assert np.allclose(projected, state["scores"], atol=1e-5)
        roots = population_roots(
            state["scores"],
            assignment.cell_type.to_numpy(),
            assignment.index,
            definition["root_population"],
            seed=42,
        )
        assert [r["cell_id"] for r in roots] == [r["cell_id"] for r in summary["roots_considered"]]
        root_mask = assignment.cell_type.eq(definition["root_population"])
        end_mask = assignment.cell_type.eq(definition["endpoint"])
        separation = (
            assignment.loc[end_mask, "pseudotime"].median()
            - assignment.loc[root_mask, "pseudotime"].median()
        )
        assert np.isclose(separation, summary["endpoint_separation"], equal_nan=True)
        comparisons = pd.read_csv(results / "tables" / f"{name}_stability.csv")
        assert len(comparisons) == 9 and comparisons.is_primary.sum() == 1
        comparable = comparisons.loc[
            comparisons.comparison_eligible & ~comparisons.is_primary, "spearman"
        ]
        assert len(comparable) == 8
        assert np.isclose(comparable.median(), summary["median_stability"], atol=1e-8)
        assert np.isclose(comparable.min(), summary["minimum_stability"], atol=1e-8)
        assert summary["passed"] == all(summary["checks"].values())
        assert summary["checks"]["endpoint_separation"] == (separation >= 0.15)
        assert summary["checks"]["median_stability"] == (comparable.median() >= 0.8)
        assert summary["checks"]["minimum_stability"] == (comparable.min() >= 0.6)
        components = pd.read_csv(results / "tables" / f"{name}_components.csv")
        assert components.groupby("neighbors").n_cells.sum().eq(len(assignment)).all()
        evidence = pd.read_csv(results / "tables" / f"{name}_markers.csv")
        for row in evidence.itertuples():
            assert row.measured == (row.gene in genes.index)
            if row.measured:
                vector = normalized[
                    assignment.cell_type.eq(row.population).to_numpy(),
                    genes.index.get_loc(row.gene),
                ]
                detected = int((vector > 0).sum())
                assert np.isclose(row.detection_rate, detected / row.n_cells)
                assert np.isclose(row.mean_log_expression, float(vector.mean()), atol=1e-6)
            else:
                assert pd.isna(row.mean_log_expression) and pd.isna(row.detection_rate)
        checks.append(
            {
                "experiment": name,
                "all_annotated_training_cells_retained_before_graph": True,
                "training_only_fit_ids": True,
                "PCA_scores_reconstructed": True,
                "population_roots_reproduced": True,
                "metric_definitions_recomputed": True,
                "population_marker_measurements_verified": True,
            }
        )
    primary_passes = [
        r for r in result["experiments"] if r["passed"] and r["role"] == "primary_candidate"
    ]
    assert result["decision"] == ("PASS" if primary_passes else "BLOCKED")
    assert result["recommended_experiment"] == (
        primary_passes[0]["experiment"] if primary_passes else None
    )
    assert artifacts_valid(root, snapshot)
    manifest = json.loads((data / "completion.json").read_text())
    assert artifacts_valid(root, manifest["artifacts"])
    figures = sorted((results / "figures").glob("*.png"))
    assert len(figures) == 12
    assert all(1000 < p.stat().st_size <= 5 * 1024**2 for p in figures)
    return {
        "artifact_validation": "passed",
        "scientific_decision": result["decision"],
        "fingerprint": result["fingerprint"],
        "original_experiment_and_sources_unchanged": True,
        "frozen_test_membership_preserved": True,
        "no_validation_or_test_expression_reads": True,
        "all_eight_experiments_disclosed": True,
        "no_targets_generated": True,
        "original_gates_unchanged": True,
        "candidate_checks": checks,
        "figures": [str(p.relative_to(root)) for p in figures],
        "checks": {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    evidence = validate(root)
    if args.checks:
        for command in [
            ["ruff", "check", "."],
            ["ruff", "format", "--check", "."],
            ["pytest", "-q"],
            ["pip", "check"],
        ]:
            completed = subprocess.run(
                [sys.executable, "-m", *command],
                cwd=root,
                text=True,
                capture_output=True,
                check=False,
            )
            evidence["checks"][" ".join(command)] = {
                "exit_code": completed.returncode,
                "output": completed.stdout + completed.stderr,
            }
            print(completed.stdout, end="", flush=True)
            assert completed.returncode == 0, completed.stdout + completed.stderr
    path = root / "results/phase2a_recovery/metrics/validation.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("fingerprint") == evidence["fingerprint"]:
            for key in ["visual_review", "fresh_fit_reproducibility"]:
                if key in old:
                    evidence[key] = old[key]
    write_json(path, evidence)
    print(f"Recovery artifacts validated; scientific decision: {evidence['scientific_decision']}")


if __name__ == "__main__":
    main()
