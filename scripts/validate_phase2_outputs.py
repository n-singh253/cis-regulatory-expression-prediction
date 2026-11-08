"""Validate actual Phase 2 artifacts, including a legitimate scientific Stage 2A stop."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.analysis.targets import KernelReference
from cisreg.analysis.trajectory import marker_matrix, standardized_marker_scores, trajectory_gate
from cisreg.data.inventory import read_metadata
from cisreg.data.preprocess import log_normalize
from cisreg.data.splits import make_partitions, validate_partitions
from cisreg.phase1 import artifacts_valid, write_json


def validate(root):
    data = root / "data/interim/mouse_skin/phase2"
    result = json.loads((data / "phase2_result.json").read_text())
    preserved = json.loads((data / "phase1_preservation.json").read_text())
    assert artifacts_valid(root, preserved), "Raw/Phase 1 artifacts changed"
    source_result = json.loads((root / "data/interim/mouse_skin/phase1_result.json").read_text())
    rna = root / source_result["embeddings"]["rna"]["processed_path"]
    obs, genes = read_metadata(rna)
    partitions = pd.read_csv(data / "cell_partitions.csv", index_col="cell_id")
    assert validate_partitions(partitions)
    expected = make_partitions(obs)
    assert partitions.partition.equals(expected.partition), "Split reproducibility failed"
    assignments = pd.read_csv(data / "trajectory_assignments.csv", index_col="cell_id")
    assert assignments.index.equals(partitions.index)
    assert assignments.partition.equals(partitions.partition)
    primary = pd.read_csv(data / "training_trajectory_assignments.csv", index_col="cell_id")
    assert partitions.loc[primary.index, "partition"].eq("train").all()
    state = np.load(data / "training_trajectory.npz")
    assert np.array_equal(state["ids"], primary.index.to_numpy(dtype=str))
    assert np.allclose(state["pseudotime"], primary.pseudotime, equal_nan=True, atol=1e-7)
    assert primary.loc[primary.eligible, "pseudotime"].between(0, 1).all()
    assert np.isfinite(state["diffusion"][primary.eligible]).all()
    preprocessing = np.load(data / "primary_training_preprocessing.npz")
    assert np.array_equal(preprocessing["training_ids"], primary.index.to_numpy(dtype=str))
    assert np.array_equal(preprocessing["feature_ids"], genes.index.to_numpy(dtype=str))
    joint = np.load(data / "joint_training_preprocessing.npz")
    assert set(joint["training_ids"]) == set(partitions.index[partitions.partition.eq("train")])
    with h5py.File(rna, "r") as f:
        counts = sparse_dataset(f["layers/counts"])[obs.index.get_indexer(primary.index)]
    log = log_normalize(counts, state="count_like")
    selected = log[:, preprocessing["keep"]][:, preprocessing["hvg_mask"]]
    projected = np.asarray(selected @ preprocessing["pca_components"].T)
    projected -= preprocessing["pca_mean"] @ preprocessing["pca_components"].T
    assert np.allclose(projected, state["scores"], atol=1e-5)
    config = json.loads((data / "protocol.json").read_text())["config"]
    diagnostics = pd.read_csv(root / "results/tables/trajectory_diagnostics.csv")
    markers = marker_matrix(log, genes.index)
    module = standardized_marker_scores(markers)
    rechecked = trajectory_gate(
        primary.pseudotime.to_numpy(),
        primary.cell_type,
        result["trajectory"]["root"],
        markers,
        module,
        diagnostics,
        config["gate"],
    )
    assert rechecked["checks"] == result["trajectory"]["gate"]["checks"]
    gate = result["trajectory"]["gate"]["passed"]
    target_path = data / "gene_targets.parquet"
    evidence = {
        "artifact_validation": "passed",
        "stage2a_scientific_gate": "passed" if gate else "blocked",
        "stage2b_status": result["targets"]["status"],
        "raw_and_phase1_unchanged": True,
        "partitions_reproducible": True,
        "partition_counts": partitions.partition.value_counts().to_dict(),
        "training_fit_ids_verified": True,
        "saved_PCA_scores_reconstructed": True,
        "prespecified_gate_independently_recomputed": True,
    }
    if not gate:
        forbidden = [
            target_path,
            data / "selected_genes.csv",
            data / "training_choices_frozen.json",
        ]
        assert not any(p.exists() for p in forbidden), (
            "Targets appeared despite failed scientific gate"
        )
        assert not list(data.glob("reference_fold_*.npz"))
        assert not any(entry["partitions"].get("test", 0) for entry in result["access_log"])
        assert assignments.loc[partitions.partition.eq("test"), "pseudotime"].isna().all()
        assert result["targets"]["status"] == "scientifically_blocked"
        evidence.update(test_expression_unaccessed=True, target_artifacts_absent=True)
    elif result["targets"]["status"] == "completed":
        frozen = json.loads((data / "training_choices_frozen.json").read_text())
        assert frozen["fingerprint"] == result["fingerprint"]
        table = pd.read_parquet(target_path)
        assert set(table.gene_id) == set(frozen["selected_genes"])
        assert set(table.cell_id) <= set(partitions.index)
        assert np.allclose(table.horizon.unique(), sorted([0.05, 0.1, 0.15])) or set(
            table.horizon
        ) == {0.05, 0.1, 0.15}
        assert not table.duplicated(["cell_id", "gene_id", "horizon"]).any()
        assert table.partition.equals(table.cell_id.map(partitions.partition))
        valid = table.supported
        assert np.isfinite(table.loc[valid, ["future_expression", "delta_expression"]]).all().all()
        assert np.allclose(
            table.loc[valid, "delta_expression"],
            table.loc[valid, "future_expression"] - table.loc[valid, "current_expression"],
            atol=1e-8,
        )
        assert table.loc[~valid, "future_expression"].isna().all()
        assert table.loc[~valid, "unsupported_reason"].notna().all()
        ledger = json.loads((data / "reference_membership.json").read_text())
        for entry in ledger:
            assert not set(entry["reference_ids"]) & set(entry["excluded_query_ids"])
            assert partitions.loc[entry["reference_ids"], "partition"].eq("train").all()
        for (fold, horizon), rows in table[valid].groupby(["reference_fold", "horizon"]):
            stored = np.load(data / f"reference_fold_{fold}.npz")
            model = KernelReference(**config["reference"])
            model.times_, model.expression_, model.cell_ids_, model.gene_ids_ = (
                stored["times"],
                stored["expression"],
                stored["cell_ids"],
                stored["gene_ids"],
            )
            model.branch_ = str(stored["branch"])
            for gene, queries in rows.groupby("gene_id"):
                _, values, _, _ = model.predict(queries.pseudotime, queries.branch, delta=horizon)
                column = list(model.gene_ids_).index(gene)
                assert np.allclose(values[:, column], queries.future_expression, atol=1e-8)
        assert all(
            entry["training_frozen"]
            for entry in result["access_log"]
            if entry["partitions"].get("test", 0)
        )
        evidence.update(
            target_rows=len(table),
            finite_supported_target_arithmetic_verified=True,
            saved_reference_reconstruction_verified=True,
            no_cross_fold_self_reference=True,
        )
    figures = sorted((root / "results/figures/trajectory").glob("*.png"))
    assert len(figures) == 5 and all(p.stat().st_size > 1000 for p in figures)
    assert (root / "reports/interim/phase2_summary.md").is_file()
    evidence["figures"] = [str(p.relative_to(root)) for p in figures]
    evidence["checks"] = {}
    return evidence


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
            assert completed.returncode == 0, completed.stderr + completed.stdout
    path = root / "results/metrics/phase2_validation.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ["visual_review", "actual_data_reproducibility"]:
            if key in old:
                evidence[key] = old[key]
    write_json(path, evidence)
    print(
        "Artifact checks passed. Scientific Stage 2A gate: "
        f"{evidence['stage2a_scientific_gate']}; Stage 2B: {evidence['stage2b_status']}."
    )


if __name__ == "__main__":
    main()
