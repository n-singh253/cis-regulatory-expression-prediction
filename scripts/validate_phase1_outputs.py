"""Independently validate actual Phase 1 outputs without loading complete matrices.

Run after `python -m cisreg.phase1 --dataset all` from the repository root.
This is separate from synthetic unit tests and checks every saved count entry.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import log_normalize
from cisreg.phase1 import verify_saved, write_json


def compare_dataset(root, dataset, result, inventory):
    """Compare all raw/saved counts and normalized values in bounded cell chunks."""
    evidence = {}
    for modality in ["rna", "atac"]:
        item = inventory[modality] if dataset == "mouse_skin" else inventory["multiome"]
        source_path = root / item["path"]
        obs, var = read_metadata(source_path)
        mask = np.ones(len(var), dtype=bool)
        key = "X"
        if dataset == "bone_marrow":
            mask = var.feature_types.eq("GEX" if modality == "rna" else "ATAC").to_numpy()
            key = "layers/counts"
        saved_path = root / result["embeddings"][modality]["processed_path"]
        verify_saved(saved_path, obs.index, var.index[mask])
        total_nnz = 0
        max_error = 0.0
        with h5py.File(source_path, "r") as source, h5py.File(saved_path, "r") as saved:
            raw_counts = sparse_dataset(source[key])
            saved_counts = sparse_dataset(
                saved["layers/counts"] if modality == "rna" else saved["X"]
            )
            saved_x = sparse_dataset(saved["X"])
            for start in range(0, len(obs), 1024):
                end = min(start + 1024, len(obs))
                expected = raw_counts[start:end][:, mask]
                observed = saved_counts[start:end]
                observed.check_format(full_check=True)
                if (observed != expected).nnz:
                    raise AssertionError(f"Counts changed: {dataset}/{modality} at row {start}")
                total_nnz += observed.nnz
                if modality == "rna":
                    if dataset == "mouse_skin":
                        target_sum = result["configuration"]["preprocessing"]["rna"][
                            "normalization_target_sum"
                        ]
                        expected_x = log_normalize(
                            expected, state="count_like", target_sum=target_sum
                        )
                    else:
                        factors = obs.GEX_size_factors.iloc[start:end].to_numpy(dtype=float)
                        expected_x = expected.multiply((1 / factors)[:, None]).tocsr()
                        expected_x.data = np.log1p(expected_x.data)
                    difference = saved_x[start:end] - expected_x
                    error = float(np.abs(difference.data).max()) if difference.nnz else 0.0
                    max_error = max(error, max_error)
                    if error > 1e-5:
                        raise AssertionError(
                            f"Normalized representation changed: {dataset}/{modality}"
                        )
        expected_nnz = result["qc"][modality]["nnz"]
        if total_nnz != expected_nnz:
            raise AssertionError("QC sparsity summary and saved matrix disagree")
        evidence[modality] = {
            "all_count_entries_equal_input": True,
            "count_nnz": total_nnz,
            "normalized_max_absolute_error": max_error if modality == "rna" else None,
            "identifiers_dimensions_provenance_and_embeddings_verified": True,
        }
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--checks", action="store_true", help="Also run Ruff, pytest and pip check")
    args = parser.parse_args()
    root = args.root.resolve()
    started = time.monotonic()
    evidence = {"datasets": {}, "raw_checksums": {}, "checks": {}}
    inventories = json.loads((root / "results/metrics/dataset_inventory.json").read_text())
    results = json.loads((root / "results/metrics/qc_summary.json").read_text())
    for dataset in ["mouse_skin", "bone_marrow"]:
        if dataset not in results or results[dataset]["status"] != "completed":
            raise AssertionError(f"No completed actual-data analysis for {dataset}")
        for role, item in inventories[dataset].items():
            assert sha256(root / item["path"]) == item["sha256"], "Raw checksum mismatch"
            assert item["opened"] and item["matrices"]["X"]["full_validation"]
            evidence["raw_checksums"][f"{dataset}/{role}"] = "unchanged"
        evidence["datasets"][dataset] = compare_dataset(
            root, dataset, results[dataset], inventories[dataset]
        )
    summary = pd.read_csv(root / "results/tables/dataset_summary.csv")
    assert len(summary) == 4
    donor_site = pd.read_csv(root / "results/tables/bone_marrow_donor_site.csv", index_col=0)
    donor_types = pd.read_csv(root / "results/tables/bone_marrow_donor_celltypes.csv", index_col=0)
    assert (
        donor_site.to_numpy().sum()
        == donor_types.to_numpy().sum()
        == results["bone_marrow"]["matched_cells"]
    )
    assert (donor_site.sum(axis=1) == donor_types.sum(axis=1)).all()
    report = root / "reports/interim/phase1_summary.md"
    assert report.is_file() and report.stat().st_size > 0
    figures = sorted((root / "results/figures").rglob("*.png"))
    assert len(figures) >= 12
    assert all(p.stat().st_size > 1000 for p in figures)
    evidence["figures_present"] = [str(p.relative_to(root)) for p in figures]
    evidence["summary_tables_consistent"] = True
    if args.checks:
        for command in [
            [sys.executable, "-m", "ruff", "check", "."],
            [sys.executable, "-m", "ruff", "format", "--check", "."],
            [sys.executable, "-m", "pytest", "-q"],
            [sys.executable, "-m", "pip", "check"],
        ]:
            completed = subprocess.run(
                command, cwd=root, text=True, capture_output=True, check=False
            )
            evidence["checks"][" ".join(command[1:])] = {
                "exit_code": completed.returncode,
                "output": completed.stdout + completed.stderr,
            }
            print(completed.stdout, end="", flush=True)
            if completed.returncode:
                raise AssertionError(f"Check failed: {command}")
    evidence["status"] = "passed"
    evidence["elapsed_seconds"] = time.monotonic() - started
    path = root / "results/metrics/phase1_validation.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if "visual_review" in previous:
            evidence["visual_review"] = previous["visual_review"]
    write_json(path, evidence)
    print(f"Actual-data output validation passed; evidence: {path}")


if __name__ == "__main__":
    main()
