"""Observed paired measurements only; no future labels, reference curves or test rows."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.data.inventory import read_metadata
from cisreg.data.phase3_inputs import TEST_METADATA, test_file_stats
from cisreg.data.preprocess import align_paired
from cisreg.data.qc import validate_matrix
from cisreg.phase1 import artifacts, artifacts_valid

POPULATIONS = ("TAC-1", "Hair Shaft-cuticle.cortex")


class Phase4Guard:
    """Guard real old test payloads and all Phase 2B outcomes/reference estimators."""

    def __init__(self, root):
        self.base = (Path(root) / "data/interim/mouse_skin/phase2b").resolve()
        self.active = True
        self.blocked = []
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if not self.active or event != "open" or not isinstance(args[0], (str, bytes, Path)):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if path.parent == self.base and (
            path.name.endswith("_targets.parquet")
            or path.name.startswith("reference_")
            and path.suffix == ".npz"
            or path.name.startswith("test")
            and path.name not in TEST_METADATA
        ):
            self.blocked.append(str(path))
            raise PermissionError("Phase 4 cannot read frozen test/future-label/reference payloads")

    def close(self):
        self.active = False


def preserve(root):
    """Checksum old outputs except forbidden payloads; record all existing data metadata."""
    manifest = json.loads(
        (root / "data/interim/mouse_skin/phase3/experiment_manifest.json").read_text()
    )
    checks = manifest["code"]
    if not artifacts_valid(root, checks):
        raise ValueError("Previously executed source hashes differ")
    records, files = {}, []
    for top in ["data", "results", "reports/interim", "configs", "src", "scripts", "tests"]:
        for p in (root / top).rglob("*"):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            rel = p.relative_to(root)
            if any("phase4" in part for part in rel.parts):
                continue
            s = p.stat()
            records[str(rel)] = {
                "bytes": s.st_size,
                "mtime_ns": s.st_mtime_ns,
                "ctime_ns": s.st_ctime_ns,
                "inode": s.st_ino,
                "device": s.st_dev,
            }
            if top != "data":
                files.append(p)
    return {
        "file_stats": records,
        "checksums": artifacts(root, files) | checks,
        "test_stats": test_file_stats(root),
    }


def verify_preservation(root, record):
    if not artifacts_valid(root, record["checksums"]):
        raise ValueError("A prior code/result/report artifact changed")
    for rel, expected in record["file_stats"].items():
        s = (root / rel).stat()
        actual = {
            "bytes": s.st_size,
            "mtime_ns": s.st_mtime_ns,
            "ctime_ns": s.st_ctime_ns,
            "inode": s.st_ino,
            "device": s.st_dev,
        }
        if actual != expected:
            raise ValueError(f"Prior artifact metadata changed: {rel}")
    if test_file_stats(root) != record["test_stats"]:
        raise ValueError("Frozen test artifact metadata changed")


class PairedMeasurements:
    """Backed sparse access to permitted rows, with exact metadata/cell alignment."""

    def __init__(self, root):
        self.root = Path(root)
        self.rna = self.root / "data/processed/mouse_skin/rna_exploratory.h5ad"
        self.atac = self.root / "data/processed/mouse_skin/atac_exploratory.h5ad"
        obs, var = read_metadata(self.rna)
        atac_obs, atac_var = read_metadata(self.atac)
        for frame in [obs, atac_obs]:
            if (
                not {"cell_type", "stage"} <= set(frame.columns)
                or frame[["cell_type", "stage"]].isna().any().any()
            ):
                raise ValueError("Missing required paired biological annotations")
        self.atac_order = align_paired(obs, atac_obs, annotation_keys=("cell_type", "stage"))
        self.ids = pd.Index(obs.index.to_numpy(dtype=str), name="cell_id")
        self.atac_ids = pd.Index(atac_obs.index.to_numpy(dtype=str))
        self.genes = pd.Index(var.index.to_numpy(dtype=str))
        self.peaks = pd.Index(atac_var.index.to_numpy(dtype=str))
        self.partitions = pd.read_csv(
            self.root / "data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id"
        )
        if not self.ids.equals(self.partitions.index) or not np.array_equal(
            obs.cell_type.astype(str), self.partitions.cell_type.astype(str)
        ):
            raise ValueError("Frozen split/annotation identities conflict")
        if not self.genes.is_unique or not self.peaks.is_unique:
            raise ValueError("Duplicated features")
        self.targets = pd.read_csv(
            self.root / "data/interim/mouse_skin/phase2b/selected_genes.csv"
        ).gene_id.tolist()
        if len(self.targets) != 10 or not pd.Index(self.targets).isin(self.genes).all():
            raise ValueError("The ten frozen measured genes are required")
        self.frozen = False
        self.log = [
            {"operation": "paired_metadata", "expression_read": False},
            {"operation": "frozen_partition_metadata", "expression_read": False},
            {"operation": "frozen_ten_gene_metadata", "expression_read": False},
        ]

    def selected_ids(self, partition):
        if partition not in {"train", "validation"}:
            raise PermissionError("Test partition is prohibited")
        frame = self.partitions
        return frame.index[
            frame.partition.eq(partition) & frame.cell_type.isin(POPULATIONS)
        ].sort_values()

    def read(self, ids, *, purpose):
        ids = pd.Index(ids)
        if not ids.is_unique or not ids.isin(self.ids).all():
            raise ValueError("Unknown/duplicated measurement IDs")
        rows = self.partitions.loc[ids]
        if not rows.partition.isin(["train", "validation"]).all():
            raise PermissionError("Test/outside measurement reads are prohibited")
        if not rows.cell_type.isin(POPULATIONS).all():
            raise ValueError("Cells outside the frozen lineage")
        if rows.partition.eq("validation").any() and not self.frozen:
            raise PermissionError("Freeze trained choices before validation measurements")
        if purpose == "fit" and not rows.partition.eq("train").all():
            raise PermissionError("Training-only fitting violated")
        positions = self.ids.get_indexer(ids)
        with h5py.File(self.rna, "r") as f:
            rna = sparse_dataset(f["layers/counts"])[positions]
        with h5py.File(self.atac, "r") as f:
            atac = sparse_dataset(f["X"])[self.atac_order[positions]]
        validate_matrix(rna, counts=True)
        validate_matrix(atac, counts=True)
        self.log.append(
            {
                "operation": "paired_counts",
                "purpose": purpose,
                "n_cells": len(ids),
                "partitions": rows.partition.value_counts().to_dict(),
                "training_frozen": self.frozen,
            }
        )
        return rna, atac
