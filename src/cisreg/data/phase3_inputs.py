"""Allowlisted Phase 3 inputs and content-read protection for actual test artifacts."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.data.inventory import read_metadata
from cisreg.phase1 import artifacts, artifacts_valid

POPULATIONS = ("TAC-1", "Hair Shaft-cuticle.cortex")
TEST_METADATA = {"test_completion.json", "test_generation_started.json"}
PLANNING_EXCEPTION = (
    "Before implementation, planning inspected the saved test Parquet schema and support counts; "
    "no test outcome distributions or prediction metrics were examined. Phase 3 execution permits "
    "zero test-content reads. This exception is not described as an untouched test-file history."
)


class TestContentGuard:
    """Deny Python open attempts on real test files; allow stat without content reads.

    The explicit allowlisted loader also protects pandas/Arrow and HDF5 entrypoints,
    including native libraries that do not generate Python file-open audit events.
    """

    __test__ = False

    def __init__(self, root):
        self.base = (Path(root) / "data/interim/mouse_skin/phase2b").resolve()
        self.active = True
        self.blocked = []
        sys.addaudithook(self.audit)

    def audit(self, event, args):
        if self.active and event == "open" and isinstance(args[0], (str, bytes, Path)):
            path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
            if (
                path.parent == self.base
                and path.name.startswith("test")
                and path.name not in TEST_METADATA
            ):
                self.blocked.append(str(path))
                raise PermissionError("Phase 3 prohibits test artifact content access")

    def close(self):
        self.active = False


def test_file_stats(root):
    """Metadata-only preservation evidence paired with the historical recorded hashes."""
    base = Path(root) / "data/interim/mouse_skin/phase2b"
    result = {}
    for path in base.glob("test*"):
        stat = path.stat()
        result[str(path.relative_to(root))] = {
            "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "inode": stat.st_ino,
            "device": stat.st_dev,
        }
    return result


def source_snapshot(root):
    base = root / "data/interim/mouse_skin/phase2b"
    freeze = json.loads((base / "freeze_manifest.json").read_text())
    validation = json.loads((root / "results/phase2b/metrics/validation.json").read_text())
    if validation["status"] != "passed" or validation["scope"] != "complete":
        raise ValueError("Stage 2B validation has not completed")
    required = freeze["fitted_state"] | freeze["development_validation"] | freeze["code"]
    if not artifacts_valid(root, required):
        raise ValueError("Historical frozen state/evidence/source checksums differ")
    snapshot = json.loads((base / "preservation.json").read_text()) | required
    files = [
        p
        for p in base.rglob("*")
        if p.is_file() and (not p.name.startswith("test") or p.name in TEST_METADATA)
    ]
    files += [p for p in (root / "results/phase2b").rglob("*") if p.is_file()]
    files += [root / "reports/interim/phase2b_summary.md", root / "configs/phase2b.yaml"]
    snapshot |= artifacts(root, files)
    if not artifacts_valid(root, snapshot):
        raise ValueError("Prior artifacts changed")
    return snapshot


class Phase3Inputs:
    """All analytic content reads are explicit and validation requires method freezing."""

    def __init__(self, root):
        self.root = Path(root)
        self.base = self.root / "data/interim/mouse_skin/phase2b"
        self.source = self.root / "data/processed/mouse_skin/rna_exploratory.h5ad"
        self.partitions = pd.read_csv(
            self.root / "data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id"
        )
        obs, var = read_metadata(self.source)
        self.source_ids = pd.Index(obs.index.to_numpy(dtype=str), name="cell_id")
        self.genes = pd.Index(var.index.to_numpy(dtype=str))
        if not self.source_ids.equals(self.partitions.index) or not self.genes.is_unique:
            raise ValueError("Source feature/cell identities do not align")
        if not np.array_equal(obs.cell_type.to_numpy(dtype=str), self.partitions.cell_type):
            raise ValueError("Source population annotations conflict")
        self.frozen = False
        self.log = [{"operation": "source_annotation_read", "expression_read": False}]

    def targets(self, partition):
        if partition not in {"train", "validation"}:
            raise PermissionError("Test targets are prohibited")
        if partition == "validation" and not self.frozen:
            raise PermissionError("Freeze training choices before validation label access")
        name = "training" if partition == "train" else "validation"
        path = self.base / f"{name}_targets.parquet"
        self.log.append(
            {
                "operation": "target_read",
                "partition": partition,
                "path": str(path.relative_to(self.root)),
                "training_frozen": self.frozen,
            }
        )
        return pd.read_parquet(path, filters=[("horizon", "=", 0.1)])

    def counts(self, ids, purpose):
        ids = pd.Index(ids)
        if not ids.is_unique or not ids.isin(self.source_ids).all():
            raise ValueError("Unknown/duplicate count row identifiers")
        rows = self.partitions.loc[ids]
        if not rows.partition.isin(["train", "validation"]).all():
            raise PermissionError("Test/outside count rows are prohibited")
        if not rows.cell_type.isin(POPULATIONS).all():
            raise ValueError("Count query outside the established lineage")
        if rows.partition.eq("validation").any() and not self.frozen:
            raise PermissionError("Validation counts require frozen models")
        if purpose == "fit" and not rows.partition.eq("train").all():
            raise PermissionError("PCA fitting accepts training rows only")
        self.log.append(
            {
                "operation": "count_read",
                "purpose": purpose,
                "n_cells": len(ids),
                "partitions": rows.partition.value_counts().to_dict(),
                "training_frozen": self.frozen,
            }
        )
        with h5py.File(self.source, "r") as handle:
            return sparse_dataset(handle["layers/counts"])[self.source_ids.get_indexer(ids)]


def target_arrays(table, names, partition, *, expected_cells):
    """Validate complete frozen support before extracting one gene-aligned small matrix."""
    if not table.partition.eq(partition).all() or not table.cell_type.isin(POPULATIONS).all():
        raise ValueError("Unexpected target partition or lineage")
    if set(table.gene_id) != set(names) or not np.isclose(table.horizon, 0.1).all():
        raise ValueError("Unexpected frozen gene identities/horizon")
    if table.duplicated(["cell_id", "gene_id"]).any():
        raise ValueError("Duplicate target cell/gene rows")
    columns = [
        "current_expression",
        "pseudotime",
        "future_expression",
        "delta_expression",
        "reference_fold",
    ]
    supported = table[table.supported]
    ids = pd.Index(sorted(supported.cell_id.unique()), name="cell_id")
    if len(ids) != expected_cells:
        raise ValueError("Frozen supported cell count changed")
    matrices = {}
    for column in columns:
        matrices[column] = (
            supported.pivot(index="cell_id", columns="gene_id", values=column)
            .loc[ids, names]
            .to_numpy()
        )
    if not all(np.isfinite(x).all() for x in matrices.values()):
        raise ValueError("Support differs across genes or values are nonfinite")
    if not np.all(matrices["pseudotime"] == matrices["pseudotime"][:, :1]):
        raise ValueError("Pseudotime differs across target genes")
    if not np.all(matrices["reference_fold"] == matrices["reference_fold"][:, :1]):
        raise ValueError("Reference fold differs across target genes")
    np.testing.assert_allclose(
        matrices["future_expression"] - matrices["current_expression"],
        matrices["delta_expression"],
        atol=1e-12,
        rtol=0,
    )
    if supported.branch.nunique() != 1 or not supported.eligible.all():
        raise ValueError("Unexpected branch or ineligible supported row")
    return ids, matrices
