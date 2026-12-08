"""Single frozen, row-restricted evaluation of the authorized holdout cohorts."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import h5py
import pandas as pd
from anndata.io import sparse_dataset

from cisreg.data.phase4_inputs import POPULATIONS
from cisreg.data.phase10_inputs import HumanMeasurements
from cisreg.data.qc import validate_matrix
from cisreg.phase1 import write_json
from cisreg.phase13_mouse import read_json_file

WORK = Path("data/interim/phase14")
OUT = Path("results/phase14")
PHASE10 = Path("data/interim/bone_marrow/phase10")
PHASE13 = Path("data/interim/phase13")
PHASE2B = Path("data/interim/mouse_skin/phase2b")


def utc():
    return datetime.now(UTC).isoformat()


def write_exclusive(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o444)


def human_history(root):
    records = []
    for source in (
        PHASE10 / "measurement_access.jsonl",
        PHASE13 / "human/measurement_access.jsonl",
    ):
        for line in (root / source).read_text().splitlines():
            item = json.loads(line)
            if item["partition"] not in {"train", "validation", "test"}:
                raise ValueError("Unrecognized historical access record")
            records.append(item)
    return {
        "audited_operations": len(records),
        "previous_test_measurement_reads": sum(i["partition"] == "test" for i in records),
    }


def mouse_history(root):
    source = root / PHASE2B / "test_completion.json"
    record = read_json_file(source)
    reads = [r for r in record["access_log"] if r["partitions"].get("test", 0)]
    if not reads or record["status"] != "test_targets_generated_once":
        raise ValueError("Historical mouse access evidence differs from the archived record")
    return {
        "previous_test_measurement_reads_at_least": len(reads),
        "cells_with_prior_read": record["test_cells"],
        "scope": "historical RNA read for frozen Phase 2B pseudotime and outcome construction",
        "predictive_scoring": "historical Phase 3 was validation-only",
        "source": str(source.relative_to(root)),
    }


def mouse_ids(reader):
    selected = reader.partitions.copy()
    selected = selected[selected.cell_type.isin(POPULATIONS)]
    return {
        s: selected.index[selected.partition.eq(s)].sort_values().tolist()
        for s in ("train", "validation", "test")
    }


def record_access(root, journal, dataset, modality, ids):
    # This is called just before the actual data slice. A failed read still consumes its slot.
    if journal != root / WORK / "test_started.json" or not journal.is_file():
        raise PermissionError("No exclusive test acquisition")
    lock = read_json_file(journal)
    if dataset not in lock["authorized_datasets"]:
        raise PermissionError("Cohort is outside the frozen plan")
    ledger = root / WORK / "test_access.jsonl"
    if ledger.is_file():
        previous = [json.loads(line) for line in ledger.read_text().splitlines()]
        if any(row["dataset"] == dataset and row["modality"] == modality for row in previous):
            raise PermissionError("This modality has already consumed its read")
    with ledger.open("a") as f:
        f.write(
            json.dumps(
                dict(
                    dataset=dataset,
                    modality=modality,
                    partition="test",
                    ids=list(ids),
                    n_cells=len(ids),
                    plan_sha256=lock["plan_sha256"],
                    timestamp=utc(),
                )
            )
            + "\n"
        )
        f.flush()
        os.fsync(f.fileno())


def read_mouse(root, reader, roster, journal):
    ids = pd.Index(roster)
    if ids.tolist() != mouse_ids(reader)["test"]:
        raise PermissionError("Mouse test roster mismatch")
    positions = reader.ids.get_indexer(ids)
    counts = []
    for label, path, key, rows in (
        ("rna", reader.rna, "layers/counts", positions),
        ("atac", reader.atac, "X", reader.atac_order[positions]),
    ):
        record_access(root, journal, "mouse", label, roster)
        with h5py.File(path, "r") as h:
            data = sparse_dataset(h[key])[rows]
        validate_matrix(data, counts=True)
        counts.append(data)
    return tuple(counts)


class FinalHuman(HumanMeasurements):
    """Use the Phase 10 row reader with authorization for the frozen test roster."""

    def __init__(self, root, roster=None, journal=None):
        self.root = root
        self.roster = roster
        self.journal = journal
        self.development = []
        super().__init__(root, root / PHASE13 / "human")

    def authorize(self, partition, ids, *, cohort=True):
        if partition != "test":
            if self.journal is not None:
                raise PermissionError("Final execution is test-only")
            return super().authorize(partition, ids, cohort=cohort)
        if self.journal is None or list(ids) != self.roster or not cohort:
            raise PermissionError("No authorized test roster")
        metadata = self.meta.loc[ids]
        if (
            set(metadata.DonorNumber) != {"donor9", "donor10"}
            or not metadata.cell_type.isin(["Proerythroblast", "Erythroblast", "Normoblast"]).all()
        ):
            raise PermissionError("Human test donor or lineage differs")

    def record(self, partition, mod, kind, ids):
        if self.journal is None and partition == "validation":
            self.development.append(dict(partition=partition, modality=mod, n_cells=len(ids)))
        elif self.journal is not None and partition == "test" and kind == "cohort_CSR":
            record_access(self.root, self.journal, "human", mod, ids)
        else:
            raise PermissionError("Unexpected measurement access")


def mask_histories(root):
    """Record prior file metadata, without hashing historical holdout payloads."""
    return {
        str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
        for base in ("data", "results", "reports")
        for p in (root / base).rglob("*")
        if "phase14" not in p.relative_to(root).parts and p.is_file()
    }


def preserve_snapshot(root):
    write_json(root / WORK / "historical_file_stats.json", mask_histories(root))
