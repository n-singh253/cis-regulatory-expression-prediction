"""Frozen Phase 2B outcome reconstruction and outer-fold-isolated target labels."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cisreg.analysis.stage2b import BRANCH, load_reference, projected_cells
from cisreg.analysis.targets import KernelReference
from cisreg.analysis.trajectory import PseudotimeProjector
from cisreg.data.phase3_inputs import TestContentGuard
from cisreg.data.phase6_inputs import GENES
from cisreg.phase1 import artifacts_valid, write_json

TASKS = ("future_expression", "delta_expression")
COUNTS = {0.05: (3041, 644), 0.1: (3000, 633), 0.15: (2948, 623)}
COLS = ("current_expression", *TASKS)


class DownstreamGuard(TestContentGuard):
    """Allowed Phase 2B development reads, with external measurements gated until freeze."""

    def __init__(self, root):
        self.root = root
        self.frozen = False
        super().__init__(root)

    def audit(self, event, args):
        super().audit(event, args)
        if (
            not self.active
            or self.frozen
            or event != "open"
            or not isinstance(args[0], (str, bytes))
        ):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        if (
            path.name.startswith("validation")
            and path.is_relative_to(self.root / "data/interim")
            or path.name
            in {
                "per_gene_metrics.csv",
                "per_gene_seed_metrics.csv",
                "model_comparison.csv",
                "baseline_metrics.csv",
                "aggregate_comparison.csv",
            }
            and path.is_relative_to(self.root / "results")
        ):
            self.blocked.append(str(path))
            raise PermissionError("External validation requires the downstream training freeze")


def read_json(path):
    return json.loads(path.read_text())


class TargetArchive:
    def __init__(self, root, guard):
        self.root, self.guard = root, guard
        self.data = root / "data/interim/mouse_skin/phase2b"
        m = read_json(self.data / "freeze_manifest.json")
        development = read_json(self.data / "development_completion.json")
        self.recorded = development["artifacts"] | m["fitted_state"] | m["code"]
        self.config = m["config"]
        if (
            m["status"] != "frozen_before_test_expression_access"
            or tuple(m["selected_genes"]) != GENES
            or self.config["reference"]["bandwidth"] != 0.05
            or self.config["reference_folds"] != 5
            or self.config["trajectory"] != BRANCH
        ):
            raise ValueError("Phase 2B frozen protocol changed")
        self.used = {}
        self.training_ids = np.asarray(m["training_ids"], dtype=str)
        self.require(
            self.data / "training_targets.parquet",
            self.data / "reference_folds.csv",
            self.data / "training_expression.npz",
            self.data / "projection_state.npz",
            *[self.data / f"reference_{i}.npz" for i in range(-1, 5)],
        )
        required_source = [
            "src/cisreg/analysis/targets.py",
            "src/cisreg/analysis/stage2b.py",
            "src/cisreg/analysis/trajectory.py",
        ]
        self.require(*(root / p for p in required_source))

    def require(self, *paths):
        records = {
            str(p.relative_to(self.root)): self.recorded[str(p.relative_to(self.root))]
            for p in paths
        }
        if not artifacts_valid(self.root, records):
            raise ValueError("A Phase 2B provenance checksum differs")
        self.used.update(records)

    def reference(self, fold):
        return load_reference(self.data / f"reference_{fold}.npz", self.config["reference"])

    def targets(self, partition):
        if partition not in {"train", "validation"} or (
            partition == "validation" and not self.guard.frozen
        ):
            raise PermissionError("Forbidden inferred label access")
        stem = "training" if partition == "train" else partition
        path = self.data / f"{stem}_targets.parquet"
        self.require(path)
        return pd.read_parquet(path, filters=[("partition", "=", partition)])


def reconstruct(archive, table, ids, y_current, partition, horizons):
    """Recompute support and both targets on every eligible and ineligible row."""
    if set(table.gene_id) != set(GENES) or not table.partition.eq(partition).all():
        raise ValueError("Unexpected archived genes or partition")
    if table.duplicated(["cell_id", "horizon", "gene_id"]).any():
        raise ValueError("Duplicate frozen outcomes")
    output, identity, support = {}, [], []
    for h in horizons:
        data = table[table.horizon.eq(h)]
        if len(data) != len(ids) * len(GENES):
            raise ValueError("Incomplete frozen target panel")
        cell = data.drop_duplicates("cell_id").set_index("cell_id").loc[ids]
        matrices = {
            k: data.pivot(index="cell_id", columns="gene_id", values=k)
            .loc[ids, list(GENES)]
            .to_numpy()
            for k in [*COLS, "supported", "pseudotime", "reference_fold"]
        }
        np.testing.assert_array_equal(matrices["current_expression"], y_current)
        for k in ["supported", "pseudotime", "reference_fold"]:
            np.testing.assert_array_equal(
                matrices[k], np.repeat(matrices[k][:, :1], len(GENES), axis=1)
            )
        eligible = matrices["supported"][:, 0]
        count = COUNTS[h][partition == "validation"]
        if eligible.sum() != count:
            raise ValueError(f"Frozen {partition} support changed at {h}")
        for k, ix in cell.groupby("reference_fold").indices.items():
            model = archive.reference(k)
            query = cell.iloc[ix]
            raw, downstream, _, _ = model.predict(query.pseudotime, query.branch, delta=h)
            keep = raw.supported.to_numpy() & query.eligible.to_numpy()
            np.testing.assert_array_equal(keep, eligible[ix])
            pos = ix[keep]
            y_future = downstream[keep]
            y_delta = y_future - y_current[pos]
            actual = {TASKS[0]: y_future, TASKS[1]: y_delta}
            for task, matrix in actual.items():
                error = np.abs(matrix - matrices[task][pos])
                np.testing.assert_allclose(error, 0.0, atol=1e-12, rtol=0)
                for j, name in enumerate(GENES):
                    identity.append(
                        {
                            "partition": partition,
                            "horizon": h,
                            "fold": k,
                            "gene_id": name,
                            "task": task,
                            "n": len(pos),
                            "max_abs_error": error[:, j].max(),
                            "mean_abs_error": error[:, j].mean(),
                        }
                    )
        absolute = np.abs(
            matrices[TASKS[0]][eligible] - y_current[eligible] - matrices[TASKS[1]][eligible]
        )
        np.testing.assert_allclose(absolute, 0.0, atol=1e-12, rtol=0)
        for j, name in enumerate(GENES):
            r = {
                "partition": partition,
                "horizon": h,
                "gene_id": name,
                "supported": count,
                "available": len(ids),
                "identity_max_abs_error": absolute[:, j].max(),
                "identity_mean_abs_error": absolute[:, j].mean(),
            }
            for task in TASKS:
                target = matrices[task][eligible, j]
                r.update(
                    {
                        f"{task}_mean": target.mean(),
                        f"{task}_sd": target.std(ddof=1),
                        f"{task}_variance": target.var(ddof=1),
                    }
                )
            support.append(r)
        output[h] = {
            "mask": eligible,
            "time": cell.pseudotime.to_numpy(),
            "cells": cell,
            "current_expression": y_current,
            **{k: matrices[k] for k in TASKS},
        }
    return output, identity, support


def nested_targets(archive, train, ids, current, folds, horizons, output):
    """Use disjoint original fold strata for inner cross-fitting on each outer complement."""
    cells = train[horizons[0]]["cells"]
    refs = archive.data
    with np.load(refs / "training_expression.npz", allow_pickle=False) as state:
        np.testing.assert_array_equal(ids, state["ids"])
        np.testing.assert_array_equal(current, state["expression"])
    np.testing.assert_array_equal(ids, archive.training_ids)
    ledger, result, records = [], {h: {} for h in horizons}, []
    for outer in range(5):
        for inner in range(5):
            if inner == outer:
                continue
            base = (folds != outer) & (folds != inner)
            query = np.flatnonzero(folds == inner)
            ref = KernelReference(**archive.config["reference"]).fit(
                cells[base], current[base], GENES
            )
            ref.save(output / f"cv_reference_{outer}_{inner}.npz")
            ledger.append(
                {
                    "outer": outer,
                    "inner": inner,
                    "reference_ids": ref.cell_ids_.tolist(),
                    "query_ids": ids[query].tolist(),
                }
            )
        for h in horizons:
            fitted = np.full_like(current, np.nan, dtype=float)
            for inner in range(5):
                if inner == outer:
                    continue
                ref = load_reference(
                    output / f"cv_reference_{outer}_{inner}.npz", archive.config["reference"]
                )
                query = np.flatnonzero(folds == inner)
                subset = cells.iloc[query]
                checks, y, _, _ = ref.predict(subset.pseudotime, subset.branch, delta=h)
                keep = checks.supported.to_numpy() & train[h]["mask"][query]
                fitted[query[keep]] = y[keep]
            fit = np.isfinite(fitted).all(axis=1)
            query = (folds == outer) & train[h]["mask"]
            if (fit & query).any():
                raise ValueError("Nested reference fitting includes held-out rows")
            heldout = archive.reference(outer)
            if np.isin(heldout.cell_ids_, ids[folds == outer]).any():
                raise ValueError("Historical OOF curve contains outer query expression")
            result[h][outer] = {
                "fit": fit,
                "query": query,
                "future_expression": fitted,
                "delta_expression": fitted - current,
            }
            records.append(
                {
                    "horizon": h,
                    "outer_fold": outer,
                    "fit": int(fit.sum()),
                    "query": int(query.sum()),
                    "original_supported_fit": int((train[h]["mask"] & (folds != outer)).sum()),
                }
            )
    write_json(output / "reference_fitting_ledger.json", ledger)
    return result, pd.DataFrame(records)


def verify_projection(archive, table, reader, ids, y_current):
    """Replay the frozen external projection using its recorded training state and query PCs."""
    inputs = archive.data / "validation_query_inputs.npz"
    archive.require(inputs)
    p = archive.config["projection"]
    with np.load(archive.data / "projection_state.npz", allow_pickle=False) as state:
        projector = PseudotimeProjector(p["neighbors"], p["maximum_dispersion"]).fit(
            state["scores"], state["times"], state["ids"]
        )
        np.testing.assert_allclose(
            projector.distance_threshold_, state["distance_threshold"], atol=1e-6, rtol=0
        )
    with np.load(inputs, allow_pickle=False) as q:
        np.testing.assert_array_equal(ids, q["ids"])
        reprojected = projected_cells(reader.partitions, ids, q["scores"], projector)
        expected_x = np.log1p(10000 * q["target_gene_counts"] / q["library_totals"][:, None])
        np.testing.assert_allclose(expected_x, y_current, atol=1e-6, rtol=0)
    old = table.drop_duplicates("cell_id").set_index("cell_id").loc[ids]
    np.testing.assert_array_equal(reprojected.eligible, old.eligible)
    distance = np.abs(reprojected.pseudotime - old.pseudotime)
    np.testing.assert_allclose(distance, 0.0, atol=1e-7, rtol=0)
    return float(distance.max())
