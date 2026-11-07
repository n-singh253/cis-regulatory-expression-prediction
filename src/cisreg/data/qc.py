"""Sparse, representation-aware validation and quality-control calculations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

COUNT_STATES = {"counts", "count_like"}
DETECTION_STATES = COUNT_STATES | {"binary", "normalized", "log_normalized"}


def validate_matrix(matrix, *, shape=None, counts=False):
    """Reject invalid orientation, nonfinite values, and invalid count representations."""
    if len(matrix.shape) != 2 or (shape is not None and tuple(matrix.shape) != tuple(shape)):
        raise ValueError("Matrix must have the expected cells-by-features dimensions")
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    if not np.isfinite(values).all():
        raise ValueError("Matrix contains nonfinite values")
    if counts and ((values < 0).any() or not np.equal(values, np.rint(values)).all()):
        raise ValueError("Counts must be nonnegative and integer-valued")
    if sparse.issparse(matrix):
        matrix.check_format(full_check=True)
        if not matrix.has_canonical_format:
            raise ValueError("Sparse matrix contains duplicate or unsorted indices")


@dataclass
class QCResult:
    """Cell and feature metrics plus summaries for the measured feature universe."""

    cells: pd.DataFrame
    features: pd.DataFrame
    summary: dict


def calculate_qc(matrix, *, state, cell_ids, feature_ids, mitochondrial=None):
    """Compute supported QC; totals are called counts only for explicit count states."""
    if state not in DETECTION_STATES:
        raise ValueError(f"QC unsupported for representation {state}")
    validate_matrix(matrix, shape=(len(cell_ids), len(feature_ids)), counts=state in COUNT_STATES)
    x = sparse.csr_matrix(matrix, copy=True)
    x.eliminate_zeros()
    if (x.data < 0).any():
        raise ValueError("Detection QC requires nonnegative data")
    detected = np.diff(x.indptr)
    cells = pd.DataFrame({"phase1_detected_features": detected}, index=pd.Index(cell_ids))
    frequency = np.bincount(x.indices, minlength=x.shape[1])
    features = pd.DataFrame(
        {"phase1_detection_count": frequency, "phase1_detection_fraction": frequency / x.shape[0]},
        index=pd.Index(feature_ids),
    )
    omitted = []
    if state in COUNT_STATES:
        totals = np.asarray(x.sum(axis=1, dtype=np.float64)).ravel()
        cells["phase1_total_counts"] = totals
        if mitochondrial is not None:
            mt = np.asarray(mitochondrial, dtype=bool)
            if mt.shape != (x.shape[1],) or not mt.any():
                raise ValueError("Mitochondrial annotation must identify measured features")
            mt_totals = np.asarray(x[:, mt].sum(axis=1, dtype=np.float64)).ravel()
            cells["phase1_pct_counts_mt"] = np.divide(
                100 * mt_totals, totals, out=np.full_like(totals, np.nan), where=totals > 0
            )
        else:
            omitted.append("Mitochondrial percentage: no verified mitochondrial annotation")
    else:
        omitted.append("Sequencing counts and mitochondrial count percentage: not a count matrix")
    summary = {
        "n_cells": x.shape[0],
        "n_features": x.shape[1],
        "nnz": int(x.nnz),
        "sparsity": float(1 - x.nnz / (x.shape[0] * x.shape[1])),
        "state": state,
        "zero_library_cells": int((detected == 0).sum()),
        "omitted": omitted,
        "cell_metrics": cells.describe().to_dict(),
    }
    return QCResult(cells, features, summary)


def metadata_summary(obs, fields):
    """Report absent columns and missing values without fabricating annotations."""
    return {
        key: {
            "present": key in obs,
            "missing": int(obs[key].isna().sum()) if key in obs else len(obs),
            "n_unique": int(obs[key].nunique()) if key in obs else 0,
        }
        for key in fields
    }
