"""Read-only HDF5 inventory, chunked integrity checks, and safe raw-input relocation."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
from anndata.io import read_elem, sparse_dataset


def sha256(path):
    """Hash file bytes without loading the file into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_metadata(path):
    """Read annotations only; do not materialize counts or gene-activity matrices."""
    with h5py.File(path, "r") as f:
        return read_elem(f["obs"]), read_elem(f["var"])


def read_sparse(path, key="X"):
    """Load one explicitly requested sparse matrix into memory."""
    with h5py.File(path, "r") as f:
        return sparse_dataset(f[key]).to_memory()


def _matrix_inventory(group, expected_shape=None, chunk_entries=1_000_000):
    if isinstance(group, h5py.Dataset):
        if group.ndim != 2:
            raise ValueError("Dense matrix must be two dimensional")
        shape = group.shape
        count_like, nonnegative, finite, binary = True, True, True, True
        minimum, maximum, nnz = np.inf, -np.inf, 0
        for start in range(0, shape[0], 256):
            v = group[start : start + 256]
            finite &= bool(np.isfinite(v).all())
            nonnegative &= bool((v >= 0).all())
            count_like &= bool(np.equal(v, np.rint(v)).all())
            binary &= bool(np.isin(v, [0, 1]).all())
            minimum, maximum = min(minimum, v.min()), max(maximum, v.max())
            nnz += np.count_nonzero(v)
        storage_bytes = group.size * group.dtype.itemsize
        dtype, storage = str(group.dtype), "dense"
    else:
        storage = group.attrs["encoding-type"]
        if storage not in {"csr_matrix", "csc_matrix"}:
            raise ValueError(f"Unsupported matrix storage {storage}")
        shape = tuple(int(v) for v in group.attrs["shape"])
        ptr = group["indptr"][:]
        axis_length = shape[0] if storage == "csr_matrix" else shape[1]
        bound = shape[1] if storage == "csr_matrix" else shape[0]
        if len(ptr) != axis_length + 1 or ptr[0] != 0 or (np.diff(ptr) < 0).any():
            raise ValueError("Malformed sparse indptr")
        n = group["data"].size
        if ptr[-1] != n or group["indices"].size != n:
            raise ValueError("Sparse data and index dimensions disagree")
        finite, nonnegative, count_like, binary = True, True, True, True
        minimum, maximum, nnz = 0.0, 0.0, 0
        previous_index = None
        # Check values, bounds, and canonical ordering across chunk boundaries.
        for start in range(0, n, chunk_entries):
            end = min(start + chunk_entries, n)
            v, indices = group["data"][start:end], group["indices"][start:end]
            finite &= bool(np.isfinite(v).all())
            nonnegative &= bool((v >= 0).all())
            count_like &= bool(np.equal(v, np.rint(v)).all())
            binary &= bool(np.isin(v, [0, 1]).all())
            if (indices < 0).any() or (indices >= bound).any():
                raise ValueError("Sparse index out of bounds")
            positions = np.arange(start, end)
            if previous_index is not None:
                bad = np.r_[indices[0] <= previous_index, np.diff(indices) <= 0]
            else:
                bad = np.r_[False, np.diff(indices) <= 0]
            bad_positions = positions[bad]
            boundaries = ptr[np.searchsorted(ptr, bad_positions)]
            if not np.array_equal(boundaries, bad_positions):
                raise ValueError("Sparse indices are unsorted or duplicated within a row/column")
            if len(indices):
                previous_index = indices[-1]
                minimum, maximum = min(minimum, v.min()), max(maximum, v.max())
            nnz += np.count_nonzero(v)
        storage_bytes = sum(group[k].size * group[k].dtype.itemsize for k in group)
        dtype = str(group["data"].dtype)
    if expected_shape is not None and tuple(shape) != tuple(expected_shape):
        raise ValueError("Matrix dimensions disagree with observation/feature annotations")
    if not finite:
        raise ValueError("Nonfinite matrix entries")
    return {
        "shape": list(shape),
        "storage": storage,
        "dtype": dtype,
        "storage_bytes": int(storage_bytes),
        "nnz": int(nnz),
        "sparsity": float(1 - nnz / (shape[0] * shape[1])),
        "min": float(minimum),
        "max": float(maximum),
        "finite": finite,
        "nonnegative": nonnegative,
        "integer_valued": count_like,
        "binary": binary,
        "full_validation": True,
    }


def inspect_h5ad(path):
    """Validate complete X/count matrices, preserving epistemic limits of provenance."""
    obs, var = read_metadata(path)
    if not obs.index.is_unique or not var.index.is_unique:
        raise ValueError(f"Duplicate identifiers in {path}")
    result = {
        "opened": True,
        "n_cells": len(obs),
        "n_features": len(var),
        "unique_cells": True,
        "unique_features": True,
        "obs_columns": {k: str(v) for k, v in obs.dtypes.items()},
        "var_columns": {k: str(v) for k, v in var.dtypes.items()},
        "cell_identifier_examples": list(obs.index[:3]),
        "feature_identifier_examples": list(var.index[:3]),
        "matrices": {},
        "metadata": {},
    }
    with h5py.File(path, "r") as f:
        result["matrices"]["X"] = _matrix_inventory(f["X"], (len(obs), len(var)))
        for key in ["layers", "obsm", "varm", "obsp", "uns"]:
            result[key] = list(f[key]) if key in f else []
        for key in result["layers"]:
            result["matrices"][f"layers/{key}"] = _matrix_inventory(
                f[f"layers/{key}"], (len(obs), len(var))
            )
            if key == "counts":
                checked = result["matrices"]["layers/counts"]
                if not checked["integer_valued"] or not checked["nonnegative"]:
                    raise ValueError("The declared counts layer is not nonnegative integer-valued")
        result["raw_present"] = "raw" in f
        if "raw" in f:
            result["matrices"]["raw/X"] = _matrix_inventory(f["raw/X"])
        result["existing_embeddings"] = {
            key: list(f["obsm"][key].shape)
            for key in result["obsm"]
            if isinstance(f["obsm"][key], h5py.Dataset)
        }
        for key in result["uns"]:
            if key != "ATAC_gene_activity_var_names":
                result["metadata"][key] = str(read_elem(f["uns"][key]))[:2000]
    return result


def locate_inputs(root, dataset):
    """Discover by existing filename patterns in root and canonical raw directories."""
    root = Path(root)
    candidates = list(root.glob("*.h5ad")) + list((root / "data/raw" / dataset).glob("*.h5ad"))
    result = {}
    for path in candidates:
        name = path.name.lower()
        role = None
        if dataset == "mouse_skin" and "skin" in name:
            role = "rna" if "rna" in name else "atac" if "atac" in name else None
        elif dataset == "bone_marrow" and "gse194122" in name and "multiome" in name:
            role = "multiome"
        if role:
            if role in result:
                raise ValueError(f"Ambiguous {dataset}/{role} files")
            result[role] = path
    expected = {"rna", "atac"} if dataset == "mouse_skin" else {"multiome"}
    if set(result) != expected:
        raise FileNotFoundError(
            f"Expected {expected}; discovered {result}. No downloads performed."
        )
    return result


def organize_input(path, root, dataset):
    """Fully validate and hash before same-device rename; never replace an existing file."""
    path, root = Path(path), Path(root)
    tracked = (
        subprocess.run(
            ["git", "ls-files", "--error-unmatch", str(path.relative_to(root))],
            cwd=root,
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )
    if tracked:
        raise ValueError(f"Raw input is tracked by Git: {path}")
    inventory = inspect_h5ad(path)
    digest = sha256(path)
    destination = root / "data/raw" / dataset / path.name
    source_stat = path.stat()
    if path != destination:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        if path.stat().st_dev != destination.parent.stat().st_dev:
            raise RuntimeError("Raw relocation requires the same filesystem; refusing a large copy")
        os.rename(path, destination)
    if sha256(destination) != digest:
        raise RuntimeError("Raw file checksum changed during relocation")
    inventory.update(
        {
            "original_path": str(path.relative_to(root)),
            "path": str(destination.relative_to(root)),
            "bytes": source_stat.st_size,
            "device": source_stat.st_dev,
            "sha256": digest,
            "git_tracked": tracked,
            "disk_free_bytes": shutil.disk_usage(root).free,
        }
    )
    return destination, inventory
