"""Exact pairing and train-fitted RNA preprocessing with explicit representations."""

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from cisreg.data.qc import validate_matrix


def align_paired(rna_obs, atac_obs, annotation_keys=("cell_type", "stage", "split")):
    """Return ATAC positional indices aligned to RNA; require identical unique cell sets."""
    if not rna_obs.index.is_unique or not atac_obs.index.is_unique:
        raise ValueError("Duplicate cell identifiers prevent one-to-one pairing")
    if len(rna_obs) != len(atac_obs) or set(rna_obs.index) != set(atac_obs.index):
        raise ValueError("RNA and ATAC cell populations differ; no inferred mappings are allowed")
    positions = atac_obs.index.get_indexer(rna_obs.index)
    aligned = atac_obs.iloc[positions]
    for key in annotation_keys:
        if key in rna_obs and key in aligned:
            a, b = rna_obs[key].astype(object), aligned[key].astype(object)
            same = a.eq(b) | (a.isna() & b.isna())
            if not same.all():
                raise ValueError(f"Conflicting paired annotation: {key}")
    return positions


def log_normalize(matrix, *, state, target_sum=10_000):
    """Normalize raw/count-like RNA once, returning a sparse log-expression copy."""
    if state not in {"counts", "count_like"}:
        raise ValueError("Normalization requires counts; refusing possible double normalization")
    validate_matrix(matrix, counts=True)
    x = normalize(sparse.csr_matrix(matrix, dtype=np.float32), norm="l1", axis=1, copy=True)
    x *= target_sum
    x.data = np.log1p(x.data)
    return x


def check_features(expected, observed):
    """Require the exact fitted feature identity and order at transformation time."""
    if not pd.Index(expected).equals(pd.Index(observed)):
        raise ValueError("Feature identifiers or order differ from fitted training features")


class RNATransformer:
    """Learn HVGs/PCA on training rows; per-cell normalization is stateless.

    No feature scaling is used. Centered sparse ARPACK PCA densifies only the small
    component scores/loadings, never the full cell-by-gene matrix.
    """

    def __init__(self, n_hvg=2000, n_components=50, target_sum=10_000, seed=42):
        self.n_hvg = n_hvg
        self.n_components = n_components
        self.target_sum = target_sum
        self.seed = seed

    def prepare(self, matrix, *, state):
        if state in {"counts", "count_like"}:
            return log_normalize(matrix, state=state, target_sum=self.target_sum)
        if state == "log_normalized":
            validate_matrix(matrix)
            if (matrix.data < 0).any():
                raise ValueError("Log-normalized expression must be nonnegative")
            return sparse.csr_matrix(matrix, dtype=np.float32, copy=True)
        raise ValueError("RNA PCA needs counts or explicitly log-normalized expression")

    def fit(self, matrix, feature_ids, *, state, purpose="supervised"):
        if purpose not in {"supervised", "exploratory"}:
            raise ValueError("Unknown fit purpose")
        validate_matrix(matrix, shape=(matrix.shape[0], len(feature_ids)))
        if matrix.shape[0] < 3 or matrix.shape[1] < 3:
            raise ValueError("PCA needs at least three cells and three genes")
        self.feature_ids_ = pd.Index(feature_ids).copy()
        if not self.feature_ids_.is_unique:
            raise ValueError("Duplicate gene identifiers")
        x = self.prepare(matrix, state=state)
        info = ad.AnnData(x, var=pd.DataFrame(index=self.feature_ids_))
        sc.pp.highly_variable_genes(info, flavor="seurat", n_top_genes=min(self.n_hvg, x.shape[1]))
        self.hvg_mask_ = info.var.highly_variable.to_numpy().copy()
        if self.hvg_mask_.sum() > self.n_hvg:
            ranking = np.argsort(
                -np.nan_to_num(info.var.dispersions_norm.to_numpy(), nan=-np.inf),
                kind="stable",
            )
            self.hvg_mask_[:] = False
            self.hvg_mask_[ranking[: self.n_hvg]] = True
        # Constant features carry no information and can make ARPACK unstable.
        means = np.asarray(x.mean(axis=0)).ravel()
        variances = np.asarray(x.power(2).mean(axis=0)).ravel() - means**2
        self.hvg_mask_ &= variances > 1e-8
        k = min(self.n_components, x.shape[0] - 1, int(self.hvg_mask_.sum()) - 1)
        if k < 1:
            raise ValueError("Too few variable genes for PCA")
        self.pca_ = PCA(n_components=k, svd_solver="arpack", random_state=self.seed)
        self.pca_.fit(x[:, self.hvg_mask_])
        self.purpose_ = purpose
        return self

    def transform(self, matrix, feature_ids, *, state, purpose="supervised"):
        check_features(self.feature_ids_, feature_ids)
        if self.purpose_ == "exploratory" and purpose != "exploratory":
            raise ValueError("Exploratory fit cannot supply supervised held-out features")
        return self.pca_.transform(self.prepare(matrix, state=state)[:, self.hvg_mask_])
