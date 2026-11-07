"""Sparse train-fitted TF-IDF/LSI; no learned peak-to-gene associations."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from cisreg.data.preprocess import check_features
from cisreg.data.qc import validate_matrix


class ATACTransformer:
    """Fit IDF and LSI on training cells and retain every component by default."""

    def __init__(self, n_components=50, n_iter=7, seed=42):
        self.n_components = n_components
        self.n_iter = n_iter
        self.seed = seed

    @staticmethod
    def _input(matrix, state):
        if state not in {"counts", "count_like", "binary"}:
            raise ValueError("TF-IDF requires counts/binary input; refusing repeated TF-IDF")
        validate_matrix(matrix, counts=True)
        x = sparse.csr_matrix(matrix, dtype=np.float32, copy=True)
        x.eliminate_zeros()
        if state == "binary" and not np.all(x.data == 1):
            raise ValueError("Binary accessibility contains values other than zero or one")
        return x

    def fit(self, matrix, feature_ids, *, state, purpose="supervised"):
        if purpose not in {"supervised", "exploratory"}:
            raise ValueError("Unknown fit purpose")
        validate_matrix(matrix, shape=(matrix.shape[0], len(feature_ids)))
        self.feature_ids_ = pd.Index(feature_ids).copy()
        if not self.feature_ids_.is_unique:
            raise ValueError("Duplicate peak identifiers")
        x = self._input(matrix, state)
        df = np.bincount(x.indices, minlength=x.shape[1])
        self.idf_ = np.log1p(x.shape[0] / (1 + df)).astype(np.float32)
        k = min(self.n_components, x.shape[0] - 1, x.shape[1] - 1)
        if k < 1:
            raise ValueError("LSI requires at least two cells and features")
        self.svd_ = TruncatedSVD(
            n_components=k, n_iter=self.n_iter, random_state=self.seed, algorithm="randomized"
        )
        self.svd_.fit(self._tfidf(x))
        self.purpose_ = purpose
        return self

    def _tfidf(self, matrix):
        return normalize(matrix, norm="l1", axis=1, copy=True).multiply(self.idf_).tocsr()

    def transform(self, matrix, feature_ids, *, state, purpose="supervised"):
        check_features(self.feature_ids_, feature_ids)
        if self.purpose_ == "exploratory" and purpose != "exploratory":
            raise ValueError("Exploratory fit cannot supply supervised held-out features")
        return self.svd_.transform(self._tfidf(self._input(matrix, state)))
