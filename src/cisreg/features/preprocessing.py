"""Train-only RNA features normalized over the full measured gene universe."""

import numpy as np
import pandas as pd

from cisreg.data.preprocess import RNATransformer, check_features, log_normalize


class TrainingRNAFeatures:
    """Wrap the existing PCA/HVG transformer while allowing explicit gene exclusions."""

    def __init__(self, n_hvg=2000, n_components=30, seed=42, excluded_genes=()):
        self.n_hvg = n_hvg
        self.n_components = n_components
        self.seed = seed
        self.excluded_genes = tuple(excluded_genes)

    def fit(self, counts, feature_ids, cell_ids):
        self.feature_ids_ = pd.Index(feature_ids).copy()
        self.training_ids_ = pd.Index(cell_ids).copy()
        if not self.training_ids_.is_unique or len(self.training_ids_) != counts.shape[0]:
            raise ValueError("Invalid training IDs")
        self.keep_ = ~self.feature_ids_.isin(self.excluded_genes)
        self.transformer_ = RNATransformer(
            n_hvg=self.n_hvg, n_components=self.n_components, seed=self.seed
        )
        # Exclusions occur AFTER full-library normalization, including for sensitivity runs.
        x = log_normalize(counts, state="count_like")
        self.transformer_.fit(
            x[:, self.keep_], self.feature_ids_[self.keep_], state="log_normalized"
        )
        return self

    def transform(self, counts, feature_ids):
        check_features(self.feature_ids_, feature_ids)
        x = log_normalize(counts, state="count_like")
        return self.transformer_.transform(
            x[:, self.keep_], self.feature_ids_[self.keep_], state="log_normalized"
        )

    def save(self, path):
        """Save numeric fitted state without serializing executable Python objects."""
        model = self.transformer_
        np.savez_compressed(
            path,
            feature_ids=self.feature_ids_.to_numpy(dtype=str),
            training_ids=self.training_ids_.to_numpy(dtype=str),
            keep=self.keep_,
            hvg_mask=model.hvg_mask_,
            pca_components=model.pca_.components_,
            pca_mean=model.pca_.mean_,
            pca_variance=model.pca_.explained_variance_ratio_,
        )
