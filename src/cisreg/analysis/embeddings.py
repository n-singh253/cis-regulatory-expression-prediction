"""Seeded exploratory UMAPs and component-depth diagnostics."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def exploratory_umap(scores, *, seed=42, n_neighbors=15, min_dist=0.3, metric="euclidean"):
    """Embed finite component scores, with one worker for fixed-seed reproducibility."""
    from umap import UMAP

    if scores.ndim != 2 or scores.shape[0] < 4 or not np.isfinite(scores).all():
        raise ValueError("UMAP requires finite scores for at least four cells")
    return UMAP(
        n_neighbors=min(n_neighbors, scores.shape[0] - 1),
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        n_jobs=1,
        init="random",
    ).fit_transform(scores)


def depth_correlations(scores, depth_fields):
    """Report depth correlations for all components; never select components implicitly."""
    rows = []
    for key, depth in depth_fields.items():
        values = np.asarray(depth, dtype=float)
        for i in range(scores.shape[1]):
            valid = np.isfinite(values) & np.isfinite(scores[:, i])
            x, y = scores[valid, i], values[valid]
            usable = len(y) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0
            rows.append(
                {
                    "component": i + 1,
                    "depth_metric": key,
                    "n_cells": int(valid.sum()),
                    "pearson": float(pearsonr(x, y).statistic) if usable else np.nan,
                    "spearman": float(spearmanr(x, y).statistic) if usable else np.nan,
                    "retained": True,
                }
            )
    return pd.DataFrame(rows)
