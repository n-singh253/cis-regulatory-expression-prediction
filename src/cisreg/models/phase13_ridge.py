"""Efficient Gaussian block ridge using a shared eigensystem per penalty ratio."""

import numpy as np
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler


def grids(settings, original, has_atac, *, original_grid):
    grids_by_name = {"extended": [(a, 1.0) for a in [*original, *settings["larger_alphas"]]]}
    if original_grid:
        grids_by_name["original"] = [(a, 1.0) for a in original]
    if has_atac:
        grids_by_name["block"] = [
            (penalty, ratio)
            for ratio in [*settings["block_atac_ratios"], np.inf]
            for penalty in settings["block_mse_penalties"]
        ]
    else:
        grids_by_name["block"] = [(penalty, 1.0) for penalty in settings["block_mse_penalties"]]
    return grids_by_name


class RidgePath:
    def __init__(self, fit, y, rna_width):
        self.scaler = StandardScaler()
        self.x = self.scaler.fit_transform(fit.astype(float))
        self.mean = y.mean(axis=0)
        self.gram = self.x.T @ self.x
        self.xy = self.x.T @ (y - self.mean)
        self.n, self.width = self.x.shape
        self.rna_width = rna_width

    def path(self, candidates, mode):
        """Return standardized coefficients, unpenalized outcome mean, and effective df."""
        ratios = sorted({ratio for _, ratio in candidates})
        result = {}
        for ratio in ratios:
            # Standardized design rescaling converts a two-penalty solve into isotropic ridge.
            scale = np.ones(self.width)
            scale[self.rna_width :] = 1 / np.sqrt(ratio)
            spectrum, vectors = eigh(self.gram * np.outer(scale, scale), check_finite=False)
            spectrum = np.maximum(spectrum, 0)
            rotated = vectors.T @ (scale[:, None] * self.xy)
            for penalty, current in candidates:
                if ratio == current:
                    alpha = penalty * self.n if mode == "block" else penalty
                    beta = scale[:, None] * (vectors @ (rotated / (spectrum + alpha)[:, None]))
                    result[penalty, ratio] = (beta, float(np.sum(spectrum / (spectrum + alpha))))
        return result

    def cross_validate(self, query, y, candidates, mode):
        z = self.scaler.transform(query)
        path = self.path(candidates, mode)
        return np.asarray(
            [np.sum((z @ path[pair][0] + self.mean - y) ** 2, axis=0) for pair in candidates]
        )

    def fit_selected(self, candidates, mode, selected):
        path = self.path(sorted(set(selected)), mode)
        weights = np.column_stack([path[key][0][:, i] for i, key in enumerate(selected)])
        df = np.array([path[key][1] for key in selected])
        return weights, df


def choose(candidates, errors, cfg):
    # Prefer ATAC shrinkage at floating-point ties, then stronger total shrinkage.
    result = []
    for scores in errors.T:
        best = scores.min()
        eligible = np.flatnonzero(scores <= best + cfg["tie_absolute"] + cfg["tie_relative"] * best)
        result.append(candidates[max(eligible, key=lambda i: (candidates[i][1], candidates[i][0]))])
    return result
