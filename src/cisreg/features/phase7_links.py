"""Local, depth-adjusted co-accessibility of promoter and distal peaks."""

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from cisreg.features.phase4_atac import derangement


def residualize(values, covariates, weights=None):
    """Remove a fitted intercept and the supplied covariates by least squares."""
    x = np.column_stack([np.ones(len(values)), covariates])
    if weights is None:
        weights = np.ones(len(values))
    w = np.sqrt(weights)[:, None]
    coef = np.linalg.lstsq(x * w, values * w, rcond=None)[0]
    return values - x @ coef


def neighborhoods(lsi, depth, size, seed):
    """Disjoint local groups around seeded anchors in depth-adjusted ATAC LSI."""
    coordinates = StandardScaler().fit_transform(residualize(lsi[:, 1:], depth))
    order = np.random.default_rng(seed).permutation(len(coordinates))
    groups = []
    while len(order) >= size or not groups:
        distances = np.sum((coordinates[order] - coordinates[order[0]]) ** 2, axis=1)
        closest = np.argsort(distances, kind="stable")[:size]
        groups.append(order[closest])
        order = np.delete(order, closest)
    if len(order) >= size // 2:
        groups.append(order)
    elif len(order):
        centers = np.stack([coordinates[group].mean(axis=0) for group in groups])
        nearest = np.argmin(np.sum((coordinates[order, None] - centers) ** 2, axis=2), axis=1)
        groups = [np.r_[group, order[nearest == i]] for i, group in enumerate(groups)]
    membership = np.empty(len(lsi), dtype=int)
    for i, group in enumerate(groups):
        membership[group] = i
    return membership


class Coaccessibility:
    """Fit from one explicit training slice. Only coordinates and selected indices leave it."""

    def __init__(self, counts, lsi, depth, config):
        if counts.shape[0] != len(lsi) or len(lsi) != len(depth):
            raise ValueError("Neighborhood inputs must have identical fitting rows")
        self.config = config
        self.counts = counts
        self.groups = neighborhoods(
            lsi, depth, config["neighborhood_size"], config["neighborhood_seed"]
        )
        self.sizes = np.bincount(self.groups)
        self.membership = sparse.csr_matrix(
            (np.ones(len(lsi)), (self.groups, np.arange(len(lsi)))),
            shape=(len(self.sizes), len(lsi)),
        )
        self.group_depth = (self.membership @ depth) / self.sizes[:, None]

    def score(self, promoter, distal, centers, peak_names):
        """Best distance-weighted positive anchor per eligible distal candidate."""
        config = self.config
        positions = np.r_[promoter, distal].astype(int)
        binary = (self.counts[:, positions] > 0).astype(np.float64)
        detected = np.asarray(binary.sum(axis=0)).ravel().astype(int)
        mean_counts = np.asarray(self.counts[:, positions].mean(axis=0)).ravel()
        group_counts = (self.membership @ binary).toarray()
        n_groups = np.count_nonzero(group_counts, axis=0)
        fractions = (group_counts + 0.5) / (self.sizes[:, None] + 1)
        adjusted = residualize(np.arcsin(np.sqrt(fractions)), self.group_depth, self.sizes)
        adjusted *= np.sqrt(self.sizes)[:, None]
        norms = np.linalg.norm(adjusted, axis=0)
        covered = (
            (detected >= config["minimum_cells"])
            & (n_groups >= config["minimum_neighborhoods"])
            & (norms > 1e-8)
        )
        n = len(promoter)
        p = np.flatnonzero(covered[:n])
        d = np.flatnonzero(covered[n:])
        table = pd.DataFrame(
            {
                "peak_position": distal,
                "detected_cells": detected[n:],
                "detected_neighborhoods": n_groups[n:],
                "mean_raw_count": mean_counts[n:],
                "coverage_eligible": covered[n:],
                "anchor_position": -1,
                "anchor_detected_cells": 0,
                "anchor_detected_neighborhoods": 0,
                "anchor_distance_bp": np.nan,
                "coaccess_correlation": np.nan,
                "coaccess_score": np.nan,
            }
        )
        if len(p) and len(d):
            q = n + d
            p = p[np.argsort(peak_names[positions[p]], kind="stable")]
            correlation = (adjusted[:, p].T @ adjusted[:, q]) / (norms[p, None] * norms[q])
            correlation = np.clip(correlation, -1, 1)
            distance = np.abs(centers[positions[p], None] - centers[positions[q]])
            scores = correlation / np.sqrt(1 + distance / config["distance_scale_bp"])
            # Prefer anchors satisfying the raw correlation threshold. Keep the best
            # signed score for diagnostics even when no anchor passes.
            qualifying = correlation >= config["minimum_correlation"]
            pair_rank = np.where(qualifying, scores, -np.inf)
            best = np.where(qualifying.any(axis=0), pair_rank.argmax(axis=0), scores.argmax(axis=0))
            k = np.arange(len(d))
            anchors = p[best]
            table.loc[d, "anchor_position"] = positions[anchors]
            table.loc[d, "anchor_detected_cells"] = detected[anchors]
            table.loc[d, "anchor_detected_neighborhoods"] = n_groups[anchors]
            table.loc[d, "anchor_distance_bp"] = distance[best, k]
            table.loc[d, "coaccess_correlation"] = correlation[best, k]
            table.loc[d, "coaccess_score"] = scores[best, k]
        return table, int(len(p))


def ranked_links(table, peak_names, maximum, threshold):
    eligible = table[table.coaccess_correlation.ge(threshold)].copy()
    eligible["peak_id"] = peak_names[eligible.peak_position.to_numpy(dtype=int)]
    ranked = eligible.sort_values(["coaccess_score", "peak_id"], ascending=[False, True])
    return ranked.head(maximum)


def matched_peaks(table, selected, seed, jitter):
    """One-to-one local control matching on distance, prevalence and coverage."""
    source = table.set_index("peak_position").loc[selected]
    pool = table[table.match_eligible & ~table.peak_position.isin(selected)]
    if len(pool) < len(source):
        raise ValueError("Too few eligible nonlinked peaks for a matched control")
    covariates = ["detected_cells", "detected_neighborhoods", "mean_raw_count", "tss_distance_bp"]
    # One natural-log unit for coverage, and log(1 + distance/2 kb) for distance.
    scales = np.array([1, 1, 0.01, 2000])
    a = np.log1p(source[covariates].to_numpy() / scales)
    b = np.log1p(pool[covariates].to_numpy() / scales)
    cost = np.abs(a[:, None, :] - b[None, :, :]).mean(axis=2)
    rng = np.random.default_rng(seed)
    rows, cols = linear_sum_assignment(cost + rng.uniform(0, jitter, size=cost.shape))
    return pool.peak_position.to_numpy(dtype=int)[cols].tolist(), cost[rows, cols].tolist()


def permuted_blocks(pcs_fit, queries, *, n_states, state_seed, seeds):
    """Fit RNA states only on fitting rows, then permute each block on its own."""
    states = KMeans(n_clusters=n_states, n_init=10, random_state=state_seed).fit(pcs_fit)
    labels = [
        states.labels_,
        *(states.predict(q) if len(q) else np.empty(0, dtype=int) for q in queries),
    ]
    source = {
        seed: [
            derangement(group, np.arange(len(group)), seed + 104729 * b)
            for b, group in enumerate(labels)
        ]
        for seed in seeds
    }
    return states, labels, source


def combine(pcs, promoter, distal, *, use_promoter, weights=()):
    """Preserve separate promoter and distal columns, including a genuine empty distal block."""
    if len(pcs) != len(promoter) or len(pcs) != len(distal):
        raise ValueError("Cis features must align to RNA rows")
    if len(weights):
        weights = np.asarray(weights, dtype=float)
        if len(weights) != distal.shape[1] or (weights <= 0).any():
            raise ValueError("Positive aggregate weights must match linked distal columns")
        distal = (distal @ (weights / weights.sum()))[:, None]
    return np.column_stack([pcs, promoter if use_promoter else promoter[:, :0], distal])
