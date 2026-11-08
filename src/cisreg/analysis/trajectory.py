"""Training-only diffusion pseudotime, biological root diagnostics, and frozen projection."""

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from cisreg.analysis.lineage import TACS

EARLY_MARKERS = ("Dlx3", "Shh")
TERMINAL_MARKERS = ("Wnt3", "Krt31", "Krt32", "Krt33a", "Krt35", "Krt86")
PRIMING_MARKERS = ("Lef1", "Hoxc13")
CYCLING_MARKERS = ("Mki67", "Top2a", "Pcna", "Cenpf")


def marker_matrix(log_expression, gene_ids):
    """Only a small marker matrix is dense; the full RNA matrix remains sparse."""
    index = pd.Index(gene_ids)
    names = [
        g
        for g in (*EARLY_MARKERS, *TERMINAL_MARKERS, *PRIMING_MARKERS, *CYCLING_MARKERS)
        if g in index
    ]
    return pd.DataFrame(log_expression[:, index.get_indexer(names)].toarray(), columns=names)


def standardized_marker_scores(markers):
    std = markers.std(axis=0, ddof=0).replace(0, 1)
    scaled = (markers - markers.mean(axis=0)) / std
    early = [g for g in EARLY_MARKERS if g in scaled]
    terminal = [g for g in TERMINAL_MARKERS if g in scaled]
    if not early or len(terminal) < 2:
        raise ValueError("Insufficient available biological marker panels")
    return pd.DataFrame(
        {"early_score": scaled[early].mean(axis=1), "terminal_score": scaled[terminal].mean(axis=1)}
    )


def candidate_roots(scores, populations, cell_ids, marker_scores, seed=42):
    """Early-state medoid plus two seeded alternatives within each TAC population."""
    labels, ids = np.asarray(populations, dtype=str), np.asarray(cell_ids, dtype=str)
    early = marker_scores.early_score.to_numpy() - marker_scores.terminal_score.to_numpy()
    candidates = []
    rng = np.random.default_rng(seed)
    for population in TACS:
        available = np.flatnonzero(labels == population)
        if not len(available):
            continue
        pool = available[early[available] >= np.quantile(early[available], 0.75)]
        if not len(pool):
            continue
        # Exact PCA medoid; pool is small relative to the full dataset.
        distances = cdist(scores[pool], scores[pool])
        medoid = pool[np.lexsort((ids[pool], distances.sum(axis=1)))[0]]
        rest = pool[pool != medoid]
        alternatives = rng.choice(rest, size=min(2, len(rest)), replace=False)
        for rank, row in enumerate([medoid, *alternatives]):
            candidates.append(
                {
                    "row": int(row),
                    "cell_id": ids[row],
                    "population": population,
                    "kind": "medoid" if rank == 0 else "alternative",
                    "population_early_score": float(np.median(early[available])),
                    "cell_early_minus_terminal": float(early[row]),
                }
            )
    if not candidates:
        raise ValueError("No candidate TAC roots")
    chosen = sorted(
        [r for r in candidates if r["kind"] == "medoid"],
        key=lambda r: (-r["population_early_score"], r["population"], r["cell_id"]),
    )[0]
    return candidates, chosen


def normalize_pseudotime(values):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    result = np.full(len(values), np.nan)
    if finite.sum() < 2 or np.ptp(values[finite]) <= 0:
        raise ValueError("Pseudotime has no finite nonconstant training coverage")
    lower, upper = float(values[finite].min()), float(values[finite].max())
    result[finite] = (values[finite] - lower) / (upper - lower)
    return result, {"lower": lower, "upper": upper}


def fit_dpt(graph_object, root, *, seed=42):
    """Run DPT in the root component, leaving every disconnected cell unassigned."""
    _, components = connected_components(graph_object.obsp["connectivities"], directed=False)
    mask = components == components[root]
    selected = np.flatnonzero(mask)
    obj = graph_object[mask].copy()
    # Slicing preserves the training graph; no held-out neighbors are added.
    local_root = int(np.flatnonzero(selected == root)[0])
    if len(selected) < 12:
        raise ValueError("Root component too small for ten diffusion components")
    sc.tl.diffmap(obj, n_comps=10, random_state=seed)
    obj.uns["iroot"] = local_root
    sc.tl.dpt(obj, n_dcs=10, n_branchings=0)
    time, scale = normalize_pseudotime(obj.obs.dpt_pseudotime.to_numpy())
    full = np.full(len(components), np.nan)
    full[selected] = time
    coords = np.full((len(components), 10), np.nan)
    coords[selected] = obj.obsm["X_diffmap"]
    return full, coords, mask, scale


def binned_association(time, values, bins=20):
    """Rank association of equal-count-bin means; not a chronological validation test."""
    valid = np.isfinite(time) & np.isfinite(values)
    if valid.sum() < bins or np.ptp(values[valid]) == 0:
        return np.nan
    order = np.argsort(time[valid], kind="stable")
    chunks = np.array_split(order, bins)
    t = np.asarray(time)[valid]
    x = np.asarray(values)[valid]
    means = [x[c].mean() for c in chunks]
    return float(spearmanr([t[c].mean() for c in chunks], means).statistic)


def trajectory_gate(time, populations, root, markers, marker_scores, correlations, config):
    """Apply prespecified operational checks without post-hoc threshold relaxation."""
    labels = np.asarray(populations, dtype=str)
    finite = np.isfinite(time)
    tacs = np.isin(labels, TACS)
    hair = labels == "Hair Shaft-cuticle.cortex"
    root_group = labels == root["population"]
    separation = float(np.nanmedian(time[hair]) - np.nanmedian(time[root_group]))
    module_rho = binned_association(time, marker_scores.terminal_score.to_numpy())
    individual = {
        g: binned_association(time, markers[g].to_numpy()) for g in TERMINAL_MARKERS if g in markers
    }
    comparable = correlations.loc[correlations.comparable, "spearman"].to_numpy(dtype=float)
    direction_ok = bool(correlations.direction_agrees.all()) if len(correlations) else False
    checks = {
        "minimum_training_TAC": int((tacs & finite).sum()) >= config["minimum_population_cells"],
        "minimum_training_hair_shaft": int((hair & finite).sum())
        >= config["minimum_population_cells"],
        "root_component_coverage": float(finite.mean())
        >= config["minimum_root_component_fraction"],
        "terminal_population_separation": separation >= config["minimum_population_separation"],
        "terminal_module_trend": bool(
            np.isfinite(module_rho) and module_rho >= config["minimum_module_rho"]
        ),
        "individual_terminal_trends": sum(
            np.isfinite(v) and v >= config["minimum_marker_rho"] for v in individual.values()
        )
        >= 2,
        "root_direction_agreement": direction_ok,
        "stability_comparisons_available": len(comparable) > 0 and np.isfinite(comparable).all(),
        "median_stability": bool(
            len(comparable) and np.nanmedian(comparable) >= config["minimum_median_stability"]
        ),
        "minimum_stability": bool(
            len(comparable) and np.nanmin(comparable) >= config["minimum_stability"]
        ),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "n_training_TAC": int((tacs & finite).sum()),
        "n_training_hair_shaft": int((hair & finite).sum()),
        "root_component_fraction": float(finite.mean()),
        "population_separation": separation,
        "terminal_module_rho": module_rho,
        "individual_marker_rhos": individual,
        "median_stability_rho": float(np.nanmedian(comparable)) if len(comparable) else None,
        "minimum_stability_rho": float(np.nanmin(comparable)) if len(comparable) else None,
    }


class PseudotimeProjector:
    """Frozen inverse-distance training-neighbor approximation, distinct from exact DPT."""

    def __init__(self, neighbors=15, maximum_dispersion=0.15):
        self.neighbors = neighbors
        self.maximum_dispersion = maximum_dispersion

    def fit(self, scores, times, cell_ids):
        valid = np.isfinite(times)
        self.scores_ = np.asarray(scores)[valid]
        self.times_ = np.asarray(times)[valid]
        self.cell_ids_ = np.asarray(cell_ids, dtype=str)[valid]
        if len(self.times_) < 3:
            raise ValueError("Insufficient finite training reference cells")
        self.k_ = min(self.neighbors, len(self.times_) - 1)
        self.index_ = NearestNeighbors(n_neighbors=self.k_ + 1, algorithm="brute").fit(self.scores_)
        distances, indices = self.index_.kneighbors(self.scores_)
        leave_one_out = []
        for row, (d, ids) in enumerate(zip(distances, indices, strict=True)):
            leave_one_out.append(d[ids != row][: self.k_].mean())
        self.distance_threshold_ = float(np.quantile(leave_one_out, 0.99))
        return self

    def transform(self, scores):
        distances, indices = self.index_.kneighbors(scores, n_neighbors=self.k_)
        zero = distances <= 1e-12
        weights = 1 / np.maximum(distances, 1e-12)
        weights[zero.any(axis=1)] = zero[zero.any(axis=1)]
        weights /= weights.sum(axis=1, keepdims=True)
        values = self.times_[indices]
        times = (weights * values).sum(axis=1)
        dispersion = np.sqrt((weights * (values - times[:, None]) ** 2).sum(axis=1))
        distance = distances.mean(axis=1)
        return pd.DataFrame(
            {
                "pseudotime": times,
                "projection_dispersion": dispersion,
                "projection_distance": distance,
                "projection_reliable": (dispersion <= self.maximum_dispersion)
                & (distance <= self.distance_threshold_),
                "assignment_method": "training_neighbor_approximation",
            }
        )
