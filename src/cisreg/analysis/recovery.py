"""Prespecified recovery diagnostics: population-root hypotheses, not prediction targets."""

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from cisreg.analysis.lineage import training_graph
from cisreg.analysis.trajectory import binned_association, fit_dpt


def population_roots(scores, populations, ids, root_population, *, seed=42):
    """Choose a population PCA medoid and two seeded central alternatives.

    No individual marker-expression threshold is used. The root population is a
    literature/annotation hypothesis; all marker evidence is evaluated at population level.
    """
    labels = np.asarray(populations, dtype=str)
    ids = np.asarray(ids, dtype=str)
    available = np.flatnonzero(labels == root_population)
    if len(available) < 3:
        raise ValueError("At least three candidate root-population cells are required")
    root_scores = scores[available]
    distance_sum = np.zeros(len(available))
    for start in range(0, len(available), 128):
        distance_sum[start : start + 128] = cdist(
            root_scores[start : start + 128], root_scores
        ).sum(axis=1)
    medoid = available[np.lexsort((ids[available], distance_sum))[0]]
    centroid_distance = np.linalg.norm(root_scores - root_scores.mean(axis=0), axis=1)
    central = available[centroid_distance <= np.median(centroid_distance)]
    pool = central[central != medoid]
    if len(pool) < 2:
        pool = available[available != medoid]
    alternatives = np.random.default_rng(seed).choice(pool, 2, replace=False)
    return [
        {
            "row": int(row),
            "cell_id": ids[row],
            "population": root_population,
            "kind": kind,
            "root_rule": "population_PCA_medoid_and_seeded_central_alternatives",
        }
        for row, kind in zip(
            [medoid, *alternatives],
            ["medoid", "central_alternative_1", "central_alternative_2"],
            strict=True,
        )
    ]


def component_summary(graph, populations, *, root=None):
    """Count every component and population without silently retaining only the largest."""
    _, labels = connected_components(graph, directed=False)
    rows = []
    for component in np.unique(labels):
        for population in sorted(set(populations)):
            n = int(((labels == component) & (np.asarray(populations) == population)).sum())
            rows.append(
                {
                    "component": int(component),
                    "population": population,
                    "n_cells": n,
                    "root_component": bool(root is not None and labels[root] == component),
                }
            )
    return pd.DataFrame(rows), labels


def population_marker_evidence(expression, gene_ids, populations, panels):
    "Record measured availability, real zeros, detection and"
    " expression per training population."
    index = pd.Index(gene_ids)
    requested = list(dict.fromkeys(g for genes in panels.values() for g in genes))
    available = [g for g in requested if g in index]
    marker_x = pd.DataFrame(
        expression[:, index.get_indexer(available)].toarray(), columns=available
    )
    rows = []
    for population in sorted(set(populations)):
        mask = np.asarray(populations) == population
        for gene in requested:
            values = marker_x[gene].to_numpy()[mask] if gene in marker_x else None
            rows.append(
                {
                    "population": population,
                    "gene": gene,
                    "measured": gene in index,
                    "n_cells": int(mask.sum()),
                    "detected_cells": int((values > 0).sum()) if values is not None else None,
                    "detection_rate": float((values > 0).mean()) if values is not None else None,
                    "mean_log_expression": float(values.mean()) if values is not None else None,
                    "median_log_expression": float(np.median(values))
                    if values is not None
                    else None,
                    "mean_expressing_cells": float(values[values > 0].mean())
                    if values is not None and (values > 0).any()
                    else None,
                }
            )
    return pd.DataFrame(rows), marker_x


def _median(time, mask):
    values = np.asarray(time)[mask & np.isfinite(time)]
    return float(np.median(values)) if len(values) else np.nan


def evaluate_candidate(
    scores, populations, ids, root_population, endpoint, markers, panels, config
):
    """Use fixed k=30, all three k values and all three roots; never pick the best graph."""
    roots = population_roots(scores, populations, ids, root_population, seed=config["seed"])
    primary_root = roots[0]
    primary_key = (config["primary_neighbors"], primary_root["cell_id"])
    trajectories, components, errors = {}, [], []
    for k in config["neighbors"]:
        graph = training_graph(scores, n_neighbors=k, seed=config["seed"])
        groups, _ = component_summary(
            graph.obsp["connectivities"], populations, root=primary_root["row"]
        )
        groups["neighbors"] = k
        components.append(groups)
        for root in roots:
            try:
                trajectories[(k, root["cell_id"])] = fit_dpt(
                    graph, root["row"], seed=config["seed"]
                )
            except ValueError as exc:
                errors.append({"neighbors": k, "root_id": root["cell_id"], "error": str(exc)})
    n = len(ids)
    base = trajectories.get(primary_key)
    if base is None:
        base = (np.full(n, np.nan), np.full((n, 10), np.nan), np.zeros(n, dtype=bool), {})
    primary_t, coordinates, _, _ = base
    root_mask = np.asarray(populations) == root_population
    end_mask = np.asarray(populations) == endpoint
    rows = []
    for k in config["neighbors"]:
        for root in roots:
            entry = trajectories.get((k, root["cell_id"]))
            t = entry[0] if entry is not None else np.full(n, np.nan)
            shared = np.isfinite(t) & np.isfinite(primary_t)
            comparison = bool(
                shared.sum() >= 20 and np.ptp(t[shared]) > 0 and np.ptp(primary_t[shared]) > 0
            )
            rho = float(spearmanr(primary_t[shared], t[shared]).statistic) if comparison else np.nan
            separation = _median(t, end_mask) - _median(t, root_mask)
            rows.append(
                {
                    "neighbors": k,
                    "root_id": root["cell_id"],
                    "root_kind": root["kind"],
                    "spearman": rho,
                    "comparison_eligible": comparison,
                    "is_primary": (k, root["cell_id"]) == primary_key,
                    "common_cells": int(shared.sum()),
                    "root_component_fraction": float(np.isfinite(t).mean()),
                    "root_median": _median(t, root_mask),
                    "endpoint_median": _median(t, end_mask),
                    "endpoint_separation": separation,
                    "direction_agrees": bool(np.isfinite(separation) and separation > 0),
                }
            )
    comparisons = pd.DataFrame(rows)
    eligible_rhos = comparisons.loc[
        comparisons.comparison_eligible & ~comparisons.is_primary, "spearman"
    ].to_numpy()
    terminal_genes = [g for g in panels["terminal"] if g in markers]
    z = (markers - markers.mean()) / markers.std(ddof=0).replace(0, 1)
    terminal_module = (
        z[terminal_genes].mean(axis=1).to_numpy() if terminal_genes else np.full(n, np.nan)
    )
    module_rho = binned_association(primary_t, terminal_module)
    individual = {g: binned_association(primary_t, markers[g].to_numpy()) for g in terminal_genes}
    # Population evidence is independent of the proposed root cell's detection zeros.
    cycling = [g for g in panels["cycling"] if g in markers]
    cycling_enrichment = {
        g: float(markers.loc[root_mask, g].mean() - markers.loc[end_mask, g].mean())
        for g in cycling
    }
    terminal_enrichment = {
        g: float(markers.loc[end_mask, g].mean() - markers.loc[root_mask, g].mean())
        for g in terminal_genes
    }
    finite = np.isfinite(primary_t)
    gate = config["gate"]
    separation = _median(primary_t, end_mask) - _median(primary_t, root_mask)
    median_rho = float(np.median(eligible_rhos)) if len(eligible_rhos) else np.nan
    min_rho = float(np.min(eligible_rhos)) if len(eligible_rhos) else np.nan
    checks = {
        "minimum_root_population": int((finite & root_mask).sum())
        >= gate["minimum_population_cells"],
        "minimum_endpoint_population": int((finite & end_mask).sum())
        >= gate["minimum_population_cells"],
        "root_component_coverage": float(finite.mean()) >= gate["minimum_root_component_fraction"],
        "endpoint_separation": bool(
            np.isfinite(separation) and separation >= gate["minimum_population_separation"]
        ),
        "median_stability": bool(
            np.isfinite(median_rho) and median_rho >= gate["minimum_median_stability"]
        ),
        "minimum_stability": bool(np.isfinite(min_rho) and min_rho >= gate["minimum_stability"]),
        "all_comparisons_available": bool(comparisons.comparison_eligible.all()),
        "all_root_directions_agree": bool(comparisons.direction_agrees.all()),
        "terminal_module_trend": bool(
            np.isfinite(module_rho) and module_rho >= gate["minimum_module_rho"]
        ),
        "two_individual_terminal_trends": sum(
            np.isfinite(v) and v >= gate["minimum_marker_rho"] for v in individual.values()
        )
        >= 2,
        "population_cycling_corroboration": sum(v > 0 for v in cycling_enrichment.values()) >= 2,
        "population_terminal_enrichment": sum(v > 0 for v in terminal_enrichment.values()) >= 2,
    }
    summary = {
        "passed": all(checks.values()),
        "checks": checks,
        "n_cells": n,
        "root_cells": int(root_mask.sum()),
        "endpoint_cells": int(end_mask.sum()),
        "root_component_fraction": float(finite.mean()),
        "endpoint_separation": separation,
        "median_stability": median_rho,
        "minimum_stability": min_rho,
        "module_rho": module_rho,
        "individual_marker_rhos": individual,
        "cycling_enrichment": cycling_enrichment,
        "terminal_enrichment": terminal_enrichment,
        "root": primary_root,
        "roots_considered": roots,
        "errors": errors,
    }
    return summary, comparisons, pd.concat(components, ignore_index=True), primary_t, coordinates
