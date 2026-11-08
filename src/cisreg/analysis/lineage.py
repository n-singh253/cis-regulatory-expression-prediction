"""Training graph connectivity and terminal-anchor branch-support diagnostics."""

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

TERMINALS = ("Hair Shaft-cuticle.cortex", "IRS", "Medulla")
TACS = ("TAC-1", "TAC-2")


def training_graph(scores, *, n_neighbors=30, seed=42):
    """Exact Gaussian kNN graph using training scores only."""
    if len(scores) < 4 or not np.isfinite(scores).all():
        raise ValueError("At least four finite training scores are required")
    obj = ad.AnnData(np.asarray(scores, dtype=np.float32))
    sc.pp.neighbors(
        obj,
        n_neighbors=min(n_neighbors, len(scores) - 1),
        use_rep="X",
        method="gauss",
        transformer="sklearn",
        random_state=seed,
    )
    return obj


def branch_support(graph, populations):
    """Absorbing probabilities of fixed annotated terminals, not observed cell fates."""
    labels = np.asarray(populations, dtype=str)
    if len(labels) != graph.shape[0]:
        raise ValueError("Graph/population dimensions disagree")
    graph = sparse.csr_matrix(graph)
    _, components = connected_components(graph, directed=False)
    probabilities = np.full((len(labels), len(TERMINALS)), np.nan)
    for component in np.unique(components):
        rows = np.flatnonzero(components == component)
        local = graph[rows][:, rows]
        terminal = np.isin(labels[rows], TERMINALS)
        if not terminal.any():
            continue
        boundary = np.zeros((terminal.sum(), len(TERMINALS)))
        for j, label in enumerate(TERMINALS):
            boundary[:, j] = labels[rows][terminal] == label
        probabilities[rows[terminal]] = boundary
        unknown = ~terminal
        if not unknown.any():
            continue
        degrees = np.asarray(local.sum(axis=1)).ravel()
        p = sparse.diags(1 / np.maximum(degrees, 1e-15)) @ local
        system = sparse.eye(unknown.sum(), format="csr") - p[unknown][:, unknown]
        rhs = p[unknown][:, terminal] @ boundary
        solution = np.asarray(spsolve(system, rhs))
        if solution.ndim == 1:
            solution = solution[:, None]
        solution = np.clip(solution, 0, 1)
        solution /= np.maximum(solution.sum(axis=1, keepdims=True), 1e-15)
        probabilities[rows[unknown]] = solution
    return probabilities, components


def connectivity_summary(graph, populations):
    """Observed weighted group transitions; these are not PAGA significance scores."""
    labels = np.asarray(populations, dtype=str)
    groups = sorted(set(labels))
    rows = []
    for source in groups:
        selected = graph[labels == source]
        total = float(selected.sum())
        for target in groups:
            weight = float(selected[:, labels == target].sum())
            rows.append(
                {
                    "source": source,
                    "target": target,
                    "weight": weight,
                    "outgoing_fraction": weight / total if total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def primary_branch_mask(populations, supports, primary_k=30, minimum=0.6):
    """Keep hair-shaft terminals and TACs consistently supported across neighborhood settings."""
    labels = np.asarray(populations, dtype=str)
    consistent = np.ones(len(labels), dtype=bool)
    for probabilities in supports.values():
        finite = np.isfinite(probabilities).all(axis=1)
        consistent &= finite & (np.argmax(np.nan_to_num(probabilities, nan=-1), axis=1) == 0)
    return (labels == TERMINALS[0]) | (
        np.isin(labels, TACS) & consistent & (supports[primary_k][:, 0] >= minimum)
    )
