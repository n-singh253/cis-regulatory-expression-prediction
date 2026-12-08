"""Cell-weighted multimodal diffusion graphs with frozen query interpolation."""

import anndata as ad
import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler, normalize

from cisreg.analysis.trajectory import fit_dpt
from cisreg.features.atac import ATACTransformer
from cisreg.features.phase4_rna import RNAContext


class Embeddings:
    """Fold-fitted context PCA and LSI. Keep depth diagnostics in the fitted state."""

    def fit(self, rna, atac, depth, ids, reader, cfg):
        self.rna = RNAContext(cfg["rna_hvgs"], cfg["rna_pcs"], cfg["seed"]).fit(
            rna, reader.genes, reader.targets, ids
        )
        self.atac = ATACTransformer(cfg["atac_lsi"], seed=cfg["seed"]).fit(
            atac, reader.peaks, state="count_like"
        )
        scores = self.atac.transform(atac, reader.peaks, state="count_like")
        self.depth_rho = spearmanr(np.column_stack([scores, depth])).statistic[:-2, -2:]
        self.keep = (np.abs(self.depth_rho) < cfg["depth_component_abs_rho"]).all(axis=1)
        if self.keep.sum() < 2:
            raise ValueError("Insufficient ATAC components after the depth screen")
        self.atac_scale = StandardScaler().fit(scores)
        self.ids = np.asarray(ids, dtype=str)
        return self

    def scores(self, rna, atac, reader):
        return (
            self.rna.transform(rna, reader.genes),
            self.atac.transform(atac, reader.peaks, state="count_like"),
        )

    def geometry(self, scores, *, all_lsi=False):
        rna, atac = scores
        zs = self.atac_scale.transform(atac)
        return normalize(rna.astype(float)), normalize(zs if all_lsi else zs[:, self.keep])


def nearest(matrix, k, *, largest=False):
    keys = -matrix if largest else matrix
    partial = np.argpartition(keys, k - 1, axis=1)[:, :k]
    values = np.take_along_axis(keys, partial, axis=1)
    return np.take_along_axis(partial, np.argsort(values, axis=1, kind="stable"), axis=1)


class WeightedNeighborhood:
    """Compare own- and cross-modal neighbor prediction, then fuse affinities.

    Each modality uses unit-length embeddings and its query-local k-th distance
    for its affinity bandwidth. Projection applies the same directional kernel.
    """

    def __init__(self, reference, k, bounds, joint):
        self.reference, self.k, self.bounds, self.joint = reference, k, bounds, joint
        self.indices, affinity, self.atac_weight, distance = self.compare(reference, training=True)
        self.distance_threshold = None
        rows = np.repeat(np.arange(len(affinity)), k)
        graph = sparse.csr_matrix(
            (
                np.take_along_axis(affinity, self.indices, axis=1).ravel(),
                (rows, self.indices.ravel()),
            ),
            shape=affinity.shape,
        )
        self.graph = graph.maximum(graph.T)
        self.scales = np.array([np.median(d) for d in distance])

    def compare(self, query, *, training=False):
        nmodal = 2 if self.joint else 1
        distances = [cdist(query[i], self.reference[i]) for i in range(nmodal)]
        if training:
            for distances_i in distances:
                np.fill_diagonal(distances_i, np.inf)
        neighbors = [nearest(d, self.k) for d in distances]
        radii = [
            np.maximum(np.take_along_axis(d, nn, 1)[:, -1], 1e-12)
            for d, nn in zip(distances, neighbors, strict=True)
        ]
        weight = np.zeros(len(query[0]))
        if self.joint:
            utility = []
            for m, q in enumerate(query):
                own, cross = [
                    np.linalg.norm(q - self.reference[m][neighbors[i]].mean(axis=1), axis=1)
                    for i in (m, 1 - m)
                ]
                utility.append(np.log((cross + 1e-8) / (own + 1e-8)))
            weight = np.clip(1 / (1 + np.exp(utility[0] - utility[1])), *self.bounds)
        kernels = [np.exp(-d / r[:, None]) for d, r in zip(distances, radii, strict=True)]
        affinity = (
            kernels[0]
            if not self.joint
            else ((1 - weight[:, None]) * kernels[0] + weight[:, None] * kernels[1])
        )
        return nearest(affinity, self.k, largest=True), affinity, weight, radii

    def time(self, root, seed):
        obj = ad.AnnData(sparse.csr_matrix((self.graph.shape[0], 1)))
        obj.obsp["connectivities"] = self.graph
        obj.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "params": {"n_neighbors": self.k, "method": "weighted_affinity"},
        }
        return fit_dpt(obj, root, seed=seed)

    def projection(self, query, time, cfg, *, calibration=False):
        neighbors, affinity, weight, radii = self.compare(query, training=calibration)
        indices = neighbors[:, : cfg["projection_neighbors"]]
        p = np.take_along_axis(affinity, indices, axis=1)
        usable = np.isfinite(time[indices])
        values = np.nan_to_num(time[indices], nan=0.0)
        p = p * usable
        p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-30)
        projected = (values * p).sum(axis=1)
        projected[~usable.any(axis=1)] = np.nan
        dispersion = np.sqrt((p * (values - projected[:, None]) ** 2).sum(axis=1))
        # Radii relative to training medians preserve an out-of-distribution distance test.
        distance = radii[0] / self.scales[0]
        if self.joint:
            distance = (1 - weight) * distance + weight * radii[1] / self.scales[1]
        if calibration:
            self.distance_threshold = float(
                np.quantile(distance, cfg["projection_distance_quantile"])
            )
        reliable = (
            np.isfinite(projected)
            & (distance <= self.distance_threshold)
            & (dispersion <= cfg["projection_maximum_dispersion"])
        )
        return projected, weight, distance, dispersion, reliable, indices
