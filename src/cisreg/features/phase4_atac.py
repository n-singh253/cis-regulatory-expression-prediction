"""Fold-fitted LSI, conditional candidate-peak ranking and matched negative controls."""

from collections import defaultdict

import numpy as np
from sklearn.cluster import KMeans

from cisreg.data.preprocess import log_normalize
from cisreg.features.atac import ATACTransformer


def technical_depth(counts):
    return np.column_stack(
        [
            np.log1p(np.asarray(counts.sum(axis=1)).ravel()),
            np.log1p(np.asarray((counts > 0).sum(axis=1)).ravel()),
        ]
    )


def derangement(labels, rows, seed):
    rows = np.asarray(rows, dtype=int)
    result = rows.copy()
    rng = np.random.default_rng(seed)
    for cluster in np.unique(labels):
        where = np.flatnonzero(labels == cluster)
        order = rng.permutation(where)
        if len(order) > 1:
            result[order] = rows[np.roll(order, 1)]
    return result


class ATACEngine:
    def __init__(self, counts, peaks, ids, config, path, key_function):
        self.counts = counts
        self.peaks = peaks
        self.ids = np.asarray(ids, dtype=str)
        self.config = config
        self.path = path
        self.key_function = key_function
        self.depth = technical_depth(counts)
        self.lsi = {}
        self.states = {}
        self.permutations = {}
        self.ledger = []

    def context(self, rows):
        key = self.key_function(rows)
        if key not in self.lsi:
            fit = ATACTransformer(
                n_components=self.config["atac"]["n_components"],
                n_iter=self.config["atac"]["n_iter"],
                seed=self.config["seed"],
            ).fit(self.counts[rows], self.peaks, state="count_like")
            scores = fit.transform(self.counts, self.peaks, state="count_like").astype(float)
            self.lsi[key] = (fit, scores)
            np.savez_compressed(
                self.path / f"atac_lsi_{key}.npz",
                fit_ids=self.ids[rows],
                idf=fit.idf_,
                components=fit.svd_.components_,
                variance=fit.svd_.explained_variance_ratio_,
            )
            self.ledger.append(
                {"scope": key, "kind": "ATAC_LSI", "fit_ids": self.ids[rows].tolist()}
            )
        return self.lsi[key]

    def permute(self, rows, rna_scores, replicate):
        rows = np.asarray(rows, dtype=int)
        key = self.key_function(rows)
        if key not in self.states:
            k = min(self.config["controls"]["state_clusters"], max(1, len(rows) // 30))
            fit = KMeans(n_clusters=k, n_init=10, random_state=self.config["seed"]).fit(
                rna_scores[rows]
            )
            self.states[key] = (fit, fit.labels_)
            np.savez_compressed(
                self.path / f"RNA_state_clusters_{key}.npz",
                fit_ids=self.ids[rows],
                labels=fit.labels_,
                centers=fit.cluster_centers_,
            )
        cache = (key, replicate)
        if cache not in self.permutations:
            labels = self.states[key][1]
            permutation = derangement(labels, rows, self.config["seed"] + 1009 * (replicate + 1))
            self.permutations[cache] = permutation
            self.ledger.append(
                {
                    "scope": key,
                    "kind": "within_RNA_state_permutation",
                    "replicate": replicate,
                    "fit_ids": self.ids[rows].tolist(),
                    "source_ids": self.ids[permutation].tolist(),
                    "shuffled_fraction": float(np.mean(permutation != rows)),
                    "singleton_clusters": sum(np.sum(labels == c) == 1 for c in np.unique(labels)),
                }
            )
        return self.permutations[cache]


def conditional_rank(log_matrix, residual, detected, peak_names, minimum, maximum):
    n = log_matrix.shape[0]
    mean = np.asarray(log_matrix.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(log_matrix.power(2).mean(axis=0)).ravel() - mean**2, 0)
    centered = np.asarray(residual, dtype=float) - np.mean(residual)
    if np.std(centered) <= 1e-12:
        return np.array([], dtype=int), np.zeros(len(mean))
    covariance = np.asarray(log_matrix.T @ centered).ravel() / n
    correlation = np.divide(
        covariance,
        np.sqrt(variance) * np.std(centered),
        out=np.zeros_like(covariance),
        where=variance > 1e-8,
    )
    keep = np.flatnonzero((detected >= minimum) & (variance > 1e-8) & np.isfinite(correlation))
    order = np.lexsort((np.asarray(peak_names, dtype=str)[keep], -np.abs(correlation[keep])))
    return keep[order[:maximum]], correlation


class CisEngine:
    def __init__(self, counts, peaks, frame, mapping, config, key_function):
        self.counts = counts
        self.peaks = np.asarray(peaks, dtype=str)
        self.frame = frame
        self.mapping = mapping
        self.config = config
        self.key_function = key_function
        self.log = log_normalize(counts, state="count_like")
        self.totals = np.asarray(counts.sum(axis=1)).ravel().astype(float)
        self.freq = {}
        self.columns = {}
        self.buckets = {}
        self.selected_cache = {}
        self.match_log = []
        self.external = {}
        self.variable = {}
        self.exclude = np.zeros(len(peaks), dtype=bool)
        for value in mapping.values():
            self.exclude[value["promoter"]] = True
            self.exclude[value["distal"]] = True

    def detection(self, rows):
        key = self.key_function(rows)
        if key not in self.freq:
            self.freq[key] = np.asarray((self.counts[rows] > 0).sum(axis=0)).ravel()
        return self.freq[key]

    def select(self, rows, gene, residual, *, permuted_rows=None):
        key = (
            self.key_function(rows),
            gene,
            None if permuted_rows is None else self.key_function(permuted_rows),
        )
        if key in self.selected_cache:
            return self.selected_cache[key]
        mapped = self.mapping[gene]
        prom = mapped["promoter"]
        dist = mapped["distal"]
        freq = self.detection(rows)
        if gene not in self.columns:
            self.columns[gene] = (self.log[:, prom].tocsr(), self.log[:, dist].tocsr())
        p_log, d_log = self.columns[gene]
        observed = rows if permuted_rows is None else permuted_rows
        chosen, correlations = conditional_rank(
            d_log[observed],
            residual,
            freq[dist],
            self.peaks[dist],
            self.config["cis"]["minimum_detection"],
            self.config["cis"]["maximum_distal_features"],
        )
        pmean = np.asarray(p_log[observed].mean(axis=0)).ravel()
        pvar = np.asarray(p_log[observed].power(2).mean(axis=0)).ravel() - pmean**2
        eligible = np.flatnonzero(
            (freq[prom] >= self.config["cis"]["minimum_detection"]) & (pvar > 1e-8)
        )
        order = np.lexsort((self.peaks[prom][eligible], -freq[prom][eligible]))
        individual = prom[eligible[order[: self.config["cis"]["maximum_promoter_features"]]]]
        spec = {
            "gene_id": gene,
            "promoter": prom.tolist(),
            "distal": dist[chosen].tolist(),
            "individual_promoter": individual.tolist(),
            "distal_correlations": correlations[chosen].tolist(),
            "fit_scope": key[0],
            "random_control": False,
            "selection_outcome": "honest OOF RNA residuals within fitting rows only",
        }
        self.selected_cache[key] = spec
        return spec

    def _bucket(self, rows):
        key = self.key_function(rows)
        if key not in self.buckets:
            freq = self.detection(rows)
            groups = defaultdict(list)
            for i in np.flatnonzero(~self.exclude):
                groups[(str(self.frame.chrom.iloc[i]), int(freq[i]))].append(int(i))
                groups[("*", int(freq[i]))].append(int(i))
            by_chrom = defaultdict(list)
            for chrom, count in groups:
                by_chrom[chrom].append(count)
            self.buckets[key] = (groups, {c: np.asarray(sorted(v)) for c, v in by_chrom.items()})
        return self.buckets[key]

    def matched(self, rows, spec, seed):
        groups, counts = self._bucket(rows)
        freq = self.detection(rows)
        scope = self.key_function(rows)
        if scope not in self.variable:
            logged = self.log[rows]
            mean = np.asarray(logged.mean(axis=0)).ravel()
            self.variable[scope] = (
                np.asarray(logged.power(2).mean(axis=0)).ravel() - mean**2
            ) > 1e-8
        rng = np.random.default_rng(seed)
        used = set()
        selected = []
        records = []
        for position, target in enumerate(spec["promoter"] + spec["distal"]):
            individual = position >= len(spec["promoter"])
            chrom = str(self.frame.chrom.iloc[target])
            frequency = int(freq[target])
            found = None
            for candidate_chrom in [chrom, "*"]:
                available = counts.get(candidate_chrom, np.array([], dtype=int))
                factor = self.config["controls"]["frequency_match_factor"]
                lower, upper = (
                    (0, 0) if frequency == 0 else (frequency / factor, frequency * factor)
                )
                if individual:
                    lower = max(lower, self.config["cis"]["minimum_detection"])
                possible = available[(available >= lower) & (available <= upper)]
                order = np.argsort(np.abs(np.log1p(possible) - np.log1p(frequency)), kind="stable")
                for count in possible[order]:
                    options = [
                        p
                        for p in groups[(candidate_chrom, int(count))]
                        if p not in used and (not individual or self.variable[scope][p])
                    ]
                    if options:
                        found = int(rng.choice(options))
                        break
                if found is not None:
                    break
            if found is None:
                raise ValueError("No faithful twofold-frequency random-peak match")
            used.add(found)
            selected.append(found)
            records.append(
                {
                    "source_peak": self.peaks[target],
                    "random_peak": self.peaks[found],
                    "source_detected": frequency,
                    "random_detected": int(freq[found]),
                    "same_chromosome": chrom == str(self.frame.chrom.iloc[found]),
                }
            )
        n = len(spec["promoter"])
        result = spec | {
            "promoter": selected[:n],
            "distal": selected[n:],
            "individual_promoter": [],
            "random_control": True,
            "matching_seed": seed,
            "matches": records,
            "matched_source_correlations": spec["distal_correlations"],
            "distal_correlations": None,
        }
        if any(self.exclude[selected]):
            raise ValueError("Random peaks overlap target-linked candidates")
        return result

    def build(self, spec, role, *, counts=None):
        counts = self.counts if counts is None else counts
        if counts is self.counts:
            log, total = self.log, self.totals
        else:
            key = id(counts)
            if key not in self.external:
                self.external[key] = (
                    log_normalize(counts, state="count_like"),
                    np.asarray(counts.sum(axis=1)).ravel().astype(float),
                )
            log, total = self.external[key]
        prom = spec["promoter"]
        dist = spec["distal"]
        if role == "I":
            indices = spec["individual_promoter"]
            return log[:, indices].toarray() if indices else np.zeros((counts.shape[0], 1))
        chunks = []
        if "P" in role:
            summed = (
                np.asarray(counts[:, prom].sum(axis=1)).ravel().astype(float)
                if prom
                else np.zeros(counts.shape[0])
            )
            value = np.log1p(
                np.divide(10000 * summed, total, out=np.zeros_like(summed), where=total > 0)
            )
            chunks.append(value[:, None])
        if "D" in role:
            values = log[:, dist].toarray()
            chunks.append(values)
        matrix = np.column_stack(chunks) if chunks else np.zeros((counts.shape[0], 1))
        return matrix if matrix.shape[1] else np.zeros((counts.shape[0], 1))
