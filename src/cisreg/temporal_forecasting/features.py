"""Fold-local inputs and GRCh38 regulatory features for population forecasts."""

import gzip
import re
from dataclasses import dataclass

import numpy as np

from cisreg.analysis.phase4_genomics import tss_coordinate

from .data import normalized, profile_names

CANONICAL = re.compile(r"chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)")
PEAK = re.compile(r"(chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)):(\d+)-(\d+)\Z")


@dataclass(frozen=True)
class Profile:
    cells: int
    rna: np.ndarray
    detection: np.ndarray
    atac: np.ndarray
    total_atac: float
    depth: np.ndarray
    composition: np.ndarray


@dataclass(frozen=True)
class Transition:
    donor: str
    day: int
    future_day: int

    @property
    def horizon(self):
        return self.day, self.future_day


class Cohort:
    def __init__(self, files, group, cfg, *, scale_by_cells=False):
        self.ids = profile_names(files)
        self.scale_by_cells = scale_by_cells
        self.profiles = {}
        labels = set()
        for file in files:
            with np.load(file, allow_pickle=False) as f:
                labels.update(g for g in f["groups"] if g.startswith("state:"))
        self.labels = sorted(labels)
        for file in files:
            donor, day = file.stem.split("_")
            with np.load(file, allow_pickle=False) as f:
                groups = dict(zip(f["groups"], f["group_n"], strict=True))
                if not groups.get(group, 0):
                    continue
                i = f["groups"].tolist().index(group)
                n = int(groups[group])
                rna, atac = f["rna"][i], f["atac"][i]
                rix = self.ids["rna"].get_indexer(f["rna_ids"])
                aix = self.ids["atac"].get_indexer(f["atac_ids"])
                rna_vector = np.full(len(self.ids["rna"]), np.nan)
                detect_vector = np.full_like(rna_vector, np.nan)
                atac_vector = np.full(len(self.ids["atac"]), np.nan)
                rna_scale = n if scale_by_cells else rna.sum()
                atac_scale = n if scale_by_cells else atac.sum()
                rna_vector[rix] = normalized(
                    rna, rna_scale, 1 if scale_by_cells else cfg["rna_scale"]
                )
                detect_vector[rix] = f["rna_detected"][i] / n
                atac_vector[aix] = atac
                fragments = f["fragments"][i]
                self.profiles[donor, int(day)] = Profile(
                    n,
                    rna_vector,
                    detect_vector,
                    atac_vector,
                    float(atac_scale),
                    np.log1p([rna.sum() / n, fragments / n, n]),
                    np.array([groups.get(label, 0) / groups["all"] for label in self.labels]),
                )

    def transitions(self, donors, horizons, minimum, required_donors):
        qualified = []
        for day, future in horizons:
            rows = [
                Transition(donor, day, future)
                for donor in donors
                if all(
                    (p := self.profiles.get((donor, d))) is not None and p.cells >= minimum
                    for d in (day, future)
                )
            ]
            if len(rows) >= required_donors:
                qualified.extend(rows)
        return qualified

    def earlier(self, rows):
        return [self.profiles[row.donor, row.day] for row in rows]

    def outcomes(self, rows, genes):
        earlier = np.stack([p.rna[genes] for p in self.earlier(rows)])
        later = np.stack([self.profiles[row.donor, row.future_day].rna[genes] for row in rows])
        return earlier, later


def annotation(gtf, symbols):
    """Use one representative transcript per unambiguous GENCODE gene symbol."""
    records = {}
    header = []
    with gzip.open(gtf, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                header.append(line.strip())
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "transcript" or not CANONICAL.fullmatch(fields[0]):
                continue
            attr = fields[8]
            symbol = re.search(r'gene_name "([^"]+)"', attr)[1]
            if symbol not in symbols:
                continue
            gene_id = re.search(r'gene_id "([^"]+)"', attr)[1]
            transcript = re.search(r'transcript_id "([^"]+)"', attr)[1]
            gene_type = re.search(r'gene_type "([^"]+)"', attr)[1]
            tags = set(re.findall(r'tag "([^"]+)"', attr))
            rank = ("MANE_Select" not in tags, "Ensembl_canonical" not in tags, transcript)
            chrom, strand = fields[0], fields[6]
            tss = tss_coordinate(int(fields[3]), int(fields[4]), strand)
            rec = (rank, chrom, strand, tss, gene_id, transcript, gene_type)
            records.setdefault(symbol, []).append(rec)
    if not any("GRCh38" in line and "version 44" in line for line in header):
        raise ValueError(f"Annotation header failed GRCh38/v44 validation: {header[:2]}")
    return {
        gene: min(recs)[1:]
        for gene, recs in records.items()
        if len({(r[1], r[2], r[4]) for r in recs}) == 1
    }


class Genome:
    def __init__(self, ids, transcripts):
        self.transcripts = transcripts
        self.chrom = np.full(len(ids), "", dtype="<U5")
        self.start = np.zeros(len(ids), dtype=int)
        self.end = np.zeros_like(self.start)
        for i, symbol in enumerate(ids):
            hit = PEAK.fullmatch(symbol)
            if hit:
                chrom, left, right = hit.groups()
                if int(right) <= int(left):
                    raise ValueError(f"Invalid half-open peak: {symbol}")
                self.chrom[i], self.start[i], self.end[i] = chrom, int(left), int(right)
        self.midpoint = (self.start + self.end) // 2
        self.by_chrom = {
            chrom: np.flatnonzero(self.chrom == chrom) for chrom in np.unique(self.chrom) if chrom
        }

    def locus(self, gene, cfg, allowed):
        if gene not in self.transcripts:
            return None, np.array([], dtype=int), np.array([], dtype=int)
        chrom, _, tss, *_ = self.transcripts[gene]
        ix = self.by_chrom.get(chrom, np.array([], dtype=int))
        ix = ix[allowed[ix]]
        promoter = (self.start[ix] <= tss + cfg["promoter_bp"]) & (
            self.end[ix] > max(0, tss - cfg["promoter_bp"])
        )
        distance = np.abs(self.midpoint[ix] - tss)
        return tss, ix[promoter], ix[(distance <= cfg["distal_bp"]) & ~promoter]


def select_targets(cohort, rows, genome, panel, cfg):
    candidates = list(cfg["panel"]) if panel == "original" else sorted(genome.transcripts)
    genes = cohort.ids["rna"].get_indexer(candidates)
    keep = genes >= 0
    names = np.asarray(candidates)[keep]
    genes = genes[keep]
    earlier, later = cohort.outcomes(rows, genes)
    detection = np.stack([p.detection[genes] for p in cohort.earlier(rows)])
    donors = np.array([r.donor for r in rows])
    coverage = np.mean(
        [
            np.any(detection[donors == donor] >= cfg["min_training_detection"], axis=0)
            for donor in np.unique(donors)
        ],
        axis=0,
    )
    available = (np.isfinite(earlier) & np.isfinite(later)).all(axis=0)
    variability = np.std(np.where(available, later - earlier, 0), axis=0)
    good = (
        available
        & (coverage >= cfg["min_training_donor_fraction"])
        & (variability >= cfg["min_training_change_sd"])
    )
    if panel == "expanded":
        good &= np.array([genome.transcripts[g][-1] == "protein_coding" for g in names], dtype=bool)
    selected = np.flatnonzero(good)
    if panel == "expanded":
        selected = selected[np.argsort(-variability[selected], kind="stable")][
            : cfg["expanded_max_genes"]
        ]
    return genes[selected], [
        {
            "gene": name,
            "training_donor_detection_fraction": float(coverage[k]),
            "training_change_sd": float(variability[k]),
            "available_in_all_training_rows": bool(available[k]),
            "selected": k in set(selected),
        }
        for k, name in enumerate(names)
        if panel == "original" or k in set(selected)
    ]


def stack_atac(profiles, scale):
    counts = np.stack([p.atac for p in profiles])
    normalized_counts = normalized(
        counts, np.array([p.total_atac for p in profiles])[:, None], scale
    )
    return counts, normalized_counts


def centered(matrix, rows):
    result = matrix.copy()
    for horizon in sorted({r.horizon for r in rows}):
        indices = [i for i, row in enumerate(rows) if row.horizon == horizon]
        result[indices] -= result[indices].mean(axis=0)
    return result


def latent(training, maximum, n):
    """Finite, variable features and all centering/scaling are learned from source rows."""
    selection = np.flatnonzero(np.isfinite(training).all(axis=0))
    finite = training[:, selection]
    variance = np.var(finite, axis=0)
    order = np.argsort(-variance, kind="stable")[:maximum]
    order = order[variance[order] > 1e-10]
    cols = selection[order]
    if not len(cols):
        return cols, np.zeros(0), np.ones(0), np.zeros((0, n))
    values = training[:, cols]
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    _, _, vectors = np.linalg.svd((values - mean) / scale, full_matrices=False)
    loadings = np.zeros((len(cols), n))
    k = min(n, len(vectors), len(values) - 1)
    loadings[:, :k] = vectors[:k].T
    return cols, mean, scale, loadings


def project(matrix, fit):
    cols, mean, scale, loadings = fit
    values = matrix[:, cols]
    return (np.where(np.isfinite(values), values, mean) - mean) / scale @ loadings


def correlations(x, y):
    denom = np.linalg.norm(x, axis=0) * np.linalg.norm(y)
    return np.divide(y @ x, denom, out=np.zeros(x.shape[1]), where=denom > 1e-10)


class FeatureMap:
    def __init__(self, cohort, genome, rows, genes, cfg, *, compute_atac=True):
        self.cohort, self.genes, self.cfg = cohort, genes, cfg
        profiles = cohort.earlier(rows)
        rna = np.stack([p.rna for p in profiles])
        excluded = cohort.ids["rna"].get_indexer(cfg["panel"])
        rna[:, excluded[excluded >= 0]] = np.nan
        self.rna_fit = latent(rna, cfg["rna_context_max_genes"], 4)
        self.rna_target_fits = {}
        for gene in np.intersect1d(genes, self.rna_fit[0]):
            values = rna[:, gene].copy()
            rna[:, gene] = np.nan
            self.rna_target_fits[int(gene)] = latent(rna, cfg["rna_context_max_genes"], 4)
            rna[:, gene] = values
        self.compute_atac = compute_atac
        if not compute_atac:
            return
        self.atac_scale = 1 if getattr(cohort, "scale_by_cells", False) else cfg["atac_scale"]
        counts, atac = stack_atac(profiles, self.atac_scale)
        self.atac_fit = latent(atac, cfg["atac_global_max_peaks"], 2)
        finite = np.isfinite(atac).all(axis=0)
        available = finite & (np.nansum(counts, axis=0) > 0)
        depth = centered(np.stack([p.depth for p in profiles])[:, 1], rows)
        metrics = np.zeros((atac.shape[1], 3))
        metrics[available] = np.column_stack(
            (
                (counts[:, available] > 0).mean(axis=0),
                atac[:, available].mean(axis=0),
                correlations(centered(atac[:, available], rows), depth),
            )
        )
        self.training_atac = atac
        self.links = []
        self.random = {seed: [] for seed in cfg["control_seeds"]}
        for gene in cohort.ids["rna"][genes]:
            tss, promoter, distal_candidates = genome.locus(gene, cfg, available)
            distal = np.array([], dtype=int)
            corr_by_peak = {}
            if len(distal_candidates):
                if len(promoter):
                    promoter_signal = centered(atac[:, promoter].mean(axis=1), rows)
                    corr = correlations(centered(atac[:, distal_candidates], rows), promoter_signal)
                    order = np.lexsort((np.abs(genome.midpoint[distal_candidates] - tss), -corr))
                    use = order[corr[order] >= cfg["local_min_positive_correlation"]][
                        : cfg["local_max_distal_peaks"]
                    ]
                    distal = distal_candidates[use]
                    corr_by_peak = dict(zip(distal.astype(int), corr[use].tolist(), strict=True))
            self.links.append((gene, tss, promoter, distal, corr_by_peak))
            for seed in self.random:
                rp, rd = self.match_local(genome, tss, promoter, distal, metrics, available, seed)
                self.random[seed].append((gene, tss, rp, rd, {}))
        self.global_random = {
            seed: self.match_global(metrics, available, seed) for seed in self.random
        }

    def match_local(self, genome, tss, promoter, distal, metrics, available, seed):
        if tss is None or not (len(promoter) or len(distal)):
            return promoter, distal
        exclude = np.r_[promoter, distal]
        chrom = genome.chrom[exclude[0]]
        pool = genome.by_chrom[chrom]
        pool = pool[available[pool] & ~np.isin(pool, exclude)]
        outside_promoter = np.abs(genome.midpoint[pool] - tss) > self.cfg["promoter_bp"]
        pool = pool[outside_promoter]
        distance = np.log1p(np.abs(genome.midpoint - tss))
        width = np.log1p(genome.end - genome.start)
        extended = np.column_stack((metrics, distance, width))
        chosen = match_columns(exclude, pool, extended, seed + int(tss))
        return chosen[: len(promoter)], chosen[len(promoter) :]

    def match_global(self, metrics, available, seed):
        selected, _, _, _ = self.atac_fit
        pool = np.flatnonzero(available & ~np.isin(np.arange(len(available)), selected))
        matched = match_columns(selected, pool, metrics, seed)
        return latent(self.training_atac[:, matched], len(matched), 2), matched

    def transform(self, rows, atac_rows=None, random_seed=None):
        profiles = self.cohort.earlier(rows)
        atac_profiles = profiles if atac_rows is None else self.cohort.earlier(atac_rows)
        rna = np.stack([p.rna for p in profiles])
        shared = project(rna, self.rna_fit)
        current = rna[:, self.genes, None]
        n, g, _ = current.shape

        def broadcast(x):
            return np.broadcast_to(x[:, None, :], (n, g, x.shape[1]))

        context = broadcast(shared).copy()
        for j, gene in enumerate(self.genes):
            if gene in self.rna_target_fits:
                context[:, j] = project(rna, self.rna_target_fits[gene])
        comp = np.stack([p.composition for p in profiles])
        depth = np.stack([p.depth for p in profiles])
        local = np.zeros((n, g, 2))
        global_atac = np.zeros((n, 2))
        if self.compute_atac:
            _, atac = stack_atac(atac_profiles, self.atac_scale)
            if random_seed is None:
                global_atac = project(atac, self.atac_fit)
                links = self.links
            else:
                random_fit, selected = self.global_random[random_seed]
                global_atac = project(atac[:, selected], random_fit)
                links = self.random[random_seed]
            for j, (_, _, promoter, distal, _) in enumerate(links):
                for k, idx in enumerate((promoter, distal)):
                    if len(idx):
                        train_mean = self.training_atac[:, idx].mean(axis=0)
                        block = atac[:, idx]
                        local[:, j, k] = np.where(np.isfinite(block), block, train_mean).mean(
                            axis=1
                        )
        return {
            "current": current,
            "rna": np.concatenate((current, context[:, :, :2]), axis=2),
            "depth": broadcast(depth),
            "composition": broadcast(comp),
            "global": broadcast(global_atac),
            "promoter": local[:, :, :1],
            "cis": local,
            "rna1": context[:, :, 2:3],
            "rna2": context[:, :, 2:4],
        }


def match_columns(selected, pool, metrics, seed):
    if not len(selected) or len(pool) < len(selected):
        return np.array([], dtype=int)
    rng = np.random.default_rng(seed)
    result = []
    # Independent pools are bounded for global modes and preserve search determinism.
    if len(pool) > max(3000, len(selected) * 5):
        pool = rng.choice(pool, max(3000, len(selected) * 5), replace=False)
    scale = np.maximum(np.std(metrics[pool], axis=0), 1e-6)
    available = np.ones(len(pool), dtype=bool)
    for ref in selected:
        dissimilarity = np.sum(((metrics[pool] - metrics[ref]) / scale) ** 2, axis=1)
        dissimilarity[~available] = np.inf
        neighbors = np.argpartition(dissimilarity, min(3, available.sum() - 1))[
            : min(4, available.sum())
        ]
        pos = rng.choice(neighbors)
        available[pos] = False
        result.append(pool[pos])
    return np.array(result, dtype=int)
