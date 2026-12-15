"""Row-restricted data and reusable, fitting-block-specific projections."""

import itertools
import json
import os
import time
from dataclasses import dataclass
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans

from cisreg.analysis.phase4_genomics import cis_mapping, gene_tss, parse_peaks
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase7_inputs import depth_features
from cisreg.data.phase10_inputs import HumanMeasurements, sha
from cisreg.data.preprocess import log_normalize
from cisreg.features.atac import ATACTransformer
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import RNAContext, context_log, measured_outcomes
from cisreg.features.phase7_links import Coaccessibility, matched_peaks, ranked_links

DATASETS = ("mouse", "human", "panel")
DONORS = {
    "train": ["donor1", "donor2", "donor3", "donor5", "donor6", "donor7"],
    "validation": ["donor4", "donor8"],
}


def read_json(path):
    return json.loads(path.read_text())


def atomic_json(path, value):
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(pending, path)


def frozen_json(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Frozen state differs at {path}")
    if not path.exists():
        atomic_json(path, value)


def dump(path, value):
    pending = path.with_suffix(".tmp")
    joblib.dump(value, pending)
    os.replace(pending, path)


@dataclass
class Rows:
    ids: np.ndarray
    labels: np.ndarray
    donors: np.ndarray
    rna: object
    atac: object
    depth: np.ndarray
    y: np.ndarray

    def subset(self, rows):
        return Rows(**{k: v[rows] for k, v in vars(self).items()})


class Cohort:
    def __init__(self, root, out, name, registry=None):
        self.root, self.out, self.name, self.registry = root, out, name, registry
        self.path = out / name
        self.path.mkdir(parents=True, exist_ok=True)
        if name == "human":
            old = root / "data/interim/bone_marrow/phase10"
            split = read_json(old / "split.json")
            self.split = {k: split["cells"][k] for k in DONORS}
            frozen_json(
                self.path / "split.json",
                {"cohort": split["cohort"], "donors": DONORS, "cells": self.split},
            )
            self.reader = HumanMeasurements(root, self.path)
            self.genes = self.reader.var["rna"].index
            self.peaks = self.reader.var["atac"].index
            self.targets = read_json(old / "panel.json")["targets"]
            self.meta = self.reader.meta
        else:
            self.reader = PairedMeasurements(root)
            self.split = {k: self.reader.selected_ids(k).tolist() for k in DONORS}
            if tuple(map(len, self.split.values())) != (3083, 660):
                raise ValueError("Unexpected mouse cohort sizes")
            self.genes = self.reader.genes
            self.peaks = self.reader.peaks
            self.targets = self.reader.targets
            self.meta = self.reader.partitions
            if name == "panel":
                self.targets = pd.read_csv(
                    root / "results/phase13/panel/frozen_panel.csv"
                ).gene.tolist()
                assert len(self.targets) == 250
        if (
            len(self.targets) != len(set(self.targets))
            or not pd.Index(self.targets).isin(self.genes).all()
        ):
            raise ValueError("Invalid measured target panel")

    def rows(self, partition):
        ids = pd.Index(self.split[partition])
        access = self.path / "cohort_access.jsonl"
        if partition == "validation":
            if self.registry != self.out / "frozen_candidates.json" or not self.registry.is_file():
                raise PermissionError("Training choices must be frozen before validation")
            if not (self.out / "validation_started.json").is_file():
                raise PermissionError("Historical validation requires the exploratory run ledger")
            if access.exists() and any(
                json.loads(line)["partition"] == "validation"
                for line in access.read_text().splitlines()
            ):
                raise PermissionError("Historical validation measurements already accessed")
            if self.name == "human":
                frozen_json(
                    self.path / "training_complete.json",
                    {"../frozen_candidates.json": sha(self.registry)},
                )
            else:
                self.reader.frozen = True
        elif partition != "train":
            raise PermissionError("Partition outside optimization protocol")
        with access.open("a") as handle:
            print(
                json.dumps(
                    {
                        "partition": partition,
                        "ids": ids.tolist(),
                        "freeze_sha256": sha(self.registry) if self.registry else None,
                    }
                ),
                file=handle,
            )
        if self.name == "human":
            rna, atac = self.reader.counts(partition, ids)
            donors = self.meta.loc[ids, "DonorNumber"].to_numpy(dtype=str)
        else:
            rna, atac = self.reader.read(ids, purpose="fit" if partition == "train" else "query")
            donors = np.repeat("mouse", len(ids))
        log, mask, valid = context_log(rna, self.genes, self.targets)
        valid &= atac.getnnz(axis=1) > 0
        exclusions = ids[~valid].tolist()
        frozen_json(self.path / f"{partition}_exclusions.json", exclusions)
        ids, rna, atac, donors, log = ids[valid], rna[valid], atac[valid], donors[valid], log[valid]
        depth = depth_features(
            np.asarray(rna[:, mask].sum(axis=1)).ravel(), log, technical_depth(atac)
        )
        labels = self.meta.loc[ids, "cell_type"].to_numpy(dtype=str)
        return Rows(
            ids.to_numpy(dtype=str),
            labels,
            donors,
            rna,
            atac,
            depth,
            measured_outcomes(rna, self.genes, self.targets),
        )

    def groups(self, train):
        if self.name == "human":
            return train.donors
        path = self.root / "data/interim/mouse_skin/phase4/CV_membership.csv"
        rows = pd.read_csv(path, index_col="cell_id").loc[train.ids]
        np.testing.assert_array_equal(rows.cell_type.to_numpy(), train.labels)
        return rows.fold.astype(str).to_numpy()

    def coordinates(self, ridge):
        names = self.peaks.to_numpy(dtype=str)
        if self.name == "human":
            bounds = np.array([name.rsplit("-", 2)[-2:] for name in names], dtype=int)
            centers = bounds.mean(axis=1)
        else:
            frame = parse_peaks(names)
            centers = (frame.start.to_numpy() + frame.end.to_numpy()) / 2
        if self.name == "human":
            pairs = pd.read_csv(self.root / "results/phase10/tables/human_cis_candidates.csv")
            np.testing.assert_array_equal(names[pairs.peak_position], pairs.peak_id)
            mapping = {}
            for gene, block in pairs.groupby("gene_id"):
                mapping[gene] = {
                    "promoter": block.loc[block.role.eq("promoter"), "peak_position"].to_numpy(),
                    "distal": block.loc[
                        block.role.eq("distal_candidate"), "peak_position"
                    ].to_numpy(),
                }
        else:
            base = self.root / "data/interim/mouse_skin/phase4/annotations"
            tss, _ = gene_tss(base / "gencode.vM25.annotation.gtf.gz", set(self.genes))
            lengths = dict(
                pd.read_csv(base / "mm10.chrom.sizes", sep="\t", header=None).itertuples(
                    index=False, name=None
                )
            )
            mapping, _, pairs = cis_mapping(frame, tss, self.targets, lengths, ridge["cis"])
        distances = {
            g: b.set_index("peak_position").nearest_TSS_midpoint_distance
            for g, b in pairs.groupby("gene_id")
        }
        return SimpleNamespace(names=names, centers=centers, mapping=mapping, distances=distances)


def local_links(fit, lsi, coords, targets, cfg, link_cfg):
    linker = Coaccessibility(fit.atac, lsi, fit.depth[:, -2:], link_cfg["linking"])
    freq = np.asarray((fit.atac > 0).sum(axis=0)).ravel()
    selections = []
    for gene in targets:
        mapped = coords.mapping.get(gene)
        if mapped is None:
            selections.append(([], [], [], {s: ([], []) for s in cfg["random_peak_seeds"]}))
            continue
        promoter = mapped["promoter"]
        promoter = promoter[freq[promoter] >= link_cfg["linking"]["minimum_cells"]]
        table, _ = linker.score(promoter, mapped["distal"], coords.centers, coords.names)
        table["tss_distance_bp"] = table.peak_position.map(coords.distances[gene])
        table["match_eligible"] = table.coverage_eligible
        available = int(table.match_eligible.sum())
        budget = min(link_cfg["linking"]["maximum_links"], max(0, (available - len(promoter)) // 2))
        retained = ranked_links(
            table, coords.names, budget, link_cfg["linking"]["minimum_correlation"]
        )
        distal = retained.peak_position.tolist()
        random = {}
        for seed in cfg["random_peak_seeds"]:
            match = matched_peaks(table, distal, seed, 0.25)[0] if distal else []
            pool = table.loc[table.match_eligible & ~table.peak_position.isin(distal + match)]
            pool = pool.peak_position.to_numpy(dtype=int)
            # Match each promoter to another covered nearby peak by training prevalence.
            rng = np.random.default_rng(seed)
            fake = []
            for peak in promoter[np.argsort(-freq[promoter], kind="stable")]:
                if not len(pool):
                    break
                cost = np.abs(np.log1p(freq[pool]) - np.log1p(freq[peak]))
                pos = np.argmin(cost + rng.uniform(0, 0.25, len(pool)))
                fake.append(int(pool[pos]))
                pool = np.delete(pool, pos)
            if len(fake) < len(promoter):
                pool = np.flatnonzero(
                    (freq >= link_cfg["linking"]["minimum_cells"])
                    & ~np.isin(np.arange(len(freq)), [*promoter, *distal, *fake, *match])
                )
                for peak in promoter[len(fake) :]:
                    cost = np.abs(np.log1p(freq[pool]) - np.log1p(freq[peak]))
                    pos = np.argmin(cost + rng.uniform(0, 0.25, len(pool)))
                    fake.append(int(pool[pos]))
                    pool = np.delete(pool, pos)
            random[seed] = (fake, match)
        selections.append((promoter.tolist(), distal, retained.coaccess_score.tolist(), random))
    return selections


def fit_projection(data, cohort, coords, cfg, ridge, links):
    rna = RNAContext(ridge["rna"]["n_hvg"], ridge["rna"]["n_components"], cfg["seed"]).fit(
        data.rna, cohort.genes, cohort.targets, data.ids
    )
    if np.isin(rna.model_.feature_ids_, cohort.targets).any():
        raise ValueError("Protected target leaked into PCA")
    access = ATACTransformer(
        ridge["atac"]["n_components"], ridge["atac"]["n_iter"], cfg["seed"]
    ).fit(data.atac, cohort.peaks, state="counts")
    lsi = access.transform(data.atac, cohort.peaks, state="counts")
    pcs = rna.transform(data.rna, cohort.genes)
    states = KMeans(n_clusters=10, n_init=10, random_state=cfg["seed"]).fit(pcs)
    freq = np.asarray((data.atac > 0).sum(axis=0)).ravel()
    eligible = np.flatnonzero(freq >= links["linking"]["minimum_cells"])
    random = {}
    for seed in cfg["random_peak_seeds"]:
        rng = np.random.default_rng(seed)
        width = lsi.shape[1]
        count = min(128, len(eligible))
        peaks = rng.choice(eligible, size=(width, count))
        axes = np.repeat(np.arange(width), count)
        values = rng.choice([-1.0, 1.0], size=len(axes)).astype(np.float32) / np.float32(
            np.sqrt(count)
        )
        random[seed] = sparse.csc_matrix(
            (values, (peaks.ravel(), axes)), shape=(len(cohort.peaks), width)
        )
    return dict(
        rna=rna,
        access=access,
        states=states,
        random=random,
        depth_thresholds=np.quantile(
            data.depth[:, -1], np.arange(1, cfg["depth_strata"]) / cfg["depth_strata"]
        ),
        links=local_links(data, lsi, coords, cohort.targets, cfg, links),
    )


def project(state, rows, cohort, cfg, side):
    rna = state["rna"].transform(rows.rna, cohort.genes)
    lsi = state["access"].transform(rows.atac, cohort.peaks, state="counts")
    states = state["states"].predict(rna)
    depth_bin = np.searchsorted(state["depth_thresholds"], rows.depth[:, -1])
    strata = np.char.add(
        np.char.add(rows.donors, ":"), (states * cfg["depth_strata"] + depth_bin).astype(str)
    )
    indices = {}
    for seed in cfg["permutation_seeds"]:
        order = derangement(strata, np.arange(len(rows.ids)), seed + side * 104729)
        np.testing.assert_array_equal(strata, strata[order])
        np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
        indices[seed] = order
    tfidf = state["access"]._tfidf(sparse.csr_matrix(rows.atac, dtype=np.float32))
    random = {seed: (tfidf @ projection).toarray() for seed, projection in state["random"].items()}
    atac_log = log_normalize(rows.atac, state="count_like").tocsc()
    counts = rows.atac.tocsc()
    total = np.asarray(rows.atac.sum(axis=1)).ravel()

    def promoter(peaks):
        signal = np.asarray(counts[:, peaks].sum(axis=1)).ravel()
        return np.log1p(10000 * signal / total).astype(np.float32)[:, None]

    locals_ = []
    for prom, dist, weights, controls in state["links"]:
        locals_.append(
            dict(
                promoter=promoter(prom),
                distal=atac_log[:, dist].toarray(),
                weights=np.array(weights, dtype=np.float32),
                controls={
                    s: (promoter(p), atac_log[:, d].toarray()) for s, (p, d) in controls.items()
                },
            )
        )
    return dict(
        ids=rows.ids,
        labels=rows.labels,
        donors=rows.donors,
        y=rows.y,
        rna=rna,
        depth=rows.depth.astype(np.float32),
        lsi=lsi,
        random=random,
        local=locals_,
        strata=strata,
        permutations=indices,
    )


def prepare(cohort, cfg, ridge, links, stage):
    data = cohort.rows("train")
    groups = cohort.groups(data)
    unique = list(np.unique(groups))
    folds = {g: data.ids[groups == g].tolist() for g in unique}
    frozen_json(
        cohort.path / "folds.json",
        {
            "folds": folds,
            "genes": cohort.targets,
            "labels": dict(zip(data.ids.tolist(), data.labels.tolist(), strict=True)),
            "metadata": cohort.meta.loc[
                data.ids,
                [c for c in ("DonorNumber", "DonorID", "Site", "batch") if c in cohort.meta],
            ].to_dict(orient="index"),
        },
    )
    coords = cohort.coordinates(ridge)
    if stage == "outer":
        tasks = [((), "final"), *[((g,), g) for g in unique]]
    else:
        tasks = [(pair, "+".join(pair)) for pair in itertools.combinations(unique, 2)]
    for held_ids, key in tasks:
        path = cohort.path / f"features_{key}.joblib"
        if path.exists():
            continue
        start = time.perf_counter()
        held = np.isin(groups, held_ids)
        fit = data.subset(~held)
        state = fit_projection(fit, cohort, coords, cfg, ridge, links)
        block = {
            "fit": project(state, fit, cohort, cfg, 0),
            "held": {},
            "fit_groups": list(np.unique(groups[~held])),
            "held_groups": list(held_ids),
            "links": state["links"],
            "rna_features": state["rna"]
            .model_.feature_ids_[state["rna"].model_.hvg_mask_]
            .tolist(),
        }
        if key == "final":
            dump(cohort.path / "final_projection.joblib", state)
        for i, g in enumerate(held_ids, 1):
            block["held"][g] = project(state, data.subset(groups == g), cohort, cfg, i)
        block["seconds"] = time.perf_counter() - start
        dump(path, block)
        print(f"{cohort.name} {key}: projection ready in {block['seconds']:.1f}s", flush=True)
