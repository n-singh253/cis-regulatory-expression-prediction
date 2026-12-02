"""Donor-scoped transforms, human cis designs, and matched feature controls."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from cisreg.data.phase7_inputs import depth_features, fit_links
from cisreg.data.preprocess import RNATransformer, log_normalize
from cisreg.features.atac import ATACTransformer
from cisreg.features.phase4_atac import CisEngine, derangement, technical_depth
from cisreg.features.phase4_rna import RidgeFit, context_log, measured_outcomes
from cisreg.features.phase7_links import Coaccessibility, combine

PRIMARY = ("H-R0", "H-R1", "H-R2", "H-R3", "H-R3-revised")
TECHNICAL = ("H-depth", "H-global-depth")
STRUCTURED = ("S0", "S4")


def design_names(config):
    controls = [
        *(f"H-global-perm-{seed}" for seed in config["permutation_seeds"]),
        *(
            f"H-{role}-random-{seed}"
            for role in ("promoter", "original", "revised")
            for seed in config["random_peak_seeds"]
        ),
    ]
    return (*PRIMARY, *TECHNICAL, *controls, *STRUCTURED)


def select_targets(counts, meta, genes, mapping, config):
    available = [gene for gene in config["target_priority"] if gene in genes]
    values = measured_outcomes(counts, genes, available)
    rows, ordered = [], []
    for rank, (gene, rationale) in enumerate(config["target_priority"].items(), 1):
        eligible = gene in mapping and len(mapping[gene]["promoter"]) > 0
        candidate_rows = []
        if gene in available:
            y = values[:, available.index(gene)]
            for donor, group in meta.groupby("DonorNumber", sort=False).indices.items():
                z = y[group]
                detection, variance = float(np.mean(z > 0)), float(np.var(z))
                passed = (
                    detection >= config["target_min_detection"]
                    and variance >= config["target_min_variance"]
                )
                eligible &= passed
                candidate_rows.append(
                    {
                        "donor": donor,
                        "n_cells": len(z),
                        "detection": detection,
                        "variance": variance,
                        "passes_measurement": passed,
                    }
                )
        else:
            eligible = False
            candidate_rows.append({"donor": "", "passes_measurement": False})
        chosen = eligible and len(ordered) < config["target_count"]
        if chosen:
            ordered.append(gene)
        rows.extend(
            row
            | {
                "priority": rank,
                "gene": gene,
                "rationale": rationale,
                "promoter_mapped": gene in mapping and len(mapping[gene]["promoter"]) > 0,
                "eligible": eligible,
                "selected": chosen,
            }
            for row in candidate_rows
        )
    if len(ordered) != config["target_count"]:
        raise ValueError("The prespecified human panel did not yield ten eligible training genes")
    return ordered, pd.DataFrame(rows)


def matrices(rna, atac, meta, genes, targets):
    log, keep, valid = context_log(rna, genes, targets)
    valid &= np.asarray(atac.getnnz(axis=1)) > 0
    keep_rows = np.flatnonzero(valid)
    exclusions = meta.loc[~valid, ["DonorNumber", "cell_type"]].copy()
    if len(exclusions):
        exclusions["reason"] = np.where(
            (np.asarray(atac.getnnz(axis=1)) == 0)[~valid],
            "zero_retained_ATAC_library",
            "zero_target_excluded_RNA_library",
        )
    log, atac, rna = log[keep_rows], atac[keep_rows], rna[keep_rows]
    library = np.asarray(rna[:, keep].sum(axis=1)).ravel()
    a_depth = technical_depth(atac)
    rna_y = measured_outcomes(rna, genes, targets)
    return {
        "log": log,
        "atac": atac,
        "meta": meta.iloc[keep_rows],
        "depth": depth_features(library, log, a_depth),
        "atac_depth": a_depth,
        "genes": genes[keep],
        "y": rna_y,
        "exclusions": exclusions,
    }


def donors_on(meta, donors):
    return np.flatnonzero(meta.DonorNumber.isin(donors))


def block_permutations(pcs, meta, states, config):
    labels = states.predict(pcs)
    donors = meta.DonorNumber.to_numpy()
    ids = meta.index.to_numpy(dtype=str)
    mapping, records = {}, []
    for seed in config["permutation_seeds"]:
        source = np.arange(len(meta))
        for i, donor in enumerate(sorted(np.unique(donors))):
            group = np.flatnonzero(donors == donor)
            source[group] = derangement(labels[group], group, seed + 104729 * i)
        if not np.array_equal(donors, donors[source]) or not np.array_equal(labels, labels[source]):
            raise ValueError("Permutation escapes its donor and RNA-state block")
        mapping[seed] = source
        records.append(
            pd.DataFrame(
                {
                    "seed": seed,
                    "cell_id": ids,
                    "source_cell": ids[source],
                    "donor": donors,
                    "state": labels,
                    "source_state": labels[source],
                }
            )
        )
    return mapping, records


def designs(pcs, lsi, data, targets, scope, config, *, logged=None):
    perms, ledger = block_permutations(pcs, data["meta"], scope["states"], config)
    counts, depth, mapping = data["atac"], data["depth"], scope["links"]
    if logged is None:
        logged = log_normalize(counts, state="count_like")
    total = np.asarray(counts.sum(axis=1)).ravel()
    shared = {
        "H-R0": pcs,
        "H-R1": np.column_stack([pcs, lsi]),
        "H-depth": np.column_stack([pcs, depth]),
        "H-global-depth": np.column_stack([pcs, depth, lsi]),
        "S0": pcs,
        **{
            f"H-global-perm-{seed}": np.column_stack([pcs, lsi[source]])
            for seed, source in perms.items()
        },
    }
    all_features = {}
    for gene in targets:
        specs = mapping[gene]
        original, revised = specs["original"], specs["revised"]

        def values(indices):
            return logged[:, indices].toarray()

        def promoter(indices):
            numerator = 10000 * np.asarray(counts[:, indices].sum(axis=1)).ravel()
            return np.log1p(numerator / total)[:, None]

        p = promoter(original["promoter"])
        d = values(revised["revised"])
        aggregate = combine(pcs, p, d, use_promoter=True, weights=revised["weights"])
        p_used = int(revised["n_promoter_eligible"] > 0)
        s4 = combine(pcs, p[:, :p_used], d, use_promoter=True, weights=revised["weights"])
        features = shared | {
            "H-R2": np.column_stack([pcs, p]),
            "H-R3": np.column_stack([pcs, p, values(original["distal"])]),
            "H-R3-revised": aggregate,
            "S4": s4,
        }
        for seed, match in specs["matched"].items():
            fake_p = promoter(match["promoter"])
            features[f"H-promoter-random-{seed}"] = np.column_stack([pcs, fake_p])
            features[f"H-original-random-{seed}"] = np.column_stack(
                [
                    pcs,
                    fake_p,
                    values(match["distal"]),
                ]
            )
            features[f"H-revised-random-{seed}"] = combine(
                pcs,
                p,
                values(revised["random"][seed]),
                use_promoter=True,
                weights=revised["weights"],
            )
        all_features[gene] = features
    return all_features, ledger


class DonorFeatures:
    """Cache RNA PCA by exact fitting donors for CV and conditional distal ranking."""

    def __init__(self, data, peaks, frame, mapping, pairs, targets, model_config):
        self.data, self.peaks, self.targets, self.cfg = data, peaks, targets, model_config
        self.config, self.p4, self.p7 = (
            model_config["human"],
            model_config["ridge"],
            model_config["links"],
        )
        self.rna_cache = {}
        self.cis = CisEngine(
            data["atac"],
            peaks,
            frame,
            {g: mapping[g] for g in targets},
            self.p4,
            lambda rows: "+".join(sorted(data["meta"].DonorNumber.iloc[rows].unique())),
        )
        self.coords = {}
        for gene in targets:
            q = pairs[pairs.gene_id.eq(gene) & pairs.role.eq("distal_candidate")]
            self.coords[gene] = q.rename(
                columns={"nearest_TSS_midpoint_distance": "tss_distance_bp"}
            )
        self.centers = (frame.start.to_numpy() + frame.end.to_numpy()) / 2

    def rna(self, donors):
        key = tuple(sorted(donors))
        if key not in self.rna_cache:
            d = self.data
            fit = donors_on(d["meta"], donors)
            model = RNATransformer(
                n_hvg=self.p4["rna"]["n_hvg"],
                n_components=self.p4["rna"]["n_components"],
                seed=self.p4["seed"],
            ).fit(d["log"][fit], d["genes"], state="log_normalized")
            scores = model.transform(d["log"], d["genes"], state="log_normalized")
            self.rna_cache[key] = (model, scores)
        return self.rna_cache[key]

    def residuals(self, donors):
        meta, y = self.data["meta"], self.data["y"]
        residual = np.full_like(y, np.nan)
        for query in donors:
            fitting = [d for d in donors if d != query]
            fit, held = donors_on(meta, fitting), donors_on(meta, [query])
            _, pcs = self.rna(fitting)
            model = RidgeFit(self.config["nuisance_ridge_alpha"]).fit(pcs[fit], y[fit])
            residual[held] = y[held] - model.predict(pcs[held])
        return residual

    def scope(self, name, donors, query):
        data, meta = self.data, self.data["meta"]
        fit, held = donors_on(meta, donors), donors_on(meta, query)
        rna, pcs = self.rna(donors)
        atac = ATACTransformer(
            n_components=self.p4["atac"]["n_components"],
            n_iter=self.p4["atac"]["n_iter"],
            seed=self.p4["seed"],
        ).fit(data["atac"][fit], self.peaks, state="counts")
        lsi = atac.transform(data["atac"], self.peaks, state="counts")
        states = KMeans(
            n_clusters=self.p7["controls"]["rna_states"],
            n_init=10,
            random_state=self.p7["controls"]["rna_state_seed"],
        ).fit(pcs[fit])
        residuals = self.residuals(donors)[fit]
        linker = Coaccessibility(
            data["atac"][fit], lsi[fit], data["atac_depth"][fit], self.p7["linking"]
        )
        scope = {"rna": rna, "atac": atac, "states": states, "links": {}}
        reports, matches, coverage = [], [], []
        for i, gene in enumerate(self.targets):
            original = self.cis.select(fit, gene, residuals[:, i])
            revised, table, records = fit_links(
                linker,
                self.cis,
                gene,
                original,
                self.coords[gene],
                self.centers,
                self.p7,
                (name, "+".join(donors)),
            )
            matched = {
                seed: self.cis.matched(fit, original, seed)
                for seed in self.config["random_peak_seeds"]
            }
            for seed, match in matched.items():
                matches.extend(
                    {"gene_id": gene, "fold": name, "seed": seed, "method": "original"} | row
                    for row in match["matches"]
                )
            scope["links"][gene] = {"original": original, "revised": revised, "matched": matched}
            reports.append(table)
            matches.extend({"method": "revised"} | row for row in records)
            freq = self.cis.detection(fit)
            coverage.append(
                {
                    "fold": name,
                    "gene": gene,
                    "n_fit": len(fit),
                    "promoter_peaks": len(original["promoter"]),
                    "promoter_prevalence": float(
                        np.mean(data["atac"][fit][:, original["promoter"]].getnnz(axis=1) > 0)
                    ),
                    "original_links": len(original["distal"]),
                    "revised_links": len(revised["revised"]),
                    "original_entry_prevalence": (
                        float(np.mean(freq[original["distal"]]) / len(fit))
                        if original["distal"]
                        else 0
                    ),
                    "revised_entry_prevalence": (
                        float(np.mean(freq[revised["revised"]]) / len(fit))
                        if revised["revised"]
                        else 0
                    ),
                    "revised_status": revised["status"],
                    "reason": revised["reason"],
                }
            )
        output, permutations = {}, []
        for partition, rows in (("fit", fit), ("query", held)):
            if len(rows):
                block = {k: data[k][rows] for k in ("atac", "depth")}
                block["meta"] = meta.iloc[rows]
                output[partition], ledger = designs(
                    pcs[rows],
                    lsi[rows],
                    block,
                    self.targets,
                    scope,
                    self.config,
                    logged=self.cis.log[rows],
                )
                permutations.extend(frame.assign(scope=name, block=partition) for frame in ledger)
        return scope, output, (reports, matches, coverage, permutations)


def project(data, scope, peaks, targets, config):
    rna = scope["rna"].transform(data["log"], data["genes"], state="log_normalized")
    atac = scope["atac"].transform(data["atac"], peaks, state="counts")
    return designs(rna, atac, data, targets, scope, config)
