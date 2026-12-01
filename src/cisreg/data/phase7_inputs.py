"""Fold-scoped feature construction and controls for the regulatory-link experiment."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from cisreg.data.phase6_inputs import ReadGuard, measurements
from cisreg.data.preprocess import log_normalize
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import context_log
from cisreg.features.phase7_links import (
    Coaccessibility,
    combine,
    matched_peaks,
    permuted_blocks,
    ranked_links,
)
from cisreg.phase1 import write_json

HISTORICAL_MLP = {"RNA": "MLP-R0", "Global": "MLP-R1", "P": "MLP-R2", "PD-original": "MLP-R3"}
HISTORICAL_RIDGE = {
    "RNA": "R0",
    "Global": "R1",
    "P": "R2-aggregate",
    "D-original": "R3-distal",
    "PD-original": "R3-promoter_distal",
}
PRIMARY = [
    "RNA",
    "Global",
    "P",
    "D-original",
    "PD-original",
    "D-revised",
    "PD-revised",
    "D-count-matched",
    "PD-count-matched",
    "D-aggregate",
    "PD-aggregate",
]


class LinkReadGuard(ReadGuard):
    def __init__(self, root):
        self.root = root
        super().__init__(root)

    def audit(self, event, args):
        super().audit(event, args)
        if (
            not self.active
            or self.training_frozen
            or event != "open"
            or not isinstance(args[0], (str, bytes))
        ):
            return
        path = Path(args[0].decode() if isinstance(args[0], bytes) else args[0]).resolve()
        phase6_data = self.root / "data/interim/mouse_skin/phase6"
        phase6_results = self.root / "results/phase6"
        if (
            path.is_relative_to(phase6_data)
            and path.name.startswith("validation")
            or path.is_relative_to(phase6_results)
            and (
                "figures" in path.parts
                or path.name
                in {
                    "aggregate_comparison.csv",
                    "per_gene_comparison.csv",
                    "per_seed_aggregate.csv",
                    "per_seed_gene_metrics.csv",
                    "phase4_reference.csv",
                }
            )
        ):
            self.blocked.append(str(path))
            raise PermissionError("Historical validation outcomes require the workstream freeze")


def depth_features(rna_library, rna_log, atac_depth):
    return np.column_stack(
        [
            np.log1p(rna_library),
            np.log1p(np.asarray((rna_log > 0).sum(axis=1)).ravel()),
            atac_depth,
        ]
    )


def matching_original(spec, historical, fold, scope, query_ids):
    reference = historical["final_spec"] if fold == -1 else historical["folds"][fold]["spec"]
    if fold != -1:
        row = historical["folds"][fold]
        np.testing.assert_array_equal(row["query_ids"], query_ids)
        if row["fit_scope"] != scope:
            raise ValueError("Historical distal fold differs")
    for role in ["promoter", "distal", "fit_scope"]:
        if reference[role] != spec[role]:
            raise ValueError(
                "Historical distal feature list differs from the verified Phase 4 design"
            )


def fit_links(linker, cis, gene, original, coordinate_table, centers, config, key):
    mapped = cis.mapping[gene]
    table, n_promoter = linker.score(mapped["promoter"], mapped["distal"], centers, cis.peaks)
    # Coordinate table was independently reproduced from GENCODE and the retained peak IDs.
    table = table.merge(coordinate_table, on="peak_position", validate="one_to_one")
    table["anchor_peak_id"] = [cis.peaks[i] if i >= 0 else "" for i in table.anchor_position]
    table["anchor_chrom"] = [
        cis.frame.chrom.iloc[i] if i >= 0 else "" for i in table.anchor_position
    ]
    table["anchor_start0"] = [
        cis.frame.start.iloc[i] if i >= 0 else -1 for i in table.anchor_position
    ]
    table["anchor_end0_exclusive"] = [
        cis.frame.end.iloc[i] if i >= 0 else -1 for i in table.anchor_position
    ]
    table["cell_prevalence"] = table.detected_cells / linker.counts.shape[0]
    table["match_eligible"] = table.coverage_eligible
    links = config["linking"]
    eligible = int(table.coaccess_correlation.ge(links["minimum_correlation"]).sum())
    # Keep exact dimensional matches feasible even when a gene has few covered peaks.
    budget = min(
        links["maximum_links"], len(original["distal"]), int(table.match_eligible.sum()) // 2
    )
    retained = ranked_links(table, cis.peaks, budget, links["minimum_correlation"])
    revised = retained.peak_position.tolist()
    smaller = original["distal"][: len(revised)]
    rank = {peak: n + 1 for n, peak in enumerate(revised)}
    orig_rank = {peak: n + 1 for n, peak in enumerate(original["distal"])}
    table["revised_rank"] = table.peak_position.map(rank)
    table["original_rank"] = table.peak_position.map(orig_rank)
    table["original_residual_correlation"] = table.peak_position.map(
        dict(zip(original["distal"], original["distal_correlations"], strict=True))
    )
    table["count_matched_original_rank"] = table.original_rank.where(
        table.original_rank.le(len(revised))
    )
    table["gene_id"] = gene
    table["fold"], table["fit_scope"] = key
    matched, comparisons = {}, []
    lookup = table.set_index("peak_position")
    for seed in config["controls"]["random_peak_seeds"]:
        positions, cost = matched_peaks(table, revised, seed, config["controls"]["match_jitter"])
        matched[seed] = positions
        for a, b, difference in zip(revised, positions, cost, strict=True):
            row = {
                "gene_id": gene,
                "fold": key[0],
                "fit_scope": key[1],
                "seed": seed,
                "source_peak": cis.peaks[a],
                "matched_peak": cis.peaks[b],
                "matching_cost": difference,
            }
            for col in [
                "detected_cells",
                "detected_neighborhoods",
                "mean_raw_count",
                "tss_distance_bp",
            ]:
                row[f"source_{col}"], row[f"matched_{col}"] = lookup.loc[a, col], lookup.loc[b, col]
            comparisons.append(row)
    result = {
        "gene_id": gene,
        "fold": key[0],
        "fit_scope": key[1],
        "promoter": original["promoter"],
        "original": original["distal"],
        "count_matched": smaller,
        "revised": revised,
        "weights": retained.coaccess_score.tolist(),
        "random": matched,
        "n_promoter_eligible": n_promoter,
        "n_distal_candidates": len(table),
        "n_distal_coverage_eligible": int(table.coverage_eligible.sum()),
        "n_distal_score_eligible": eligible,
        "selection_budget": budget,
        "status": "retained" if revised else "no_supported_links",
        "reason": (
            ""
            if revised
            else "no_covered_promoter"
            if not n_promoter
            else "no_covered_distal"
            if not table.coverage_eligible.any()
            else "no_candidate_reaches_score_threshold"
            if not eligible
            else "insufficient_candidates_for_matched_comparison"
        ),
    }
    return result, table, comparisons


def local_matrices(pcs, logged, promoter, depth, selection, permuted):
    """Use Phase 4 per-cell normalized columns with fitting-scope link specifications."""
    designs = {
        "RNA-depth": np.column_stack([pcs, depth]),
        "P-depth": np.column_stack([pcs, promoter, depth]),
    }
    distal = {
        name: logged[:, selection[key]].toarray()
        for name, key in [
            ("original", "original"),
            ("count-matched", "count_matched"),
            ("revised", "revised"),
        ]
    }
    distal["aggregate"] = distal["revised"]
    distal.update(
        {
            f"random-{seed}": logged[:, peaks].toarray()
            for seed, peaks in selection["random"].items()
        }
    )
    distal.update(
        {f"permuted-{seed}": distal["revised"][sources] for seed, sources in permuted.items()}
    )
    # Use the same source-rank weights for the one-column negative controls.
    distal.update(
        {
            f"aggregate-{name}": values
            for name, values in distal.items()
            if name.startswith(("random-", "permuted-"))
        }
    )
    for name, values in distal.items():
        weights = selection["weights"] if name.startswith("aggregate") else ()
        for prefix in ["D", "PD"]:
            designs[f"{prefix}-{name}"] = combine(
                pcs, promoter, values, use_promoter=prefix == "PD", weights=weights
            )
    return designs


def design_diagnostics(gene, fold, pcs, promoter, training_features, selection):
    rows = []
    for name in ["D-original", "D-count-matched", "D-revised", "D-aggregate"]:
        matrix = training_features[name]
        distal = matrix[:, pcs.shape[1] :]
        frequency = (distal != 0).mean(axis=0)
        std = distal.std(axis=0)
        positive = std > 1e-12
        # The original Phase 4 design and every comparator use the same scaler rule.
        all_std = matrix.std(axis=0)
        nonconstant = all_std > 1e-12
        scaled = matrix[:, nonconstant] / all_std[nonconstant]
        scaled -= scaled.mean(axis=0)
        singular = np.linalg.svd(scaled, compute_uv=False)
        rank = np.count_nonzero(singular > singular[0] * 1e-10)
        rows.append(
            {
                "gene_id": gene,
                "fold": fold,
                "model": name,
                "candidate_distal_peaks": selection["n_distal_candidates"],
                "coverage_eligible_distal_peaks": selection["n_distal_coverage_eligible"],
                "score_eligible_distal_peaks": selection["n_distal_score_eligible"],
                "promoter_peaks": len(selection["promoter"]),
                "eligible_promoter_peaks": selection["n_promoter_eligible"],
                "retained_distal_links": len(
                    selection[
                        {"D-original": "original", "D-count-matched": "count_matched"}.get(
                            name, "revised"
                        )
                    ]
                ),
                "distal_columns": distal.shape[1],
                "predictor_columns": matrix.shape[1],
                "design_rank": rank,
                "standardized_condition_number": singular[0] / singular[-1]
                if rank == len(singular)
                else np.inf,
                "promoter_positive_cell_fraction": np.mean(promoter.ravel() > 0),
                "median_promoter_accessibility": np.median(promoter),
                "mean_promoter_accessibility": np.mean(promoter),
                "distal_any_positive_cell_fraction": np.mean((distal > 0).any(axis=1)),
                "distal_zero_fraction": 1 - frequency.mean() if len(frequency) else np.nan,
                "median_distal_peak_detection": np.median(frequency) if len(frequency) else np.nan,
                "median_distal_accessibility": np.median(distal) if distal.size else np.nan,
                "mean_positive_distal_accessibility": distal[distal > 0].mean()
                if (distal > 0).any()
                else np.nan,
                "maximum_distal_standardization_multiplier": (1 / std[positive]).max()
                if positive.any()
                else np.nan,
                "link_status": selection["status"],
                "link_reason": selection["reason"],
            }
        )
    return rows


def audit_permutation(fold, block, ids, labels, seed, source):
    ids = np.asarray(ids)
    if not np.array_equal(np.sort(source), np.arange(len(ids))) or not np.array_equal(
        labels, labels[source]
    ):
        raise ValueError("Permutation crossed an RNA state or partition")
    return pd.DataFrame(
        {
            "fold": fold,
            "block": block,
            "cell_id": ids,
            "rna_state": labels,
            "seed": seed,
            "source_cell_id": ids[source],
        }
    )


def training_features(rna, atac, cis, archive, outer, original_designs, provenance, config, paths):
    originals = {(p["fold"], p["gene_id"]): p["cis"] for p in provenance if p["model"] == "MLP-R3"}
    designs = {
        (name, gene): list(original_designs[historical, gene])
        for name, historical in HISTORICAL_MLP.items()
        for gene in rna.targets
    }
    path = archive.tables / "peak_gene_mapping.csv"
    archive.require(path)
    coordinates = pd.read_csv(path).rename(
        columns={"nearest_TSS_midpoint_distance": "tss_distance_bp"}
    )
    coordinates = (
        coordinates[coordinates.role.eq("distal_candidate")]
        .drop(columns=["role", "annotation_gene_id", "gene_id"])
        .join(coordinates.gene_id)
    )
    centers = (cis.frame.start.to_numpy() + cis.frame.end.to_numpy()) / 2
    with archive.load("training_identity.npz") as history:
        np.testing.assert_array_equal(history["ids"], rna.ids)
        depth = depth_features(history["context_library"], rna.x, atac.depth)
    historical_distal = archive.selections("R3-distal")
    rows = np.arange(len(rna.ids))
    selected, candidates, matches, feature_stats, grouping, shuffle = [], [], [], [], [], []
    controls = config["controls"]
    for fold, (fit, query) in zip(
        [*range(len(outer)), -1], [*outer, (rows, rows[:0])], strict=True
    ):
        logging.info("Estimating regulatory links and controls for fold %s", fold)
        pcs = rna.context(fit)[1]
        lsi = atac.context(fit)[1]
        linker = Coaccessibility(cis.counts[fit], lsi[fit], atac.depth[fit], config["linking"])
        logged_blocks = [cis.log[fit], cis.log[query]]
        states, labels, permutations = permuted_blocks(
            pcs[fit],
            [pcs[query]],
            n_states=controls["rna_states"],
            state_seed=controls["rna_state_seed"],
            seeds=controls["permutation_seeds"],
        )
        grouping.append(
            pd.DataFrame(
                {
                    "fold": fold,
                    "fit_scope": rna.key(fit),
                    "cell_id": rna.ids[fit],
                    "atac_neighborhood": linker.groups,
                    "rna_state": labels[0],
                }
            )
        )
        for seed, sources in permutations.items():
            shuffle.append(
                audit_permutation(fold, "fit", rna.ids[fit], labels[0], seed, sources[0])
            )
            shuffle.append(
                audit_permutation(fold, "query", rna.ids[query], labels[1], seed, sources[1])
            )
        for gene in rna.targets:
            spec = originals[fold, gene]
            scope = rna.key(fit)
            matching_original(spec, historical_distal[gene], fold, scope, rna.ids[query])
            local = coordinates[coordinates.gene_id.eq(gene)].drop(columns="gene_id")
            link, report, matched = fit_links(
                linker, cis, gene, spec, local, centers, config, (fold, scope)
            )
            selected.append(link)
            candidates.append(report)
            matches.extend(matched)
            historical_pd = original_designs["MLP-R3", gene]
            index = fold if fold >= 0 else len(outer)
            fit_blocks, query_blocks = [
                local_matrices(
                    pcs[subset],
                    logged_blocks[i],
                    block[:, 30:31],
                    depth[subset],
                    link,
                    {seed: p[i] for seed, p in permutations.items()},
                )
                for i, (subset, block) in enumerate(
                    zip([fit, query], historical_pd[index], strict=True)
                )
            ]
            np.testing.assert_array_equal(fit_blocks.pop("PD-original"), historical_pd[index][0])
            np.testing.assert_array_equal(query_blocks.pop("PD-original"), historical_pd[index][1])
            for name, x in fit_blocks.items():
                designs.setdefault((name, gene), []).append((x, query_blocks[name]))
            feature_stats.extend(
                design_diagnostics(
                    gene, fold, pcs[fit], historical_pd[index][0][:, 30:31], fit_blocks, link
                )
            )
    write_json(paths["data"] / "selected_links.json", selected)
    pd.concat(candidates, ignore_index=True).to_csv(
        paths["tables"] / "candidate_links.csv", index=False
    )
    pd.DataFrame(matches).to_csv(paths["tables"] / "random_peak_matches.csv", index=False)
    pd.DataFrame(feature_stats).to_csv(paths["tables"] / "feature_diagnostics.csv", index=False)
    pd.concat(grouping, ignore_index=True).to_csv(
        paths["data"] / "fitting_membership.csv", index=False
    )
    pd.concat(shuffle, ignore_index=True).to_parquet(
        paths["data"] / "training_permutations.parquet", index=False, compression="zstd"
    )
    # Always returned by the final, all-training scope; no re-fitting during evaluation.
    return designs, selected, states


def validation_features(reader, archive, rna, atac, cis, links, states, config, paths):
    ids, counts, access, y, hashes = measurements(reader, archive, "validation")
    rows = np.arange(len(rna.ids))
    logged, keep, _ = context_log(counts, reader.genes, reader.targets)
    pcs = (
        rna.context(rows)[0]
        .transform(logged, reader.genes[keep], state="log_normalized")
        .astype(float)
    )
    lsi = atac.context(rows)[0].transform(access, reader.peaks, state="count_like")
    with archive.load("validation_features.npz") as old:
        np.testing.assert_allclose(pcs, old["rna_pcs"], atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(lsi, old["atac_lsi"], atol=2e-6, rtol=2e-5)
    depth = depth_features(
        np.asarray(counts[:, keep].sum(axis=1)).ravel(), logged, technical_depth(access)
    )
    logged_atac = log_normalize(access, state="count_like")
    labels = states.predict(pcs)
    permutations = {
        seed: derangement(labels, np.arange(len(ids)), seed + 2 * 104729)
        for seed in config["controls"]["permutation_seeds"]
    }
    pd.concat(
        [
            audit_permutation(-1, "validation", ids, labels, seed, source)
            for seed, source in permutations.items()
        ],
        ignore_index=True,
    ).to_parquet(paths["data"] / "validation_permutations.parquet", index=False, compression="zstd")
    designs = {}
    for link in links:
        if link["fold"] != -1:
            continue
        gene = link["gene_id"]
        promoter = cis.build(link | {"distal": link["revised"]}, "P", counts=access)
        blocks = local_matrices(pcs, logged_atac, promoter, depth, link, permutations)
        blocks.update(
            {
                "RNA": pcs,
                "Global": np.column_stack([pcs, lsi]),
                "P": np.column_stack([pcs, promoter]),
            }
        )
        designs.update({(name, gene): matrix for name, matrix in blocks.items()})
    return ids, y, designs, hashes
