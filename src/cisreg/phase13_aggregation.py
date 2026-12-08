"""Independent multi-gene and disjoint metacell measured-expression experiments."""

import pickle

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cisreg.analysis.phase4_genomics import cis_mapping, gene_tss, parse_peaks
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import ReadGuard
from cisreg.data.phase7_inputs import depth_features
from cisreg.data.preprocess import log_normalize
from cisreg.features.atac import ATACTransformer
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import RNAContext, context_log, measured_outcomes
from cisreg.features.phase7_links import (
    Coaccessibility,
    combine,
    matched_peaks,
    permuted_blocks,
    ranked_links,
)
from cisreg.phase1 import artifacts, write_json
from cisreg.phase13_mouse import fit_models, score_models, summary

ATAC = {"state": "count_like"}


def expanded_panel(rna, features, states, annotation, settings):
    counts = (rna > 0).astype(float)
    log = log_normalize(rna, **ATAC)
    means = np.asarray(log.mean(axis=0)).ravel()
    variance = np.maximum(np.asarray(log.power(2).mean(axis=0)).ravel() - means**2, 0)
    a, b = sorted(np.unique(states))
    observed = [np.asarray(counts[states == name].mean(axis=0)).ravel() for name in (a, b)]
    state_means = [np.asarray(log[states == name].mean(axis=0)).ravel() for name in (a, b)]
    effect = abs(state_means[0] - state_means[1]) / np.sqrt(np.maximum(variance, 1e-8))
    annotation_ok = (
        annotation.drop_duplicates(["gene_id", "annotation_gene_id", "chrom", "strand"])
        .groupby("gene_id")
        .size()
    )
    table = pd.DataFrame(
        dict(
            gene=features,
            variance=variance,
            detection_hair_shaft=observed[0],
            detection_tac1=observed[1],
            standardized_state_effect=effect,
            unambiguous_annotation=pd.Index(features).map(annotation_ok).to_numpy() == 1,
        )
    )
    minimum = settings["panel_minimum_detection_each_state"]
    valid = table[
        table.unambiguous_annotation
        & table.detection_hair_shaft.ge(minimum)
        & table.detection_tac1.ge(minimum)
        & table.variance.ge(settings["panel_minimum_variance"])
        & table.standardized_state_effect.ge(settings["panel_minimum_state_effect"])
    ]
    chosen = valid.sort_values(
        ["standardized_state_effect", "variance", "gene"], ascending=[False, False, True]
    ).head(settings["panel_size"])
    if len(chosen) != settings["panel_size"]:
        raise ValueError("Insufficient annotated, adequately observed differentiation markers")
    return chosen.reset_index(drop=True)


def aggregation(rna, atac, ids, labels, coords, size, partition):
    """Balanced disjoint neighborhoods seeded by the lowest remaining frozen RNA PC1."""
    groups, group_labels = [], []
    for label in sorted(np.unique(labels)):
        remaining = np.flatnonzero(labels == label)
        remaining = remaining[np.argsort(coords[remaining, 0], kind="stable")]
        target = max(1, round(len(remaining) / size))
        # Balanced sizes prevent a small last aggregate even at the validation boundary.
        sizes = [len(chunk) for chunk in np.array_split(remaining, target)]
        for take in sizes:
            d = np.sum((coords[remaining] - coords[remaining[0]]) ** 2, axis=1)
            chosen = np.argsort(d, kind="stable")[:take]
            groups.append(remaining[chosen])
            group_labels.append(label)
            remaining = np.delete(remaining, chosen)
    cols = np.concatenate(groups)
    membership = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    assert np.array_equal(np.sort(cols), np.arange(len(ids)))
    matrix = sparse.csr_matrix(
        (np.ones(len(ids), dtype=np.int32), (membership, cols)), shape=(len(groups), len(ids))
    )
    group_names = np.asarray([f"{partition}_{size}_{i:03d}" for i in range(len(groups))])
    ledger = pd.DataFrame(
        dict(
            metacell=group_names[membership],
            partition=partition,
            cell=ids[cols],
            cell_type=labels[cols],
        )
    )
    if ledger.groupby("metacell").cell_type.nunique().max() != 1:
        raise ValueError("An aggregate mixes annotated populations")
    counts = [matrix @ x for x in (rna, atac)]
    for layer in counts:
        layer.sum_duplicates()
        layer.sort_indices()
    return *counts, group_names, np.asarray(group_labels), ledger


def fit_scope(rna, atac, ids, reader, genes, mapping, r_cfg, links, config, pcs, lsi):
    expression = RNAContext(r_cfg["rna"]["n_hvg"], pcs, r_cfg["seed"]).fit(
        rna, reader.genes, genes, ids
    )
    access = ATACTransformer(lsi, seed=r_cfg["seed"]).fit(atac, reader.peaks, **ATAC)
    scores = expression.transform(rna, reader.genes)
    atac_depth = technical_depth(atac)
    projected = access.transform(atac, reader.peaks, **ATAC)
    states, _, _ = permuted_blocks(
        scores,
        [],
        n_states=min(10, max(2, rna.shape[0] // 20)),
        state_seed=config["seed"],
        seeds=(),
    )
    linker = Coaccessibility(atac, projected, atac_depth, links)
    peak_names = np.asarray(reader.peaks, dtype=str)
    frame = parse_peaks(peak_names)
    centers = (frame.start.to_numpy() + frame.end.to_numpy()) / 2
    freq = np.asarray((atac > 0).sum(axis=0)).ravel()
    selections = {}
    for gene in genes:
        mp = mapping.get(gene)
        if mp is None:
            selections[gene] = dict(promoter=[], distal=[], weights=[], controls={})
            continue
        promoter = mp["promoter"][freq[mp["promoter"]] >= links["minimum_cells"]]
        table, _ = linker.score(promoter, mp["distal"], centers, peak_names)
        table["match_eligible"] = table.coverage_eligible
        table["tss_distance_bp"] = [mp["distances"][int(pos)] for pos in table.peak_position]
        budget = min(links["maximum_links"], int(table.match_eligible.sum()) // 2)
        retained = ranked_links(table, peak_names, budget, links["minimum_correlation"])
        distal = retained.peak_position.tolist()
        matches = {
            seed: matched_peaks(table, distal, seed, 0.25)[0] if distal else []
            for seed in config["random_peak_seeds"]
        }
        selections[gene] = dict(
            promoter=promoter.tolist(),
            distal=distal,
            weights=retained.coaccess_score.tolist(),
            controls=matches,
        )
    return expression, access, states, selections


def build(scope, rna, atac, ids, reader, genes, config, side_seed, eligible=None):
    expression, access, states, selections = scope
    pcs = expression.transform(rna, reader.genes)
    lsi = access.transform(atac, reader.peaks, **ATAC)
    log, keep, _ = context_log(rna, reader.genes, genes)
    depth = depth_features(np.asarray(rna[:, keep].sum(axis=1)).ravel(), log, technical_depth(atac))
    labels = states.predict(pcs)
    shuffle = {
        seed: derangement(labels, np.arange(len(ids)), seed + side_seed)
        for seed in config["permutation_seeds"]
    }
    ledger = []
    for seed, src in shuffle.items():
        assert np.array_equal(labels, labels[src]) and np.array_equal(
            np.sort(src), np.arange(len(ids))
        )
        ledger.append(
            pd.DataFrame(
                dict(
                    cell=ids,
                    source_cell=np.asarray(ids)[src],
                    seed=seed,
                    rna_state=labels,
                    source_state=labels[src],
                )
            )
        )
    designs = {
        ("RNA", None): pcs,
        ("Global", None): np.column_stack([pcs, lsi]),
        ("RNA-depth", None): np.column_stack([pcs, depth]),
    }
    for seed, source in shuffle.items():
        designs[f"Global-permuted-{seed}", None] = np.column_stack([pcs, lsi[source]])
    norm = log_normalize(atac, **ATAC).tocsc()
    raw = atac.tocsc()
    totals = np.asarray(atac.sum(axis=1)).ravel()
    for gene, spec in selections.items():
        promoter = np.log1p(
            10000 * np.asarray(raw[:, spec["promoter"]].sum(axis=1)).ravel() / np.maximum(totals, 1)
        )[:, None]
        if eligible is None or ("P", gene) in eligible:
            designs["P", gene] = np.column_stack([pcs, promoter])
        if eligible is not None and ("PD-linked", gene) not in eligible:
            continue
        distal = norm[:, spec["distal"]].toarray()
        weights = spec["weights"]
        if not len(weights):
            distal = np.zeros((len(ids), 1))
        designs["PD-linked", gene] = combine(
            pcs, promoter, distal, use_promoter=True, weights=weights
        )
        for seed, source in shuffle.items():
            designs[f"PD-permuted-{seed}", gene] = combine(
                pcs, promoter, distal[source], use_promoter=True, weights=weights
            )
        for seed, peaks in spec["controls"].items():
            random = norm[:, peaks].toarray() if peaks else np.zeros((len(ids), 1))
            designs[f"PD-random-{seed}", gene] = combine(
                pcs, promoter, random, use_promoter=True, weights=weights
            )
    return designs, ledger


def training_designs(
    root,
    work,
    out,
    reader,
    genes,
    mapping,
    config,
    r_cfg,
    link_cfg,
    rna,
    atac,
    ids,
    folds,
    pcs,
    lsi,
):
    final = fit_scope(rna, atac, ids, reader, genes, mapping, r_cfg, link_cfg, config, pcs, lsi)
    reference, ledger = build(final, rna, atac, ids, reader, genes, config, 0)
    valid = {key for key in reference if key[1] is None}
    for gene, spec in final[-1].items():
        if spec["promoter"]:
            valid.add(("P", gene))
        if spec["distal"]:
            valid.update(key for key in reference if key[1] == gene and key[0].startswith("PD-"))
    # An eligible feature family may lack covered links in a particular CV fit.
    # Keep the family matched by using a zero distal column for that scope.
    scope_designs, details = [], []
    all_ledger = [x.assign(scope="final", block="fit") for x in ledger]
    for fold in range(5):
        fit, query = folds != fold, folds == fold
        fitted = fit_scope(
            rna[fit], atac[fit], ids[fit], reader, genes, mapping, r_cfg, link_cfg, config, pcs, lsi
        )
        matrices = []
        for side, rows in enumerate((fit, query)):
            matrix, log = build(
                fitted,
                rna[rows],
                atac[rows],
                ids[rows],
                reader,
                genes,
                config,
                side * 104729,
                valid,
            )
            matrices.append(matrix)
            all_ledger.extend(x.assign(scope=str(fold), block=("fit", "query")[side]) for x in log)
        scope_designs.append(
            {key: (matrices[0][key], matrices[1][key]) for key in reference if key in valid}
        )
        details.append(
            {
                "fold": fold,
                "fit_ids": ids[fit].tolist(),
                "query_ids": ids[query].tolist(),
                "links": fitted[-1],
            }
        )
    pd.concat(all_ledger).to_csv(work / "training_permutations.csv.gz", index=False)
    scope_designs.append({key: (None, value) for key, value in reference.items() if key in valid})
    y = measured_outcomes(rna, reader.genes, genes)
    fitted_models = fit_models(
        scope_designs, folds, y, genes, r_cfg, config, work, out, original_grid=False, rna_width=pcs
    )
    with (work / "preprocessing.pkl").open("wb") as f:
        pickle.dump(final, f, protocol=5)
    write_json(
        work / "training_freeze.json",
        {
            "fit_ids": ids.tolist(),
            "allowed_gene_panel": genes,
            "training_measurements": list(reader.log),
            "final_links": final[-1],
            "folds": details,
            "checkpoints": artifacts(
                root, [work / "preprocessing.pkl", *list((work / "checkpoints").glob("*.npz"))]
            ),
        },
    )
    return final, fitted_models, valid


def prepare_inputs(root, reader, r_cfg, config, stage, rna, ids):
    annotation_base = root / "data/interim/mouse_skin/phase4/annotations"
    states = reader.partitions.loc[ids].cell_type.to_numpy()
    tss, _ = gene_tss(annotation_base / "gencode.vM25.annotation.gtf.gz", set(reader.genes))
    genes = reader.targets
    panel = None
    if stage == "panel":
        panel = expanded_panel(rna, reader.genes, states, tss, config)
        panel["historical_target"] = panel.gene.isin(genes)
        genes = panel.gene.tolist()
    lengths = dict(
        pd.read_csv(annotation_base / "mm10.chrom.sizes", sep="\t", header=None).itertuples(
            index=False, name=None
        )
    )
    mapping, _, pairs = cis_mapping(parse_peaks(reader.peaks), tss, genes, lengths, r_cfg["cis"])
    for name, group in pairs.groupby("gene_id"):
        mapping[name]["distances"] = group.set_index(
            "peak_position"
        ).nearest_TSS_midpoint_distance.to_dict()
    return genes, mapping, states, panel


def bootstrapped_effects(pred_file, labels, out, settings):
    with np.load(pred_file, allow_pickle=False) as f:
        pred, y, keys, genes = f["predictions"], f["y"], f["keys"], f["genes"]
    lookup = {(model, mode, gene): i for i, (model, mode, gene) in enumerate(keys)}
    rng = np.random.default_rng(settings["seed"])
    reps = settings["cell_bootstrap_repeats"]
    weights = np.zeros((reps, len(y)))
    for population in np.unique(labels):
        ids = np.flatnonzero(labels == population)
        weights[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps)
    weights /= len(y)
    variance = weights @ (y**2) - (weights @ y) ** 2
    out_rows = []
    combos = sorted({(a, b) for a, b, _ in keys if a != "RNA"})
    for model, mode in combos:
        available = np.asarray([j for j, gene in enumerate(genes) if (model, mode, gene) in lookup])
        names = genes[available]
        first = pred[:, [lookup[model, mode, gene] for gene in names]]
        base = pred[:, [lookup["RNA", mode, gene] for gene in names]]
        target = y[:, available]
        e = weights @ ((target - base) ** 2 - (target - first) ** 2)
        d = e / np.where(variance[:, available] > 1e-12, variance[:, available], np.nan)
        for stat, value in (
            ("mean", np.nanmean(d, axis=1)),
            ("median", np.nanmedian(d, axis=1)),
            ("fraction_positive", (d > 1e-10).mean(axis=1)),
        ):
            low, med, high = np.nanquantile(value, [0.025, 0.5, 0.975])
            out_rows.append(
                dict(model=model, strategy=mode, statistic=stat, lower=low, median=med, upper=high)
            )
    pd.DataFrame(out_rows).to_csv(out / "shared_cell_bootstrap.csv", index=False)


def run(root, work, out, settings, stage):
    r_cfg = yaml.safe_load((root / "configs/phase4.yaml").read_text())
    link_cfg = yaml.safe_load((root / "configs/phase7.yaml").read_text())["linking"]
    guard = ReadGuard(root)
    reader = PairedMeasurements(root)
    ids = reader.selected_ids("train")
    val_ids = reader.selected_ids("validation")
    assert len(ids) == 3083 and len(val_ids) == 660
    rna, atac = reader.read(ids, purpose="fit")
    genes, mapping, labels, panel = prepare_inputs(root, reader, r_cfg, settings, stage, rna, ids)
    experiments = []
    if stage == "metacells":
        group_fit = RNAContext(2000, 30, settings["seed"]).fit(rna, reader.genes, genes, ids)
        pcs = group_fit.transform(rna, reader.genes)
        scale = StandardScaler().fit(pcs)
        coords = scale.transform(pcs)
        with (work / "grouping.pkl").open("wb") as f:
            pickle.dump((group_fit, scale), f, protocol=5)
        link_cfg = link_cfg | {
            "neighborhood_size": 5,
            "minimum_neighborhoods": 3,
            "minimum_cells": 4,
        }
        for size in settings["metacell_sizes"]:
            target = out / str(size)
            state = work / str(size)
            for path in (target, state):
                path.mkdir(exist_ok=True)
            a, b, groups, states, members = aggregation(
                rna, atac, ids, labels, coords, size, "train"
            )
            members.to_csv(target / "train_membership.csv", index=False)
            fold = np.full(len(groups), -1)
            for k, (_, query) in enumerate(
                StratifiedKFold(5, shuffle=True, random_state=settings["seed"]).split(
                    groups, states
                )
            ):
                fold[query] = k
            pcs_n, lsi_n = (settings["metacell_rna_pcs"], settings["metacell_atac_lsi"])
            print(f"Fitting {len(groups)} training metacells at size {size}", flush=True)
            result = training_designs(
                root,
                state,
                target,
                reader,
                genes,
                mapping,
                settings,
                r_cfg,
                link_cfg,
                a,
                b,
                groups,
                fold,
                pcs_n,
                lsi_n,
            )
            pd.DataFrame(dict(metacell=groups, fold=fold, cell_type=states)).to_csv(
                target / "folds.csv", index=False
            )
            experiments.append((size, target, state, result, members, b))
    else:
        panel.to_csv(out / "frozen_panel.csv", index=False)
        fold = (
            pd.read_csv(
                root / "data/interim/mouse_skin/phase2b/reference_folds.csv", index_col="cell_id"
            )
            .loc[ids]
            .reference_fold.to_numpy()
        )
        print(f"Fitting {len(genes)} training-selected mouse genes", flush=True)
        result = training_designs(
            root,
            work,
            out,
            reader,
            genes,
            mapping,
            settings,
            r_cfg,
            link_cfg,
            rna,
            atac,
            ids,
            fold,
            30,
            30,
        )
        experiments.append((None, out, work, result, None, atac))
    reader.frozen = guard.training_frozen = True
    val_rna, val_atac = reader.read(val_ids, purpose="frozen_validation")
    states = reader.partitions.loc[val_ids].cell_type.to_numpy()
    for size, target, state, (preprocessing, fitted, valid), members, fit_atac in experiments:
        if size:
            coord = scale.transform(group_fit.transform(val_rna, reader.genes))
            a, b, u, labels_v, ledger = aggregation(
                val_rna, val_atac, val_ids, states, coord, size, "validation"
            )
            assert set(members.cell).isdisjoint(ledger.cell)
            ledger.to_csv(target / "validation_membership.csv", index=False)
            quality = []
            for name, ag, raw, mem in (
                ("train", fit_atac, atac, members),
                ("validation", b, val_atac, ledger),
            ):
                sizes = mem.groupby("metacell").size()
                quality.append(
                    dict(
                        partition=name,
                        n_metacells=len(sizes),
                        min_size=int(sizes.min()),
                        median_size=float(sizes.median()),
                        max_size=int(sizes.max()),
                        metacell_median_detected_peaks=float(np.median(ag.getnnz(axis=1))),
                        raw_median_detected_peaks=float(np.median(raw.getnnz(axis=1))),
                        metacell_zero_fraction=1 - ag.nnz / (ag.shape[0] * ag.shape[1]),
                        raw_zero_fraction=1 - raw.nnz / (raw.shape[0] * raw.shape[1]),
                    )
                )
            pd.DataFrame(quality).to_csv(target / "sparsity.csv", index=False)
        else:
            a, b, u, labels_v = val_rna, val_atac, val_ids, states
        matrix, permutation = build(preprocessing, a, b, u, reader, genes, settings, 209458, valid)
        pd.concat(permutation).to_csv(target / "validation_permutations.csv.gz", index=False)
        y = measured_outcomes(a, reader.genes, genes)
        scores = score_models(
            fitted,
            matrix,
            y,
            u,
            genes,
            target,
            state,
            minimum_cells=settings["metacell_minimum_validation"] if size else 2,
        )
        summary(scores, target, settings)
        if stage == "panel":
            links = preprocessing[-1]
            freq = np.asarray((fit_atac > 0).mean(axis=0)).ravel()
            coverage = panel.assign(
                promoter_peaks=[len(links[g]["promoter"]) for g in genes],
                linked_distal_peaks=[len(links[g]["distal"]) for g in genes],
                distal_zero_fraction=[
                    1 - float(freq[links[g]["distal"]].mean()) if links[g]["distal"] else np.nan
                    for g in genes
                ],
            )
            coverage.to_csv(out / "gene_coverage.csv", index=False)
            scores.merge(coverage, on="gene", validate="many_to_one").merge(
                pd.read_csv(out / "penalties.csv"),
                on=["model", "gene", "strategy"],
                validate="one_to_one",
            ).to_csv(out / "panel_gene_effects.csv", index=False)
            bootstrapped_effects(state / "validation_predictions.npz", labels_v, out, settings)
    assert not guard.blocked
    write_json(
        out / "verification.json",
        {
            "measurement_ledger": reader.log,
            "test_opens": guard.blocked,
            "n_genes": len(genes),
            "n_training_cells": len(ids),
            "n_validation_cells": len(val_ids),
        },
    )
