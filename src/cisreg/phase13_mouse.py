"""Matched mouse measured-expression analyses with isolated validation scoring."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import Phase4Archive, ReadGuard, measurements
from cisreg.data.phase7_inputs import depth_features, local_matrices
from cisreg.data.preprocess import log_normalize
from cisreg.features.phase4_atac import technical_depth
from cisreg.features.phase4_rna import RNAEngine, context_log
from cisreg.models.phase13_ridge import RidgePath, choose, grids
from cisreg.phase1 import artifacts, artifacts_valid, write_json

CORE = [
    "RNA",
    "Global",
    "P",
    "PD-original",
    "PD-revised",
    "PD-aggregate",
    "PD-count-matched",
    "RNA-depth",
    "P-depth",
]


def fit_models(scopes, folds, y, genes, cfg, settings, work, out, *, original_grid, rna_width):
    """Fit model selection and refits using only the scoped training designs."""
    states, paths, selections = {}, [], []
    final = scopes[-1]
    for key, (_, final_fit) in final.items():
        model, gene = key
        columns = [genes.index(gene)] if gene is not None else list(range(len(genes)))
        target = y[:, columns]
        width = min(rna_width, final_fit.shape[1])
        has_atac = final_fit.shape[1] > width
        model_grids = grids(settings, cfg["alpha_grid"], has_atac, original_grid=original_grid)
        trainer = RidgePath(final_fit, target, width)
        errors = {mode: np.zeros((len(pairs), len(columns))) for mode, pairs in model_grids.items()}
        for fold, scope in enumerate(scopes[:-1]):
            fit, query = scope[key]
            local = RidgePath(fit, target[folds != fold], min(rna_width, fit.shape[1]))
            for mode, pairs in model_grids.items():
                loss = local.cross_validate(query, target[folds == fold], pairs, mode) / len(y)
                errors[mode] += loss
                for index, (penalty, ratio) in enumerate(pairs):
                    paths.extend(
                        (
                            model,
                            genes[j],
                            mode,
                            fold,
                            penalty,
                            ratio,
                            loss[index, i],
                            int((folds == fold).sum()),
                        )
                        for i, j in enumerate(columns)
                    )
        for mode, pairs in model_grids.items():
            winners = choose(pairs, errors[mode], cfg)
            coefficients, df = trainer.fit_selected(pairs, mode, winners)
            states[model, gene, mode] = (
                trainer.scaler.mean_,
                trainer.scaler.scale_,
                coefficients,
                trainer.mean,
                columns,
            )
            for i, j in enumerate(columns):
                penalty, ratio = winners[i]
                alpha = penalty * len(y) if mode == "block" else penalty
                selections.append(
                    dict(
                        model=model,
                        gene=genes[j],
                        strategy=mode,
                        penalty=penalty,
                        atac_ratio=ratio,
                        alpha_rna=alpha,
                        alpha_atac=alpha * ratio if has_atac else np.nan,
                        lambda_rna=alpha / len(y),
                        lambda_atac=alpha * ratio / len(y) if has_atac else np.nan,
                        rna_coef_norm=np.linalg.norm(coefficients[:width, i]),
                        atac_coef_norm=np.linalg.norm(coefficients[width:, i]),
                        effective_df=df[i],
                        n_features=coefficients.shape[0],
                        minimum_penalty=penalty == min(p[0] for p in pairs),
                        maximum_penalty=penalty == max(p[0] for p in pairs),
                        cv_mse=errors[mode][pairs.index((penalty, ratio)), i],
                    )
                )
    labels = [
        "model",
        "gene",
        "strategy",
        "fold",
        "penalty",
        "atac_ratio",
        "pooled_mse_contribution",
        "n_query",
    ]
    pd.DataFrame(paths, columns=labels).to_parquet(out / "cv_paths.parquet", index=False)
    pd.DataFrame(selections).to_csv(out / "penalties.csv", index=False)
    state_path = work / "checkpoints"
    state_path.mkdir(exist_ok=True)
    for i, ((model, gene, mode), state) in enumerate(states.items()):
        mean, scale, weights, offset, columns = state
        np.savez_compressed(
            state_path / f"{i:04d}.npz",
            mean=mean,
            scale=scale,
            coef=weights,
            intercept=offset,
            genes=np.asarray([genes[j] for j in columns]),
            model=model,
            model_gene=gene or "",
            strategy=mode,
        )
    return states


def score_models(states, designs, y, ids, genes, out, work, *, minimum_cells=2):
    rows, prediction = [], {}
    for (model, gene, mode), (mean, scale, weights, offset, columns) in states.items():
        predicted = ((designs[model, gene] - mean) / scale) @ weights + offset
        error = y[:, columns] - predicted
        for i, j in enumerate(columns):
            mse = float(np.mean(error[:, i] ** 2))
            var = float(np.var(y[:, j]))
            r2 = 1 - mse / var if var > 1e-12 and len(y) >= minimum_cells else np.nan
            rows.append(
                dict(
                    model=model,
                    gene=genes[j],
                    strategy=mode,
                    n_validation=len(y),
                    variance=var,
                    r2=r2,
                    mse=mse,
                )
            )
            prediction[model, mode, genes[j]] = predicted[:, i]
    scores = pd.DataFrame(rows)
    baseline = scores[scores.model.eq("RNA")].set_index(["strategy", "gene"]).r2
    scores = scores.join(baseline.rename("rna_r2"), on=["strategy", "gene"], validate="many_to_one")
    scores["delta_r2"] = scores.r2 - scores.rna_r2
    scores.loc[scores.delta_r2.abs().le(1e-10), "delta_r2"] = 0.0
    scores.to_csv(out / "per_gene.csv", index=False)
    names = list(prediction)
    np.savez_compressed(
        work / "validation_predictions.npz",
        ids=np.asarray(ids, dtype=str),
        genes=np.asarray(genes),
        y=y,
        keys=np.asarray(names, dtype=str),
        predictions=np.column_stack([prediction[n] for n in names]),
    )
    return scores


def summary(scores, out, settings):
    threshold = settings["practical_delta_r2"]
    table = (
        scores.groupby(["model", "strategy"])
        .agg(
            n_genes=("gene", "size"),
            defined=("r2", "count"),
            mean_r2=("r2", "mean"),
            mean_mse=("mse", "mean"),
            mean_delta=("delta_r2", "mean"),
            median_delta=("delta_r2", "median"),
            p05_delta=("delta_r2", lambda a: a.quantile(0.05)),
            p95_delta=("delta_r2", lambda a: a.quantile(0.95)),
            positive=("delta_r2", lambda a: (a.dropna() > 0).mean()),
            practically_positive=("delta_r2", lambda a: (a.dropna() >= threshold[0]).mean()),
            large_positive=("delta_r2", lambda a: (a.dropna() >= threshold[1]).mean()),
            negative_r2=("r2", lambda a: int((a < 0).sum())),
        )
        .reset_index()
    )
    table["undefined_r2"] = table.n_genes - table.defined
    table.to_csv(out / "summary.csv", index=False)


def permutation_for_scope(frame, fold, side, ids, settings):
    if not len(ids):
        return {seed: np.array([], dtype=int) for seed in settings["permutation_seeds"]}
    sources = {}
    for seed in settings["permutation_seeds"]:
        take = frame[frame.fold.eq(fold) & frame.block.eq(side) & frame.seed.eq(seed)]
        take = take.set_index("cell_id", verify_integrity=True).loc[ids]
        source = pd.Index(ids).get_indexer(take.source_cell_id)
        assert np.array_equal(np.sort(source), np.arange(len(ids)))
        assert np.array_equal(take.rna_state, take.rna_state.to_numpy()[source])
        sources[seed] = source
    return sources


def load_scope(archive, train, fit, atac):
    name = RNAEngine.key(fit)
    with archive.load(f"preprocessing/rna_context_{name}.npz") as r:
        np.testing.assert_array_equal(r["fit_ids"], train[fit])
        pcs = r["scores"]
    with archive.load(f"preprocessing/atac_lsi_{name}.npz") as a:
        np.testing.assert_array_equal(a["fit_ids"], train[fit])
        tfidf = normalize(atac.astype(np.float32), norm="l1", axis=1).multiply(a["idf"]).tocsr()
        lsi = tfidf @ a["components"].T
    return pcs, lsi


def archive_scope_matrix(name, local, pcs, lsi, permutations):
    if name == "RNA":
        return pcs
    if name == "Global":
        return np.column_stack([pcs, lsi])
    if name.startswith("Global-permuted-"):
        seed = int(name.rsplit("-", 1)[-1])
        return np.column_stack([pcs, lsi[permutations[seed]]])
    if name == "P":
        return local["PD-original"][:, : pcs.shape[1] + 1]
    return local[name]


def archived_ridge(root, work, out, settings):
    guard = ReadGuard(root)
    reader, archive = PairedMeasurements(root), Phase4Archive(root)
    ids, rna, atac, y, hashes = measurements(reader, archive, "train")
    _, cols, _ = context_log(rna, reader.genes, reader.targets)
    context = log_normalize(rna[:, cols], state="count_like")
    depth = depth_features(
        np.asarray(rna[:, cols].sum(axis=1)).ravel(), context, technical_depth(atac)
    )
    folds = (
        pd.read_csv(archive.data / "CV_membership.csv", index_col="cell_id")
        .loc[ids]
        .fold.to_numpy()
    )
    old = root / "data/interim/mouse_skin/phase7/regulatory_links"
    archived = read_json_file(root / "results/phase7/regulatory_links/experiment_manifest.json")
    records = archived["artifacts"]
    required = [old / n for n in ("selected_links.json", "training_permutations.parquet")]
    assert artifacts_valid(
        root, {str(p.relative_to(root)): records[str(p.relative_to(root))] for p in required}
    )
    links = {
        (row["fold"], row["gene_id"]): row for row in read_json_file(old / "selected_links.json")
    }
    ledger = pd.read_parquet(old / "training_permutations.parquet")
    genes = reader.targets
    names = CORE + [
        f"{base}-{tag}-{seed}"
        for base in ("PD", "PD-aggregate")
        for tag, seeds in (
            ("random", settings["random_peak_seeds"]),
            ("permuted", settings["permutation_seeds"]),
        )
        for seed in seeds
    ]
    names += [f"Global-permuted-{seed}" for seed in settings["permutation_seeds"]]
    atac_log = log_normalize(atac, state="count_like")
    total = np.asarray(atac.sum(axis=1)).ravel()
    all_scopes = []
    for fold in [*range(5), -1]:
        fit = np.flatnonzero(folds != fold)
        query = np.flatnonzero(folds == fold)
        pcs, lsi = load_scope(archive, ids, fit, atac)
        by_side = []
        for side, block in (("fit", fit), ("query", query)):
            perm = permutation_for_scope(ledger, fold, side, ids[block], settings)
            designs = {}
            for gene in genes:
                selection = links[fold, gene]
                assert selection["fit_scope"] == RNAEngine.key(fit)
                promoter = np.log1p(
                    10000
                    * np.asarray(atac[block][:, selection["promoter"]].sum(axis=1)).ravel()
                    / total[block]
                )[:, None]
                local = local_matrices(
                    pcs[block], atac_log[block], promoter, depth[block], selection, perm
                )
                for name in names:
                    if name in {"RNA", "Global", "RNA-depth"} or name.startswith("Global-permuted"):
                        if gene != genes[0]:
                            continue
                        key = (name, None)
                    else:
                        key = (name, gene)
                    designs[key] = archive_scope_matrix(name, local, pcs[block], lsi[block], perm)
            by_side.append(designs)
        if fold == -1:
            all_scopes.append({key: (None, value) for key, value in by_side[0].items()})
        else:
            all_scopes.append({key: (by_side[0][key], by_side[1][key]) for key in by_side[0]})
    fitted = fit_models(
        all_scopes,
        folds,
        y,
        genes,
        archive.config,
        settings,
        work,
        out,
        original_grid=True,
        rna_width=30,
    )
    freeze_training(root, work, reader, details={"fit_ids": ids.tolist(), "input_hashes": hashes})
    reader.frozen = guard.training_frozen = True
    validation_paths = [
        old / n for n in ("validation_designs.npz", "validation_permutations.parquet")
    ]
    assert artifacts_valid(
        root,
        {str(p.relative_to(root)): records[str(p.relative_to(root))] for p in validation_paths},
    )
    val, _, _, outcomes, _ = measurements(reader, archive, "validation")
    with (
        np.load(validation_paths[0], allow_pickle=False) as ref,
        archive.load("validation_features.npz") as state,
    ):
        np.testing.assert_array_equal(ref["ids"], val)
        np.testing.assert_array_equal(ref["genes"], genes)
        np.testing.assert_array_equal(ref["y"], outcomes)
        pc, ls = state["rna_pcs"], state["atac_lsi"]
        perm = permutation_for_scope(
            pd.read_parquet(validation_paths[1]), -1, "validation", val, settings
        )
        designs = {}
        for name, gene in all_scopes[-1]:
            g = gene or genes[0]
            local = {name: ref[f"{name}__{g}"]} if f"{name}__{g}" in ref else {}
            if name == "P":
                local["PD-original"] = ref[f"PD-original__{g}"]
            designs[name, gene] = archive_scope_matrix(name, local, pc, ls, perm)
    scores = score_models(fitted, designs, outcomes, val, genes, out, work)
    summary(scores, out, settings)
    archived_metrics = pd.read_csv(archive.tables / "per_gene_metrics.csv")
    ref_models = {
        "RNA": "R0",
        "Global": "R1",
        "P": "R2-aggregate",
        "PD-original": "R3-promoter_distal",
    }
    expected = (
        archived_metrics[archived_metrics.model.isin(ref_models.values())]
        .set_index(["model", "gene_id"])
        .r2
    )
    used = scores[scores.strategy.eq("original") & scores.model.isin(ref_models)]
    errors = [abs(row.r2 - expected[ref_models[row.model], row.gene]) for row in used.itertuples()]
    np.testing.assert_allclose(errors, 0, atol=2e-6)
    write_json(
        out / "verification.json",
        {
            "phase4_original_max_r2_error": max(errors),
            "measurement_ledger": reader.log,
            "test_opens": guard.blocked,
        },
    )


def read_json_file(path):
    return json.loads(Path(path).read_text())


def freeze_training(root, work, reader, details):
    write_json(
        work / "training_freeze.json",
        dict(
            measurements=list(reader.log),
            details=details,
            fitted=artifacts(root, list((work / "checkpoints").glob("*.npz"))),
        ),
    )


def run(root, work, out, config, stage):
    if stage == "ridge":
        archived_ridge(root, work, out, config)
    else:
        from cisreg.phase13_aggregation import run as extended

        extended(root, work, out, config, stage)
