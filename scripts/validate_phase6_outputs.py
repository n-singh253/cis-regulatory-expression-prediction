"""Verify Phase 6 fitting scopes, training choices, predictions and metrics."""

import argparse
import json
import pickle
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import GENES, MATCHED, Phase4Archive, ReadGuard, measurements
from cisreg.features.phase4_rna import RNAEngine, context_log
from cisreg.models.phase6_mlp import fit_mlp, fold_data, init_worker, predict_checkpoint
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase6 import locations

MODEL_KEYS = ["model", "gene_id", "seed"]
FOLD_KEYS = ["model", "gene_id", "candidate", "seed", "fold"]


def read_json(path):
    return json.loads(path.read_text())


def check_equal(actual, expected, *, rtol=1e-9, atol=1e-11):
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)


def validate_scopes(reader, paths, archive, train_ids, validation_ids):
    membership = pd.read_csv(paths["data"] / "CV_membership.csv")
    np.testing.assert_array_equal(membership.cell_id, train_ids)
    np.testing.assert_array_equal(validation_ids, reader.selected_ids("validation"))
    assert set(train_ids).isdisjoint(validation_ids)
    main = archive.config["main_folds"]
    folds = membership.fold.to_numpy()
    rows = np.arange(len(train_ids))
    assert set(folds) == set(range(main))
    fit_rows = {-1: rows} | {f: rows[folds != f] for f in range(main)}
    fit_ids = {f: train_ids[idx].tolist() for f, idx in fit_rows.items()}
    fit_scopes = {f: RNAEngine.key(idx) for f, idx in fit_rows.items()}
    provenance = read_json(paths["data"] / "feature_provenance.json")
    assert {(r["model"], r["gene_id"], r["fold"]) for r in provenance} == set(
        product(MATCHED, GENES, fit_scopes)
    )
    assert len(provenance) == len(MATCHED) * len(GENES) * len(fit_scopes)
    for row in provenance:
        fold = row["fold"]
        assert row["fit_scope"] == fit_scopes[fold]
        spec = row["cis"]
        n_features = {"MLP-R0": 30, "MLP-R1": 60, "MLP-R2": 31, "MLP-R3": 31}[row["model"]]
        if row["model"] == "MLP-R3":
            n_features += len(spec["distal"])
        assert row["n_features"] == n_features
        if spec is not None:
            assert spec["gene_id"] == row["gene_id"] and spec["fit_scope"] == fit_scopes[fold]
            assert not set(spec["promoter"]) & set(spec["distal"])

    prep = paths["preprocessing"]
    ledger = read_json(prep / "rna_fitting_ledger.json")
    contexts = {r["scope"]: r["fit_ids"] for r in ledger if r["kind"] == "RNA_context"}
    for scope, ids in contexts.items():
        idx = train_ids.get_indexer(ids)
        assert len(set(ids)) == len(ids) and (idx >= 0).all() and scope == RNAEngine.key(idx)
        with np.load(prep / f"rna_context_{scope}.npz", allow_pickle=False) as state:
            np.testing.assert_array_equal(state["fit_ids"], ids)
            np.testing.assert_array_equal(state["feature_ids"], reader.genes)
            np.testing.assert_array_equal(state["keep"], ~reader.genes.isin(GENES))
            assert not set(state["feature_ids"][state["keep"]][state["hvg_mask"]]) & set(GENES)

    expected = {fit_scopes[f]: ids for f, ids in fit_ids.items()}
    lsi = read_json(prep / "atac_fitting_ledger.json")
    assert len(lsi) == len(expected) and {r["scope"]: r["fit_ids"] for r in lsi} == expected
    for scope, ids in expected.items():
        assert contexts[scope] == ids
        with np.load(prep / f"atac_lsi_{scope}.npz", allow_pickle=False) as state:
            np.testing.assert_array_equal(state["fit_ids"], ids)
            assert state["components"].shape == (30, len(reader.peaks))

    ridge_scopes = {}
    for record in ledger:
        if record["kind"] != "RNA_ridge":
            continue
        scope = record["scope"]
        assert record["fit_ids"] == contexts[scope]
        parent = set(contexts[scope])
        visited = set()
        for block in record["cv"]:
            fit, query = set(contexts[block["fit_scope"]]), set(block["query_ids"])
            assert not visited & query and not fit & query and fit | query == parent
            visited |= query
        assert visited == parent
        ridge_scopes[scope, record["cv_folds"]] = record
    # Every OOF query's nuisance model was tuned using only its own fit rows.
    inner = archive.config["inner_folds"]
    for fold, scope in fit_scopes.items():
        n_splits = main if fold == -1 else inner
        parent = fit_rows[fold]
        if fold == -1:
            splits = [(fit_rows[f], rows[folds == f]) for f in range(main)]
        else:
            splitter = StratifiedKFold(
                n_splits=inner, shuffle=True, random_state=archive.config["seed"]
            )
            splits = [
                (parent[a], parent[b])
                for a, b in splitter.split(parent, membership.cell_type[parent])
            ]
        with np.load(prep / f"rna_oof_{scope}_{n_splits}.npz", allow_pickle=False) as oof:
            np.testing.assert_array_equal(oof["ids"], fit_ids[fold])
            prediction = oof["prediction"]
        assert prediction.shape == (len(fit_ids[fold]), len(GENES))
        for fit, query in splits:
            key = RNAEngine.key(fit)
            assert ridge_scopes[key, inner]["fit_ids"] == train_ids[fit].tolist()
            assert not np.intersect1d(fit, query).size
            with (
                np.load(prep / f"rna_context_{key}.npz", allow_pickle=False) as context,
                np.load(prep / f"rna_ridge_{key}_{inner}.npz", allow_pickle=False) as coeff,
            ):
                scaled = (context["scores"][query] - coeff["mean"]) / coeff["scale"]
                replay = scaled @ coeff["coef"].T + coeff["intercept"]
            check_equal(replay, prediction[np.searchsorted(parent, query)])
    return folds, provenance, len(contexts)


def validate_training(paths, config, folds):
    cv = pd.read_csv(paths["tables"] / "training_cv_fits.csv")
    final = pd.read_csv(paths["tables"] / "final_training_choices.csv")
    histories = pd.read_parquet(paths["data"] / "training_history.parquet")
    candidates = [c["id"] for c in config["candidates"]]
    seeds = config["seeds"]
    expected = set(product(MATCHED, GENES, candidates, seeds, np.unique(folds)))
    assert len(cv) == len(expected) and set(cv[FOLD_KEYS].itertuples(index=False, name=None)) == (
        expected
    )
    assert not final.duplicated(MODEL_KEYS).any()
    assert set(final[MODEL_KEYS].itertuples(index=False, name=None)) == set(
        product(MATCHED, GENES, seeds)
    )
    assert not histories.duplicated(FOLD_KEYS + ["epoch"]).any()
    internal = histories[histories.fold.ge(0)].groupby(FOLD_KEYS, sort=False)
    stop = config["training"]
    for row in cv.itertuples():
        assert row.n_fit == np.count_nonzero(folds != row.fold)
        assert row.n_query == np.count_nonzero(folds == row.fold)
        if row.status != "completed":
            assert row.reason == "nonfinite_loss"
            continue
        curve = internal.get_group((row.model, row.gene_id, row.candidate, row.seed, row.fold))
        assert np.isfinite(curve[["fit_mse", "query_mse"]]).all().all()
        np.testing.assert_array_equal(curve.epoch, np.arange(1, row.epochs_run + 1))
        best = curve.loc[curve.query_mse.idxmin()]
        assert row.best_epoch == best.epoch
        check_equal(row.query_sse, best.query_mse * row.n_query)
        if row.reason == "patience":
            assert row.epochs_run == row.best_epoch + stop["patience"]
        else:
            assert row.reason == "epoch_limit" and row.epochs_run == stop["max_epochs"]

    refits = histories[histories.fold.eq(-1)].groupby(MODEL_KEYS)
    for (model, gene), group in cv.groupby(["model", "gene_id"]):
        selected = final[final.model.eq(model) & final.gene_id.eq(gene)]
        complete = group.groupby("candidate").status.apply(lambda s: s.eq("completed").all())
        totals = group.groupby("candidate")[["query_sse", "n_query"]].sum()
        scores = (totals.query_sse / totals.n_query).reindex(candidates)[
            complete.reindex(candidates)
        ]
        if scores.empty:
            assert selected.status.eq("failed").all() and selected.candidate.isna().all()
            continue
        candidate = scores.idxmin()
        epochs = int(np.floor(group[group.candidate.eq(candidate)].best_epoch.median() + 0.5))
        assert selected.candidate.eq(candidate).all() and selected.refit_epochs.eq(epochs).all()
        check_equal(selected.cv_mse, scores.loc[candidate])
        for row in selected[selected.status.eq("completed")].itertuples():
            curve = refits.get_group((model, gene, row.seed))
            assert curve.query_mse.isna().all() and np.isfinite(curve.fit_mse).all()
            np.testing.assert_array_equal(curve.epoch, np.arange(1, epochs + 1))
    return cv, final


def validate_metrics(paths, config, val, choices, reference):
    metric = pd.read_csv(paths["tables"] / "per_seed_gene_metrics.csv")
    completed = metric[metric.status.eq("completed")]
    assert not metric.duplicated(MODEL_KEYS).any()
    assert set(metric[MODEL_KEYS].itertuples(index=False, name=None)) == set(
        choices[MODEL_KEYS].itertuples(index=False, name=None)
    )
    predictions_file = paths["data"] / "validation_predictions.parquet"
    if not len(completed):
        assert not predictions_file.exists()
        return metric, 0, 0.0
    predictions = pd.read_parquet(predictions_file)
    assert predictions.partition.eq("validation").all()
    grouped = predictions.groupby(MODEL_KEYS, sort=False)
    assert len(grouped) == len(completed)
    assert len(predictions) == len(val["ids"]) * len(completed)
    candidates = {c["id"]: c for c in config["candidates"]}
    max_error = 0.0
    for row in completed.itertuples():
        group = grouped.get_group((row.model, row.gene_id, row.seed))
        assert row.n_validation == len(group)
        np.testing.assert_array_equal(group.cell_id, val["ids"])
        y = val["y"][:, GENES.index(row.gene_id)]
        np.testing.assert_array_equal(group.measured_log_expression, y)
        prediction = group.prediction.to_numpy()
        assert np.isfinite(prediction).all()
        check_equal(row.r2, r2_score(y, prediction, force_finite=False))
        check_equal(row.mse, mean_squared_error(y, prediction))
        path = paths["checkpoints"] / f"{row.model}__{row.gene_id}__{row.seed}.npz"
        with np.load(path, allow_pickle=False) as state:
            design = val[f"{row.model}__{row.gene_id}"]
            assert design.shape[1] == row.n_features and (state["scale"] > 0).all()
            assert all(np.isfinite(state[key]).all() for key in state.files)
            restored = predict_checkpoint(
                state, design, candidates[row.candidate], config["training"]
            )
        check_equal(restored, prediction)
        max_error = max(max_error, float(np.max(np.abs(restored - prediction))))

    rna = metric[metric.model.eq("MLP-R0")].set_index(["gene_id", "seed"]).r2
    ridge = reference[reference.model.isin(MATCHED.values())].set_index(["model", "gene_id"]).r2
    for row in metric.itertuples():
        check_equal(row.delta_r2_vs_MLP_R0, row.r2 - rna.loc[row.gene_id, row.seed])
        check_equal(row.delta_r2_vs_R0, row.r2 - ridge.loc["R0", row.gene_id])
        check_equal(
            row.delta_r2_vs_matched_ridge, row.r2 - ridge.loc[MATCHED[row.model], row.gene_id]
        )

    gene_summary = pd.read_csv(paths["tables"] / "per_gene_comparison.csv").set_index(
        ["model", "gene_id"], verify_integrity=True
    )
    seed_summary = pd.read_csv(paths["tables"] / "per_seed_aggregate.csv").set_index(
        ["model", "seed"], verify_integrity=True
    )
    for key, rows in metric.groupby(["model", "gene_id"]):
        summary = gene_summary.loc[key]
        check_equal([summary.mean_r2, summary.sd_r2], [rows.r2.mean(), rows.r2.std(ddof=1)])
        check_equal([summary.mean_mse, summary.sd_mse], [rows.mse.mean(), rows.mse.std(ddof=1)])
    for key, rows in metric.groupby(["model", "seed"]):
        summary = seed_summary.loc[key]
        check_equal([summary.mean_r2, summary.median_r2], [rows.r2.mean(), rows.r2.median()])
        check_equal(summary.mean_mse, rows.mse.mean())
        check_equal(summary.mean_delta_r2_vs_MLP_R0, rows.delta_r2_vs_MLP_R0.mean())

    summary = pd.read_csv(paths["tables"] / "aggregate_comparison.csv").set_index(
        "model", verify_integrity=True
    )
    for model, group in metric.groupby("model"):
        scores = group.pivot(index="seed", columns="gene_id", values="r2").dropna()
        gains = group.pivot(index="seed", columns="gene_id", values="delta_r2_vs_MLP_R0").dropna()
        seed_means = scores.mean(axis=1)
        gains = gains.loc[gains.index.intersection(seed_means.index)].mean(axis=1)
        row = summary.loc[model]
        assert row.n_full_panel_seeds == len(scores) and row.n_paired_full_panel_seeds == len(gains)
        check_equal([row.mean_r2, row.sd_r2], [seed_means.mean(), seed_means.std(ddof=1)])
        check_equal(row.median_r2, scores.median(axis=1).mean())
        mse_by_seed = group.pivot(index="seed", columns="gene_id", values="mse").loc[scores.index]
        mse_by_seed = mse_by_seed.mean(axis=1)
        check_equal([row.mean_mse, row.sd_mse], [mse_by_seed.mean(), mse_by_seed.std(ddof=1)])
        check_equal(
            [row.mean_delta_r2_vs_MLP_R0, row.sd_delta_r2_vs_MLP_R0],
            [gains.mean(), gains.std(ddof=1)],
        )
        check_equal(row.ridge_mean_r2, ridge.loc[MATCHED[model]].mean())
        check_equal(row.mean_delta_r2_vs_matched_ridge, row.mean_r2 - row.ridge_mean_r2)
        check_equal(row.mean_delta_r2_vs_R0, row.mean_r2 - ridge.loc["R0"].mean())
    originals = reference.groupby(["model", "replicate"])
    for row in pd.read_csv(paths["tables"] / "phase4_reference.csv").itertuples():
        original = originals.get_group((row.model, row.replicate))
        assert row.n_genes == original.r2.count()
        check_equal(row.mean_r2, original.r2.mean())
        check_equal(row.mean_delta_r2_vs_R0, original.delta_r2_vs_R0.mean())
    return metric, len(predictions), max_error


def verify_real_refit(reader, paths, archive, config, provenance, choices, freeze):
    _, counts, atac, y, hashes = measurements(reader, archive, "train")
    assert freeze["training_input_sha256"] == hashes
    log, keep, eligible = context_log(counts, reader.genes, GENES)
    changed = counts + sparse.csr_matrix(
        (
            np.full(len(counts.indptr) - 1, 100000, dtype=np.float32),
            (np.arange(counts.shape[0]), np.full(counts.shape[0], reader.genes.get_loc(GENES[0]))),
        ),
        shape=counts.shape,
    )
    perturbed, kept, still_eligible = context_log(changed, reader.genes, GENES)
    np.testing.assert_array_equal(kept, keep)
    np.testing.assert_array_equal(eligible, still_eligible)
    assert (log != perturbed).nnz == 0

    # Refit a real final model using the stored preprocessing and its selected epoch count.
    model, gene, seed = "MLP-R3", GENES[0], config["seeds"][0]
    row = choices.set_index(MODEL_KEYS).loc[model, gene, seed]
    if row.status != "completed":
        return None
    spec = next(
        p["cis"] for p in provenance if (p["model"], p["gene_id"], p["fold"]) == (model, gene, -1)
    )
    with (paths["preprocessing"] / "final_transformers.pkl").open("rb") as handle:
        transform = pickle.load(handle)
    np.testing.assert_array_equal(transform["genes"], reader.genes)
    np.testing.assert_array_equal(transform["rna_keep"], keep)
    pcs = transform["rna"].transform(log, reader.genes[keep], state="log_normalized")
    rows = np.arange(counts.shape[0])
    scope = RNAEngine.key(rows)
    with np.load(paths["preprocessing"] / f"rna_context_{scope}.npz", allow_pickle=False) as state:
        scores = state["scores"]
    check_equal(pcs, scores, atol=3e-5, rtol=3e-5)
    cis = archive.mapping(reader, atac)
    design = np.column_stack([scores[rows], cis.build(spec, "PD")[rows]])
    candidate = next(c for c in config["candidates"] if c["id"] == row.candidate)
    data = fold_data(design, y[:, GENES.index(gene)])
    refit, _, current = fit_mlp(
        data, candidate, seed, config["training"], epochs=int(row.refit_epochs)
    )
    assert refit["status"] == "completed"
    maximum_error = 0.0
    with np.load(
        paths["checkpoints"] / f"{model}__{gene}__{seed}.npz", allow_pickle=False
    ) as state:
        for key in state.files:
            check_equal(current[key], state[key], atol=5e-7, rtol=1e-6)
            maximum_error = max(maximum_error, float(np.max(np.abs(current[key] - state[key]))))
    return maximum_error


def validate(root, paths):
    manifest = read_json(paths["results"] / "experiment_manifest.json")
    protocol = read_json(paths["results"] / "experiment_config.json")
    freeze = read_json(paths["data"] / "training_choices_freeze.json")
    assert manifest["status"].startswith("actual_data_executed")
    assert manifest["software"] == protocol
    assert manifest["historical_outputs_preserved"] and not manifest["validation_model_selection"]
    assert manifest["test_measurement_reads"] == manifest["future_target_reads"] == 0
    assert not manifest["blocked_payload_attempts"]
    for state in [
        protocol["code"],
        freeze["artifacts"],
        manifest["artifacts"],
        manifest["phase4_artifacts"],
    ]:
        assert artifacts_valid(root, state)
    assert manifest["phase4_comparability"]["matched_ridge_designs_replayed"] == 40
    train_log = freeze["training_access_log"]
    measurements_log = [item for item in train_log if item["operation"] == "paired_counts"]
    assert len(measurements_log) == 1 and measurements_log[0]["partitions"] == {"train": 3083}
    assert not measurements_log[0]["training_frozen"]
    assert manifest["access_log"][:-1] == train_log
    assert manifest["access_log"][-1]["partitions"] == {"validation": 660}
    assert manifest["access_log"][-1]["training_frozen"]

    config = protocol["config"]
    init_worker()
    guard = ReadGuard(root)
    try:
        archive = Phase4Archive(root)
        reader = PairedMeasurements(root)
        train_ids = reader.selected_ids("train")
        assert len(train_ids) == manifest["n_training"] == 3083
        with np.load(paths["data"] / "validation_designs.npz", allow_pickle=False) as val:
            np.testing.assert_array_equal(val["genes"], GENES)
            assert len(val["ids"]) == manifest["n_validation"] == 660
            folds, provenance, n_contexts = validate_scopes(
                reader, paths, archive, train_ids, val["ids"]
            )
            cv, final = validate_training(paths, config, folds)
            guard.training_frozen = True
            history_path = archive.tables / "per_gene_metrics.csv"
            archive.require(history_path)
            historical = pd.read_csv(history_path)
            metric, n_predictions, max_error = validate_metrics(
                paths, config, val, final, historical
            )
            guard.training_frozen = False
        with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
            refit_error = verify_real_refit(
                reader, paths, archive, config, provenance, final, freeze
            )
        assert not guard.blocked
    finally:
        guard.close()
    assert manifest["cv_fits_requested"] == len(cv)
    assert manifest["cv_fits_completed"] == cv.status.eq("completed").sum()
    assert manifest["final_fits_requested"] == len(metric)
    assert manifest["final_fits_completed"] == metric.status.eq("completed").sum()
    result = {
        "status": "passed",
        "training_folds": len(set(folds)),
        "audited_RNA_context_scopes": n_contexts,
        "audited_feature_scopes": len(provenance),
        "target_count_perturbation": "RNA predictor normalization was unchanged",
        "training_choices_verified": len(cv),
        "final_checkpoints_replayed": int(metric.status.eq("completed").sum()),
        "real_data_refit_max_checkpoint_absolute_error": refit_error,
        "validation_prediction_rows": n_predictions,
        "max_checkpoint_replay_absolute_error": max_error,
        "matched_historical_ridge_models": 40,
        "test_measurement_reads": 0,
    }
    write_json(paths["results"] / "validation_checks.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--run-name", default="standard_mlp")
    args = parser.parse_args()
    root = args.root.resolve()
    validate(root, locations(root, args.run_name))
