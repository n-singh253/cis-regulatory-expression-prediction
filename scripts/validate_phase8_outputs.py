"""Independent finite-fit, feature-scope, read boundary, and prediction audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import GENES, Phase4Archive, measurements
from cisreg.data.phase8_inputs import INFERENCE, RegulatoryArchive, StructuredReadGuard
from cisreg.features.phase4_rna import RNAEngine
from cisreg.models.phase6_mlp import fold_data, init_worker
from cisreg.models.phase8_structured import candidates_for, fit_model, replay
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase8 import locations

KEYS = ["model", "gene_id", "seed"]


def load(path):
    return json.loads(path.read_text())


def same(actual, expected, *, atol=1e-8):
    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=atol, equal_nan=True)


def scopes(paths, reader, regulatory, dims):
    assert load(paths["data"] / "selected_links.json") == regulatory.links
    fit_ids = reader.selected_ids("train").to_numpy(dtype=str)
    membership = pd.read_csv(paths["data"] / "CV_membership.csv")
    np.testing.assert_array_equal(membership.cell_id, fit_ids)
    np.testing.assert_array_equal(
        pd.read_csv(regulatory.data / "CV_membership.csv").fold, membership.fold
    )
    fold = membership.fold.to_numpy()
    prep = paths["preprocessing"]
    context = load(prep / "rna_fitting_ledger.json")
    for row in context:
        assert set(row["fit_ids"]) <= set(fit_ids)
        if row["kind"] == "RNA_context":
            with np.load(prep / f"rna_context_{row['scope']}.npz", allow_pickle=False) as state:
                np.testing.assert_array_equal(state["fit_ids"], row["fit_ids"])
                keep = ~np.isin(state["feature_ids"], GENES)
                assert (~keep).sum() == len(GENES)
                np.testing.assert_array_equal(state["keep"], keep)
    group = pd.read_csv(paths["data"] / "fitting_membership.csv")
    for f in [-1, *sorted(set(fold))]:
        ix = np.arange(len(fold)) if f == -1 else np.flatnonzero(fold != f)
        block = dims[dims.fold.eq(f)]
        scope = RNAEngine.key(ix)
        assert block.fit_scope.eq(scope).all() and block.n_fit.eq(len(ix)).all()
        assert block.n_query.eq(0 if f == -1 else len(fold) - len(ix)).all()
        np.testing.assert_array_equal(group[group.fold.eq(f)].cell_id, fit_ids[ix])
        assert block.n_rna.eq(30).all()
        subtotal = block[
            ["rna_parameters", "promoter_parameters", "distal_parameters", "gate_parameters"]
        ].sum(axis=1)
        np.testing.assert_array_equal(subtotal, block.n_parameters)
    assert len(dims) == dims[["model", "gene_id", "fold"]].drop_duplicates().shape[0]
    return int(len(dims))


def validate_designs(paths, regulatory, val, models):
    prior = regulatory.data / "validation_designs.npz"
    permutations = paths["data"] / "validation_permutations.parquet"
    earlier = regulatory.data / permutations.name
    regulatory.require(prior, earlier)
    frame = pd.read_parquet(permutations)
    pd.testing.assert_frame_equal(frame, pd.read_parquet(earlier))
    ids = pd.Index(val["ids"])
    permuted = {
        seed: ids.get_indexer(block.source_cell_id)
        for seed, block in frame.groupby("seed", sort=False)
    }
    for seed, group in frame.groupby("seed", sort=False):
        np.testing.assert_array_equal(group.cell_id, ids)
        source = permuted[seed]
        np.testing.assert_array_equal(np.sort(source), np.arange(len(ids)))
        np.testing.assert_array_equal(group.rna_state, group.rna_state.to_numpy()[source])
    with np.load(prior, allow_pickle=False) as archive:
        for k in ["ids", "genes", "y"]:
            np.testing.assert_array_equal(val[k], archive[k])
        for gene in GENES:
            pcs = archive[f"RNA__{gene}"]
            raw_p = archive[f"P__{gene}"][:, 30:31]
            depth = archive[f"RNA-depth__{gene}"]
            for name, spec in models.items():
                control = spec["control"]
                seed = spec["control_seed"]
                columns = [pcs]
                if spec["promoter"]:
                    p = raw_p if control != "depth" else depth[:, 32:33]
                    columns.append(p[permuted[seed]] if control == "permuted" else p)
                if spec["distal"]:
                    if control == "depth":
                        j = 30 if spec["promoter"] else 33
                        columns.append(depth[:, j : j + 1])
                    else:
                        source = "D-aggregate" if spec["distal"] == "aggregate" else "D-revised"
                        if control in {"permuted", "random"}:
                            source += f"-{control}-{seed}"
                        columns.append(archive[f"{source}__{gene}"][:, 30:])
                same(val[f"{name}__{gene}"], np.column_stack(columns), atol=2e-6)
    return len(frame)


def validate_selection(paths, protocol):
    table = pd.read_csv(paths["tables"] / "cv_fits.csv")
    choices = pd.read_csv(paths["tables"] / "training_choices.csv")
    cfg = protocol["config"]
    summary = choices.set_index(KEYS, verify_integrity=True).sort_index()
    histories = pd.read_parquet(paths["data"] / "training_history.parquet")
    by = ["model", "gene_id", "candidate", "seed", "fold"]
    internal = histories[histories.fold.ge(0)]
    assert not histories.duplicated(by + ["epoch"]).any()
    assert not table.duplicated(by).any()
    for col in ["fit_mse", "fit_objective"]:
        assert histories[col].dropna().ge(0).all()
    completed = table[table.status.eq("completed")].set_index(by)
    minima = internal.groupby(by, sort=False).query_mse.idxmin().dropna()
    best = internal.loc[minima.to_numpy(dtype=int)].set_index(by).reindex(completed.index)
    np.testing.assert_array_equal(completed.best_epoch, best.epoch)
    same(completed.query_sse, best.query_mse * completed.n_query)
    assert (
        (
            completed[completed.reason.eq("patience")].epochs_run
            - completed[completed.reason.eq("patience")].best_epoch
        )
        .eq(cfg["training"]["patience"])
        .all()
    )
    assert (
        completed[completed.reason.eq("epoch_limit")]
        .epochs_run.eq(cfg["training"]["max_epochs"])
        .all()
    )
    for (model, gene), block in table.groupby(["model", "gene_id"]):
        eligible = [c["id"] for c in candidates_for(protocol["models"][model]["family"], cfg)]
        assert len(block) == len(eligible) * len(cfg["seeds"]) * 5
        fit = summary.loc[model, gene]
        np.testing.assert_array_equal(fit.index, cfg["seeds"])
        raw = (
            block.groupby("candidate")
            .agg(
                ok=("status", lambda x: x.eq("completed").all()),
                sse=("query_sse", "sum"),
                n=("n_query", "sum"),
                median_epoch=("best_epoch", "median"),
            )
            .loc[eligible]
        )
        raw = raw[raw.ok]
        if raw.empty:
            assert fit.status.eq("failed").all()
            continue
        pooled = raw.sse / raw.n
        chosen = pooled.idxmin()
        assert fit.candidate.eq(chosen).all()
        assert fit.refit_epochs.eq(int(np.floor(raw.loc[chosen, "median_epoch"] + 0.5))).all()
        same(fit.cv_mse, pooled.loc[chosen])
    final_curves = histories[histories.fold.eq(-1)].groupby(KEYS, sort=False)
    for row in choices[choices.status.eq("completed")].itertuples():
        final = final_curves.get_group((row.model, row.gene_id, row.seed))
        np.testing.assert_array_equal(final.epoch, np.arange(row.refit_epochs) + 1)
        assert final.query_mse.isna().all()
    return choices, len(table)


def masked_value(values, name):
    active = INFERENCE[name]
    y = values["rna"].astype(np.float32)
    if active[0]:
        y = y + values["gate_p"].astype(np.float32) * values["promoter"].astype(np.float32)
    if active[1]:
        y = y + values["gate_d"].astype(np.float32) * values["distal"].astype(np.float32)
    return y.astype(float)


def validate_predictions(paths, val, protocol, choices):
    pred = pd.read_parquet(paths["data"] / "validation_predictions.parquet")
    table = pd.read_csv(paths["tables"] / "per_gene_seed_metrics.csv").set_index(
        KEYS, verify_integrity=True
    )
    population = pd.read_csv(paths["tables"] / "population_per_gene_seed.csv").set_index(
        KEYS + ["population"], verify_integrity=True
    )
    assert pred.partition.eq("validation").all()
    by = pred.groupby(KEYS, sort=False)
    assert set(by.groups) == set(table[table.status.eq("completed")].index)
    cfg, models = protocol["config"], protocol["models"]
    candidates = {c["id"]: c for c in cfg["candidates"]}
    error = 0.0
    for row in choices[choices.status.eq("completed")].itertuples():
        shape = val[f"{row.model}__{row.gene_id}"]
        assert shape.shape[1] == row.n_features and np.isfinite(shape).all()
        path = paths["checkpoints"] / f"{row.model}__{row.gene_id}__{row.seed}.npz"
        with np.load(path, allow_pickle=False) as state:
            parts = replay(state, shape, models[row.model], candidates[row.candidate], cfg)
        expect = {row.model: parts["prediction"]}
        if row.model == "S4":
            expect |= {name: masked_value(parts, name) for name in INFERENCE}
        y = val["y"][:, GENES.index(row.gene_id)]
        assert all(np.isfinite(value).all() for value in parts.values())
        for gate in [parts["gate_p"], parts["gate_d"]]:
            assert np.logical_and(gate >= 0, gate <= 1).all()
        for name, scores in expect.items():
            key = (name, row.gene_id, row.seed)
            block = by.get_group(key)
            np.testing.assert_array_equal(block.cell_id, val["ids"])
            np.testing.assert_array_equal(block.measured_log_expression, y)
            same(scores, block.prediction)
            for dest, component in [
                ("rna_prediction", "rna"),
                ("promoter_correction", "promoter"),
                ("distal_correction", "distal"),
                ("gate_p", "gate_p"),
                ("gate_d", "gate_d"),
            ]:
                same(block[dest], parts[component])
            error = max(error, float(np.max(np.abs(scores - block.prediction))))
            observed = table.loc[key]
            same(observed.r2, r2_score(y, scores, force_finite=False))
            same(observed.mse, mean_squared_error(y, scores))
            for label in block.population.unique():
                use = block.population.eq(label).to_numpy()
                group = population.loc[(*key, label)]
                assert group.n_validation == use.sum()
                same(group.r2, r2_score(y[use], scores[use], force_finite=False))
                same(group.mse, mean_squared_error(y[use], scores[use]))
    s0 = table.xs("S0", level="model").r2
    s3 = table.xs("S3", level="model").r2
    archive = (
        pd.read_csv(paths["tables"] / "historical_per_gene.csv")
        .set_index(["estimator", *KEYS], verify_integrity=True)
        .r2
    )
    for row in table.reset_index().itertuples():
        same(row.delta_vs_S0, row.r2 - s0.loc[row.gene_id, row.seed])
        same(row.delta_vs_S3, row.r2 - s3.loc[row.gene_id, row.seed])
        for estimator, label, seed in [
            ("Ridge", "matched_ridge", -1),
            ("MLP", "matched_mlp", row.seed),
        ]:
            ref = archive.loc[estimator, row.matched_reference, row.gene_id, seed]
            same(getattr(row, f"delta_vs_{label}"), row.r2 - ref)
    per_run = pd.read_csv(paths["tables"] / "per_run_comparison.csv")
    for row in per_run.itertuples():
        values = table.xs((row.model, row.seed), level=("model", "seed"))
        same(
            [row.mean_r2, row.median_r2, row.mean_mse],
            [values.r2.mean(), values.r2.median(), values.mse.mean()],
        )
    aggregate = pd.read_csv(paths["tables"] / "aggregate_comparison.csv").set_index(
        "comparison", verify_integrity=True
    )
    complete = per_run[per_run.n_genes.eq(len(GENES))].copy()
    complete["comparison"] = [
        row.model if row.control in {"none", "inference"} else f"{row.family}-{row.control}"
        for row in complete.itertuples()
    ]
    for name, group in complete.groupby("comparison"):
        row = aggregate.loc[name]
        assert row.n_runs == len(group)
        same(
            [row.mean_r2, row.sd_r2, row.delta_vs_S0],
            [group.mean_r2.mean(), group.mean_r2.std(ddof=1), group.delta_vs_S0.mean()],
        )
    gate = pd.read_csv(paths["tables"] / "gate_and_correction_diagnostics.csv").query(
        "model == 'S4' and population == 'All'"
    )
    for row in gate.itertuples():
        values = by.get_group(("S4", row.gene_id, row.seed))
        g = values.gate_p if row.branch == "promoter" else values.gate_d
        delta = g * values[f"{row.branch}_correction"]
        same(row.gate_mean, g.mean())
        same(row.mean_abs_contribution, np.abs(delta).mean())
        same(
            row.small_contribution_fraction,
            np.mean(np.abs(delta) <= cfg["diagnostics"]["contribution_epsilon"]),
        )
    return len(pred), error


def repeat_real_fit(paths, reader, archive, protocol, choices, freeze):
    """Rebuild one full-training S4 design from measured counts and frozen link weights."""
    cfg = protocol["config"]
    name, gene, seed = "S4", GENES[0], cfg["seeds"][0]
    row = choices.set_index(KEYS).loc[name, gene, seed]
    if row.status != "completed":
        return None
    ids, _, atac, y, hashes = measurements(reader, archive, "train")
    assert hashes == freeze["train_sha256"]
    cis = archive.mapping(reader, atac)
    link = next(
        v
        for v in load(paths["data"] / "selected_links.json")
        if v["fold"] == -1 and v["gene_id"] == gene
    )
    promoter = cis.build(link | {"distal": link["revised"]}, "P")
    scope = RNAEngine.key(np.arange(len(ids)))
    cache = paths["preprocessing"] / f"rna_context_{scope}.npz"
    with np.load(cache, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["fit_ids"], ids)
        pcs = saved["scores"]
    weight = np.asarray(link["weights"])
    distal = (cis.log[:, link["revised"]].toarray() @ (weight / weight.sum()))[:, None]
    features = np.column_stack([pcs, promoter, distal])
    candidate = next(c for c in cfg["candidates"] if c["id"] == row.candidate)
    fit, _, state = fit_model(
        fold_data(features, y[:, GENES.index(gene)]),
        (1, 1),
        True,
        candidate,
        seed,
        cfg,
        epochs=int(row.refit_epochs),
    )
    assert fit["status"] == "completed"
    maximum = 0.0
    with np.load(paths["checkpoints"] / f"{name}__{gene}__{seed}.npz", allow_pickle=False) as saved:
        for k, value in state.items():
            same(saved[k], value, atol=5e-7)
            maximum = max(maximum, float(np.max(np.abs(saved[k] - value))))
    return maximum


def main(root, paths):
    protocol = load(paths["results"] / "experiment_config.json")
    manifest = load(paths["results"] / "experiment_manifest.json")
    freeze = load(paths["data"] / "training_choices_freeze.json")
    for item in [
        protocol["code"],
        freeze["evaluation_code"],
        freeze["artifacts"],
        manifest["artifacts"],
        manifest["phase4_artifacts"],
        manifest["phase7_artifacts"],
    ]:
        assert artifacts_valid(root, item)
    assert manifest["status"] == "actual_data_executed"
    assert manifest["n_training"] == 3083 and manifest["n_validation"] == 660
    assert manifest["test_measurement_reads"] == manifest["future_target_reads"] == 0
    assert manifest["historical_outputs_preserved"] and not manifest["validation_model_selection"]
    assert manifest["access_log"][:-1] == freeze["access_log"]
    counts = [a for a in manifest["access_log"] if a["operation"] == "paired_counts"]
    assert len(counts) == 2
    assert counts[0]["partitions"] == {"train": 3083} and not counts[0]["training_frozen"]
    assert counts[1]["partitions"] == {"validation": 660} and counts[1]["training_frozen"]
    dims = pd.read_csv(paths["tables"] / "feature_and_parameter_counts.csv")
    init_worker()
    guard = StructuredReadGuard(root)
    try:
        reader = PairedMeasurements(root)
        archive = Phase4Archive(root)
        regulatory = RegulatoryArchive(root, protocol["config"]["paths"]["phase7_run"])
        n_scopes = scopes(paths, reader, regulatory, dims)
        choices, n_cv = validate_selection(paths, protocol)
        assert n_cv == manifest["cv_fits"] and len(choices) == manifest["final_fits"]
        with threadpool_limits(limits=protocol["config"]["execution"]["preprocessing_threads"]):
            refit = repeat_real_fit(paths, reader, archive, protocol, choices, freeze)
        guard.training_frozen = True
        with np.load(paths["data"] / "validation_designs.npz", allow_pickle=False) as val:
            np.testing.assert_array_equal(reader.selected_ids("validation"), val["ids"])
            audited_permutation_rows = validate_designs(paths, regulatory, val, protocol["models"])
            n_pred, error = validate_predictions(paths, val, protocol, choices)
        assert not guard.blocked
    finally:
        guard.close()
    result = {
        "status": "passed",
        "scoped_feature_designs_checked": n_scopes,
        "training_fold_choices_checked": n_cv,
        "validation_permutation_rows_checked": audited_permutation_rows,
        "validation_predictions_replayed": n_pred,
        "maximum_replay_error": error,
        "real_data_refit_max_checkpoint_error": refit,
        "test_measurement_reads": 0,
    }
    write_json(paths["results"] / "validation_checks.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-name", default="structured_cis")
    args = parser.parse_args()
    root = args.root.resolve()
    main(root, locations(root, args.run_name))
