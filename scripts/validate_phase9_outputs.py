"""Independent Phase 9 reference-scope, support, fit-selection and prediction audit."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from cisreg.analysis.stage2b import BRANCH, load_reference
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import GENES, Phase4Archive, measurements
from cisreg.data.phase9_targets import (
    COUNTS,
    TASKS,
    DownstreamGuard,
    TargetArchive,
    read_json,
    verify_projection,
)
from cisreg.features.phase4_atac import derangement
from cisreg.features.phase4_rna import RNAEngine, best_alphas
from cisreg.models.phase6_mlp import fit_mlp, fold_data, init_worker, predict_checkpoint, selection
from cisreg.models.phase9_learning import KEYS, model_file
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase9 import locations

RUN = [*KEYS, "estimator", "seed"]


def same(x, y, atol=1e-9):
    np.testing.assert_allclose(x, y, atol=atol, rtol=1e-8, equal_nan=True)


def scopes(paths, archive, saved, config):
    ids, folds, current, times = (saved[k] for k in ["ids", "folds", "current", "pseudotime"])
    np.testing.assert_array_equal(ids, archive.training_ids)
    prep = paths["preprocessing"]
    ledger = read_json(prep / "reference_fitting_ledger.json")
    assert len(ledger) == 20
    scope_table = pd.read_csv(paths["tables"] / "nested_cv_support.csv").set_index(
        ["horizon", "outer_fold"], verify_integrity=True
    )
    index = pd.Index(ids)
    for row in ledger:
        outer, inner = row["outer"], row["inner"]
        ref_ids, query_ids = row["reference_ids"], row["query_ids"]
        base = (folds != outer) & (folds != inner)
        assert set(ref_ids) == set(ids[base]) and set(query_ids) == set(ids[folds == inner])
        assert not set(ref_ids).intersection(ids[folds == outer])
        k = index.get_indexer(ref_ids)
        ref = load_reference(
            prep / f"cv_reference_{outer}_{inner}.npz", archive.config["reference"]
        )
        np.testing.assert_array_equal(ref.cell_ids_, ref_ids)
        np.testing.assert_array_equal(ref.expression_, current[k])
        np.testing.assert_array_equal(ref.times_, times[k])
        ix = np.flatnonzero(folds == inner)
        for h in config["horizons"]:
            stem = f"h{round(100 * h):02d}"
            outer_prefix = f"{stem}__f{outer}__"
            seen, y, _, _ = ref.predict(times[ix], [BRANCH] * len(ix), delta=h)
            support = seen.supported.to_numpy() & saved[f"{stem}__mask"][ix]
            np.testing.assert_array_equal(saved[outer_prefix + "fit"][ix], support)
            ix_keep = ix[support]
            same(saved[outer_prefix + "future_expression"][ix_keep], y[support], 1e-12)
            same(
                saved[outer_prefix + "delta_expression"][ix_keep],
                y[support] - current[ix_keep],
                1e-12,
            )
    for h in config["horizons"]:
        stem = f"h{round(100 * h):02d}"
        mask = saved[f"{stem}__mask"]
        assert mask.sum() == COUNTS[h][0]
        same(
            saved[f"{stem}__future_expression"][mask] - current[mask],
            saved[f"{stem}__delta_expression"][mask],
            atol=1e-12,
        )
        for outer in range(5):
            prefix = f"{stem}__f{outer}__"
            query = saved[prefix + "query"]
            fit = saved[prefix + "fit"]
            np.testing.assert_array_equal(query, (folds == outer) & mask)
            assert not (fit & query).any() and (fit <= mask).all()
            assert fit.sum() == scope_table.loc[h, outer]["fit"]
            assert query.sum() == scope_table.loc[h, outer]["query"]
            assert not np.isin(archive.reference(outer).cell_ids_, ids[folds == outer]).any()
    ledger = read_json(prep / "rna_fitting_ledger.json")
    for item in ledger:
        assert set(item["fit_ids"]) <= set(ids)
        if item["kind"] == "RNA_context":
            with np.load(prep / f"rna_context_{item['scope']}.npz", allow_pickle=False) as state:
                np.testing.assert_array_equal(state["fit_ids"], item["fit_ids"])
                np.testing.assert_array_equal(state["keep"], ~np.isin(state["feature_ids"], GENES))
    return len(scope_table)


def choices(paths, protocol, ridge_config, train):
    saved = pd.read_csv(paths["tables"] / "model_registry.csv").set_index(
        RUN, verify_integrity=True
    )
    ridge = pd.read_csv(paths["tables"] / "ridge_cv.csv")
    for key, frame in ridge.groupby(RUN):
        h, _, _, _, estimator, _ = key
        for fold, forms in frame.groupby("fold"):
            assert forms.n_query.eq(train[f"h{round(h * 100):02d}__f{fold}__query"].sum()).all()
        selected = saved.loc[key]
        if estimator == "Ridge":
            mse = frame.groupby("alpha").query_sse.sum().loc[ridge_config["alpha_grid"]]
            n = frame.drop_duplicates("fold").n_query.sum()
            assert best_alphas(mse, n, ridge_config)[0] == selected.alpha
            same(mse.loc[selected.alpha] / n, selected.cv_mse)
        else:
            form = (
                frame.assign(knots=frame.knots.fillna(0))
                .groupby(["knots", "alpha"])[["query_sse", "n_query"]]
                .sum()
            )
            mse = form.query_sse / form.n_query
            cfg = protocol["phase3_spline"]
            t = mse.min() + cfg["tie_absolute"] + cfg["tie_relative"] * mse.min()
            k, a = min(mse[mse <= t].index, key=lambda v: (v[0], -v[1]))
            assert (k, a) == (selected.knots, selected.alpha)
    mlp = pd.read_csv(paths["tables"] / "mlp_cv.csv")
    for key, frame in mlp.groupby(KEYS):
        h, _, _, _ = key
        cfg = protocol["mlp"][str(h)]
        for fold, forms in frame.groupby("fold"):
            prefix = f"h{round(h * 100):02d}__f{fold}__"
            assert forms.n_query.eq(train[prefix + "query"].sum()).all()
            assert forms.n_fit.eq(train[prefix + "fit"].sum()).all()
        assert len(frame) == len(cfg["candidates"]) * len(cfg["seeds"]) * 5
        assert not frame.duplicated(["seed", "fold", "candidate"]).any()
        chosen = selection(frame.to_dict("records"), cfg["candidates"])
        for seed in cfg["seeds"]:
            row = saved.loc[(*key, "MLP", seed)]
            if chosen is None:
                assert row.status == "failed"
                continue
            candidate, err, epoch = chosen
            assert (row.candidate, row.refit_epochs) == (candidate, epoch)
            same(row.cv_mse, err)
    return saved.reset_index(), len(mlp)


def predict_baseline(state, model, time, current):
    if model == "M0":
        return np.full(len(time), state["training_target_mean"].item())
    if model == "M1":
        x = current[:, None]
    else:
        k = int(state["spline_degree"])
        t = state["spline_t"]
        spline = BSpline(t, state["spline_c"], k)
        clip = np.clip(time, t[k], t[-k - 1])
        x = (spline(clip) + spline.derivative()(clip) * (time - clip)[:, None])[:, :-1]
        if model == "M4":
            x = np.column_stack([x, current])
    return ((x - state["scaler_mean"]) / state["scaler_scale"]) @ state["coefficient"] + state[
        "intercept"
    ]


def replay(paths, h, val, protocol, registry, pred, metrics):
    cfg = protocol["mlp"][str(h)]
    reviewed = metrics.reset_index()
    completed = reviewed[
        reviewed.horizon.eq(h)
        & reviewed.status.eq("completed")
        & reviewed.estimator.ne("Phase 3 archive")
    ]
    table = registry.merge(completed[RUN], on=RUN, validate="one_to_one")
    assert table.status.eq("completed").all()
    assert len(val["ids"]) == COUNTS[h][1]
    pred = pred[pred.horizon.eq(h)]
    by = pred.groupby(RUN)
    assert len(by) == len(table)
    total_error = 0.0
    for row in table.itertuples():
        name, gene, seed, task, est = row.model, row.gene_id, row.seed, row.task, row.estimator
        j = GENES.index(gene)
        y = val[task][:, j]
        current = val["current"][:, j]
        key = (h, task, name, gene, est, seed)
        observed = by.get_group(key)
        np.testing.assert_array_equal(observed.cell_id, val["ids"])
        np.testing.assert_array_equal(observed.observed_inferred_target, y)
        np.testing.assert_array_equal(observed.current_expression, current)
        with np.load(
            paths["checkpoints"] / model_file(h, task, name, gene, seed), allow_pickle=False
        ) as state:
            if est == "RNA control":
                values = predict_baseline(state, name, val["pseudotime"], current)
            else:
                x = val[f"{name}__{gene}"]
                if name == "D-R0-no-current":
                    assert x.shape[1] == 30
                else:
                    np.testing.assert_array_equal(x[:, 30], current)
                if est == "Ridge":
                    values = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state[
                        "intercept"
                    ]
                else:
                    found = next(c for c in cfg["candidates"] if c["id"] == row.candidate)
                    values = predict_checkpoint(state, x, found, cfg["training"])
        saved = observed.prediction.to_numpy()
        same(saved, values, 1e-7)
        total_error = max(total_error, float(np.max(np.abs(saved - values))))
        metric = metrics.loc[key]
        assert metric.n_validation == len(y)
        same(metric.r2, r2_score(y, saved, force_finite=False))
        same(metric.mse, mean_squared_error(y, saved))
    return len(pred), total_error


def validate_controls(h, val, protocol, root, paths):
    """Recreate optional inputs independently from the recorded, held-out Phase 7 design."""
    old = root / "data/interim/mouse_skin/phase7" / protocol["config"]["paths"]["phase7_run"]
    p = paths["data"] / "validation_permutations.parquet"
    states = (
        pd.read_parquet(p)
        .drop_duplicates("cell_id")
        .set_index("cell_id")
        .loc[val["ids"], "rna_state"]
    )
    with np.load(old / "validation_designs.npz", allow_pickle=False) as base:
        row = pd.Index(base["ids"]).get_indexer(val["ids"])
        assert (row >= 0).all()
        np.testing.assert_array_equal(base["y"][row], val["current"])
        for gene in GENES:
            pcs = base[f"RNA__{gene}"][row]
            for model, (source, kind, seed) in protocol["registries"][str(h)].items():
                x = val[f"{model}__{gene}"]
                same(x[:, :30], pcs, 2e-6)
                if model == "D-R0-no-current":
                    continue
                extra = base[f"{source}__{gene}"][row, 30:]
                if kind:
                    perm = derangement(states.to_numpy(), np.arange(len(states)), seed + 2 * 104729)
                    np.testing.assert_array_equal(states.to_numpy(), states.to_numpy()[perm])
                    extra = (
                        np.column_stack([extra[:, :1], extra[perm, 1:]])
                        if kind == "distal_permuted"
                        else extra[perm]
                    )
                same(x[:, 31:], extra, 2e-6)


def verify_summaries(paths, metrics):
    table = metrics.reset_index()
    index = ["horizon", "task", "model", "estimator"]
    scores = pd.read_csv(paths["tables"] / "aggregate_comparison.csv").set_index(index)
    for key, block in table.groupby(index):
        r2 = block.pivot(index="seed", columns="gene_id", values="r2").dropna()
        if not len(r2):
            continue
        mse = block.pivot(index="seed", columns="gene_id", values="mse").loc[r2.index]
        summary = scores.loc[key]
        mean = r2.mean(axis=1)
        assert summary.runs == len(r2)
        same(
            [summary.mean_r2, summary.seed_sd_r2, summary.median_r2, summary.mean_mse],
            [mean.mean(), mean.std(ddof=1), r2.median(axis=1).mean(), mse.mean().mean()],
        )
    algebra = pd.read_csv(paths["tables"] / "algebraic_prediction_control.csv")
    algebra["task"] = TASKS[0]
    actual = metrics.mse.reindex(algebra.set_index(RUN).index).to_numpy()
    same(actual, algebra.mse_change_from_future, atol=1e-12)
    assert algebra.max_abs_residual_identity_error.max() <= 1e-12


def refit(paths, train, protocol, registry):
    h, task, model, gene, seed = 0.1, TASKS[0], "D-R0", GENES[0], 17
    param = registry.set_index(RUN).loc[h, task, model, gene, "MLP", seed]
    if param.status != "completed":
        return None
    fit = train["h10__mask"]
    scope = RNAEngine.key(np.arange(len(fit)))
    with np.load(
        paths["preprocessing"] / f"rna_context_{scope}.npz", allow_pickle=False
    ) as context:
        np.testing.assert_array_equal(context["fit_ids"], train["ids"])
        x = np.column_stack([context["scores"][fit], train["current"][fit, 0]])
    y = train[f"h10__{task}"][fit, 0]
    cfg = protocol["mlp"]["0.1"]
    candidate = next(c for c in cfg["candidates"] if c["id"] == param.candidate)
    info, _, result = fit_mlp(
        fold_data(x, y), candidate, seed, cfg["training"], epochs=int(param.refit_epochs)
    )
    assert info["status"] == "completed"
    with np.load(
        paths["checkpoints"] / model_file(h, task, model, gene, seed), allow_pickle=False
    ) as state:
        for k, v in result.items():
            same(state[k], v, 1e-7)
        return max(float(np.max(np.abs(state[k] - v))) for k, v in result.items())


def main(root, paths):
    protocol = read_json(paths["results"] / "experiment_config.json")
    manifest = read_json(paths["results"] / "experiment_manifest.json")
    freeze = read_json(paths["data"] / "training_choices_freeze.json")
    for state in [
        protocol["code"],
        freeze["evaluating_code"],
        freeze["trained_artifacts"],
        manifest["artifacts"],
        manifest["phase2b_artifacts"],
        manifest["phase4_artifacts"],
        manifest["phase7_artifacts"],
        manifest["results"]["phase3_artifacts"],
    ]:
        assert artifacts_valid(root, state)
    assert manifest["historical_outputs_preserved"] and manifest["test_measurement_reads"] == 0
    assert manifest["exploratory"] and not manifest["validation_model_selection"]
    log = manifest["count_access_log"]
    assert log[:-1] == freeze["count_access_log"]
    assert log[-1]["partitions"] == {"validation": 660} and log[-1]["training_frozen"]
    guard = DownstreamGuard(root)
    init_worker()
    try:
        archive = TargetArchive(root, guard)
        phase4 = Phase4Archive(root)
        train = np.load(paths["data"] / "training_targets.npz", allow_pickle=False)
        with train, threadpool_limits(limits=4):
            scopes_checked = scopes(paths, archive, train, protocol["config"])
            native_registry, n_cv = choices(paths, protocol, phase4.config, train)
            repeated = refit(paths, train, protocol, native_registry)
        guard.frozen = True
        reader = PairedMeasurements(root)
        reader.frozen = True
        ids, _, _, current, sha = measurements(reader, phase4, "validation")
        assert sha == manifest["validation_measurement_sha256"]
        official = archive.targets("validation")
        with threadpool_limits(limits=4):
            projection_error = verify_projection(archive, official, reader, ids, current)
        same(projection_error, manifest["validation_projection_max_error"])
        reference = archive.reference(-1)
        predictions = pd.read_parquet(paths["data"] / "validation_predictions.parquet")
        assert predictions.partition.eq("validation").all()
        metrics = pd.read_csv(paths["tables"] / "per_gene_seed_metrics.csv").set_index(RUN)
        verify_summaries(paths, metrics)
        n, worst = 0, 0.0
        for h in COUNTS:
            with np.load(
                paths["data"] / f"validation_h{round(100 * h):02d}.npz", allow_pickle=False
            ) as val:
                position = ids.get_indexer(val["ids"])
                assert (position >= 0).all()
                np.testing.assert_array_equal(current[position], val["current"])
                cells = (
                    official[official.horizon.eq(h)]
                    .drop_duplicates("cell_id")
                    .set_index("cell_id")
                    .loc[ids]
                )
                supported, future, _, _ = reference.predict(cells.pseudotime, cells.branch, delta=h)
                keep = (supported.supported & cells.eligible.reset_index(drop=True)).to_numpy()
                np.testing.assert_array_equal(keep, cells.supported)
                np.testing.assert_array_equal(ids[keep], val["ids"])
                same(future[keep], val[TASKS[0]], 1e-12)
                same(val[TASKS[0]] - val["current"], val[TASKS[1]], 1e-12)
                validate_controls(h, val, protocol, root, paths)
                j, error = replay(paths, h, val, protocol, native_registry, predictions, metrics)
                n += j
                worst = max(worst, error)
        assert not guard.blocked
    finally:
        guard.close()
    result = {
        "status": "passed",
        "nested_reference_fold_horizons_verified": scopes_checked,
        "mlp_cv_fits_checked": n_cv,
        "predictions_replayed": n,
        "max_prediction_replay_absolute_error": worst,
        "real_refit_max_weight_error": repeated,
        "target_reconstruction_max_error": manifest["target_reconstruction_max_error"],
        "test_measurement_reads": 0,
        "torch": version("torch"),
    }
    write_json(paths["results"] / "validation_checks.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-name", default="inferred_downstream")
    args = parser.parse_args()
    main(args.root.resolve(), locations(args.root.resolve(), args.run_name))
