"""Inferred-outcome comparisons, construction controls and sensitivity figures."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from cisreg.analysis.phase6_outputs import save_figure
from cisreg.data.phase6_inputs import GENES
from cisreg.data.phase9_features import CORE
from cisreg.data.phase9_targets import TASKS, read_json
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.models.phase6_mlp import predict_checkpoint
from cisreg.models.phase9_learning import KEYS, make_batch, model_file
from cisreg.phase1 import artifacts_valid

NAMES = [
    "RNA only",
    "+ Global ATAC",
    "+ Promoter",
    "+ Original P/D",
    "+ Revised P/D",
    "+ Aggregated P/D",
]


def evaluate(ids, val, features, choices, mlps, baselines, config, paths):
    metrics, predictions, bins = [], [], []
    predictions_by_model = {}
    for row in choices.to_dict("records"):
        h, task, model, gene = (row[k] for k in KEYS)
        family, seed = row["estimator"], row["seed"]
        label = val[h]
        mask = label["mask"]
        j = GENES.index(gene)
        y = label[task][mask, j]
        if row["status"] != "completed":
            metrics.append(row | {"r2": np.nan, "mse": np.nan, "n_validation": len(y)})
            continue
        if family == "RNA control":
            value = baselines[h, task, model, gene].predict(
                make_batch(ids, label, mask, j, "validation")
            )
        else:
            x = features[h, model, gene]
            path = paths["checkpoints"] / model_file(h, task, model, gene, seed)
            with np.load(path, allow_pickle=False) as state:
                if family == "Ridge":
                    value = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state[
                        "intercept"
                    ]
                else:
                    cfg = mlps[h]
                    candidate = next(c for c in cfg["candidates"] if c["id"] == row["candidate"])
                    value = predict_checkpoint(state, x, candidate, cfg["training"])
        if not np.isfinite(value).all():
            metrics.append(
                row
                | {
                    "status": "failed",
                    "reason": "nonfinite_prediction",
                    "r2": np.nan,
                    "mse": np.nan,
                    "n_validation": len(y),
                }
            )
            continue
        metrics.append(row | regression_metrics(y, value))
        key = {k: row[k] for k in [*KEYS, "seed", "estimator"]}
        time = label["time"][mask]
        bucket = np.digitize(time, config["pseudotime_bins"]) - 1
        for i in range(len(config["pseudotime_bins"]) - 1):
            sub = bucket == i
            y_sub = y[sub]
            if sub.sum() >= 30:
                mse = float(np.mean((y_sub - value[sub]) ** 2))
                denom = np.var(y_sub)
                r2 = 1 - mse / denom if denom > 0 else np.nan
            else:
                mse = r2 = np.nan
            bins.append(
                key | {"pseudotime_bin": i, "n_validation": int(sub.sum()), "r2": r2, "mse": mse}
            )
        predictions.append(
            pd.DataFrame(
                key
                | {
                    "cell_id": ids[mask],
                    "partition": "validation",
                    "pseudotime": time,
                    "current_expression": label["current_expression"][mask, j],
                    "observed_inferred_target": y,
                    "prediction": value,
                }
            )
        )
        predictions_by_model[h, task, family, model, gene, seed] = value
    pd.concat(predictions, ignore_index=True).to_parquet(
        paths["data"] / "validation_predictions.parquet", index=False, compression="zstd"
    )
    positions = pd.DataFrame(bins)
    positions.to_csv(paths["tables"] / "pseudotime_bin_metrics.csv", index=False)
    position_keys = ["horizon", "task", "estimator", "model", "pseudotime_bin", "seed"]
    binned = (
        positions.groupby(position_keys)
        .agg(
            n_genes=("r2", "count"),
            n_cells=("n_validation", "min"),
            mean_r2=("r2", "mean"),
            mean_mse=("mse", "mean"),
        )
        .reset_index()
    )
    paired = [k for k in position_keys if k != "model"]
    rna = binned[binned.model.eq("D-R0")].set_index(paired).mean_r2
    binned = binned.join(rna.rename("rna_mean_r2"), on=paired, validate="many_to_one")
    binned["delta_vs_rna"] = binned.mean_r2 - binned.rna_mean_r2
    binned.to_csv(paths["tables"] / "pseudotime_bin_comparison.csv", index=False)
    return pd.DataFrame(metrics), predictions_by_model


def historical(root, ids, labels, paths):
    old = root / "data/interim/mouse_skin/phase3"
    pred_path = old / "predictions/validation_predictions.parquet"
    metric_path = root / "results/phase3/tables/per_gene_metrics.csv"
    completion = read_json(old / "completion.json")
    keys = [str(p.relative_to(root)) for p in [pred_path, metric_path]]
    sources = {k: completion["artifacts"][k] for k in keys}
    if not artifacts_valid(root, sources):
        raise ValueError("Archived Phase 3 validation records changed")
    old_models = ["M0", "M1", "M2", "M3-spline", "M4"]
    predicted = pd.read_parquet(
        pred_path, filters=[("experiment", "=", "primary"), ("model", "in", old_models)]
    )
    table = pd.read_csv(metric_path)
    metrics = table[table.experiment.eq("primary") & table.model.isin(old_models)].set_index(
        ["task", "model", "gene_id"], verify_integrity=True
    )
    supported = labels["mask"]
    by = predicted.groupby(["task", "model", "gene_id"])
    if set(by.groups) != set(metrics.index):
        raise ValueError("Phase 3 historical prediction registry differs")
    for (task, model, gene), rows in by:
        indexed = rows.set_index("cell_id", verify_integrity=True)
        if set(indexed.index) != set(ids[supported]):
            raise ValueError("Phase 3 supported cohort differs")
        q = indexed.loc[ids[supported]]
        j = GENES.index(gene)
        observed = labels[task][supported, j]
        np.testing.assert_array_equal(q.observed_inferred_target, observed)
        m = regression_metrics(observed, q.prediction.to_numpy())
        expected = metrics.loc[task, model, gene]
        np.testing.assert_allclose([m["r2"], m["mse"]], [expected.r2, expected.mse], atol=1e-12)
    m = metrics.reset_index()[["model", "task", "gene_id", "r2", "mse", "n_validation"]]
    m = m.assign(horizon=0.10, seed=-1, estimator="Phase 3 archive", status="completed")
    m.to_csv(paths["tables"] / "phase3_archived_metrics.csv", index=False)
    return m, sources


def identity_linked(val, predictions, paths):
    rows = []
    for (h, task, family, model, gene, seed), predicted in predictions.items():
        if task != TASKS[0]:
            continue
        b = val[h]
        j = GENES.index(gene)
        mask = b["mask"]
        y = b[TASKS[1]][mask, j]
        derived = predicted - b["current_expression"][mask, j]
        errors = np.abs((derived - y) - (predicted - b[TASKS[0]][mask, j]))
        np.testing.assert_allclose(errors, 0, atol=1e-12, rtol=0)
        lookup = (h, TASKS[1], family, model, gene, seed)
        direct = predictions.get(lookup)
        a = regression_metrics(y, derived)
        rows.append(
            {
                "horizon": h,
                "estimator": family,
                "model": model,
                "gene_id": gene,
                "seed": seed,
                "r2_change_from_future": a["r2"],
                "mse_change_from_future": a["mse"],
                "r2_direct_change": None if direct is None else regression_metrics(y, direct)["r2"],
                "mse_direct_change": None if direct is None else np.mean((y - direct) ** 2),
                "max_abs_residual_identity_error": errors.max(),
            }
        )
    pd.DataFrame(rows).to_csv(paths["tables"] / "algebraic_prediction_control.csv", index=False)


def aggregate(metrics, paths):
    lookup = metrics.set_index(
        ["horizon", "task", "model", "gene_id", "estimator", "seed"], verify_integrity=True
    ).r2
    base, ridge = [], []
    for row in metrics.itertuples():
        h, task, model, gene, est, seed = (
            row.horizon,
            row.task,
            row.model,
            row.gene_id,
            row.estimator,
            row.seed,
        )
        a = lookup.get((h, task, "D-R0", gene, est, seed), np.nan)
        b = lookup.get((h, task, model, gene, "Ridge", -1), np.nan)
        base.append(row.r2 - a)
        ridge.append(row.r2 - b if est == "MLP" else np.nan)
    metrics["delta_vs_rna"] = base
    metrics["delta_vs_ridge"] = ridge
    metrics.to_csv(paths["tables"] / "per_gene_seed_metrics.csv", index=False)
    grouping = ["horizon", "task", "model", "estimator"]
    seeds = (
        metrics.groupby([*grouping, "seed"])
        .agg(
            n_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            delta_vs_rna=("delta_vs_rna", "mean"),
            delta_vs_ridge=("delta_vs_ridge", "mean"),
        )
        .reset_index()
    )
    seeds.to_csv(paths["tables"] / "per_seed_comparison.csv", index=False)
    complete = seeds[seeds.n_genes.eq(len(GENES))]
    score = (
        complete.groupby(grouping)
        .agg(
            runs=("seed", "size"),
            mean_r2=("mean_r2", "mean"),
            seed_sd_r2=("mean_r2", "std"),
            median_r2=("median_r2", "mean"),
            mean_mse=("mean_mse", "mean"),
            delta_vs_rna=("delta_vs_rna", "mean"),
            sd_delta_vs_rna=("delta_vs_rna", "std"),
            delta_vs_ridge=("delta_vs_ridge", "mean"),
        )
        .reset_index()
    )
    score.to_csv(paths["tables"] / "aggregate_comparison.csv", index=False)
    primary = [*CORE, "D-R0-no-current"]
    controls = complete[
        ~complete.model.isin(primary) & complete.estimator.isin(["Ridge", "MLP"])
    ].copy()
    controls["control"] = controls.model.str.replace(r"-\d+$", "", regex=True)
    controls.to_csv(paths["tables"] / "control_runs.csv", index=False)
    controls.groupby(["horizon", "task", "estimator", "control"]).agg(
        runs=("seed", "size"),
        mean_r2=("mean_r2", "mean"),
        min_r2=("mean_r2", "min"),
        max_r2=("mean_r2", "max"),
        delta_vs_rna=("delta_vs_rna", "mean"),
    ).reset_index().to_csv(paths["tables"] / "control_comparison.csv", index=False)
    score[score.estimator.isin(["RNA control", "Phase 3 archive"]) | score.model.eq("D-R0")].to_csv(
        paths["tables"] / "rna_baselines_and_circularity.csv", index=False
    )
    return score


def figures(score, metrics, config, paths):
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    colors = ["#343E4D", "#087A83", "#C16B43", "#8C6AA7", "#758446", "#BF922B"]
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.8), layout="constrained")
    terms = ["Inferred downstream expression", "Inferred expression change"]
    for r, (task, term) in enumerate(zip(TASKS, terms, strict=True)):
        for ax, est in zip(axes[r], ["Ridge", "MLP"], strict=True):
            frame = score[score.task.eq(task) & score.estimator.eq(est)]
            for (model, color), label in zip(zip(CORE, colors, strict=True), NAMES, strict=True):
                table = frame[frame.model.eq(model)].sort_values("horizon")
                ax.plot(table.horizon, table.mean_r2, "o-", ms=3, lw=1.2, color=color, label=label)
            ax.set_title(f"{term} · {est}")
            ax.set(ylabel="Mean gene-wise R²", xticks=config["horizons"])
    axes[0, 1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=8, frameon=False)
    fig.supxlabel("Pseudotime offset")
    save_figure(fig, paths["figures"] / "01_horizon_comparison")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.6), layout="constrained")
    for i, (task, term) in enumerate(zip(TASKS, terms, strict=True)):
        table = metrics[metrics.horizon.eq(config["primary"]) & metrics.task.eq(task)]
        matrices = [
            table[table.estimator.eq(est) & table.model.isin(list(CORE)[1:])]
            .groupby(["model", "gene_id"])
            .delta_vs_rna.mean()
            .unstack()
            .loc[list(CORE)[1:], list(GENES)]
            .to_numpy()
            for est in ["Ridge", "MLP"]
        ]
        bound = max(0.001, float(np.nanmax(np.abs(np.stack(matrices)))))
        for ax, x, est in zip(axes[i], matrices, ["Ridge", "MLP"], strict=True):
            heat = ax.imshow(x, cmap="RdBu", vmin=-bound, vmax=bound, aspect="auto")
            ax.set_title(f"{term} · {est}")
            ax.set_yticks(np.arange(len(NAMES) - 1), NAMES[1:])
            ax.set_xticks(np.arange(len(GENES)), GENES, rotation=55, ha="right")
        fig.colorbar(heat, ax=axes[i].tolist(), label="ΔR² vs. matched RNA only")
    save_figure(fig, paths["figures"] / "02_gene_wise_atac_delta")

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4), layout="constrained")
    for ax, task, label in zip(axes, TASKS, terms, strict=True):
        table = score[score.horizon.eq(config["primary"]) & score.task.eq(task)]
        old = table[table.estimator.eq("Phase 3 archive")].set_index("model")
        new = table[table.estimator.eq("Ridge")].set_index("model")
        names = ["M0", "M1", "M2", "M3 spline", "M4", "D-R0", "D-R1"]
        scores = list(old.loc[["M0", "M1", "M2", "M3-spline", "M4"], "mean_r2"])
        scores += list(new.loc[["D-R0", "D-R1"], "mean_r2"])
        ax.barh(names, scores, color=["#82909C"] * 5 + ["#087A83"] * 2)
        ax.axvline(0, color="#2B3335", lw=0.7)
        ax.set_title(label)
        ax.set_xlabel("Mean validation R²")
        ax.invert_yaxis()
    save_figure(fig, paths["figures"] / "03_circularity_controls")


def run_outputs(root, config, ids, val, features, choices, mlps, baselines, paths):
    learned, predicted = evaluate(ids, val, features, choices, mlps, baselines, config, paths)
    old, sources = historical(root, ids, val[config["primary"]], paths)
    identity_linked(val, predicted, paths)
    all_scores = pd.concat([learned, old], ignore_index=True)
    summary = aggregate(all_scores, paths)
    for h, label in val.items():
        m = label["mask"]
        np.savez_compressed(
            paths["data"] / f"validation_h{round(100 * h):02d}.npz",
            ids=ids[m].to_numpy(dtype=str),
            current=label["current_expression"][m],
            pseudotime=label["time"][m],
            genes=np.asarray(GENES),
            **{task: label[task][m] for task in TASKS},
            **{f"{name}__{gene}": x for (offset, name, gene), x in features.items() if h == offset},
        )
    figures(summary, all_scores, config, paths)
    return {
        "requested_models": len(choices),
        "completed_models": int(learned.status.eq("completed").sum()),
        "phase3_scores_verified": len(old),
        "phase3_artifacts": sources,
        "supported_validation": {h: int(label["mask"].sum()) for h, label in val.items()},
    }
