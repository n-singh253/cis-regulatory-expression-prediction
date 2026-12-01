"""Fold-specific labels with the established ridge and MLP solvers."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from cisreg.data.phase6_inputs import GENES
from cisreg.data.phase9_targets import TASKS
from cisreg.features.phase4_rna import RidgeFit, best_alphas, ridge_grid
from cisreg.models.phase3_baselines import BaselineRegressor, FeatureBatch
from cisreg.models.phase6_mlp import init_worker, train_gene_model

BASELINES = {"M0": "M0", "M1": "M1", "M3": "M3-spline", "M4": "M4"}
KEYS = ["horizon", "task", "model", "gene_id"]


def model_file(h, task, name, gene, seed):
    return f"h{round(100 * h):02d}__{task}__{name}__{gene}__{seed}.npz"


def fit_ridge(blocks, scoped, final_y, cfg):
    errors, rows = [], []
    alphas = cfg["alpha_grid"]
    for fold, ((x, q), (y, target)) in enumerate(zip(blocks[:-1], scoped, strict=True)):
        prediction = ridge_grid(x, y, q, alphas)[:, 0, :]
        error = np.sum((prediction - target[:, None]) ** 2, axis=0)
        errors.append(error)
        rows.extend(
            {"fold": fold, "alpha": a, "query_sse": s, "n_query": len(q)}
            for a, s in zip(alphas, error, strict=True)
        )
    n = sum(len(q) for _, q in blocks[:-1])
    sse = np.sum(errors, axis=0)
    alpha = float(best_alphas(sse, n, cfg)[0])
    fit = RidgeFit(alpha).fit(blocks[-1][0], final_y)
    state = {
        "mean": fit.scaler_.mean_,
        "scale": fit.scaler_.scale_,
        "coef": fit.model_.coef_,
        "intercept": fit.model_.intercept_,
    }
    return (
        state,
        rows,
        {"alpha": alpha, "cv_mse": sse[alphas.index(alpha)] / n, "n_features": len(state["coef"])},
    )


def make_batch(ids, values, mask, j, partition):
    return FeatureBatch(
        ids[mask],
        values["current_expression"][mask, j],
        values["time"][mask],
        np.empty((int(mask.sum()), 0)),
        partition,
    )


def fit_baseline(name, train, nested, ids, gene_idx, task, cfg):
    model = BASELINES[name]
    h_fit = train["mask"]
    final_y = train[task][h_fit, gene_idx]
    final = make_batch(ids, train, h_fit, gene_idx, "train")
    if model == "M0":
        return BaselineRegressor(model).fit(final, final_y), [], {"alpha": 0, "knots": 0}
    row = []
    knots = cfg["spline_knots"] if model in {"M3-spline", "M4"} else [0]
    for k in knots:
        for fold, scope in nested.items():
            fit, query = (
                make_batch(ids, train, scope[x], gene_idx, "train") for x in ("fit", "query")
            )
            params = BaselineRegressor(model, knots=k)
            x = params.design(fit, fit=True)
            q = params.design(query)
            y = scope[task][scope["fit"], gene_idx]
            target = train[task][scope["query"], gene_idx]
            p = ridge_grid(x, y, q, cfg["alpha_grid"])[:, 0, :]
            error = np.sum((target[:, None] - p) ** 2, axis=0)
            row.extend(
                {"fold": fold, "alpha": a, "knots": k, "query_sse": s, "n_query": len(target)}
                for a, s in zip(cfg["alpha_grid"], error, strict=True)
            )
    scores = pd.DataFrame(row).groupby(["knots", "alpha"]).sum(numeric_only=True)
    mse = scores.query_sse / scores.n_query
    threshold = mse.min() + cfg["tie_absolute"] + cfg["tie_relative"] * mse.min()
    k, a = min(mse[mse.le(threshold)].index, key=lambda key: (key[0], -key[1]))
    fit = BaselineRegressor(model, a, k).fit(final, final_y)
    return (
        fit,
        row,
        {
            "alpha": a,
            "knots": k,
            "cv_mse": mse.loc[k, a],
            "current_coefficient": fit.current_coefficient(),
        },
    )


def train_linear(train, nested, ids, designs, r_cfg, b_cfg, paths):
    registry, cv, baselines = [], [], {}
    for h, labels in train.items():
        for task in TASKS:
            for j, gene in enumerate(GENES):
                key = {"horizon": h, "task": task, "gene_id": gene, "seed": -1}
                scoped = [
                    (scope[task][scope["fit"], j], labels[task][scope["query"], j])
                    for scope in nested[h].values()
                ]
                final_y = labels[task][labels["mask"], j]
                for model in [name for (h0, name, g) in designs if h0 == h and g == gene]:
                    state, errors, chosen = fit_ridge(
                        designs[h, model, gene], scoped, final_y, r_cfg
                    )
                    np.savez_compressed(
                        paths["checkpoints"] / model_file(h, task, model, gene, -1), **state
                    )
                    info = key | {"model": model, "estimator": "Ridge"}
                    registry.append(info | chosen | {"status": "completed"})
                    cv.extend(info | r for r in errors)
                for model in BASELINES:
                    fitted, errors, chosen = fit_baseline(
                        model, labels, nested[h], ids, j, task, b_cfg
                    )
                    state = fitted.numeric_state()
                    np.savez_compressed(
                        paths["checkpoints"] / model_file(h, task, model, gene, -1), **state
                    )
                    baselines[h, task, model, gene] = fitted
                    info = key | {"model": model, "estimator": "RNA control"}
                    registry.append(info | chosen | {"status": "completed"})
                    cv.extend(info | r for r in errors)
    pd.DataFrame(cv).to_csv(paths["tables"] / "ridge_cv.csv", index=False)
    return pd.DataFrame(registry), baselines


def train_mlps(train, nested, designs, configs, workers, paths):
    tasks, jobs = [], []
    for (h, name, gene), blocks in designs.items():
        j = GENES.index(gene)
        labels = train[h]
        for task in TASKS:
            scoped = [
                (x, s[task][s["fit"], j], q, labels[task][s["query"], j])
                for (x, q), s in zip(blocks[:-1], nested[h].values(), strict=True)
            ]
            tasks.append((h, task, name, gene))
            jobs.append(
                (name, gene, scoped, blocks[-1][0], labels[task][labels["mask"], j], configs[h])
            )
    cv, choices, losses = [], [], []
    total = len(jobs)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker) as executor:
        for i, (key, result) in enumerate(
            zip(tasks, executor.map(train_gene_model, jobs), strict=True)
        ):
            h, task, name, gene = key
            folds, final, curves, states = result
            cv.extend({"horizon": h, "task": task} | x for x in folds)
            choices.extend({"horizon": h, "task": task, "estimator": "MLP"} | x for x in final)
            losses.extend((h, task, *row) for row in curves)
            for seed, state in states.items():
                np.savez_compressed(
                    paths["checkpoints"] / model_file(h, task, name, gene, seed), **state
                )
            if (i + 1) % 20 == 0 or i + 1 == total:
                import logging

                logging.info("Finished %d/%d downstream MLP per-gene jobs", i + 1, total)
    cv = pd.DataFrame(cv)
    choices = pd.DataFrame(choices)
    cv.to_csv(paths["tables"] / "mlp_cv.csv", index=False)
    choices.to_csv(paths["tables"] / "mlp_training_choices.csv", index=False)
    pd.DataFrame(
        losses,
        columns=[
            "horizon",
            "task",
            "model",
            "gene_id",
            "candidate",
            "seed",
            "fold",
            "epoch",
            "fit_mse",
            "query_mse",
        ],
    ).to_parquet(paths["data"] / "training_histories.parquet", compression="zstd", index=False)
    return choices
