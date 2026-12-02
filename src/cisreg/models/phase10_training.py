"""Cross-validate ridge, standard MLPs and structured models across training donors."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cisreg.data.phase10_inputs import sha
from cisreg.features.phase4_rna import RidgeFit, best_alphas, ridge_grid
from cisreg.features.phase10_human import STRUCTURED, design_names
from cisreg.models.phase6_mlp import fit_mlp, fold_data, init_worker, selection
from cisreg.models.phase8_structured import fit_model
from cisreg.phase1 import write_json

TRAINING = None
SINGLE_THREAD = None


def checked_manifest(work, filename):
    manifest = json.loads((work / filename).read_text())
    for name, digest in manifest.items():
        if sha(work / name) != digest:
            raise ValueError(f"Training artifact differs from frozen manifest: {name}")
    return manifest


def worker_init(path):
    global TRAINING, SINGLE_THREAD
    init_worker()
    SINGLE_THREAD = threadpool_limits(limits=1)
    TRAINING = joblib.load(path, mmap_mode="r")


def fold_scores(y, sse):
    mse = sse / len(y)
    variance = np.var(y)
    return {
        "n_query": len(y),
        "sse": float(sse),
        "mse": float(mse),
        "r2": float(1 - mse / variance) if variance > 1e-6 else None,
    }


def ridge_job(model, gene, blocks, final, j, config):
    alphas = config["alpha_grid"]
    rows = []
    for fold, block in blocks.items():
        y = block["query_y"][:, j]
        source, query = block["fit"][gene][model], block["query"][gene][model]
        fitted = ridge_grid(source, block["fit_y"][:, j], query, alphas)[:, 0, :]
        for alpha, sse in zip(alphas, np.sum((fitted - y[:, None]) ** 2, axis=0), strict=True):
            rows.append(
                {"fold": fold, "candidate": alpha, "seed": -1, "n_fit": len(source)}
                | fold_scores(y, sse)
            )
    mean = pd.DataFrame(rows).groupby("candidate").mse.mean().reindex(alphas)
    alpha = float(best_alphas(mean.to_numpy(), 1, config)[0])
    model = RidgeFit(alpha).fit(final["fit"][gene][model], final["fit_y"][:, j])
    state = {
        "mean": model.scaler_.mean_,
        "scale": model.scaler_.scale_,
        "coef": model.model_.coef_,
        "intercept": model.model_.intercept_,
    }
    return rows, [], {"candidate": alpha, "cv_mse": float(mean.loc[alpha])}, {-1: state}


def neural_job(model, gene, blocks, final, j, config, structured):
    def fit(data, block, candidate, seed, epochs=None):
        if structured:
            p = block["promoter"][gene] if model == "S4" else 0
            return fit_model(
                data,
                (p, data[0].shape[1] - 30 - p),
                model == "S4",
                candidate,
                seed,
                config,
                epochs=epochs,
            )
        return fit_mlp(data, candidate, seed, config["training"], epochs=epochs)

    def history_rows(points, fold, candidate, seed):
        for point in points:
            epoch, mse, *extra = point
            yield {
                "fold": fold,
                "candidate": candidate,
                "seed": seed,
                "epoch": epoch,
                "train_mse": mse,
                "train_objective": extra[0] if structured else mse,
                "query_mse": extra[-1],
            }

    cv, history, states = [], [], {}
    for fold, block in blocks.items():
        y = block["query_y"][:, j]
        data = fold_data(
            block["fit"][gene][model], block["fit_y"][:, j], block["query"][gene][model], y
        )
        for candidate, seed in product(config["candidates"], config["seeds"]):
            result, points, _ = fit(data, block, candidate, seed)
            if result["status"] != "completed":
                raise RuntimeError(f"Incomplete neural CV: {model} {gene} {fold} {result}")
            cv.append(
                {
                    "fold": fold,
                    "candidate": candidate["id"],
                    "seed": seed,
                    "n_fit": len(data[1]),
                    "best_epoch": result["best_epoch"],
                    "epochs_run": result["epochs_run"],
                    "reason": result["reason"],
                    "status": result["status"],
                }
                | fold_scores(y, result["query_sse"])
            )
            history.extend(history_rows(points, fold, candidate["id"], seed))
    # Adapt the established selector's sum/count interface to equal donor x seed weight.
    cv_equal = [row | {"n_query": 1, "query_sse": row["mse"]} for row in cv]
    candidate_id, cv_mse, epochs = selection(cv_equal, config["candidates"])
    candidate = next(c for c in config["candidates"] if c["id"] == candidate_id)
    data = fold_data(final["fit"][gene][model], final["fit_y"][:, j])
    for seed in config["seeds"]:
        result, points, state = fit(data, final, candidate, seed, epochs)
        if result["status"] != "completed":
            raise RuntimeError(f"Incomplete neural refit: {model} {gene} {seed}")
        states[seed] = state
        history.extend(history_rows(points, "final", candidate_id, seed))
    return cv, history, {"candidate": candidate_id, "cv_mse": cv_mse, "epochs": epochs}, states


def train_one(job):
    algorithm, model, gene, work = job
    job_dir = Path(work) / "model_jobs" / f"{algorithm}-{model}-{gene}"
    job_dir.mkdir(parents=True, exist_ok=True)
    j = TRAINING["targets"].index(gene)
    config = TRAINING["config"][algorithm]
    blocks = TRAINING["blocks"].copy()
    final = blocks.pop("final")
    if algorithm == "ridge":
        output = ridge_job(model, gene, blocks, final, j, config)
    else:
        output = neural_job(model, gene, blocks, final, j, config, algorithm == "structured")
    cv, history, selected, states = output
    common = {"algorithm": algorithm, "model": model, "gene": gene}
    checkpoint_rows = []
    for seed, state in states.items():
        path = job_dir / f"seed{seed}.npz"
        np.savez_compressed(path, **state)
        checkpoint_rows.append(
            common
            | selected
            | {
                "seed": seed,
                "n_features": final["fit"][gene][model].shape[1],
                "promoter_width": final["promoter"][gene] if model == "S4" else 0,
                "n_fit": len(final["fit_y"]),
                "sha256": sha(path),
                "checkpoint": str(path.relative_to(work)),
            }
        )
    pd.DataFrame([common | row for row in cv]).to_csv(job_dir / "cv.csv", index=False)
    if history:
        pd.DataFrame([common | row for row in history]).to_csv(
            job_dir / "history.csv.gz", index=False
        )
    return job_dir, checkpoint_rows


def train(paths):
    work = paths["work"]
    if (work / "training_complete.json").exists():
        checked_manifest(work, "training_complete.json")
        print("Frozen Phase 10 training already complete", flush=True)
        return
    feature_artifacts = checked_manifest(work, "features_complete.json")
    config = json.loads((work / "protocol.json").read_text())["config"]["human"]
    targets = json.loads((work / "panel.json").read_text())["targets"]
    models = [name for name in design_names(config) if name not in STRUCTURED]
    jobs = [
        (a, m, g, work)
        for a, families in (("structured", ("S4", "S0")), ("mlp", models), ("ridge", models))
        for m, g in product(families, targets)
    ]
    print(f"Starting {len(jobs)} independent model/gene CV and refit jobs", flush=True)
    directories, selected = [], []
    with ProcessPoolExecutor(
        max_workers=config["workers"],
        initializer=worker_init,
        initargs=(work / "training_designs.joblib",),
    ) as pool:
        for i, future in enumerate(as_completed([pool.submit(train_one, j) for j in jobs]), 1):
            folder, result = future.result()
            directories.append(folder)
            selected.extend(result)
            if i % 10 == 0 or i == len(jobs):
                print(f"Completed {i}/{len(jobs)} Phase 10 jobs", flush=True)
    cv = pd.concat([pd.read_csv(d / "cv.csv") for d in sorted(directories)], ignore_index=True)
    cv.to_csv(paths["tables"] / "training_donor_cv.csv.gz", index=False)
    registry = pd.DataFrame(selected).sort_values(["algorithm", "model", "gene", "seed"])
    registry.to_csv(work / "model_registry.csv", index=False)
    selection_columns = [col for col in registry if col not in {"checkpoint", "sha256"}]
    registry[selection_columns].to_csv(paths["tables"] / "training_selections.csv", index=False)
    freeze = {
        key: feature_artifacts[key]
        for key in (
            "split.json",
            "panel.json",
            "protocol.json",
            "feature_provenance.json",
            "links.json",
            "transforms.joblib",
        )
    }
    write_json(
        work / "training_complete.json",
        freeze
        | {
            "model_registry.csv": sha(work / "model_registry.csv"),
        },
    )
