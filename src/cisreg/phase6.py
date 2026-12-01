"""Train and evaluate the standard per-gene multimodal MLPs on measured RNA."""

import argparse
import logging
import pickle
import platform
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase6_outputs import comparisons, figures, historical_metrics
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import (
    MATCHED,
    Phase4Archive,
    ReadGuard,
    check_cohort,
    prepare_training,
    training_designs,
    validation_designs,
)
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.models.phase6_mlp import init_worker, predict_checkpoint, train_gene_model
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase4 import versions

LOG = logging.getLogger(__name__)


def locations(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Run name must contain only letters, digits, underscores, and hyphens")
    paths = {}
    for key, base in [("data", "data/interim/mouse_skin/phase6"), ("results", "results/phase6")]:
        path = root / base / name
        if path.resolve() != path:
            raise ValueError(f"Phase 6 output may not point to a different directory: {path}")
        paths[key] = path
    paths.update({name: paths["data"] / name for name in ["preprocessing", "checkpoints"]})
    paths.update({name: paths["results"] / name for name in ["figures", "tables"]})
    return paths


def validate_config(config):
    seeds = config["seeds"]
    if (
        len(seeds) < 3
        or len(set(seeds)) != len(seeds)
        or not all(type(seed) is int and 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError(
            "At least three distinct unsigned 32-bit initialization seeds are required"
        )
    candidates = config["candidates"]
    if not candidates or len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Specify a nonempty candidate list with unique IDs")
    for c in candidates:
        if (
            len(c["widths"]) != 2
            or not all(type(w) is int and w > 0 for w in c["widths"])
            or not 0 < c["dropout"] < 1
            or not c["learning_rate"] > 0
            or not c["weight_decay"] > 0
            or not np.isfinite([c["learning_rate"], c["weight_decay"]]).all()
        ):
            raise ValueError(f"Invalid two-hidden-layer candidate: {c}")
    training = config["training"]
    if training["activation"] not in {"relu", "gelu"}:
        raise ValueError("Use relu or gelu activation")
    for group, keys in [
        (training, ["batch_size", "max_epochs", "patience"]),
        (config["execution"], ["preprocessing_threads", "workers"]),
    ]:
        if not all(type(group[key]) is int and group[key] > 0 for key in keys):
            raise ValueError(f"Expected positive integer settings: {keys}")


def input_state(root):
    """Track historical artifacts without opening or hashing protected measurements."""
    state = {}
    for top in ["data", "results", "reports"]:
        for path in (root / top).rglob("*"):
            rel = path.relative_to(root)
            if "phase6" not in rel.parts and path.is_file():
                stat = path.stat()
                state[str(rel)] = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return state


def training_config(root, config_path, config):
    paths = [
        root / "configs/phase4.yaml",
        root / "requirements-phase6.txt",
        root / "requirements-lock.txt",
    ]
    paths += list((root / "src/cisreg").rglob("*phase6*.py"))
    code = artifacts(root, paths)
    if config_path.is_relative_to(root):
        code.update(artifacts(root, [config_path]))
    return {
        "config": config,
        "code": code,
        "versions": versions() | {"torch": torch.__version__},
        "platform": platform.platform(),
        "backend": "deterministic CPU, float32 model, float64 feature scaling/validation metrics",
        "task": "current measured log1p RNA expression with full-library size 10000",
        "features": MATCHED,
        "selection": "Pooled training-fold SSE divided by total query cells across folds and seeds",
        "tie_break": "candidate order in the configuration; earliest epoch within a fit",
        "refit": "Median best epoch over the selected candidate's folds and seeds, rounded half up",
    }


def train_models(rna, folds, designs, config, paths):
    jobs = []
    for (model, gene), scope_designs in designs.items():
        y = rna.y[:, rna.targets.index(gene)]
        fold_data = [
            (x, y[fit], query, y[holdout])
            for (fit, holdout), (x, query) in zip(folds, scope_designs[:-1], strict=True)
        ]
        jobs.append((model, gene, fold_data, scope_designs[-1][0], y, config))
    cv, choices, history = [], [], []
    with ProcessPoolExecutor(
        max_workers=config["execution"]["workers"], initializer=init_worker
    ) as pool:
        for job, trained in zip(jobs, pool.map(train_gene_model, jobs), strict=True):
            model, gene = job[:2]
            records, final, curves, states = trained
            for seed, state in states.items():
                np.savez_compressed(paths["checkpoints"] / f"{model}__{gene}__{seed}.npz", **state)
            cv.extend(records)
            choices.extend(final)
            history.extend(curves)
            LOG.info("Training finished for %s %s (%d final seeds)", model, gene, len(states))
    cv = pd.DataFrame(cv)
    final = pd.DataFrame(choices)
    histories = pd.DataFrame(
        history,
        columns=["model", "gene_id", "candidate", "seed", "fold", "epoch", "fit_mse", "query_mse"],
    )
    cv.to_csv(paths["tables"] / "training_cv_fits.csv", index=False)
    final.to_csv(paths["tables"] / "final_training_choices.csv", index=False)
    histories.to_parquet(
        paths["data"] / "training_history.parquet", index=False, compression="zstd"
    )
    return cv, final, histories


def evaluate(final, ids, genes, y, designs, config, paths):
    candidates = {candidate["id"]: candidate for candidate in config["candidates"]}
    prediction_table = []
    records = []
    for row in final.to_dict("records"):
        model, gene, seed = row["model"], row["gene_id"], row["seed"]
        record = row | {"n_validation": len(ids), "r2": np.nan, "mse": np.nan}
        if row["status"] == "completed":
            with np.load(
                paths["checkpoints"] / f"{model}__{gene}__{seed}.npz", allow_pickle=False
            ) as state:
                values = predict_checkpoint(
                    state, designs[model, gene], candidates[row["candidate"]], config["training"]
                )
            if not np.isfinite(values).all():
                records.append(record | {"status": "failed", "reason": "nonfinite_prediction"})
                continue
            actual = y[:, genes.index(gene)]
            record.update(regression_metrics(actual, values))
            prediction_table.append(
                pd.DataFrame(
                    {
                        "cell_id": ids,
                        "gene_id": gene,
                        "model": model,
                        "seed": seed,
                        "partition": "validation",
                        "measured_log_expression": actual,
                        "prediction": values,
                    }
                )
            )
        records.append(record)
    if prediction_table:
        pd.concat(prediction_table, ignore_index=True).to_parquet(
            paths["data"] / "validation_predictions.parquet", index=False, compression="zstd"
        )
    return pd.DataFrame(records)


def run(root, config_path, config, paths, reader, archive, guard):
    original = input_state(root)
    protocol = training_config(root, config_path, config)
    paths["data"].mkdir(parents=True, exist_ok=False)
    paths["results"].mkdir(parents=True, exist_ok=False)
    for name in ["preprocessing", "checkpoints", "figures", "tables"]:
        paths[name].mkdir()
    write_json(paths["results"] / "experiment_config.json", protocol)
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        rna, atac, cis, train_hashes = prepare_training(reader, archive, paths)
        folds, designs, provenance = training_designs(rna, atac, cis, archive, paths)
        rows = np.arange(len(rna.ids))
        with (paths["preprocessing"] / "final_transformers.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "rna": rna.context(rows)[0],
                    "rna_keep": rna.keep,
                    "genes": reader.genes,
                    "atac": atac.context(rows)[0],
                },
                handle,
                protocol=5,
            )

    LOG.info(
        "Starting %d candidate-fold-seed fits",
        len(designs) * len(config["seeds"]) * len(config["candidates"]) * len(folds),
    )
    cv, final, histories = train_models(rna, folds, designs, config, paths)
    files = [p for p in paths["data"].rglob("*") if p.is_file()] + [
        paths["results"] / "experiment_config.json",
        paths["tables"] / "training_cv_fits.csv",
        paths["tables"] / "final_training_choices.csv",
    ]
    freeze = {
        "status": "frozen_before_validation_measurements_and_reference_metrics",
        "training_input_sha256": train_hashes,
        "historical_training_artifacts": dict(archive.verified),
        "artifacts": artifacts(root, files),
        "training_access_log": list(reader.log),
        "frozen_at_utc": datetime.now(UTC).isoformat(),
    }
    write_json(paths["data"] / "training_choices_freeze.json", freeze)
    if not artifacts_valid(root, freeze["artifacts"]) or not artifacts_valid(
        root, protocol["code"]
    ):
        raise ValueError("Frozen training artifacts or code changed")
    LOG.info("Training frozen. Reading the 660 external validation rows for the first time.")
    reader.frozen = guard.training_frozen = True
    init_worker()
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        ids, y, val_designs, val_hashes = validation_designs(
            reader, archive, rna, atac, cis, provenance
        )
        historical, verification = historical_metrics(archive, ids, y, val_designs)
    np.savez_compressed(
        paths["data"] / "validation_designs.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(rna.targets),
        y=y,
        **{f"{model}__{gene}": design for (model, gene), design in val_designs.items()},
    )
    metrics = evaluate(final, ids, rna.targets, y, val_designs, config, paths)
    names = [
        "per_seed_gene_metrics",
        "per_gene_comparison",
        "per_seed_aggregate",
        "aggregate_comparison",
        "phase4_reference",
    ]
    outputs = comparisons(metrics, historical)
    for name, table in zip(names, outputs, strict=True):
        table.to_csv(paths["tables"] / f"{name}.csv", index=False)
    figures(paths["figures"], outputs[3], outputs[1], outputs[4], histories, cv, final)
    if input_state(root) != original:
        raise ValueError("A historical data, result or report artifact changed")
    outputs_paths = [
        p for name in ["data", "results"] for p in paths[name].rglob("*") if p.is_file()
    ]
    manifest = {
        "status": "actual_data_executed"
        if metrics.status.eq("completed").all()
        else "actual_data_executed_with_failed_fits",
        "n_training": len(rna.ids),
        "n_validation": len(ids),
        "genes": rna.targets,
        "phase4_fingerprint": archive.manifest["fingerprint"],
        "phase4_comparability": verification,
        "phase4_artifacts": archive.verified,
        "validation_input_sha256": val_hashes,
        "access_log": reader.log,
        "test_measurement_reads": 0,
        "future_target_reads": 0,
        "validation_model_selection": False,
        "blocked_payload_attempts": guard.blocked,
        "historical_outputs_preserved": True,
        "cv_fits_requested": len(cv),
        "cv_fits_completed": int(cv.status.eq("completed").sum()),
        "final_fits_requested": len(metrics),
        "final_fits_completed": int(metrics.status.eq("completed").sum()),
        "software": protocol,
        "artifacts": artifacts(root, outputs_paths),
    }
    write_json(paths["results"] / "experiment_manifest.json", manifest)
    LOG.info("Phase 6 results saved to %s", paths["results"].relative_to(root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase6.yaml"))
    parser.add_argument("--run-name", default="standard_mlp")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    config_path = (root / args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    validate_config(config)
    paths = locations(root, args.run_name)
    for name in ["data", "results"]:
        if paths[name].exists():
            raise FileExistsError(f"Choose an unused --run-name. Output exists: {paths[name]}")
    if shutil.disk_usage(root).free < 512 * 1024**2:
        raise OSError("Phase 6 requires 512 MiB of free workspace disk")
    guard = ReadGuard(root)
    try:
        archive = Phase4Archive(root)
        reader = PairedMeasurements(root)
        for partition in ["train", "validation"]:
            ids = check_cohort(reader, partition)
            LOG.info("Verified %s IDs in frozen %s metadata", len(ids), partition)
        LOG.info("Phase 4 references and output paths available; CPU PyTorch %s", torch.__version__)
        if not args.preflight:
            run(root, config_path, config, paths, reader, archive, guard)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
