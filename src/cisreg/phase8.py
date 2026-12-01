"""Workstream 2: training-only comparison of structured regulatory correction models."""

import argparse
import logging
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import (
    Phase4Archive,
    check_cohort,
    prepare_training,
    training_designs,
)
from cisreg.data.phase7_inputs import training_features, validation_features
from cisreg.data.phase8_inputs import (
    RegulatoryArchive,
    StructuredReadGuard,
    registry,
    validation_designs,
)
from cisreg.data.phase8_inputs import training_designs as structured_designs
from cisreg.models.phase6_mlp import init_worker
from cisreg.models.phase8_structured import StructuredNetwork, parameter_counts, train_job
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase4 import versions


def locations(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid Phase 8 run name")
    paths = {
        "data": root / "data/interim/mouse_skin/phase8" / name,
        "results": root / "results/phase8" / name,
    }
    if any(p.resolve() != p for p in paths.values()):
        raise ValueError("A Phase 8 output path resolves to another directory")
    for key in ["checkpoints", "preprocessing"]:
        paths[key] = paths["data"] / key
    for key in ["tables", "figures"]:
        paths[key] = paths["results"] / key
    return paths


def history_snapshot(root):
    records = {}
    for name in ["data", "results", "reports"]:
        for path in (root / name).rglob("*"):
            rel = path.relative_to(root)
            if "phase8" not in rel.parts and path.is_file():
                stat = path.stat()
                records[str(rel)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return records


def check_config(config):
    if config["seeds"] != [17, 42, 73]:
        raise ValueError("The prespecified initialization seeds are 17, 42, and 73")
    arch = config["architecture"]
    hidden = [*arch["rna_widths"], arch["promoter_width"], arch["distal_width"]]
    if len(hidden) != 4 or not all(type(n) is int and n > 0 for n in hidden):
        raise ValueError("Expected two RNA hidden layers and positive ATAC branch widths")
    if not (0 < arch["fixed_multiplier"] < 1 and arch["gate_penalty"] > 0):
        raise ValueError("Use a bounded fusion multiplier and a positive gate penalty")
    trial = config["candidates"]
    if len(trial) < 2 or len({c["id"] for c in trial}) != len(trial):
        raise ValueError("Provide distinct MLP candidate IDs")
    for c in trial:
        positive = [c["learning_rate"], c["weight_decay"], c["correction_penalty"]]
        if not np.isfinite(positive).all() or min(positive) <= 0 or not 0 < c["dropout"] < 1:
            raise ValueError("Invalid optimizer, dropout, or correction penalty")
    train = config["training"]
    if (
        train["activation"] not in {"relu", "gelu"}
        or min(train["batch_size"], train["max_epochs"], train["patience"]) < 1
    ):
        raise ValueError("Invalid training schedule")


def scope_dims(spec, link):
    d = len(link["revised"])
    if spec["distal"] == "aggregate":
        d = int(d > 0)
    if not spec["distal"]:
        d = 0
    elif spec["control"] == "depth":
        d = 1
    return int(spec["promoter"]), d


def inspect_designs(rna, folds, designs, links, models, config, paths):
    checked = {(row["gene_id"], row["fold"]): row for row in links}
    records = []
    counts = {}
    for (name, gene), blocks in designs.items():
        spec = models[name]
        for fold, ((fit, query), (x, q)) in enumerate(
            zip([*folds, (np.arange(len(rna.ids)), np.array([], dtype=int))], blocks, strict=True)
        ):
            f = fold if fold < len(folds) else -1
            link = checked[gene, f]
            if np.intersect1d(fit, query).size or link["fit_scope"] != rna.key(fit):
                raise ValueError("Feature fitting crossed a Phase 4/7 scope")
            p, d = scope_dims(spec, link)
            if x.shape != (len(fit), 30 + p + d) or not np.isfinite(x).all():
                raise ValueError(f"Incorrect input rows or columns: {name}, {gene}, fold {f}")
            if len(query) and (q.shape != (len(query), x.shape[1]) or not np.isfinite(q).all()):
                raise ValueError(f"Incorrect fold query matrix: {name}, {gene}, fold {f}")
            signature = (p, d, spec["gated"])
            if signature not in counts:
                counts[signature] = parameter_counts(
                    StructuredNetwork(*signature, config, config["candidates"][0]["dropout"])
                )
            records.append(
                {
                    "model": name,
                    "gene_id": gene,
                    "fold": f,
                    "fit_scope": link["fit_scope"],
                    "n_fit": len(fit),
                    "n_query": len(query),
                    "n_rna": 30,
                    "n_promoter": p,
                    "n_distal": d,
                }
                | counts[signature]
            )
    result = pd.DataFrame(records)
    result.to_csv(paths["tables"] / "feature_and_parameter_counts.csv", index=False)
    return result


def train(rna, folds, designs, models, config, paths):
    jobs = []
    for (name, gene), blocks in designs.items():
        y = rna.y[:, rna.targets.index(gene)]
        inputs = [
            (x, y[fit], q, y[query])
            for (fit, query), (x, q) in zip(folds, blocks[:-1], strict=True)
        ]
        jobs.append((name, models[name], gene, inputs, blocks[-1][0], y, config))
    cv, final, histories = [], [], []
    with ProcessPoolExecutor(
        max_workers=config["execution"]["workers"], initializer=init_worker
    ) as pool:
        for job, result in zip(jobs, pool.map(train_job, jobs), strict=True):
            name, _, gene = job[:3]
            train_cv, refits, curve, checkpoints = result
            cv.extend(train_cv)
            final.extend(refits)
            histories.extend(curve)
            for seed, state in checkpoints.items():
                np.savez_compressed(paths["checkpoints"] / f"{name}__{gene}__{seed}.npz", **state)
            logging.info("Finished %s %s, %d refits", name, gene, len(checkpoints))
    fold_frame, final_frame = pd.DataFrame(cv), pd.DataFrame(final)
    curve_frame = pd.DataFrame(
        histories,
        columns=[
            "model",
            "gene_id",
            "candidate",
            "seed",
            "fold",
            "epoch",
            "fit_mse",
            "fit_objective",
            "query_mse",
        ],
    )
    fold_frame.to_csv(paths["tables"] / "cv_fits.csv", index=False)
    final_frame.to_csv(paths["tables"] / "training_choices.csv", index=False)
    curve_frame.to_parquet(
        paths["data"] / "training_history.parquet", compression="zstd", index=False
    )
    return fold_frame, final_frame


def run(root, args, config, archive, regulatory, reader, guard, paths):
    previous = history_snapshot(root)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    models = registry(regulatory.config)
    config_path = (root / args.config).resolve()
    sources = [
        Path(__file__).resolve(),
        root / "src/cisreg/data/phase8_inputs.py",
        root / "src/cisreg/models/phase8_structured.py",
    ]
    if config_path.is_relative_to(root):
        sources.append(config_path)
    code = artifacts(root, sources)
    protocol = {
        "workstream": 2,
        "design": "exploratory model development on previously examined validation",
        "task": "Phase 4 measured current RNA expression",
        "config": config,
        "models": models,
        "phase7_config": regulatory.config,
        "phase7_path": str(regulatory.result.relative_to(root)),
        "code": code,
        "versions": versions() | {"torch": torch.__version__},
        "fusion": "RNA + gate_p * promoter + gate_d * distal; fixed gates are 0.5 by default",
        "regularization": "AdamW, squared corrections and squared gate deviations from midpoint",
        "selection": "Pooled training-fold MSE across seeds; rounded median best epoch for refits",
        "controls": {
            "random": "Phase 7 equally sized weighted distal aggregates, promoter remains observed",
            "permuted": "Phase 7 RNA-state-preserving independent blocks; both branches use the "
            "same row map for dual-branch models",
            "depth": "One log-depth column per branch; retained ATAC total for promoter, "
            "non-target RNA library for dual-branch distal, detected ATAC peaks for S2",
        },
    }
    write_json(paths["results"] / "experiment_config.json", protocol)
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        rna, atac, cis, training_sha = prepare_training(reader, archive, paths)
        outer, original, provenance = training_designs(rna, atac, cis, archive, paths)
        base, links, states = training_features(
            rna, atac, cis, archive, outer, original, provenance, regulatory.config, paths
        )
        regulatory.check_training(training_sha, paths)
        designs = structured_designs(base, outer, rna, models, paths)
        del original, base
        dimensions = inspect_designs(rna, outer, designs, links, models, config, paths)
    logging.info(
        "Verified %d scoped designs; training %d structured model/gene combinations",
        len(dimensions),
        len(designs),
    )
    cv, choices = train(rna, outer, designs, models, config, paths)
    # Scoring code is fingerprinted with the training freeze, before validation access.
    from cisreg.analysis.phase8_outputs import run_outputs

    evaluation = artifacts(root, [root / "src/cisreg/analysis/phase8_outputs.py"])
    freeze = {
        "status": "frozen_before_external_validation",
        "train_sha256": training_sha,
        "access_log": list(reader.log),
        "phase4_training_artifacts": dict(archive.verified),
        "phase7_training_artifacts": dict(regulatory.used),
        "evaluation_code": evaluation,
        "artifacts": artifacts(
            root, [p for key in ["results", "data"] for p in paths[key].rglob("*") if p.is_file()]
        ),
    }
    write_json(paths["data"] / "training_choices_freeze.json", freeze)
    if any(not artifacts_valid(root, state) for state in [freeze["artifacts"], code, evaluation]):
        raise ValueError("Workstream training inputs or implementation drifted before freezing")
    reader.frozen = guard.training_frozen = True
    logging.info("Training frozen. Reading the 660 external validation rows.")
    init_worker()
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        ids, y, historical_designs, validation_sha = validation_features(
            reader, archive, rna, atac, cis, links, states, regulatory.config, paths
        )
        if validation_sha != regulatory.manifest["validation_sha256"]:
            raise ValueError("Validation cohort measurements differ from Phase 7")
        validation = validation_designs(historical_designs, rna.targets, ids, models, paths)
    if validation.keys() != designs.keys() or any(
        validation[k].shape != (len(ids), v[-1][0].shape[1]) for k, v in designs.items()
    ):
        raise ValueError("Fitting and evaluation design dimensions differ")
    np.savez_compressed(
        paths["data"] / "validation_designs.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(rna.targets),
        y=y,
        **{f"{name}__{gene}": x for (name, gene), x in validation.items()},
    )
    del designs
    population = reader.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    outcomes = run_outputs(
        root,
        archive,
        regulatory,
        paths,
        config,
        models,
        choices,
        cv,
        ids,
        y,
        validation,
        historical_designs,
        population,
    )
    if guard.blocked or history_snapshot(root) != previous:
        raise ValueError("An archived output changed or a protected payload was requested")
    write_json(
        paths["results"] / "experiment_manifest.json",
        {
            "status": "actual_data_executed",
            "historical_outputs_preserved": True,
            "n_training": len(rna.ids),
            "n_validation": len(ids),
            "genes": rna.targets,
            "cv_fits": len(cv),
            "completed_cv_fits": int(cv.status.eq("completed").sum()),
            "final_fits": len(choices),
            "completed_final_fits": int(choices.status.eq("completed").sum()),
            "test_measurement_reads": 0,
            "future_target_reads": 0,
            "validation_model_selection": False,
            "access_log": reader.log,
            "validation_sha256": validation_sha,
            "outcomes": outcomes,
            "phase4_artifacts": archive.verified,
            "phase7_artifacts": regulatory.used,
            "artifacts": artifacts(
                root,
                [p for key in ["results", "data"] for p in paths[key].rglob("*") if p.is_file()],
            ),
        },
    )
    logging.info("Structured comparison complete: %s", paths["results"].relative_to(root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/phase8.yaml"))
    parser.add_argument("--run-name", default="structured_cis")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    root = args.root.resolve()
    paths = locations(root, args.run_name)
    if any(paths[k].exists() for k in ["data", "results"]):
        raise FileExistsError("Choose a fresh Phase 8 run name")
    if shutil.disk_usage(root).free < 2 * 1024**3:
        raise OSError("Phase 8 needs at least 2 GiB of workspace storage")
    config = yaml.safe_load((root / args.config).read_text())
    check_config(config)
    guard = StructuredReadGuard(root)
    try:
        archive = Phase4Archive(root)
        reader = PairedMeasurements(root)
        for partition in ["train", "validation"]:
            logging.info(
                "Frozen %s metadata: %d cells", partition, len(check_cohort(reader, partition))
            )
        regulatory = RegulatoryArchive(root, config["paths"]["phase7_run"])
        if regulatory.manifest["phase4_fingerprint"] != archive.manifest["fingerprint"]:
            raise ValueError("Phase 7 and Phase 4 fingerprints differ")
        for name, spec in registry(regulatory.config).items():
            if name != spec["family"]:
                continue
            p = {scope_dims(spec, link) for link in regulatory.links if link["fold"] == -1}
            sizes = sorted(
                {
                    parameter_counts(StructuredNetwork(*shape, spec["gated"], config, 0.1))[
                        "n_parameters"
                    ]
                    for shape in p
                }
            )
            logging.info(
                "Preflight %s: regulatory dimensions %s; parameters %s", name, sorted(p), sizes
            )
        if not args.preflight:
            run(root, args, config, archive, regulatory, reader, guard, paths)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
