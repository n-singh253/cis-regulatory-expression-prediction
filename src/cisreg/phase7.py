"""Workstream 4: assess revised regulatory peak–gene linking using measured RNA."""

import argparse
import json
import logging
import pickle
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase7_outputs import (
    evaluate_ridges,
    figures,
    link_stability,
    metric_tables,
    selected_cv,
    train_ridges,
    verify_history,
)
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import (
    Phase4Archive,
    check_cohort,
    prepare_training,
    training_designs,
)
from cisreg.data.phase7_inputs import (
    LinkReadGuard,
    training_features,
    validation_features,
)
from cisreg.models.phase6_mlp import init_worker
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase4 import versions
from cisreg.phase6 import evaluate as evaluate_mlps
from cisreg.phase6 import train_models
from cisreg.phase6 import validate_config as validate_mlp_config


def locations(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Run name must contain only letters, digits, underscores, and hyphens")
    bases = {"data": "data/interim/mouse_skin/phase7", "results": "results/phase7"}
    paths = {key: root / base / name for key, base in bases.items()}
    if any(path.resolve() != path for path in paths.values()):
        raise ValueError("A Phase 7 output directory resolves to another location")
    for key in ["preprocessing", "checkpoints", "ridge"]:
        paths[key] = paths["data"] / key
    for key in ["figures", "tables"]:
        paths[key] = paths["results"] / key
    return paths


def history_snapshot(root):
    """Protect existing files without reading the contents of the frozen test partition."""
    snapshot = {}
    for top in ["data", "results", "reports"]:
        for path in (root / top).rglob("*"):
            if "phase7" not in path.relative_to(root).parts and path.is_file():
                stat = path.stat()
                snapshot[str(path.relative_to(root))] = (
                    stat.st_ino,
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                )
    return snapshot


def check_config(config):
    link, controls = config["linking"], config["controls"]
    for group, keys in [
        (
            link,
            [
                "neighborhood_size",
                "minimum_cells",
                "minimum_neighborhoods",
                "distance_scale_bp",
                "maximum_links",
            ],
        ),
        (controls, ["rna_states"]),
        (config["execution"], ["preprocessing_threads", "mlp_workers"]),
    ]:
        if not all(type(group[key]) is int and group[key] > 0 for key in keys):
            raise ValueError(f"Expected positive integer configuration values for {keys}")
    if link["neighborhood_size"] < 2 or not 0 < link["minimum_correlation"] < 1:
        raise ValueError("Expected local neighborhoods and a positive correlation threshold")
    if not np.isfinite(controls["match_jitter"]) or controls["match_jitter"] < 0:
        raise ValueError("Random matching jitter must be finite and nonnegative")
    for key in ["random_peak_seeds", "permutation_seeds"]:
        seeds = controls[key]
        if (
            len(seeds) < 2
            or len(set(seeds)) != len(seeds)
            or not all(type(seed) is int and seed >= 0 for seed in seeds)
        ):
            raise ValueError(f"Expected multiple unique nonnegative seeds for {key}")


def load_phase6(root, name, config):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid Phase 6 reference run name")
    data = root / "data/interim/mouse_skin/phase6" / name
    results = root / "results/phase6" / name
    historical = json.loads((results / "experiment_manifest.json").read_text())
    checked = json.loads((results / "validation_checks.json").read_text())
    if historical["status"] != "actual_data_executed" or checked["status"] != "passed":
        raise ValueError("Phase 6 reference needs a complete independently validated run")
    files = historical["artifacts"]
    freeze_path = data / "training_choices_freeze.json"
    freeze_key = str(freeze_path.relative_to(root))
    if not artifacts_valid(root, {freeze_key: files[freeze_key]}):
        raise ValueError("Phase 6 training freeze checksum differs")
    for path in [data / "validation_designs.npz", results / "tables/per_seed_gene_metrics.csv"]:
        if not path.is_file() or str(path.relative_to(root)) not in files:
            raise FileNotFoundError(f"Missing recorded Phase 6 evaluation input: {path}")
    phase6_config = historical["software"]["config"]
    mlp_config = phase6_config | {
        "execution": phase6_config["execution"] | {"workers": config["execution"]["mlp_workers"]}
    }
    validate_mlp_config(mlp_config)
    return {"data": data, "results": results, "tables": results / "tables"}, historical, mlp_config


def protocol(root, config_path, config, archive, mlp):
    paths = sorted((root / "src/cisreg").rglob("*.py"))
    code = artifacts(root, [p for p in paths if "phase7" in p.name or "phase6" in p.name])
    if config_path.is_relative_to(root):
        code.update(artifacts(root, [config_path]))
    return {
        "workstream": 4,
        "config": config,
        "mlp_config": mlp,
        "phase4_config": archive.config,
        "code": code,
        "versions": versions() | {"torch": torch.__version__},
        "task": "Phase 4 measured current RNA expression after full-library log normalization",
        "genome": "mm10/GRCm38",
        "annotation": "GENCODE M25; all annotated target TSSs",
        "method_reference": "https://doi.org/10.1016/j.molcel.2018.06.044",
        "link_method": {
            "neighborhood": "Seeded disjoint nearest-cell groups in standardized, depth-adjusted "
            "training ATAC LSI components 2–30",
            "score": "Size-weighted correlation of arcsin-sqrt Jeffreys-smoothed neighborhood "
            "detection fractions after regression on mean log ATAC depth covariates",
            "ranking": "Best qualifying promoter anchor for each distal peak; positive "
            "correlation divided by sqrt(1 + anchor distance / distance scale)",
            "budget": "Minimum of prespecified maximum, original count, and half of covered "
            "distal candidate pool; final dimension may be smaller after thresholding",
            "individual": "Identical per-cell log-normalized accessibility to Phase 4",
            "aggregate": "One column, weighted average of those per-cell distal columns by score",
            "fallback": "No distal columns when no link is supported",
            "interpretation": "Putative local associations; scores are descriptive thresholds",
        },
        "controls": {
            "representations": "Random and permuted distal controls use individual columns and "
            "the same score-weighted aggregate as their main comparators",
            "random": "Seeded one-to-one matches among unselected eligible candidates of the same "
            "gene; log prevalence, neighborhood coverage, mean counts, TSS distance",
            "permutation": "10 (configurable) states fit to fitting RNA PCs; shuffle whole distal "
            "vectors separately within each state and block; promoter stays intact",
            "depth": "Log retained ATAC total and detected peaks; RNA non-target total and "
            "detected genes; paired RNA-only and promoter-anchor controls",
            "count": "Truncate Phase 4 ranking to the exact revised link count in each scope",
        },
        "inference": "Descriptive evaluation of separately reported prespecified alternatives",
    }


def run(root, config_path, config, paths, archive, reader, guard, old_paths, old, mlp):
    previous = history_snapshot(root)
    specification = protocol(root, config_path, config, archive, mlp)
    paths["data"].mkdir(parents=True, exist_ok=False)
    paths["results"].mkdir(parents=True, exist_ok=False)
    for name in ["preprocessing", "checkpoints", "ridge", "tables", "figures"]:
        paths[name].mkdir()
    write_json(paths["results"] / "experiment_config.json", specification)
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        rna, atac, cis, training_sha = prepare_training(reader, archive, paths)
        old_freeze = json.loads((old_paths["data"] / "training_choices_freeze.json").read_text())
        if old_freeze["training_input_sha256"] != training_sha:
            raise ValueError("Permitted training slices differ from Phase 6")
        outer, original, provenance = training_designs(rna, atac, cis, archive, paths)
        design, links, rna_states = training_features(
            rna, atac, cis, archive, outer, original, provenance, config, paths
        )
        stability = link_stability(links, paths)
        states, ridge_choices, ridge_cv = train_ridges(rna, outer, design, paths)
        rows = np.arange(len(rna.ids))
        with (paths["preprocessing"] / "final_transformers.pkl").open("wb") as handle:
            pickle.dump(
                {
                    "rna": rna.context(rows)[0],
                    "rna_keep": rna.keep,
                    "genes": reader.genes,
                    "atac": atac.context(rows)[0],
                    "rna_states": rna_states,
                },
                handle,
                protocol=5,
            )

    logging.info(
        "Training %d model/gene combinations with the frozen Phase 6 MLP protocol", len(design)
    )
    mlp_cv, mlp_choices, _ = train_models(rna, outer, design, mlp, paths)
    selected_cv(rna, outer, ridge_choices, ridge_cv, mlp_choices, mlp_cv, paths)
    freeze = {
        "status": "frozen_before_validation_measurements_and_historical_outcomes",
        "train_sha256": training_sha,
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "training_access_log": list(reader.log),
        "phase4_training_artifacts": dict(archive.verified),
        "artifacts": artifacts(
            root, [p for k in ["results", "data"] for p in paths[k].rglob("*") if p.is_file()]
        ),
    }
    write_json(paths["data"] / "training_choices_freeze.json", freeze)
    if not artifacts_valid(root, freeze["artifacts"]) or not artifacts_valid(
        root, specification["code"]
    ):
        raise ValueError("Workstream training artifacts changed before evaluation")

    reader.frozen = guard.training_frozen = True
    logging.info("Training and linking frozen. Reading frozen external validation cells.")
    init_worker()
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        ids, y, validation, validation_sha = validation_features(
            reader, archive, rna, atac, cis, links, rna_states, config, paths
        )
        if validation_sha != old["validation_input_sha256"]:
            raise ValueError("Validation measurements differ from Phase 6")
        if set(design) != set(validation):
            raise ValueError("Training and validation design registries differ")
        for key, blocks in design.items():
            if validation[key].shape != (len(ids), blocks[-1][0].shape[1]):
                raise ValueError(f"Validation design shape differs for {key}")
        ridge, _ = evaluate_ridges(rna, states, ridge_choices, ids, y, validation, paths)
    mlp_scores = evaluate_mlps(mlp_choices, ids, rna.targets, y, validation, mlp, paths)
    verification = verify_history(
        archive, old_paths, old["artifacts"], ids, y, validation, ridge, mlp_scores, paths
    )
    aggregate = metric_tables(ridge, mlp_scores, paths)
    figures(aggregate, stability, paths)
    np.savez_compressed(
        paths["data"] / "validation_designs.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(rna.targets),
        y=y,
        **{f"{name}__{gene}": matrix for (name, gene), matrix in validation.items()},
    )
    if guard.blocked or history_snapshot(root) != previous:
        raise ValueError("A protected payload was requested or a prior artifact changed")
    output = [p for k in ["results", "data"] for p in paths[k].rglob("*") if p.is_file()]
    write_json(
        paths["results"] / "experiment_manifest.json",
        {
            "status": "actual_data_executed"
            if mlp_scores.status.eq("completed").all()
            else "actual_data_executed_with_failed_fits",
            "n_training": len(rna.ids),
            "n_validation": len(ids),
            "genes": rna.targets,
            "history": verification,
            "phase4_artifacts": archive.verified,
            "phase6_path": str(old_paths["results"].relative_to(root)),
            "phase4_fingerprint": archive.manifest["fingerprint"],
            "validation_sha256": validation_sha,
            "access_log": reader.log,
            "test_measurement_reads": 0,
            "future_target_reads": 0,
            "validation_model_selection": False,
            "historical_outputs_preserved": True,
            "n_ridge_final": len(ridge),
            "n_mlp_cv": len(mlp_cv),
            "n_mlp_cv_completed": int(mlp_cv.status.eq("completed").sum()),
            "n_mlp_final": len(mlp_scores),
            "n_mlp_final_completed": int(mlp_scores.status.eq("completed").sum()),
            "artifacts": artifacts(root, output),
        },
    )
    logging.info("Regulatory-link comparison saved to %s", paths["results"].relative_to(root))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--config", default=Path("configs/phase7.yaml"), type=Path)
    parser.add_argument("--run-name", default="regulatory_links")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    root = args.root.resolve()
    config_path = (root / args.config).resolve()
    config = yaml.safe_load(config_path.read_text())
    check_config(config)
    paths = locations(root, args.run_name)
    if any(paths[key].exists() for key in ["data", "results"]):
        raise FileExistsError("Choose an unused --run-name for isolated outputs")
    if shutil.disk_usage(root).free < 1024**3:
        raise OSError("Workstream 4 requires at least 1 GiB of workspace storage")
    guard = LinkReadGuard(root)
    try:
        archive = Phase4Archive(root)
        reader = PairedMeasurements(root)
        for partition in ["train", "validation"]:
            logging.info(
                "Frozen %s metadata: %d cells", partition, len(check_cohort(reader, partition))
            )
        old_paths, old, mlp = load_phase6(root, config["paths"]["phase6_run"], config)
        if old["phase4_fingerprint"] != archive.manifest["fingerprint"]:
            raise ValueError("Phase 6 does not use the available Phase 4 reference")
        logging.info(
            "Phase 4 and Phase 6 archives, CPU Torch %s and output paths verified",
            torch.__version__,
        )
        if not args.preflight:
            run(root, config_path, config, paths, archive, reader, guard, old_paths, old, mlp)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
