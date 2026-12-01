"""Workstream 3: agreement with RNA-derived downstream reference outcomes."""

import argparse
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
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
from cisreg.data.phase8_inputs import RegulatoryArchive
from cisreg.data.phase9_features import registry, validation_designs
from cisreg.data.phase9_features import training_designs as multimodal_designs
from cisreg.data.phase9_targets import (
    COUNTS,
    DownstreamGuard,
    TargetArchive,
    nested_targets,
    reconstruct,
    verify_projection,
)
from cisreg.models.phase6_mlp import init_worker
from cisreg.models.phase9_learning import train_linear, train_mlps
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase4 import versions


def locations(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid Phase 9 run name")
    result = {
        "data": root / "data/interim/mouse_skin/phase9" / name,
        "results": root / "results/phase9" / name,
    }
    if any(p != p.resolve() for p in result.values()):
        raise ValueError("Phase 9 output path resolves outside its scope")
    result.update({k: result["data"] / k for k in ["preprocessing", "checkpoints"]})
    result.update({k: result["results"] / k for k in ["tables", "figures"]})
    return result


def history_snapshot(root):
    records = {}
    for name in ["data", "results", "reports"]:
        for path in (root / name).rglob("*"):
            rel = path.relative_to(root)
            if "phase9" not in rel.parts and path.is_file():
                stat = path.stat()
                records[str(rel)] = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    return records


def preflight(root, config, targets, regulatory, reader):
    if config["horizons"] != list(COUNTS) or config["primary"] != 0.1:
        raise ValueError("The three supported frozen horizons are required")
    if targets.config["horizons"] != config["horizons"]:
        raise ValueError("Phase 2B horizon mismatch")
    for name, h in COUNTS.items():
        logging.info("Archived horizon %.2f support: %d train, %d validation", name, *h)
    for name in ["train", "validation"]:
        check_cohort(reader, name)
    for key in ["permutation_seeds", "random_peak_seeds"]:
        seeds = config["controls"][key]
        if (
            len(set(seeds)) != len(seeds)
            or len(seeds) < 2
            or not set(seeds) <= set(regulatory.config["controls"][key])
        ):
            raise ValueError("Control seeds must be a prespecified subset of Phase 7")
    base = yaml.safe_load((root / "configs/phase6.yaml").read_text())
    if base["seeds"] != [17, 42, 73]:
        raise ValueError("Unexpected Phase 6 initialization seeds")
    mlps = {}
    for h in config["horizons"]:
        label = "primary" if h == config["primary"] else "sensitivity"
        selected = config["mlp_candidate_ids"][label]
        candidates = [c for c in base["candidates"] if c["id"] in selected]
        if len(candidates) != len(selected) or not candidates:
            raise ValueError("MLP candidates must exist in the Phase 6 grid")
        mlps[h] = base | {"candidates": candidates}
    return mlps


def run(root, config_file, config, archive, regulatory, targets, reader, guard, paths, mlps):
    previous = history_snapshot(root)
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=False)
    files = [
        root / k
        for k in [
            "src/cisreg/phase9.py",
            "src/cisreg/data/phase9_targets.py",
            "src/cisreg/data/phase9_features.py",
            "src/cisreg/models/phase9_learning.py",
            "configs/phase6.yaml",
            "configs/phase3.yaml",
        ]
    ]
    if config_file.is_relative_to(root):
        files.append(config_file)
    code = artifacts(root, files)
    b_cfg = yaml.safe_load((root / "configs/phase3.yaml").read_text())
    specification = {
        "workstream": 3,
        "design": "exploratory development on previously examined validation",
        "config": config,
        "code": code,
        "versions": versions(),
        "phase7_run": str(regulatory.result.relative_to(root)),
        "reference": targets.config["reference"],
        "targets": {
            "future_expression": "frozen RNA reference mean at pseudotime + offset",
            "delta_expression": "inferred downstream mean minus measured current RNA",
        },
        "nested_labels": "Outer query uses its original OOF reference. Fit-side labels use the "
        "original remaining four strata with each inner query and outer query "
        "excluded from the reference. Fit support intersects frozen support.",
        "limit": "Frozen RNA-derived DPT and gene panel are conditional throughout CV. "
        "Original trajectory and gene selection were fitted on all training RNA. "
        "The change target deterministically includes current measured expression.",
        "primary_inputs": "30 Phase 4 RNA PCs, current target expression, optional ATAC; "
        "all target genes removed before context library normalization",
        "comparators": {
            "M2": "Archived at 0.10 after verified identity checks. D-R0 is the "
            "matched analogue at all horizons using Phase 4 RNA context.",
            "S4": "Deferred. Prior gating lost to matched controls and its frozen "
            "30-column RNA path would require adaptation for explicit "
            "current-expression conditioning.",
        },
        "controls": "Depth and global conditional permutations at every horizon. "
        "Promoter permutations, original count matching, and revised unpooled and "
        "aggregate local random/permuted controls at 0.10. Permutations restrict "
        "donors to each supported block and saved RNA state.",
        "registries": {h: registry(config, h) for h in config["horizons"]},
        "mlp": mlps,
        "phase4_ridge": archive.config["alpha_grid"],
        "phase3_spline": b_cfg,
    }
    write_json(paths["results"] / "experiment_config.json", specification)
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        rna, atac, cis, sha = prepare_training(reader, archive, paths)
        outer, original, provenance = training_designs(rna, atac, cis, archive, paths)
        base, links, states = training_features(
            rna, atac, cis, archive, outer, original, provenance, regulatory.config, paths
        )
        regulatory.check_training(sha, paths)
        ids = rna.ids
        folds = (
            pd.read_csv(targets.data / "reference_folds.csv", index_col="cell_id")
            .loc[ids, "reference_fold"]
            .to_numpy()
        )
        train, audit, support = reconstruct(
            targets, targets.targets("train"), ids, rna.y, "train", config["horizons"]
        )
        for fold in range(5):
            np.testing.assert_array_equal(outer[fold][1], np.flatnonzero(folds == fold))
        nested, nested_support = nested_targets(
            targets, train, ids, rna.y, folds, config["horizons"], paths["preprocessing"]
        )
        designs = multimodal_designs(base, nested, train, folds, ids, config, paths)
        del base, original
        nested_support.to_csv(paths["tables"] / "nested_cv_support.csv", index=False)
        np.savez_compressed(
            paths["data"] / "training_targets.npz",
            ids=ids,
            genes=np.asarray(rna.targets),
            folds=folds,
            current=rna.y,
            pseudotime=train[0.1]["time"],
            **{
                f"h{int(round(h * 100)):02d}__{k}": a
                for h, labels in train.items()
                for k, a in labels.items()
                if k in {"mask", "future_expression", "delta_expression"}
            },
            **{
                f"h{int(round(h * 100)):02d}__f{fold}__{k}": a
                for h, scopes in nested.items()
                for fold, data in scopes.items()
                for k, a in data.items()
            },
        )
        logging.info(
            "Verified %d horizon/model/gene designs and training-only nested labels", len(designs)
        )
        linear, baselines = train_linear(train, nested, ids, designs, archive.config, b_cfg, paths)
    logging.info("Starting downstream MLP CV and full-training refits")
    neural = train_mlps(train, nested, designs, mlps, config["execution"]["workers"], paths)
    choices = pd.concat([linear, neural], ignore_index=True)
    choices.to_csv(paths["tables"] / "model_registry.csv", index=False)
    from cisreg.analysis.phase9_outputs import run_outputs

    scored_code = artifacts(root, [root / "src/cisreg/analysis/phase9_outputs.py"])
    freeze = {
        "status": "frozen_before_validation",
        "train_measurement_sha256": sha,
        "count_access_log": list(reader.log),
        "evaluating_code": scored_code,
        "training_target_artifacts": dict(targets.used),
        "trained_artifacts": artifacts(
            root, [p for key in ["data", "results"] for p in paths[key].rglob("*") if p.is_file()]
        ),
    }
    write_json(paths["data"] / "training_choices_freeze.json", freeze)
    if any(not artifacts_valid(root, v) for v in [code, scored_code, freeze["trained_artifacts"]]):
        raise ValueError("A training artifact or implementation changed before validation")
    reader.frozen = guard.frozen = True
    logging.info("Training choices frozen. Opening 660 validation measurement rows and targets.")
    init_worker()
    with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
        val_ids, current, val_base, sha_val = validation_features(
            reader, archive, rna, atac, cis, links, states, regulatory.config, paths
        )
        if sha_val != regulatory.manifest["validation_sha256"]:
            raise ValueError("Validation RNA or ATAC differs from the confirmed Phase 7 rows")
        official = targets.targets("validation")
        projection_error = verify_projection(targets, official, reader, val_ids, current)
        val, identity_val, support_val = reconstruct(
            targets, official, val_ids, current, "validation", config["horizons"]
        )
        features = validation_designs(val_base, val, val_ids, config, paths)
        for key, x in features.items():
            if x.shape != (val[key[0]]["mask"].sum(), designs[key][-1][0].shape[1]):
                raise ValueError(f"Historical validation design width or support differs: {key}")
    del designs, val_base
    identity = pd.DataFrame(audit + identity_val)
    identity.to_csv(paths["tables"] / "target_reconstruction.csv", index=False)
    pd.DataFrame(support + support_val).to_csv(paths["tables"] / "target_support.csv", index=False)
    result = run_outputs(root, config, val_ids, val, features, choices, mlps, baselines, paths)
    if guard.blocked or history_snapshot(root) != previous:
        raise ValueError("Historical data changed or a protected payload was requested")
    write_json(
        paths["results"] / "experiment_manifest.json",
        {
            "status": "actual_data_executed",
            "exploratory": True,
            "validation_model_selection": False,
            "test_measurement_reads": 0,
            "historical_outputs_preserved": True,
            "count_access_log": reader.log,
            "validation_measurement_sha256": sha_val,
            "validation_projection_max_error": projection_error,
            "target_reconstruction_max_error": float(identity.max_abs_error.max()),
            "phase2b_artifacts": targets.used,
            "phase4_artifacts": archive.verified,
            "phase7_artifacts": regulatory.used,
            "results": result,
            "artifacts": artifacts(
                root,
                [p for key in ["data", "results"] for p in paths[key].rglob("*") if p.is_file()],
            ),
        },
    )
    logging.info("Downstream comparison completed in %s", paths["results"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=Path.cwd(), type=Path)
    parser.add_argument("--config", default=Path("configs/phase9.yaml"), type=Path)
    parser.add_argument("--run-name", default="inferred_downstream")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    root = args.root.resolve()
    config_file = (root / args.config).resolve()
    config = yaml.safe_load(config_file.read_text())
    paths = locations(root, args.run_name)
    if any(paths[n].exists() for n in ["results", "data"]):
        raise FileExistsError("Choose a new Phase 9 run name")
    guard = DownstreamGuard(root)
    try:
        reader = PairedMeasurements(root)
        archive = Phase4Archive(root)
        targets = TargetArchive(root, guard)
        regulatory = RegulatoryArchive(root, config["paths"]["phase7_run"])
        if archive.manifest["fingerprint"] != regulatory.manifest["phase4_fingerprint"]:
            raise ValueError("Phase 4/7 feature reference differs")
        mlps = preflight(root, config, targets, regulatory, reader)
        if not args.preflight:
            run(root, config_file, config, archive, regulatory, targets, reader, guard, paths, mlps)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
