"""Workstream 8B plan freeze, one-time test execution, and evidence generation."""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase10_outputs import score
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase10_inputs import sha
from cisreg.phase1 import artifacts, artifacts_valid, versions, write_json
from cisreg.phase13_mouse import read_json_file
from cisreg.phase14_access import (
    OUT,
    PHASE10,
    PHASE13,
    WORK,
    FinalHuman,
    human_history,
    mask_histories,
    mouse_history,
    mouse_ids,
    preserve_snapshot,
    read_mouse,
    utc,
    write_exclusive,
)
from cisreg.phase14_models import predict_human, predict_panel, predict_primary, preflight_dry_run

CONFIG = Path("configs/phase14.yaml")


def settings(root):
    return yaml.safe_load((root / CONFIG).read_text())


def no_phase14_reads(root):
    for name in ("test_started.json", "test_access.jsonl", "test_completed.json"):
        if (root / WORK / name).exists():
            raise PermissionError("A test acquisition already exists. Use only saved predictions.")


def verify_artifacts(root, record):
    if not artifacts_valid(root, record["artifacts"]):
        raise PermissionError("A frozen phase 14 input, checkpoint, or source file changed")
    prior = read_json_file(root / WORK / "historical_file_stats.json")
    if mask_histories(root) != prior:
        raise PermissionError("A prior-phase artifact changed after the holdout snapshot")


def preflight(root):
    no_phase14_reads(root)
    if (root / WORK / "plan.json").exists():
        raise PermissionError("Preflight cannot refit after freeze")
    config = settings(root)
    preserve_snapshot(root)
    mouse = PairedMeasurements(root)
    md = mouse_ids(mouse)
    hd_record = read_json_file(root / PHASE10 / "split.json")
    hd = hd_record["cells"]
    if {k: len(v) for k, v in md.items()} != {"train": 3083, "validation": 660, "test": 662}:
        raise ValueError("Unexpected frozen mouse cohort")
    if {k: len(v) for k, v in hd.items()} != {"train": 4455, "validation": 3598, "test": 943}:
        raise ValueError("Unexpected frozen human cohort")
    cohort = FinalHuman(root)
    for part, cells in hd.items():
        if len(set(cells)) != len(cells) or set(cohort.meta.loc[cells].DonorNumber) != set(
            hd_record["donors"][part]
        ):
            raise ValueError("Human donor roster differs")
    h_audit = human_history(root)
    m_audit = mouse_history(root)
    if h_audit["previous_test_measurement_reads"]:
        raise PermissionError("Human input has prior test measurement access")
    for roster in (md, hd):
        assert sum(map(len, roster.values())) == len(set().union(*map(set, roster.values())))
    proof = preflight_dry_run(root, config, md, hd)
    sample = np.column_stack([np.arange(5.0), np.ones(5)])
    _, r2, _, _ = score(sample, np.zeros_like(sample), 1e-12)
    assert r2[0] < 0 and np.isnan(r2[1])
    written = root / WORK
    registry = pd.read_csv(written / "human_registry.csv", dtype={"candidate": str})
    paths = [
        written / "historical_file_stats.json",
        written / "human_registry.csv",
        *list((written / "mouse_primary").iterdir()),
    ]
    paths += [root / path for path in proof["mouse_panel"]["checkpoints"].values()]
    paths += [root / path for path in registry.checkpoint]
    paths += [
        root / p
        for p in (
            CONFIG,
            "configs/phase4.yaml",
            "configs/phase13.yaml",
            "configs/phase10.yaml",
            "configs/phase6.yaml",
            "configs/mouse_skin.yaml",
            "configs/bone_marrow.yaml",
        )
    ]
    paths += list((root / "src/cisreg").glob("phase14*.py"))
    paths += list((root / "scripts").glob("*phase14*.py"))
    paths += [
        root / PHASE10 / n
        for n in (
            "split.json",
            "protocol.json",
            "transforms.joblib",
            "training_complete.json",
            "model_registry.csv",
            "measurement_access.jsonl",
            "feature_provenance.json",
        )
    ]
    paths += [
        root / PHASE13 / n
        for n in (
            "human/measurement_access.jsonl",
            "human/training_complete.json",
            "human/freeze.json",
            "human/model_registry.csv",
            "panel/preprocessing.pkl",
            "panel/training_freeze.json",
        )
    ]
    paths += [
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
        root / "results/phase13/panel/frozen_panel.csv",
        root / m_audit["source"],
    ]
    paths += [
        root / p
        for p in (
            "src/cisreg/data/phase4_inputs.py",
            "src/cisreg/data/phase10_inputs.py",
            "src/cisreg/features/phase4_rna.py",
            "src/cisreg/features/phase10_human.py",
            "src/cisreg/phase13_mouse.py",
            "src/cisreg/phase13_aggregation.py",
            "src/cisreg/models/phase13_ridge.py",
            "src/cisreg/models/phase6_mlp.py",
            "src/cisreg/analysis/phase10_outputs.py",
            "src/cisreg/data/preprocess.py",
        )
    ]
    manifest = dict(
        created=utc(),
        status="development_preflight_passed",
        configuration=config,
        datasets={"mouse": config["mouse_accession"], "human": config["human_accession"]},
        rosters={"mouse": md, "human": hd},
        human_donors=hd_record["donors"],
        history={"mouse": m_audit, "human": h_audit},
        dry_run=proof,
        protected_phase14_reads=0,
        artifacts=artifacts(root, paths),
        versions=versions(),
        metrics={
            "mouse_primary": "gene-wise R2, then equal gene weights; M-RDA minus M-RD",
            "mouse_panel": "all frozen genes; mean, median, p05/p95; fractions positive and >=0.01",
            "human_primary": "gene and seed means with equal donor weights; H-M1 minus H-M0",
            "mse": "same paired models and cells; equal weights across defined group units",
            "undefined": "variance floor and minimum two cells; retain negative R2",
            "uncertainty": "paired mouse bootstrap; human donor, seed and gene variation",
        },
        decisions={
            "training_only": True,
            "combine_train_validation": False,
            "target": "measured log1p expression per 10000 using full RNA library",
            "predictor_RNA": "exclude all task targets before RNA normalization and PCA",
            "predictor_ATAC": "train-fitted TF-IDF and LSI; no new test feature/link selection",
            "mouse_blocks": "30 RNA PCs and four depth features versus 30 ATAC LSI components",
            "mouse_core_penalty": "Phase 4 M-R0 grid; other models use the Phase13 mean-loss grid",
            "permutation": "training RNA states, within human donor; LSI only; 503 and 521",
            "eligibility": "nonzero context RNA and ATAC on frozen roster; matched models",
            "sensitivity": "HBB exclusion; pooled, donor, site, batch and cell types >=30",
            "phase9": "historical validation only; Phase9 test guard retained",
        },
        expected_outputs=[
            "prediction archives",
            "read journal",
            "per-gene and donor metrics",
            "controls",
            "sensitivity and uncertainty",
            "independent validator",
            "compact evidence figures",
        ],
    )
    verify_artifacts(root, manifest)
    write_json(written / "preflight.json", manifest)
    print("Development preflight passed. Historical mouse RNA access recorded.", flush=True)


def freeze(root, mouse_override):
    no_phase14_reads(root)
    work = root / WORK
    plan = read_json_file(work / "preflight.json")
    verify_artifacts(root, plan)
    if plan["history"]["human"]["previous_test_measurement_reads"]:
        raise PermissionError("Human protected cohort fails the prior-access check")
    plan["stage"] = "frozen_before_phase14_measurement_access"
    plan["frozen_at_utc"] = utc()
    plan["mouse_prior_access_exception_authorized"] = bool(mouse_override)
    plan["authorized_datasets"] = ["mouse", "human"] if mouse_override else ["human"]
    plan["mouse_disposition"] = (
        "authorized measured-expression evaluation with historical RNA exposure disclosed"
        if mouse_override
        else "blocked by prior mouse RNA measurement access"
    )
    write_exclusive(work / "plan.json", plan)
    write_exclusive(
        work / "plan_seal.json",
        {"sha256": sha(work / "plan.json"), "frozen_at_utc": plan["frozen_at_utc"]},
    )
    print(f"Frozen plan {sha(work / 'plan.json')}", flush=True)


def verified_plan(root):
    work = root / WORK
    seal = read_json_file(work / "plan_seal.json")
    if sha(work / "plan.json") != seal["sha256"]:
        raise PermissionError("Immutable analysis plan checksum differs")
    plan = read_json_file(work / "plan.json")
    verify_artifacts(root, plan)
    return plan, seal["sha256"]


def save_prediction(path, **payload):
    with path.open("xb") as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)


def immutable_csv(frame, path):
    with path.open("x") as handle:
        frame.to_csv(handle, index=False)
        handle.flush()
        os.fsync(handle.fileno())
    path.chmod(0o444)


def evaluate(root):
    no_phase14_reads(root)
    plan, digest = verified_plan(root)
    cfg = plan["configuration"]
    work = root / WORK
    prediction = work / "predictions"
    prediction.mkdir(exist_ok=True)
    lock = work / "test_started.json"
    write_exclusive(
        lock,
        dict(plan_sha256=digest, timestamp=utc(), authorized_datasets=plan["authorized_datasets"]),
    )
    human_ids = plan["rosters"]["human"]["test"]
    reader = FinalHuman(root, human_ids, lock)
    registry = pd.read_csv(work / "human_registry.csv", dtype={"candidate": str})
    r, a = reader.counts("test", human_ids)
    data, names, predicted, ledger = predict_human(root, reader, human_ids, r, a, registry, cfg)
    meta = data["meta"]
    save_prediction(
        prediction / "human.npz",
        ids=meta.index.to_numpy(str),
        outcomes=data["y"],
        genes=np.asarray(plan["dry_run"]["human"]),
        predictions=predicted,
    )
    immutable_csv(names, prediction / "human_models.csv")
    immutable_csv(meta.reset_index(), prediction / "human_cells.csv")
    immutable_csv(pd.concat(ledger, ignore_index=True), prediction / "human_permutations.csv")
    if "mouse" in plan["authorized_datasets"]:
        m = PairedMeasurements(root)
        ids = plan["rosters"]["mouse"]["test"]
        r, a = read_mouse(root, m, ids, lock)
        panel_cfg = yaml.safe_load((root / "configs/phase13.yaml").read_text())
        params = {
            "mouse_primary": (predict_primary(root, r, a, m, ids, cfg), m.targets),
            "mouse_panel": (
                predict_panel(root, r, a, m, ids, plan["dry_run"]["mouse_panel"], panel_cfg),
                plan["dry_run"]["mouse_panel"]["genes"],
            ),
        }
        for task, ((ix, y, p, perm), genes) in params.items():
            read_ids = np.asarray(ids)[ix]
            values = m.partitions.loc[read_ids].cell_type.to_numpy(str)
            save_prediction(
                prediction / f"{task}.npz",
                ids=read_ids,
                cell_type=values,
                outcomes=y,
                genes=np.asarray(genes),
                models=np.asarray(list(p)),
                predictions=np.stack(list(p.values())),
            )
            if task == "mouse_primary":
                write_exclusive(prediction / f"{task}_permutations.json", perm)
            else:
                immutable_csv(
                    pd.concat(perm, ignore_index=True), prediction / f"{task}_permutations.csv"
                )
    (work / "test_access.jsonl").chmod(0o444)
    write_exclusive(
        work / "test_completed.json",
        dict(
            status="completed",
            plan_sha256=digest,
            timestamp=utc(),
            execution_count=1,
            artifacts=artifacts(root, [*prediction.iterdir(), work / "test_access.jsonl", lock]),
        ),
    )
    print("Exclusive test execution completed and prediction payloads sealed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("preflight", "freeze", "evaluate-test", "validate", "report")
    )
    parser.add_argument(
        "--mouse-prior-access-authorized",
        action="store_true",
        help="Freeze only with explicit authorization to accept prior mouse RNA access",
    )
    args = parser.parse_args()
    if args.mouse_prior_access_authorized and args.stage != "freeze":
        parser.error("Prior-access exception applies only at freeze")
    root = Path.cwd()
    for path in (WORK, OUT):
        (root / path).mkdir(exist_ok=True, parents=True)
    with threadpool_limits(limits=4):
        if args.stage == "preflight":
            preflight(root)
        elif args.stage == "freeze":
            freeze(root, args.mouse_prior_access_authorized)
        elif args.stage == "evaluate-test":
            evaluate(root)
        else:
            from cisreg.phase14_evidence import report, validate

            (validate if args.stage == "validate" else report)(root)


if __name__ == "__main__":
    main()
