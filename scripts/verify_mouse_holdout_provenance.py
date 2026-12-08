"""Verify mouse holdout lineage using explicitly named provenance files only."""

import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

MOUSE = Path("data/interim/mouse_skin")
PHASE2B = MOUSE / "phase2b"
FINAL = Path("data/interim/phase14")
MEASURED_RUNS = {
    "phase4": MOUSE / "phase4/experiment_manifest.json",
    "phase6": Path("results/phase6/standard_mlp/experiment_manifest.json"),
    "phase7": Path("results/phase7/regulatory_links/experiment_manifest.json"),
    "phase8": Path("results/phase8/structured_cis/experiment_manifest.json"),
}
LINEAGE = {"TAC-1", "Hair Shaft-cuticle.cortex"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, context):
    if not condition:
        raise ValueError(context)


def check_access(records, context, allowed=("train", "validation")):
    for row in records:
        if "partition" in row:
            require(row["partition"] in allowed, f"{context}: unexpected partition")
        if "partitions" not in row:
            continue
        counts = row["partitions"]
        require(set(counts) <= set(allowed), f"{context}: unexpected measurement partitions")
        require(sum(counts.values()) == row["n_cells"], f"{context}: incorrect count")
        if row["purpose"] in {"fit", "reference_fit", "gene_selection"}:
            require(set(counts) == {"train"}, f"{context}: nontraining fit rows")


def roster(path):
    groups = {split: [] for split in ("train", "validation", "test")}
    seen = set()
    with path.open(newline="") as f:
        for record in csv.DictReader(f):
            cell = record["cell_id"]
            require(cell not in seen, "duplicate cell in original partition manifest")
            seen.add(cell)
            split = record["partition"]
            if split in groups and record["cell_type"] in LINEAGE:
                groups[split].append(cell)
    return {split: sorted(ids) for split, ids in groups.items()}


def check_cv(scopes, train, context):
    queries = []
    final = 0
    for scope in scopes:
        fit, query = set(scope["fit_ids"]), set(scope["query_ids"])
        require(len(fit) == len(scope["fit_ids"]), f"{context}: duplicate fit IDs")
        require(len(query) == len(scope["query_ids"]), f"{context}: duplicate query IDs")
        require(fit.isdisjoint(query) and fit | query == train, f"{context}: fold boundary")
        if scope["fold"] == -1:
            require(not query, f"{context}: final fit has query rows")
            final += 1
        else:
            require(bool(query), f"{context}: empty CV fold")
            queries.extend(query)
    require(final <= 1 and Counter(queries) == Counter(train), f"{context}: CV coverage")
    return len(scopes)


def verify():
    partition_path = MOUSE / "phase2/cell_partitions.csv"
    groups = roster(partition_path)
    sizes = {key: len(ids) for key, ids in groups.items()}
    require(sizes == {"train": 3083, "validation": 660, "test": 662}, "lineage counts")
    train = set(groups["train"])
    original = read(MOUSE / "phase2/phase2_result.json")
    require(original["targets"]["status"] == "scientifically_blocked", "Phase 2 target gate")
    check_access(original["access_log"], "Phase 2")
    recovery = read(Path("results/phase2a_recovery/metrics/recovery_results.json"))
    check_access(recovery["access_log"], "Phase 2A recovery", ("train",))
    require(recovery["test_partition_sha256"] == digest(partition_path), "Phase 2A roster hash")

    freeze_path = PHASE2B / "freeze_manifest.json"
    frozen = read(freeze_path)
    before_test = read(PHASE2B / "target_metadata.json")
    check_access(before_test["access_log"], "Phase 2B development")
    require(before_test["test_expression_accesses"] == 0, "Phase 2B development read test")
    require(frozen["training_ids"] == groups["train"], "Phase 2B training IDs")
    require(
        frozen["fitted_state"][str(partition_path)]["sha256"] == digest(partition_path),
        "Phase 2B roster hash",
    )
    for name in ("selected_genes.csv", "reference_folds.csv", "reference_ledger.json"):
        path = PHASE2B / name
        require(frozen["fitted_state"][str(path)]["sha256"] == digest(path), str(path))
    refs = read(PHASE2B / "reference_ledger.json")
    check_cv(
        [
            {
                "fold": row["reference_fold"],
                "fit_ids": row["reference_ids"],
                "query_ids": row["excluded_query_ids"],
            }
            for row in refs
        ],
        train,
        "Phase 2B kernel references",
    )
    completion = read(PHASE2B / "test_completion.json")
    journal = read(PHASE2B / "test_generation_started.json")
    require(
        completion["freeze_sha256"] == journal["freeze_sha256"] == digest(freeze_path),
        "Phase 2B journal/freeze identity",
    )
    require(
        completion["access_log"]
        == [
            {
                "purpose": "frozen_test_projection_and_current_expression_once",
                "n_cells": 662,
                "partitions": {"test": 662},
                "training_frozen": True,
            }
        ],
        "Phase 2B post-freeze raw RNA read",
    )
    checked = read(Path("results/phase2b/metrics/validation.json"))
    require(
        checked["scope"] == "complete"
        and checked["status"] == "passed"
        and not checked["test_outcome_distributions_inspected"],
        "Phase 2B technical validator",
    )
    phase3 = read(MOUSE / "phase3/experiment_manifest.json")
    require(
        phase3["historical_test_artifact_hashes"] == completion["artifacts"],
        "historical test hashes differ between manifests",
    )
    require(
        phase3["test_content_reads"] == 0 and not phase3["test_prediction_metrics_computed"],
        "Phase 3 supervised execution",
    )
    check_access(phase3["access_log"], "Phase 3")

    for name, file in MEASURED_RUNS.items():
        run = read(file)
        require(run["test_measurement_reads"] == run["future_target_reads"] == 0, name)
        check_access(run["access_log"], name)
    fit_counts = {}
    for name in ("rna", "atac"):
        path = MOUSE / f"phase4/preprocessing/{name}_fitting_ledger.json"
        scopes = read(path)
        require(
            scopes
            and all(
                0 < len(set(s["fit_ids"])) == len(s["fit_ids"]) and set(s["fit_ids"]) <= train
                for s in scopes
            ),
            f"Phase 4 {name} fit scope",
        )
        fit_counts[name] = len(scopes)
    phase9 = read(Path("results/phase9/inferred_downstream/experiment_manifest.json"))
    require(phase9["test_measurement_reads"] == 0, "Phase 9 measurement reads")
    check_access(phase9["count_access_log"], "Phase 9")
    require(
        not set(phase9["phase2b_artifacts"]) & set(completion["artifacts"]),
        "Phase 9 recorded a Phase 2B test dependency",
    )
    for name in ("training", "validation"):
        require(
            str(PHASE2B / f"{name}_targets.parquet") in phase9["phase2b_artifacts"],
            f"Phase 9 {name} dependency missing",
        )

    phase5a = read(MOUSE / "phase5a/experiment_manifest.json")
    require(phase5a["test_measurement_reads"] == 0, "Phase 5A measurement reads")
    check_access(phase5a["access_log"], "Phase 5A")
    recount = read(Path("data/interim/phase11/recount_alignment_ledger.json"))
    require(
        recount["partition"] == "train" and recount["protected_counted_cells"] == 0,
        "Phase 11 protected read counting",
    )
    check_access(
        read(Path("data/interim/phase11/kinetic_measurement_ledger.json")), "Phase 11", ("train",)
    )
    phase12 = read(Path("data/interim/phase12/trajectory_freeze.json"))
    require(phase12["train_ids"] == groups["train"], "Phase 12 training membership")
    check_access(phase12["counts_access"], "Phase 12", ("train",))
    phase13 = read(Path("results/phase13/validation.json"))
    require(
        phase13["status"] == "passed" and phase13["protected_test_measurements_accessed"] == 0,
        "Phase 13 validation",
    )
    ridge = read(Path("data/interim/phase13/ridge/training_freeze.json"))
    require(ridge["details"]["fit_ids"] == groups["train"], "Phase 13 ridge membership")
    check_access(ridge["measurements"], "Phase 13 ridge", ("train",))
    panel_path = Path("data/interim/phase13/panel/training_freeze.json")
    panel = read(panel_path)
    require(panel["fit_ids"] == groups["train"], "Phase 13 panel membership")
    require(len(set(panel["allowed_gene_panel"])) == 250, "Phase 13 fixed gene panel")
    panel_table = Path("results/phase13/panel/frozen_panel.csv")
    with panel_table.open(newline="") as f:
        genes = [row["gene"] for row in csv.DictReader(f)]
    require(genes == panel["allowed_gene_panel"], "Phase 13 panel table versus freeze")
    check_access(panel["training_measurements"], "Phase 13 panel", ("train",))
    panel_scopes = check_cv(panel["folds"], train, "Phase 13 panel")

    plan_path = FINAL / "plan.json"
    plan = read(plan_path)
    plan_hash = digest(plan_path)
    require(plan_hash == read(FINAL / "plan_seal.json")["sha256"], "Phase 14 plan hash")
    require(
        plan["rosters"]["mouse"] == groups and plan["authorized_datasets"] == ["human"],
        "Phase 14 roster or authorized cohorts",
    )
    require(
        plan["artifacts"][str(PHASE2B / "test_completion.json")]["sha256"]
        == digest(PHASE2B / "test_completion.json"),
        "historical access record hash",
    )
    require(
        plan["artifacts"][str(panel_path)]["sha256"] == digest(panel_path),
        "Phase 14 panel training freeze hash",
    )
    require(
        plan["dry_run"]["mouse_panel"]["genes"] == panel["allowed_gene_panel"]
        and plan["dry_run"]["mouse_primary"] == frozen["selected_genes"],
        "Phase 14 panel identity",
    )
    for checkpoint in plan["dry_run"]["mouse_panel"]["checkpoints"].values():
        require(
            plan["artifacts"][checkpoint] == panel["checkpoints"][checkpoint],
            f"Phase 13 and Phase 14 recorded panel checkpoint hashes: {checkpoint}",
        )
    primary_path = FINAL / "mouse_primary/training_membership.json"
    require(
        plan["artifacts"][str(primary_path)]["sha256"] == digest(primary_path),
        "Phase 14 primary training membership hash",
    )
    primary = read(primary_path)
    primary_scopes = check_cv(primary["blocks"], train, "Phase 14 primary")
    check_access(plan["dry_run"]["mouse_development_access"], "Phase 14 preflight")
    require(
        read(FINAL / "test_started.json")["authorized_datasets"] == ["human"],
        "Phase 14 execution scope",
    )
    require(
        read(FINAL / "test_completed.json")["plan_sha256"] == plan_hash, "Phase 14 completion seal"
    )
    seal = read(FINAL / "evidence_seal.json")
    require(
        seal["status"] == "sealed_human_only" and seal["plan_sha256"] == plan_hash,
        "Phase 14 evidence scope",
    )
    for path in (
        FINAL / "plan_seal.json",
        FINAL / "test_completed.json",
        Path("results/phase14/evidence_manifest.json"),
    ):
        require(digest(path) == seal["evidence"][str(path)]["sha256"], f"evidence hash: {path}")

    return {
        "phase14_plan_sha256": plan_hash,
        "phase2b_freeze_sha256": completion["freeze_sha256"],
        "roster_sha256": digest(partition_path),
        "lineage_roster_counts": sizes,
        "phase2b_logged_raw_test_reads": len(completion["access_log"]),
        "phase2b_cells_projected": completion["test_cells"],
        "phase2b_cells_reliably_projected": completion["reliable_cells"],
        "phase2b_archived_artifact_records": completion["artifacts"],
        "phase4_preprocessing_fit_scopes": fit_counts,
        "phase13_panel_training_cv_scopes": panel_scopes,
        "phase14_mouse_primary_training_scopes": primary_scopes,
        "phase14_authorized_datasets": plan["authorized_datasets"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
