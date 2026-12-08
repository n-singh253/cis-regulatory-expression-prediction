"""Execute the authorized mouse-only extension of the sealed Phase 14 plan."""

import argparse
import json
import runpy
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from cisreg import phase14_access as access
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase10_inputs import sha
from cisreg.phase1 import artifacts, artifacts_valid
from cisreg.phase14 import immutable_csv, save_prediction, verified_plan
from cisreg.phase14_access import PHASE13, WORK, mouse_history, mouse_ids, utc, write_exclusive
from cisreg.phase14_models import panel_registry, predict_panel, predict_primary

MOUSE_WORK = WORK / "qualified_mouse"
MOUSE_OUT = Path("results/phase14/qualified_mouse")
ADDENDUM = Path("configs/phase14_mouse_holdout_addendum.json")
ADDENDUM_SHA = "9928ce65538da436bffb15183061e89168b7a6363ad8bbc89d14c8df479e7754"
PROVENANCE = Path("reports/interim/phase14/mouse_holdout_provenance.md")
PROVENANCE_CHECK = Path("scripts/verify_mouse_holdout_provenance.py")
PANEL_CONFIG = Path("configs/phase13.yaml")
TASKS = ("mouse_primary", "mouse_panel")


def read(path):
    return json.loads(path.read_text())


def require(valid, message):
    if not valid:
        raise ValueError(message)


def human_evidence(root, digest):
    """Verify the human seals and derived tables without reopening human predictions."""
    parent = root / WORK
    seal = read(parent / "evidence_seal.json")
    require(
        seal["plan_sha256"] == digest and seal["status"] == "sealed_human_only",
        "Human evidence scope differs",
    )
    require(artifacts_valid(root, seal["evidence"]), "Sealed human evidence changed")
    manifest = read(root / "results/phase14/evidence_manifest.json")
    require(
        manifest["plan_sha256"] == digest and artifacts_valid(root, manifest["artifacts"]),
        "Human evidence table or figure changed",
    )
    completed = read(parent / "test_completed.json")
    require(
        completed["plan_sha256"] == digest and completed["execution_count"] == 1,
        "Human journal differs",
    )
    ledger = [json.loads(x) for x in (parent / "test_access.jsonl").read_text().splitlines()]
    require(
        [(x["dataset"], x["modality"]) for x in ledger] == [("human", "rna"), ("human", "atac")],
        "Original ledger contains unexpected reads",
    )
    stats = {}
    for name, record in completed["artifacts"].items():
        info = (root / name).stat()
        require(info.st_size == record["bytes"], f"Sealed human execution artifact size: {name}")
        stats[name] = [info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino]
        if not Path(name).is_relative_to(WORK / "predictions"):
            require(sha(root / name) == record["sha256"], f"Human execution ledger: {name}")
    return dict(seal_sha256=sha(parent / "evidence_seal.json"), execution_file_stats=stats)


def frozen_protocol(root):
    plan, digest = verified_plan(root)
    require(plan["authorized_datasets"] == ["human"], "Original plan must stay human-only")
    require(
        sha(root / ADDENDUM) == ADDENDUM_SHA and ADDENDUM_SHA in (root / PROVENANCE).read_text(),
        "Provenance addendum checksum differs",
    )
    addendum = read(root / ADDENDUM)
    require(
        addendum["classification"]
        == "A_historical_access_without_demonstrated_modeling_contamination"
        and not addendum["original_zero_prior_read_requirement_satisfied"],
        "Historical mouse qualification differs",
    )
    require(
        sha(root / PROVENANCE_CHECK) == addendum["verifier_sha256"],
        "Recorded provenance verifier changed",
    )
    require(
        addendum["verified_provenance"]["phase14_plan_sha256"] == digest,
        "Addendum points to another analysis plan",
    )
    cfg, decisions = plan["configuration"], plan["decisions"]
    protocol = addendum["frozen_protocol"]
    expected = dict(
        primary_models=cfg["mouse_primary_models"],
        secondary_models=cfg["mouse_panel_models"],
        permutation_seeds=cfg["permutation_seeds"],
        targets=decisions["target"],
        inclusion=decisions["eligibility"],
        predictor_RNA=decisions["predictor_RNA"],
        secondary_summary=plan["metrics"]["mouse_panel"],
        mouse_r2_variance_floor=cfg["mouse_r2_variance_floor"],
        panel_practical_delta_r2=cfg["panel_practical_delta_r2"],
    )
    require(all(protocol[k] == v for k, v in expected.items()), "Addendum changes a frozen setting")
    boot = protocol["mouse_bootstrap"]
    require(
        (boot["seed"], boot["replicates"])
        == (cfg["mouse_bootstrap_seed"], cfg["mouse_bootstrap_replicates"]),
        "Bootstrap settings differ",
    )
    require(
        sha(root / PANEL_CONFIG) == plan["artifacts"][str(PANEL_CONFIG)]["sha256"],
        "Phase 13 settings differ",
    )
    panel_settings = yaml.safe_load((root / PANEL_CONFIG).read_text())
    require(
        panel_settings["permutation_seeds"] == cfg["permutation_seeds"],
        "Expanded permutation seeds differ",
    )
    return plan, digest, addendum, panel_settings


def panels(plan):
    return {
        "mouse_primary": (
            plan["dry_run"]["mouse_primary"],
            plan["configuration"]["mouse_primary_models"],
        ),
        "mouse_panel": (
            plan["dry_run"]["mouse_panel"]["genes"],
            plan["configuration"]["mouse_panel_models"],
        ),
    }


def arrays(plan, panel_settings, root, reader, ids, rna, atac):
    return {
        "mouse_primary": predict_primary(root, rna, atac, reader, ids, plan["configuration"]),
        "mouse_panel": predict_panel(
            root, rna, atac, reader, ids, plan["dry_run"]["mouse_panel"], panel_settings
        ),
    }


def verify_permutations(ids, ledger, primary, seeds):
    if primary:
        rows = {row["seed"]: (row["ids"], row["sources"], row["labels"]) for row in ledger}
        require(len(rows) == len(ledger), "Duplicate primary control seed")
    else:
        rows = {
            seed: (frame.cell, frame.source_cell, frame.rna_state)
            for seed, frame in ledger.groupby("seed", sort=False)
        }
    require(set(rows) == set(seeds), "Control seed set differs")
    states = None
    for seed, (query, source, labels) in rows.items():
        np.testing.assert_array_equal(query, ids)
        labels = np.asarray(labels)
        if states is not None:
            np.testing.assert_array_equal(labels, states)
        states = labels
        expected = access_derangement(labels, seed)
        np.testing.assert_array_equal(source, np.asarray(ids)[expected])
        np.testing.assert_array_equal(labels, labels[expected])
        if not primary:
            np.testing.assert_array_equal(
                ledger.loc[ledger.seed.eq(seed), "source_state"], labels[expected]
            )


def access_derangement(labels, seed):
    # Verify the exact seed+salt, fitted-state membership, and bijection from saved query labels.
    from cisreg.features.phase4_atac import derangement

    return derangement(labels, np.arange(len(labels)), seed + 209458)


def validate_arrays(root, plan, settings, reader):
    """Run the frozen inference functions on permitted development cells, with no refits."""
    train, val = (plan["rosters"]["mouse"][s] for s in ("train", "validation"))
    require(mouse_ids(reader) == plan["rosters"]["mouse"], "Mouse frozen partition IDs differ")
    require(reader.targets == plan["dry_run"]["mouse_primary"], "Original ten-gene panel differs")
    require(
        panel_registry(root, plan["configuration"], train) == plan["dry_run"]["mouse_panel"],
        "Expanded checkpoint registry differs",
    )
    primary = root / WORK / "mouse_primary"
    with (
        np.load(primary / "rna.npz", allow_pickle=False) as rna,
        np.load(primary / "atac.npz", allow_pickle=False) as atac,
    ):
        np.testing.assert_array_equal(rna["fit_ids"], train)
        np.testing.assert_array_equal(atac["fit_ids"], train)
        np.testing.assert_array_equal(rna["feature_ids"], reader.genes)
        np.testing.assert_array_equal(rna["keep"], ~reader.genes.isin(reader.targets))
    context, transform, _, _ = joblib.load(root / PHASE13 / "panel/preprocessing.pkl")
    np.testing.assert_array_equal(context.ids_, train)
    np.testing.assert_array_equal(context.genes_, reader.genes)
    np.testing.assert_array_equal(
        context.keep_, ~reader.genes.isin(plan["dry_run"]["mouse_panel"]["genes"])
    )
    np.testing.assert_array_equal(transform.feature_ids_, reader.peaks)
    reader.frozen = True
    rna, atac = reader.read(val, purpose="frozen_validation")
    outputs = arrays(plan, settings, root, reader, val, rna, atac)
    for task, (ix, y, pred, ledger) in outputs.items():
        genes, models = panels(plan)[task]
        require(len(ix) == len(val) and set(pred) == set(models), f"{task}: development replay")
        require(
            y.shape == (len(val), len(genes))
            and all(p.shape == y.shape and np.isfinite(p).all() for p in pred.values()),
            f"{task}: development prediction identity",
        )
        verify_permutations(
            np.asarray(val)[ix],
            ledger if task == "mouse_primary" else pd.concat(ledger),
            task == "mouse_primary",
            plan["configuration"]["permutation_seeds"],
        )
    _, y, pred, _ = outputs["mouse_primary"]
    history = pd.read_csv(root / "results/phase4/tables/per_gene_metrics.csv")
    r0 = history[history.model.eq("R0")].set_index("gene_id").loc[reader.targets]
    np.testing.assert_allclose(r0.mse, ((pred["M-R0"] - y) ** 2).mean(axis=0), atol=1e-7)
    with np.load(root / PHASE13 / "panel/validation_predictions.npz", allow_pickle=False) as old:
        _, yy, pp, _ = outputs["mouse_panel"]
        np.testing.assert_array_equal(old["ids"], val)
        np.testing.assert_array_equal(old["y"], yy)
        keys = pd.MultiIndex.from_arrays(old["keys"].T)
        genes = plan["dry_run"]["mouse_panel"]["genes"]
        for label, pred in pp.items():
            name, strategy = label.split("/")
            cols = keys.get_indexer([(name, strategy, gene) for gene in genes])
            require((cols >= 0).all(), f"Archived panel missing {label}")
            np.testing.assert_allclose(old["predictions"][:, cols], pred, atol=5e-6)
    return outputs, reader.log


def preflight(root):
    from cisreg.phase14_mouse_report import smoke

    work = root / MOUSE_WORK
    require(
        not any(
            (work / n).exists() for n in ("freeze.json", "test_started.json", "test_access.jsonl")
        ),
        "Mouse preflight is already frozen or execution started",
    )
    plan, digest, addendum, settings = frozen_protocol(root)
    evidence = human_evidence(root, digest)
    checked = runpy.run_path(str(root / PROVENANCE_CHECK))["verify"]()
    require(checked == addendum["verified_provenance"], "Provenance reconstruction differs")
    reader = PairedMeasurements(root)
    require(len(plan["rosters"]["mouse"]["test"]) == 662, "Wrong mouse test size")
    dev, log = validate_arrays(root, plan, settings, reader)
    smoke(root, plan, reader, dev)
    require(human_evidence(root, digest) == evidence, "Human evidence changed during preflight")
    work.mkdir(parents=True, exist_ok=True)
    write_exclusive(
        work / "freeze.json",
        dict(
            status="qualified_mouse_preflight_passed",
            sealed_at=utc(),
            plan_sha256=digest,
            addendum_sha256=ADDENDUM_SHA,
            authorized_datasets=["mouse"],
            historical_mouse_access=mouse_history(root),
            human_evidence=evidence,
            development_access=log,
            model_counts={k: len(v[1]) for k, v in panels(plan).items()},
            code=artifacts(
                root,
                [root / "src/cisreg/phase14_mouse.py", root / "src/cisreg/phase14_mouse_report.py"],
            ),
        ),
    )
    print(f"Qualified mouse preflight passed. Freeze SHA-256 {sha(work / 'freeze.json')}")


def checked_freeze(root):
    plan, digest, _, settings = frozen_protocol(root)
    path = root / MOUSE_WORK / "freeze.json"
    seal = read(path)
    require(
        seal["status"] == "qualified_mouse_preflight_passed"
        and seal["plan_sha256"] == digest
        and seal["addendum_sha256"] == ADDENDUM_SHA
        and seal["authorized_datasets"] == ["mouse"],
        "Mouse preflight seal differs",
    )
    require(artifacts_valid(root, seal["code"]), "Qualified execution source changed")
    require(
        human_evidence(root, digest) == seal["human_evidence"], "Human evidence preservation failed"
    )
    require(
        mouse_history(root) == seal["historical_mouse_access"], "Historical access record differs"
    )
    return plan, settings, seal, sha(path)


def evaluate(root):
    work = root / MOUSE_WORK
    names = ("test_started.json", "test_access.jsonl", "test_completed.json", "predictions")
    if any((work / n).exists() for n in names):
        raise PermissionError("Qualified mouse evaluation already acquired, started, or sealed")
    plan, settings, seal, digest = checked_freeze(root)
    reader = PairedMeasurements(root)
    ids = plan["rosters"]["mouse"]["test"]
    require(mouse_ids(reader) == plan["rosters"]["mouse"], "Mouse roster changed")
    folder = work / "predictions"
    lock = work / "test_started.json"
    write_exclusive(
        lock,
        dict(
            plan_sha256=seal["plan_sha256"],
            addendum_sha256=ADDENDUM_SHA,
            freeze_sha256=digest,
            timestamp=utc(),
            authorized_datasets=["mouse"],
        ),
    )
    folder.mkdir()
    # Rebind only the journal directory of the frozen Phase 14 access mechanism.
    with patch.object(access, "WORK", MOUSE_WORK):
        rna, atac = access.read_mouse(root, reader, ids, lock)
    outputs = arrays(plan, settings, root, reader, ids, rna, atac)
    ledger = work / "test_access.jsonl"
    ledger.chmod(0o444)
    for task, (ix, y, predictions, controls) in outputs.items():
        genes, models = panels(plan)[task]
        matched = np.asarray(ids)[ix]
        perm = controls if task == "mouse_primary" else pd.concat(controls, ignore_index=True)
        verify_permutations(matched, perm, task == "mouse_primary", settings["permutation_seeds"])
        require(set(predictions) == set(models), f"Missing or surplus predictions: {task}")
        save_prediction(
            folder / f"{task}.npz",
            ids=matched,
            outcomes=y,
            genes=np.asarray(genes),
            models=np.asarray(models),
            predictions=np.stack([predictions[m] for m in models]),
            cell_type=reader.partitions.loc[matched].cell_type.to_numpy(str),
        )
        if task == "mouse_primary":
            write_exclusive(folder / f"{task}_permutations.json", perm)
        else:
            immutable_csv(perm, folder / f"{task}_permutations.csv")
    require(
        human_evidence(root, seal["plan_sha256"]) == seal["human_evidence"],
        "Human evidence drift during evaluation",
    )
    write_exclusive(
        work / "test_completed.json",
        dict(
            status="completed",
            execution_count=1,
            freeze_sha256=digest,
            plan_sha256=seal["plan_sha256"],
            addendum_sha256=ADDENDUM_SHA,
            timestamp=utc(),
            artifacts=artifacts(root, [lock, ledger, *folder.iterdir()]),
        ),
    )
    print("One mouse-only execution completed. Both prediction archives are sealed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "evaluate-test", "validate", "report"))
    args = parser.parse_args()
    root = Path.cwd()
    with threadpool_limits(limits=4):
        if args.stage == "preflight":
            preflight(root)
        elif args.stage == "evaluate-test":
            evaluate(root)
        else:
            from cisreg.phase14_mouse_report import report, validate

            (validate if args.stage == "validate" else report)(root)


if __name__ == "__main__":
    main()
