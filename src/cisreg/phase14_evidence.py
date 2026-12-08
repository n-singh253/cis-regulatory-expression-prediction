"""Independent scoring audit and report-ready Phase 14 evidence artifacts."""

import json

import numpy as np
import pandas as pd

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase13_mouse import read_json_file
from cisreg.phase14 import verified_plan
from cisreg.phase14_access import OUT, WORK, FinalHuman, human_history, mouse_ids
from cisreg.phase14_metrics import human_outputs, mouse_outputs


def checked_execution(root):
    plan, digest = verified_plan(root)
    work = root / WORK
    finished = read_json_file(work / "test_completed.json")
    started = read_json_file(work / "test_started.json")
    assert finished["plan_sha256"] == started["plan_sha256"] == digest
    assert started["authorized_datasets"] == plan["authorized_datasets"]
    assert finished["status"] == "completed" and finished["execution_count"] == 1
    assert artifacts_valid(root, finished["artifacts"])
    ledger = [json.loads(line) for line in (work / "test_access.jsonl").read_text().splitlines()]
    expected = {(d, m) for d in plan["authorized_datasets"] for m in ("rna", "atac")}
    assert (
        len(ledger) == len(expected)
        and {(row["dataset"], row["modality"]) for row in ledger} == expected
    )
    for item in ledger:
        assert item["partition"] == "test" and item["plan_sha256"] == digest
        assert item["ids"] == plan["rosters"][item["dataset"]]["test"]
        assert item["n_cells"] == len(set(item["ids"]))
        assert item["timestamp"] >= started["timestamp"] >= plan["frozen_at_utc"]
    return plan, digest, ledger


def human_independent(root, plan):
    folder = root / WORK / "predictions"
    tables = root / OUT / "human"
    data = pd.read_csv(folder / "human_cells.csv", index_col="cell_id")
    features = pd.read_csv(folder / "human_models.csv")
    reader = FinalHuman(root)
    for field in reader.meta:
        np.testing.assert_array_equal(data[field], reader.meta.loc[data.index, field])
    roster = plan["rosters"]["human"]
    assert set(data.index) <= set(roster["test"]) and set(data.DonorNumber) == {"donor9", "donor10"}
    assert human_history(root)["previous_test_measurement_reads"] == 0
    assert data.index.is_unique and features.shape[0] == 140
    assert not features.duplicated(["algorithm", "model", "gene", "seed"]).any()
    permutations = pd.read_csv(folder / "human_permutations.csv")
    assert permutations.source_state.eq(permutations.state).all()
    for _, rows in permutations.groupby("seed"):
        assert set(rows.cell_id) == set(rows.source_cell) == set(data.index)
        assert rows.cell_id.is_unique and rows.source_cell.is_unique
        np.testing.assert_array_equal(rows.donor, data.loc[rows.source_cell].DonorNumber)
    with np.load(folder / "human.npz", allow_pickle=False) as payload:
        np.testing.assert_array_equal(data.index, payload["ids"])
        np.testing.assert_array_equal(plan["dry_run"]["human"], payload["genes"])
        y = payload["outcomes"][:, pd.Index(payload["genes"]).get_indexer(features.gene)]
        pred = payload["predictions"]
    assert np.isfinite(y).all() and np.isfinite(pred).all()
    actual = pd.read_csv(tables / "per_gene.csv")
    floor = plan["configuration"]["human_r2_variance_floor"]
    rows = []
    for (axis, group), scored in actual.groupby(["axis", "group"], sort=False):
        pd.testing.assert_frame_equal(
            scored[["algorithm", "model", "gene", "seed"]].reset_index(drop=True), features
        )
        if axis == "pooled":
            take = np.ones(len(data), dtype=bool)
        elif axis == "donor_cell_type":
            donor, cell = group.split("/", 1)
            take = data.DonorNumber.eq(donor).to_numpy() & data.cell_type.eq(cell).to_numpy()
        else:
            take = (
                data[
                    {
                        "donor": "DonorNumber",
                        "cell_type": "cell_type",
                        "site": "Site",
                        "batch": "batch",
                    }[axis]
                ]
                .eq(group)
                .to_numpy()
            )
        assert take.sum() == scored.n_cells.iat[0]
        ss = np.sum((y[take] - pred[take]) ** 2, axis=0)
        tss = np.sum((y[take] - y[take].mean(axis=0)) ** 2, axis=0)
        r2 = 1 - ss / np.where((tss > floor * take.sum()) & (take.sum() > 1), tss, np.nan)
        np.testing.assert_allclose(scored.mse, ss / take.sum(), atol=1e-12)
        np.testing.assert_allclose(scored.r2, r2, atol=1e-12)
        if axis == "donor":
            rows.append(features.assign(donor=group, r2=r2))
    independent = pd.concat(rows, ignore_index=True)
    mr = independent.groupby(["model", "seed", "donor"]).r2.mean().groupby(["model", "seed"]).mean()
    exported = (
        pd.read_csv(tables / "models_full.csv")
        .query("axis=='donor_macro'")
        .set_index(["model", "seed"])
    )
    np.testing.assert_allclose(mr, exported.loc[mr.index].mean_r2, atol=1e-12)
    paired = pd.read_csv(tables / "paired_deltas.csv")
    index = ["axis", "group", "gene", "seed", "model"]
    reference = actual[actual.algorithm.eq("mlp")].set_index(index, verify_integrity=True)
    for metric in ("r2", "mse"):
        a = reference.loc[pd.MultiIndex.from_frame(paired[index]), metric].to_numpy()
        b_keys = paired[index].assign(model=paired.control)
        b = reference.loc[pd.MultiIndex.from_frame(b_keys), metric].to_numpy()
        np.testing.assert_allclose(paired[f"delta_{metric}"], a - b, atol=1e-12)
    return {
        "n_evaluated": len(data),
        "donor_counts": data.DonorNumber.value_counts().to_dict(),
        "matched_permutations": 2,
        "n_prediction_columns": len(features),
        "metrics_recomputed": True,
        "prior_Human_measurement_reads": 0,
    }


def mouse_independent(root, plan):
    reader = PairedMeasurements(root)
    ids = mouse_ids(reader)["test"]
    assert ids == plan["rosters"]["mouse"]["test"]
    result = {}
    for task in ("mouse_primary", "mouse_panel"):
        path = root / WORK / "predictions" / f"{task}.npz"
        with np.load(path, allow_pickle=False) as f:
            positions = pd.Index(ids).get_indexer(f["ids"])
            assert len(set(positions)) == len(positions) and min(positions) >= 0
            np.testing.assert_array_equal(f["cell_type"], reader.partitions.loc[f["ids"]].cell_type)
            names = (
                plan["dry_run"]["mouse_primary"]
                if task == "mouse_primary"
                else plan["dry_run"]["mouse_panel"]["genes"]
            )
            np.testing.assert_array_equal(f["genes"], names)
            y = f["outcomes"]
            predicts = f["predictions"]
            scored = pd.read_csv(root / OUT / task / "per_gene.csv")
            error = np.mean((predicts - y[None, :, :]) ** 2, axis=1)
            v = y.var(axis=0)
            r2 = 1 - error / np.where(
                v > plan["configuration"]["mouse_r2_variance_floor"], v, np.nan
            )
            np.testing.assert_allclose(scored.mse, error.ravel(), atol=1e-12)
            np.testing.assert_allclose(scored.r2, r2.ravel(), atol=1e-12)
            result[task] = {
                "n_evaluated": len(y),
                "genes": len(names),
                "model_families": len(f["models"]),
            }
            if task == "mouse_primary":
                permutations = read_json_file(path.with_name(f"{task}_permutations.json"))
                for row in permutations:
                    np.testing.assert_array_equal(row["ids"], f["ids"])
                    source = pd.Index(row["ids"]).get_indexer(row["sources"])
                    np.testing.assert_array_equal(np.sort(source), np.arange(len(positions)))
                    labels = np.asarray(row["labels"])
                    np.testing.assert_array_equal(labels[source], labels)
            else:
                perm = pd.read_csv(path.with_name(f"{task}_permutations.csv"))
                assert perm.rna_state.eq(perm.source_state).all()
                for _, group in perm.groupby("seed"):
                    assert group.cell.is_unique and group.source_cell.is_unique
                    assert set(group.cell) == set(group.source_cell) == set(f["ids"])
    return result


def validate(root):
    plan, digest, ledger = checked_execution(root)
    cfg = plan["configuration"]
    human_outputs(root, cfg)
    result = human_independent(root, plan)
    mouse = {"status": plan["mouse_disposition"], "test_reads": 0}
    if "mouse" in plan["authorized_datasets"]:
        mouse_outputs(root, cfg)
        mouse = mouse_independent(root, plan)
    write_json(
        root / OUT / "independent_validation.json",
        dict(
            status="passed_for_authorized_cohorts",
            plan_sha256=digest,
            human=result,
            mouse=mouse,
            test_ledger_entries=len(ledger),
            controlled_executions=1,
            prior_artifacts_verified=True,
            no_metric_refitting=True,
        ),
    )


def historical(root, out):
    folder = root / "results/phase9/inferred_downstream/tables"
    a = pd.read_csv(folder / "rna_baselines_and_circularity.csv")
    a = a[a.model.isin(["D-R0", "D-R1", "M1", "M3-spline", "M4"])].copy()
    a.assign(partition="historical_validation").to_csv(
        out / "phase9_inferred_summary.csv", index=False
    )
    faq = [
        (
            "Regulatory linking",
            "Smaller distal panels reduced the loss. Local effects were close to controls.",
            "results/phase7/regulatory_links/validation_checks.json",
        ),
        (
            "Structured fusion",
            "RNA-conditioned gating performed similarly to the baseline and controls.",
            "results/phase8/structured_cis/tables/aggregate_comparison.csv",
        ),
        (
            "Ridge regularization",
            "The shared grid changed little. Separate ATAC shrinkage mitigated the loss.",
            "results/phase13/ridge/summary.csv",
        ),
        (
            "Metacells",
            "Coverage rose after aggregation, with weak or negative matched ATAC effects.",
            "reports/interim/phase13/summary.md",
        ),
        (
            "Inferred downstream",
            "Global ATAC improved agreement with RNA-derived labels. Changes showed little gain.",
            "results/phase9/inferred_downstream/tables/rna_baselines_and_circularity.csv",
        ),
        (
            "RNA velocity",
            "The full recount and alternative estimators yielded zero qualifying genes.",
            "reports/interim/phase5c/recovery.md",
        ),
        (
            "Joint trajectory",
            "ATAC altered ranks. The joint trajectory failed stability and projection.",
            "reports/interim/phase12/summary.md",
        ),
    ]
    pd.DataFrame(faq, columns=["experiment", "finding", "source"]).to_csv(
        out / "secondary_evidence.csv", index=False
    )


def report(root):
    plan, digest, _ = checked_execution(root)
    out = root / OUT
    status = read_json_file(out / "independent_validation.json")
    if status["plan_sha256"] != digest or not status["status"].startswith("passed"):
        raise ValueError("Independent validation must pass before evidence generation")
    historical(root, out)
    from cisreg.phase14_figures import figures

    figures(root, out, plan)
    write_json(
        out / "evidence_manifest.json",
        dict(
            plan_sha256=digest,
            status="evidence_package_prepared",
            artifacts=artifacts(
                root,
                [p for p in out.rglob("*") if p.is_file() and p.name != "evidence_manifest.json"],
            ),
        ),
    )
