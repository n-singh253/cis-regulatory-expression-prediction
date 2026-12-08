"""Re-audit Phase 14 sealed predictions using string donor identifiers.

The frozen validator inferred numeric DonorID values when reading CSV. This
revision changes the metadata parsing and checks donor and permutation-seed
identity. It does not read either cohort's protected measurements.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from cisreg.phase1 import write_json
from cisreg.phase14_access import OUT, WORK, FinalHuman, human_history
from cisreg.phase14_evidence import checked_execution, mouse_independent
from cisreg.phase14_metrics import human_outputs, mouse_outputs


def human_independent(root, plan):
    folder = root / WORK / "predictions"
    tables = root / OUT / "human"
    data = pd.read_csv(folder / "human_cells.csv", index_col="cell_id", dtype=str)
    features = pd.read_csv(folder / "human_models.csv")
    reader = FinalHuman(root)
    for field in reader.meta:
        np.testing.assert_array_equal(data[field], reader.meta.loc[data.index, field])
    roster = plan["rosters"]["human"]
    assert set(data.index) <= set(roster["test"]) and set(data.DonorNumber) == {"donor9", "donor10"}
    assert human_history(root)["previous_test_measurement_reads"] == 0
    for split in ("train", "validation"):
        assert set(data.DonorNumber).isdisjoint(reader.meta.loc[roster[split], "DonorNumber"])
    assert data.index.is_unique and features.shape[0] == 140
    assert not features.duplicated(["algorithm", "model", "gene", "seed"]).any()
    permutations = pd.read_csv(folder / "human_permutations.csv")
    assert permutations.source_state.eq(permutations.state).all()
    assert set(permutations.seed) == set(plan["configuration"]["permutation_seeds"])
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
    actual = pd.read_csv(tables / "per_gene.csv", dtype={"group": str})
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
        "prior_human_measurement_reads": 0,
    }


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
            audit_revision={
                "path": str(Path(__file__).resolve().relative_to(root)),
                "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "change": "Preserve identifier strings in CSV and check donor and seed identity",
            },
        ),
    )


if __name__ == "__main__":
    validate(Path.cwd())
    print("Independent audit of sealed predictions passed.")
