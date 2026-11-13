"""Independent Phase 5A count, kinetic arithmetic, gate, isolation and output validation."""

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import read_elem

from cisreg.data.phase5a_inputs import Phase4Guard, SplicingInputs, verify_previous
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase5a import code_state, fingerprint, locations


def independent_slope(s, u, upper):
    """Reproduce pinned scVelo no-intercept trimming without calling its fit primitive."""
    scaled = s / np.maximum(s.max(axis=0), 1e-3) + u / np.maximum(u.max(axis=0), 1e-3)
    selected = scaled >= np.percentile(scaled, upper, axis=0)
    xx = np.sum(selected * s * s, axis=0)
    xy = np.sum(selected * s * u, axis=0)
    return np.divide(xy, xx, out=np.zeros_like(xy), where=xx > 0)


def validate(root, config, paths):
    manifest = json.loads((paths["data"] / "experiment_manifest.json").read_text())
    freeze = json.loads((paths["data"] / "training_choices_freeze.json").read_text())
    assert manifest["fingerprint"] == fingerprint(root, config, paths)
    assert manifest["code"] == freeze["code"] == code_state(root)
    assert freeze["validation_outcome_reads"] == freeze["test_reads"] == 0
    assert artifacts_valid(root, freeze["artifacts"])
    assert artifacts_valid(root, manifest["inputs"])
    verify_previous(root, manifest["previous_preservation"])
    assert manifest["test_measurement_reads"] == manifest["future_reference_reads"] == 0
    assert not manifest["ATAC_used_for_labels"] and not manifest["validation_model_selection"]
    reader = SplicingInputs(root, paths["raw"])
    original_ids = reader.selected_ids("train")
    eligibility = pd.read_csv(paths["data"] / "training_eligibility.csv").set_index("cell_id")
    assert eligibility.index.equals(original_ids)
    ids = eligibility.index[eligibility.eligible]
    s, u = reader.read(ids, purpose="fit")
    s_total = np.asarray(s.sum(axis=1)).ravel()
    u_total = np.asarray(u.sum(axis=1)).ravel()
    targets = reader.paired.targets
    assert len(targets) == 10 and ids.is_unique
    max_error = 0.0
    genewise = []
    for estimator, upper in [("primary", 95), ("p98", 98)]:
        data = np.load(paths["data"] / f"{estimator}_training_velocity.npz", allow_pickle=False)
        assert list(data["ids"]) == list(ids)
        genes = list(data["genes"])
        ix = reader.genes.get_indexer(genes)
        # Multiplication by the frozen row factor preserves percentile-boundary ties exactly.
        sn = s[:, ix].toarray().astype(float) * (10000 / s_total[:, None])
        un = u[:, ix].toarray().astype(float) * (10000 / u_total[:, None])
        np.testing.assert_allclose(data["S"], sn, atol=1e-10, rtol=1e-12)
        np.testing.assert_allclose(data["U"], un, atol=1e-10, rtol=1e-12)
        gamma = independent_slope(sn, un, upper)
        np.testing.assert_allclose(data["gamma"], gamma, atol=1e-12, rtol=1e-10)
        value = un - gamma * sn
        max_error = max(max_error, float(np.max(np.abs(value - data["velocity"]))))
        np.testing.assert_allclose(data["velocity"], value, atol=1e-9, rtol=1e-11)
        total = np.sum((un - un.mean(axis=0)) ** 2, axis=0)
        r2 = 1 - np.sum(value**2, axis=0) / total
        rng = np.random.default_rng(config["seed"])
        bootstrap = []
        for _ in range(config["velocity"]["bootstraps"]):
            sample = rng.integers(0, len(ids), size=len(ids))
            bootstrap.append(independent_slope(sn[sample], un[sample], upper))
        bootstrap = np.asarray(bootstrap)
        np.testing.assert_allclose(data["bootstrap_gamma"], bootstrap, atol=1e-11, rtol=1e-10)
        qc = pd.read_csv(paths["tables"] / f"{estimator}_velocity_QC.csv").set_index("gene_id")
        assert list(qc.index) == targets
        for j, gene in enumerate(genes):
            row = qc.loc[gene]
            sd = sn[:, j] > 0
            ud = un[:, j] > 0
            cv = bootstrap[:, j].std(ddof=1) / abs(bootstrap[:, j].mean())
            criteria = [
                sd.mean() >= 0.05,
                ud.mean() >= 0.05,
                sd.sum() >= 50,
                ud.sum() >= 50,
                (sd & ud).sum() >= 20,
                np.isfinite(gamma[j]) and gamma[j] > 0,
                np.isfinite(r2[j]) and r2[j] >= 0.01,
                np.isfinite(cv) and cv <= 0.50,
                np.isfinite(value[:, j]).all() and np.ptp(value[:, j]) > 0,
            ]
            assert bool(row.qualified) == all(criteria)
            np.testing.assert_allclose(
                [row.gamma, row.phase_portrait_r2, row.gamma_bootstrap_cv],
                [gamma[j], r2[j], cv],
                atol=1e-10,
                rtol=1e-10,
            )
            assert row.n_spliced_detected == sd.sum() and row.n_unspliced_detected == ud.sum()
            genewise.append({"estimator": estimator, "gene_id": gene, "QC_reproduced": True})
        for gene in set(targets) - set(genes):
            assert qc.loc[gene, "status"] == "unavailable" and not qc.loc[gene, "qualified"]
        with (paths["data"] / f"{estimator}_kinetics.pkl").open("rb") as f:
            kinetic = pickle.load(f)
        np.testing.assert_allclose(
            kinetic.transform(s, u, reader.genes), value, atol=1e-9, rtol=1e-11
        )
    ledger = json.loads((paths["data"] / "kinetic_scope_ledger.json").read_text())
    membership = pd.read_csv(paths["data"] / "CV_membership.csv").set_index("cell_id").loc[ids]
    primary = np.load(paths["data"] / "primary_training_velocity.npz", allow_pickle=False)
    sn, un = primary["S"], primary["U"]
    for entry in ledger:
        fit_ids = pd.Index(entry["fit_ids"])
        query_ids = pd.Index(entry["query_ids"])
        assert not fit_ids.isin(query_ids).any() and set(fit_ids) | set(query_ids) == set(ids)
        f = entry["fold"]
        assert membership.loc[query_ids, "fold"].eq(f).all()
        fit = ids.get_indexer(fit_ids)
        query = ids.get_indexer(query_ids)
        gamma = independent_slope(sn[fit], un[fit], 95 if entry["estimator"] == "primary" else 98)
        saved = np.load(paths["data"] / f"{entry['estimator']}_fold_{f}.npz", allow_pickle=False)
        np.testing.assert_allclose(saved["gamma"], gamma, atol=1e-12, rtol=1e-10)
        np.testing.assert_allclose(
            saved["query_velocity"], un[query] - gamma * sn[query], atol=1e-9, rtol=1e-11
        )
    dynamics = paths["data"] / "training_dynamical_state.h5ad"
    dynamic_error = None
    if dynamics.exists():
        with h5py.File(dynamics, "r") as f:
            var = read_elem(f["var"])
        saved = np.load(paths["data"] / "training_dynamical_velocity.npz", allow_pickle=False)
        # get_vars multiplies beta by scaling; get_reads divides U by the same scaling.
        value = un * var.fit_beta.to_numpy() - sn * var.fit_gamma.to_numpy()
        np.testing.assert_allclose(saved["velocity"], value, atol=1e-8, rtol=1e-10, equal_nan=True)
        mask = np.isfinite(value) & np.isfinite(saved["velocity"])
        dynamic_error = (
            float(np.max(np.abs(value[mask] - saved["velocity"][mask]))) if mask.any() else None
        )
    gate = manifest["gate"]
    qc = pd.read_csv(paths["tables"] / "primary_velocity_QC.csv")
    assert gate["n_qualified"] == int(qc.qualified.sum())
    assert not gate["automatic_threshold_relaxation"]
    metrics = pd.read_csv(paths["tables"] / "per_gene_metrics.csv")
    assert set(metrics.gene_id) == set(targets)
    if not manifest["validation_outcomes_read"]:
        if gate["status"] != "passed":
            assert gate["n_qualified"] < config["velocity"]["minimum_genes"]
        assert manifest["validation_outcomes_read"] is False
        expected_status = (
            "scientifically_blocked" if gate["status"] != "passed" else "not_requested"
        )
        assert metrics.status.eq(expected_status).all()
        assert metrics[["r2", "mse", "mae", "delta_r2_vs_V0"]].isna().all().all()
        assert not (paths["data"] / "validation_predictions.parquet").exists()
        assert not list(paths["data"].glob("*/models/*.pkl"))
        for entry in manifest["access_log"]:
            assert "validation" not in entry.get("partitions", {})
            assert entry.get("purpose") != "frozen_validation"
    else:
        # The supported branch must have exactly aligned validation-only finite predictions.
        predictions = pd.read_parquet(paths["data"] / "validation_predictions.parquet")
        assert predictions.partition.eq("validation").all()
        assert np.isfinite(predictions.prediction).all()
        assert not predictions.duplicated(
            ["estimator", "gene_id", "model", "replicate", "cell_id"]
        ).any()
        from sklearn.metrics import mean_squared_error, r2_score

        for _, row in metrics[metrics.status.eq("completed")].iterrows():
            group = predictions[
                predictions.estimator.eq(row.estimator)
                & predictions.gene_id.eq(row.gene_id)
                & predictions.model.eq(row.model)
                & predictions.replicate.eq(row.replicate)
            ]
            assert len(group) == row.n_validation
            np.testing.assert_allclose(
                [row.r2, row.mse],
                [
                    r2_score(group.observed_velocity, group.prediction),
                    mean_squared_error(group.observed_velocity, group.prediction),
                ],
            )
    for file in paths["results"].rglob("*"):
        if file.is_file():
            assert file.stat().st_size <= 5 * 1024**2, file.name
    assert len(list(paths["figures"].glob("*.pdf"))) == 5
    assert len(list(paths["figures"].glob("*.png"))) == 5
    verify_previous(root, manifest["previous_preservation"])
    return {
        "status": "passed",
        "fingerprint": manifest["fingerprint"],
        "scientific_status": manifest["status"],
        "selected_training_cells_validated": len(ids),
        "splicing_features": len(reader.genes),
        "frozen_genes_reported": 10,
        "measured_genes": len(primary["genes"]),
        "qualified_genes": gate["n_qualified"],
        "maximum_independent_velocity_error": max_error,
        "maximum_dynamical_reconstruction_error": dynamic_error,
        "bootstrap_reproducibility": "100 resamples per estimator independently reproduced",
        "kinetic_query_exclusion_scopes": len(ledger),
        "test_measurement_reads": 0,
        "validation_outcome_reads": int(manifest["validation_outcomes_read"]),
        "future_target_reads": 0,
        "previous_artifacts_preserved": True,
        "gene_QC_reproduction": genewise,
        "blocked_models_have_no_performance_values": gate["status"] != "passed",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase5a.yaml"))
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    config = yaml.safe_load((root / args.config).read_text())
    paths = locations(root, config)
    guard = Phase4Guard(root)
    try:
        record = validate(root, config, paths)
        if args.checks:
            record["checks"] = {}
            for name, command in [
                ("ruff_lint", ["ruff", "check", "."]),
                ("ruff_format", ["ruff", "format", "--check", "."]),
                ("pytest", ["pytest"]),
                ("pip_check", ["pip", "check"]),
            ]:
                result = subprocess.run(
                    [sys.executable, "-m", *command],
                    cwd=root,
                    text=True,
                    capture_output=True,
                    env=os.environ.copy(),
                )
                record["checks"][name] = {
                    "returncode": result.returncode,
                    "output": (result.stdout + result.stderr).replace(str(root), "<repository>"),
                }
                if result.returncode:
                    record["status"] = "failed"
        record["protected_payload_open_attempts"] = guard.blocked
        write_json(paths["metrics"] / "phase5a_validation.json", record)
        print(json.dumps(record, indent=2))
        if record["status"] != "passed":
            raise SystemExit(1)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
