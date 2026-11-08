"""Independent validation of Phase 3 fits, matching rows, isolation and prior artifacts."""

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from cisreg.analysis.stage2b import FrozenRNAProjection, load_reference
from cisreg.data.phase3_inputs import Phase3Inputs, TestContentGuard, target_arrays, test_file_stats
from cisreg.data.preprocess import log_normalize
from cisreg.models.phase3_baselines import TASKS, FeatureBatch
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase3 import code_state, locations


def validate(root, config, paths):
    guard = TestContentGuard(root)
    try:
        manifest = json.loads((paths["data"] / "experiment_manifest.json").read_text())
        assert artifacts_valid(root, manifest["prior_preservation"])
        assert test_file_stats(root) == manifest["test_file_stats"]
        assert manifest["code"] == code_state(root)
        assert (
            manifest["test_content_reads"] == 0 and not manifest["test_prediction_metrics_computed"]
        )
        assert not manifest["blocked_test_accesses"]
        frozen = json.loads((paths["data"] / "training_choices_freeze.json").read_text())
        assert frozen["status"] == "frozen_before_validation_access"
        assert frozen["validation_reads_at_freeze"] == frozen["test_reads"] == 0
        assert frozen["code"] == manifest["code"]
        assert artifacts_valid(root, frozen["artifacts"])
        names = manifest["selected_genes"]
        reader = Phase3Inputs(root)
        tables = {"train": reader.targets("train")}
        reader.frozen = True
        tables["validation"] = reader.targets("validation")
        arrays, ids, predictors = {}, {}, {}
        for partition, n in [("train", 3000), ("validation", 633)]:
            ids[partition], arrays[partition] = target_arrays(
                tables[partition], names, partition, expected_cells=n
            )
            filename = "training" if partition == "train" else "validation"
            predictors[partition] = np.load(
                paths["preprocessing"] / f"{filename}_predictors.npz", allow_pickle=False
            )
            z = predictors[partition]
            assert np.array_equal(z["ids"], ids[partition]) and np.array_equal(z["genes"], names)
            np.testing.assert_array_equal(z["current"], arrays[partition]["current_expression"])
            np.testing.assert_array_equal(z["pseudotime"], arrays[partition]["pseudotime"][:, 0])
            counts = reader.counts(ids[partition], "validation_check")
            current = log_normalize(counts, state="count_like")[
                :, reader.genes.get_indexer(names)
            ].toarray()
            np.testing.assert_allclose(current, z["current"], atol=1e-6, rtol=0)
            for context in ["excluded", "recovered"]:
                state = FrozenRNAProjection(
                    paths["preprocessing"] / f"final_{context}_features.npz"
                )
                np.testing.assert_allclose(
                    state.transform(counts, reader.genes), z[f"{context}_pcs"], atol=1e-5, rtol=0
                )
                fit_genes = state.state["feature_ids"][state.state["keep"]][state.state["hvg_mask"]]
                if context == "excluded":
                    assert not set(fit_genes) & set(names)
        assert not set(ids["train"]) & set(ids["validation"])
        assert np.array_equal(frozen["training_ids"], ids["train"])
        membership = (
            pd.read_csv(paths["preprocessing"] / "cv_membership.csv")
            .set_index("cell_id")
            .loc[ids["train"]]
        )
        folds = predictors["train"]["folds"]
        assert np.array_equal(membership.fold, folds)
        assert np.array_equal(folds, arrays["train"]["reference_fold"][:, 0])
        all_train = reader.partitions.index[
            reader.partitions.partition.eq("train")
            & reader.partitions.cell_type.isin(["TAC-1", "Hair Shaft-cuticle.cortex"])
        ]
        ledger = json.loads((paths["preprocessing"] / "fitting_ledger.json").read_text())
        assert len(ledger) == 10
        for entry in ledger:
            context, fold = entry["context"], entry["fold"]
            query = ids["train"][folds == fold]
            expected = set(all_train) - set(query)
            assert expected == set(entry["fit_ids"])
            assert set(query) == set(entry["excluded_query_ids"])
            state = np.load(
                paths["preprocessing"] / f"cv_{context}_{fold}_features.npz", allow_pickle=False
            )
            assert set(state["training_ids"]) == expected and not set(query) & set(
                state["training_ids"]
            )
            assert reader.partitions.loc[state["training_ids"]].partition.eq("train").all()
            if context == "excluded":
                assert not set(state["feature_ids"][state["keep"]]) & set(names)
        metrics = pd.read_csv(paths["tables"] / "per_gene_metrics.csv")
        summary = pd.read_csv(paths["tables"] / "baseline_metrics.csv")
        predictions = pd.read_parquet(paths["predictions"] / "validation_predictions.parquet")
        registry = json.loads((paths["data"] / "model_registry.json").read_text())
        assert len(registry) == len(metrics) == 260
        assert len(predictions) == 260 * 633
        assert set(predictions.cell_id) == set(ids["validation"])
        assert "M5" not in set(metrics.model)
        for experiment, count in [("primary", 120), ("full_reference", 120), ("recovered_PCA", 20)]:
            group = metrics[metrics.experiment.eq(experiment)]
            assert (
                len(group) == count
                and group.n_training.eq(3000).all()
                and group.n_validation.eq(633).all()
            )
            assert set(group.task) == set(TASKS) and set(group.gene_id) == set(names)
        cv = pd.read_parquet(paths["data"] / "cv_results.parquet")
        selected = pd.read_csv(paths["tables"] / "selected_configurations.csv")
        assert len(selected) == 140
        for row in selected.itertuples():
            if row.model == "M0":
                continue
            rows = cv[
                cv.gene_id.eq(row.gene_id)
                & cv.task.eq(row.task)
                & cv.model.eq(row.model)
                & cv.experiment.eq(row.experiment)
            ]
            recomputed = (
                rows[rows.fold.ne(-1)]
                .groupby(["alpha", "knots"])[["squared_error_sum", "n_query"]]
                .sum()
            )
            pooled = rows[rows.fold.eq(-1)].set_index(["alpha", "knots"])
            np.testing.assert_allclose(
                recomputed.squared_error_sum,
                pooled.loc[recomputed.index].squared_error_sum,
                atol=1e-10,
            )
            scores = (recomputed.squared_error_sum / recomputed.n_query).rename("mse").reset_index()
            minimum = scores.mse.min()
            best = scores[
                scores.mse <= minimum + config["tie_absolute"] + config["tie_relative"] * minimum
            ]
            best = best.sort_values(["knots", "alpha"], ascending=[True, False]).iloc[0]
            assert row.alpha == best.alpha and row.knots == best.knots
        identity_max = 0.0
        reference_config = json.loads((reader.base / "target_metadata.json").read_text())["config"][
            "reference"
        ]
        for table in tables.values():
            for fold, group in table[table.supported].groupby("reference_fold"):
                ref = load_reference(reader.base / f"reference_{int(fold)}.npz", reference_config)
                unique = group.drop_duplicates("cell_id").set_index("cell_id").sort_index()
                support, values, _, _ = ref.predict(unique.pseudotime, unique.branch, delta=0.1)
                assert support.supported.all()
                for j, gene in enumerate(names):
                    rows = group[group.gene_id.eq(gene)].set_index("cell_id").loc[unique.index]
                    error = max(
                        float(np.abs(values[:, j] - rows.future_expression).max()),
                        float(
                            np.abs(
                                values[:, j] - rows.current_expression - rows.delta_expression
                            ).max()
                        ),
                    )
                    identity_max = max(identity_max, error)
        assert identity_max <= 1e-12
        primary_config = selected[selected.experiment.eq("primary")].set_index(
            ["gene_id", "task", "model"]
        )
        sensitivity = pd.read_parquet(paths["data"] / "full_reference_sensitivity.parquet")
        reference = load_reference(reader.base / "reference_-1.npz", reference_config)
        support, future, _, _ = reference.predict(
            arrays["train"]["pseudotime"][:, 0], [reference.branch_] * 3000, delta=0.1
        )
        assert support.supported.all()
        for j, gene in enumerate(names):
            rows = sensitivity[sensitivity.gene_id.eq(gene)].set_index("cell_id").loc[ids["train"]]
            np.testing.assert_allclose(rows.future_expression, future[:, j], atol=1e-12, rtol=0)
            np.testing.assert_allclose(
                rows.delta_expression,
                future[:, j] - predictors["train"]["current"][:, j],
                atol=1e-12,
                rtol=0,
            )
        max_prediction_error = 0.0
        selected_cv_reproductions = 0
        for entry in registry:
            gene, task, model, experiment, context = [
                entry[k] for k in ["gene_id", "task", "model", "experiment", "context"]
            ]
            j = names.index(gene)
            with (paths["fitted_models"] / entry["filename"]).open("rb") as handle:
                fit = pickle.load(handle)
            assert np.array_equal(fit.training_ids_, ids["train"])
            numeric = np.load(
                (paths["fitted_models"] / entry["filename"]).with_suffix(".npz"), allow_pickle=False
            )
            for key, value in fit.numeric_state().items():
                np.testing.assert_array_equal(numeric[key], value)
            z = predictors["validation"]
            features = FeatureBatch(
                z["ids"], z["current"][:, j], z["pseudotime"], z[f"{context}_pcs"], "validation"
            )
            values = fit.predict(features)
            group = (
                predictions[
                    predictions.gene_id.eq(gene)
                    & predictions.task.eq(task)
                    & predictions.model.eq(model)
                    & predictions.experiment.eq(experiment)
                ]
                .set_index("cell_id")
                .loc[ids["validation"]]
            )
            max_prediction_error = max(
                max_prediction_error, float(np.abs(values - group.prediction).max())
            )
            y = arrays["validation"][task][:, j]
            np.testing.assert_array_equal(group.observed_inferred_target, y)
            expected = {
                "r2": r2_score(y, values),
                "mse": mean_squared_error(y, values),
                "mae": mean_absolute_error(y, values),
            }
            if np.ptp(values) > 0:
                expected |= {
                    "pearson": pearsonr(y, values).statistic,
                    "spearman": spearmanr(y, values).statistic,
                }
            actual = metrics[(metrics.filename == entry["filename"])].iloc[0]
            for key, value in expected.items():
                assert np.isclose(actual[key], value, rtol=1e-10, atol=1e-12)
            if experiment == "full_reference":
                original = primary_config.loc[(gene, task, model)]
                assert entry["alpha"] == original.alpha and entry["knots"] == original.knots
            train_z = predictors["train"]
            train = FeatureBatch(
                train_z["ids"],
                train_z["current"][:, j],
                train_z["pseudotime"],
                train_z[f"{context}_pcs"],
                "train",
            )
            # Check final scaler on training design; held-out rows cannot affect its moments.
            if model != "M0":
                design = fit.design(train)
                np.testing.assert_allclose(fit.scaler_.mean_, design.mean(axis=0), atol=1e-12)
            if experiment != "full_reference" and model != "M0":
                # Independently rebuild the winning CV design, scaler and ridge using sklearn.
                for fold in range(5):
                    train_mask, query = folds != fold, folds == fold
                    current, time = train.current[:, None], train.pseudotime[:, None]
                    if model == "M1":
                        design = current
                    elif model == "M2":
                        pc = np.load(
                            paths["preprocessing"] / f"cv_{context}_{fold}_scores.npz",
                            allow_pickle=False,
                        )
                        design = np.column_stack([current, pc["scores"]])
                    elif model == "M3-linear":
                        design = time
                    else:
                        spline = SplineTransformer(
                            n_knots=entry["knots"],
                            degree=3,
                            knots="quantile",
                            include_bias=False,
                            extrapolation="linear",
                        ).fit(time[train_mask])
                        design = spline.transform(time)
                        if model == "M4":
                            design = np.column_stack([design, current])
                    scaler = StandardScaler().fit(design[train_mask])
                    target = arrays["train"][task][:, j]
                    ridge = Ridge(alpha=entry["alpha"], solver="svd").fit(
                        scaler.transform(design[train_mask]), target[train_mask]
                    )
                    residual = ridge.predict(scaler.transform(design[query])) - target[query]
                    rows = cv[
                        cv.gene_id.eq(gene)
                        & cv.task.eq(task)
                        & cv.model.eq(model)
                        & cv.experiment.eq(experiment)
                        & cv.fold.eq(fold)
                        & cv.alpha.eq(entry["alpha"])
                        & cv.knots.eq(entry["knots"])
                    ]
                    assert len(rows) == 1 and np.isclose(
                        rows.squared_error_sum.iloc[0], residual @ residual, rtol=1e-10, atol=1e-10
                    )
                    selected_cv_reproductions += 1
        assert max_prediction_error <= 1e-12
        for row in summary.itertuples():
            rows = metrics[
                metrics.experiment.eq(row.experiment)
                & metrics.task.eq(row.task)
                & metrics.model.eq(row.model)
            ]
            assert row.n_genes == 10
            for column, expected in [
                ("mean_r2", rows.r2.mean()),
                ("median_r2", rows.r2.median()),
                ("mean_mse", rows.mse.mean()),
                ("mean_mae", rows.mae.mean()),
            ]:
                assert np.isclose(getattr(row, column), expected, atol=1e-12)
        assert len(list(paths["figures"].glob("*.png"))) == 9
        assert len(list(paths["figures"].glob("*.pdf"))) == 9
        assert all(
            p.stat().st_size <= 5 * 1024**2 for p in paths["results"].rglob("*") if p.is_file()
        )
        assert test_file_stats(root) == manifest["test_file_stats"] and not guard.blocked
        return {
            "status": "passed",
            "fitted_baseline_instances": 260,
            "genes": 10,
            "training_cells": 3000,
            "validation_cells": 633,
            "test_content_reads": 0,
            "test_metrics_computed": False,
            "selected_cv_fits_independently_reproduced": selected_cv_reproductions,
            "saved_prediction_max_absolute_error": max_prediction_error,
            "exact_identity_max_error": identity_max,
            "prior_artifacts_checksum_verified": len(manifest["prior_preservation"]),
            "test_payload_preservation": (
                "filesystem metadata unchanged; historical hashes recorded without payload reads"
            ),
            "validator_access_log": reader.log,
        }
    finally:
        guard.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/phase3.yaml"))
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    config = yaml.safe_load((root / args.config).read_text())
    paths = locations(root, config)
    with threadpool_limits(limits=min(4, config["execution"]["numerical_threads"])):
        result = validate(root, config, paths)
    output = paths["metrics"] / "phase3_validation.json"
    result["checks"] = json.loads(output.read_text()).get("checks", []) if output.exists() else []
    if args.checks:
        result["checks"] = []
        for command in [
            ["ruff", "check", "."],
            ["ruff", "format", "--check", "."],
            ["pytest"],
            ["pip", "check"],
        ]:
            completed = subprocess.run(
                [sys.executable, "-m", *command],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            result["checks"].append(
                {
                    "command": "python -m " + " ".join(command),
                    "returncode": completed.returncode,
                    "output": (completed.stdout + completed.stderr)[-16000:],
                }
            )
        if any(c["returncode"] for c in result["checks"]):
            result["status"] = "failed"
    write_json(output, result)
    print(json.dumps(result, indent=2))
    if result["status"] != "passed":
        sys.exit(1)


if __name__ == "__main__":
    main()
