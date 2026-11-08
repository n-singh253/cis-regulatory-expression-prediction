"""Training-selected RNA baselines and validation-only inferred-label agreement."""

import argparse
import hashlib
import json
import logging
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from cisreg.analysis.stage2b import BRANCH, FrozenRNAProjection, load_reference
from cisreg.data.phase3_inputs import (
    PLANNING_EXCEPTION,
    Phase3Inputs,
    TestContentGuard,
    source_snapshot,
    target_arrays,
    test_file_stats,
)
from cisreg.data.preprocess import log_normalize
from cisreg.evaluation.phase3_metrics import model_comparison, regression_metrics, summarize_metrics
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.models.phase3_baselines import (
    MODELS,
    TASKS,
    BaselineRegressor,
    FeatureBatch,
    choose_parameters,
)
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase2 import versions

LOG = logging.getLogger(__name__)


def locations(root, config):
    paths = {key: (root / value).resolve() for key, value in config["paths"].items()}
    expected = {"data": root / "data/interim/mouse_skin/phase3", "results": root / "results/phase3"}
    for key, base in expected.items():
        if not paths[key].is_relative_to(base):
            raise ValueError("Outputs must stay inside the separate Phase 3 directories")
    if paths["report"].parent != root / "reports/interim" or not paths["report"].name.startswith(
        "phase3"
    ):
        raise ValueError("Phase 3 report cannot overwrite previous phases")
    for key in ["figures", "tables", "metrics"]:
        paths[key] = paths["results"] / key
    for key in ["fitted_models", "preprocessing", "predictions"]:
        paths[key] = paths["data"] / key
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def code_state(root):
    files = list((root / "src/cisreg").rglob("*.py")) + list((root / "tests").glob("*.py"))
    files += [
        root / "scripts/validate_phase3_outputs.py",
        root / "configs/phase3.yaml",
        root / "pyproject.toml",
    ]
    return artifacts(root, files)


def fingerprint(config, sources, code):
    return hashlib.sha256(
        json.dumps(
            {"config": config, "sources": sources, "code": code, "versions": versions()},
            sort_keys=True,
        ).encode()
    ).hexdigest()


def feature_batch(ids, arrays, pcs, gene_index, partition):
    return FeatureBatch(
        ids.to_numpy(dtype=str),
        arrays["current_expression"][:, gene_index],
        arrays["pseudotime"][:, 0],
        pcs,
        partition,
    )


def prepare_training(reader, training_table, names, config, paths):
    ids, arrays = target_arrays(training_table, names, "train", expected_cells=3000)
    all_ids = reader.partitions.index[
        reader.partitions.partition.eq("train")
        & reader.partitions.cell_type.isin(config["populations"])
    ].sort_values()
    if len(all_ids) != 3083 or not ids.isin(all_ids).all():
        raise ValueError("Recovered training population changed")
    counts = reader.counts(all_ids, "fit")
    # Conservative upper bound for sparse copies, sequential fitting, and small dense scores.
    sparse_bytes = counts.data.nbytes + counts.indices.nbytes + counts.indptr.nbytes
    estimated_bytes = 12 * sparse_bytes + len(all_ids) * config["rna"]["n_components"] * 8 * 20
    if estimated_bytes > config["execution"]["memory_budget_gib"] * 1024**3:
        raise MemoryError("Required feature fitting exceeds the configured working-memory budget")
    positions = all_ids.get_indexer(ids)
    measured = log_normalize(counts, state="count_like")[
        :, reader.genes.get_indexer(names)
    ].toarray()
    np.testing.assert_allclose(measured[positions], arrays["current_expression"], atol=1e-6, rtol=0)
    saved_folds = pd.read_csv(
        reader.base / "reference_folds.csv", index_col="cell_id"
    ).reference_fold
    folds = saved_folds.loc[ids].to_numpy(dtype=int)
    if not np.array_equal(folds, arrays["reference_fold"][:, 0]) or set(folds) != set(range(5)):
        raise ValueError("Frozen reference-fold membership differs")
    populations = reader.partitions.loc[ids, "cell_type"]
    fold_counts = pd.crosstab(folds, populations.to_numpy())
    if (fold_counts == 0).any().any():
        raise ValueError("A training fold lacks population coverage")
    pd.DataFrame({"cell_id": ids, "fold": folds, "cell_type": populations.to_numpy()}).to_csv(
        paths["preprocessing"] / "cv_membership.csv", index=False
    )
    states = {
        "excluded": reader.base / "exclusion_features.npz",
        "recovered": reader.root
        / "data/interim/mouse_skin/phase2a_recovery"
        / BRANCH
        / "training_features.npz",
    }
    final_pcs, fold_pcs, fitting_ledger, contribution = {}, {}, [], []
    for context, path in states.items():
        frozen = FrozenRNAProjection(path)
        if not np.array_equal(frozen.state["training_ids"], all_ids):
            raise ValueError("Saved PCA training IDs do not match recovery")
        np.savez_compressed(
            paths["preprocessing"] / f"final_{context}_features.npz", **frozen.state
        )
        scores = frozen.transform(counts, reader.genes)
        final_pcs[context] = scores[positions]
        selected = set(frozen.state["feature_ids"][frozen.state["keep"]][frozen.state["hvg_mask"]])
        if context == "excluded" and selected.intersection(names):
            raise ValueError("Primary PCA includes target genes")
        contribution += [
            {"context": context, "gene_id": g, "contributes_to_PCA": g in selected} for g in names
        ]
        fold_pcs[context] = {}
        for fold in range(5):
            query_ids = ids[folds == fold]
            mask = ~all_ids.isin(query_ids)
            LOG.info(
                "Fitting %s PCA without CV fold %s (%s fit cells)", context, fold, int(mask.sum())
            )
            features = TrainingRNAFeatures(
                n_hvg=config["rna"]["n_hvg"],
                n_components=config["rna"]["n_components"],
                seed=config["seed"],
                excluded_genes=names if context == "excluded" else (),
            ).fit(counts[mask], reader.genes, all_ids[mask])
            features.save(paths["preprocessing"] / f"cv_{context}_{fold}_features.npz")
            local_scores = features.transform(counts[positions], reader.genes)
            fold_pcs[context][fold] = local_scores
            np.savez_compressed(
                paths["preprocessing"] / f"cv_{context}_{fold}_scores.npz",
                ids=ids.to_numpy(dtype=str),
                scores=local_scores,
            )
            fitting_ledger.append(
                {
                    "context": context,
                    "fold": fold,
                    "fit_ids": all_ids[mask].tolist(),
                    "excluded_query_ids": query_ids.tolist(),
                }
            )
    np.savez_compressed(
        paths["preprocessing"] / "training_predictors.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(names),
        current=arrays["current_expression"],
        pseudotime=arrays["pseudotime"][:, 0],
        excluded_pcs=final_pcs["excluded"],
        recovered_pcs=final_pcs["recovered"],
        folds=folds,
    )
    write_json(paths["preprocessing"] / "fitting_ledger.json", fitting_ledger)
    pd.DataFrame(contribution).to_csv(paths["tables"] / "pca_target_contributions.csv", index=False)
    write_json(
        paths["metrics"] / "resource_estimate.json",
        {
            "working_estimate_bytes": estimated_bytes,
            "budget_gib": config["execution"]["memory_budget_gib"],
            "full_cell_by_gene_densification": False,
            "feature_fit_training_cells": len(all_ids),
            "label_fit_training_cells": len(ids),
        },
    )
    return ids, arrays, final_pcs, fold_pcs, folds


def exact_identity(table, reader, reference_config):
    rows = []
    for fold, group in table[table.supported].groupby("reference_fold"):
        model = load_reference(reader.base / f"reference_{int(fold)}.npz", reference_config)
        cells = group.drop_duplicates("cell_id").set_index("cell_id").sort_index()
        support, future, _, _ = model.predict(cells.pseudotime, cells.branch, delta=0.1)
        if not support.supported.all():
            raise ValueError("Saved supported target cannot be reconstructed")
        for j, gene in enumerate(model.gene_ids_):
            observed = group[group.gene_id.eq(gene)].set_index("cell_id").loc[cells.index]
            future_error = float(np.abs(future[:, j] - observed.future_expression).max())
            change_error = float(
                np.abs(future[:, j] - observed.current_expression - observed.delta_expression).max()
            )
            if max(future_error, change_error) > 1e-12:
                raise ValueError("Exact-construction identity failed")
            rows.append(
                {
                    "partition": str(observed.partition.iloc[0]),
                    "gene_id": str(gene),
                    "reference_fold": int(fold),
                    "n_cells": len(cells),
                    "future_max_absolute_error": future_error,
                    "change_max_absolute_error": change_error,
                    "interpretation": "construction identity; not a learned prediction",
                }
            )
    return rows


def fit_models(reader, ids, arrays, pcs, fold_pcs, folds, names, config, paths):
    reference_config = json.loads((reader.base / "target_metadata.json").read_text())["config"][
        "reference"
    ]
    reference = load_reference(reader.base / "reference_-1.npz", reference_config)
    support, future, _, _ = reference.predict(
        arrays["pseudotime"][:, 0], [BRANCH] * len(ids), delta=0.1
    )
    if not support.supported.all() or not np.array_equal(reference.gene_ids_, names):
        raise ValueError("Full-reference sensitivity does not support identical training rows")
    full_targets = {
        "future_expression": future,
        "delta_expression": future - arrays["current_expression"],
    }
    sensitivity = []
    for j, gene in enumerate(names):
        sensitivity.append(
            pd.DataFrame(
                {
                    "cell_id": ids,
                    "gene_id": gene,
                    "future_expression": future[:, j],
                    "delta_expression": full_targets["delta_expression"][:, j],
                    "primary_future_expression": arrays["future_expression"][:, j],
                    "reference_fold": -1,
                    "reference_provenance": "frozen full-training reference_-1.npz",
                }
            )
        )
    pd.concat(sensitivity, ignore_index=True).to_parquet(
        paths["data"] / "full_reference_sensitivity.parquet", index=False, compression="zstd"
    )
    configs, all_cv, registry, mismatch = [], [], [], []
    for j, gene in enumerate(names):
        difference = future[:, j] - arrays["future_expression"][:, j]
        mismatch.append(
            {
                "gene_id": gene,
                "n_training": len(ids),
                "mean_absolute_difference": float(np.abs(difference).mean()),
                "root_mean_squared_difference": float(np.sqrt(np.mean(difference**2))),
                "max_absolute_difference": float(np.abs(difference).max()),
            }
        )
        for task in TASKS:
            LOG.info("Training baselines for %s / %s", gene, task)
            for model in MODELS:
                features = feature_batch(ids, arrays, pcs["excluded"], j, "train")
                chosen, cv = choose_parameters(
                    model, features, arrays[task][:, j], folds, fold_pcs["excluded"], config
                )
                if len(cv):
                    all_cv.append(
                        cv.assign(gene_id=gene, task=task, model=model, experiment="primary")
                    )
                configs.append(
                    {
                        "gene_id": gene,
                        "task": task,
                        "model": model,
                        "experiment": "primary",
                        **chosen,
                    }
                )
                for experiment, target in [
                    ("primary", arrays[task][:, j]),
                    ("full_reference", full_targets[task][:, j]),
                ]:
                    fitted = BaselineRegressor(model, **chosen).fit(features, target)
                    registry.append(
                        save_model(paths, fitted, gene, task, model, experiment, "excluded", chosen)
                    )
            features = feature_batch(ids, arrays, pcs["recovered"], j, "train")
            chosen, cv = choose_parameters(
                "M2", features, arrays[task][:, j], folds, fold_pcs["recovered"], config
            )
            all_cv.append(
                cv.assign(gene_id=gene, task=task, model="M2", experiment="recovered_PCA")
            )
            configs.append(
                {
                    "gene_id": gene,
                    "task": task,
                    "model": "M2",
                    "experiment": "recovered_PCA",
                    **chosen,
                }
            )
            fitted = BaselineRegressor("M2", **chosen).fit(features, arrays[task][:, j])
            registry.append(
                save_model(paths, fitted, gene, task, "M2", "recovered_PCA", "recovered", chosen)
            )
    pd.concat(all_cv, ignore_index=True).to_parquet(
        paths["data"] / "cv_results.parquet", index=False, compression="zstd"
    )
    pd.DataFrame(configs).to_csv(paths["tables"] / "selected_configurations.csv", index=False)
    pd.DataFrame(mismatch).to_csv(paths["tables"] / "reference_label_mismatch.csv", index=False)
    write_json(paths["data"] / "model_registry.json", registry)
    files = list(paths["fitted_models"].glob("*")) + list(paths["preprocessing"].glob("*"))
    files += [
        paths["data"] / "model_registry.json",
        paths["tables"] / "selected_configurations.csv",
        paths["data"] / "cv_results.parquet",
    ]
    write_json(
        paths["data"] / "training_choices_freeze.json",
        {
            "status": "frozen_before_validation_access",
            "config": config,
            "code": code_state(reader.root),
            "versions": versions(),
            "training_ids": ids.tolist(),
            "selected_genes": names,
            "configurations": configs,
            "artifacts": artifacts(reader.root, files),
            "validation_reads_at_freeze": 0,
            "test_reads": 0,
        },
    )
    return registry, reference_config


def save_model(paths, fitted, gene, task, model, experiment, context, chosen):
    stem = f"{experiment}__{task}__{gene}__{model}"
    path = paths["fitted_models"] / f"{stem}.pkl"
    with path.open("wb") as handle:
        pickle.dump(fitted, handle, protocol=5)
    np.savez_compressed(path.with_suffix(".npz"), **fitted.numeric_state())
    return {
        "gene_id": gene,
        "task": task,
        "model": model,
        "experiment": experiment,
        "context": context,
        "filename": path.name,
        "n_training": len(fitted.training_ids_),
        "current_expression_coefficient": fitted.current_coefficient(),
        **chosen,
    }


def evaluate(reader, registry, names, config, paths):
    frozen = json.loads((paths["data"] / "training_choices_freeze.json").read_text())
    if not artifacts_valid(reader.root, frozen["artifacts"]):
        raise ValueError("Training choices changed before validation")
    if frozen["code"] != code_state(reader.root) or frozen["versions"] != versions():
        raise ValueError("Frozen methodology changed before validation")
    reader.frozen = True
    table = reader.targets("validation")
    ids, arrays = target_arrays(table, names, "validation", expected_cells=633)
    if np.intersect1d(ids, frozen["training_ids"]).size:
        raise ValueError("Training/validation IDs overlap")
    counts = reader.counts(ids, "validation_transform")
    measured = log_normalize(counts, state="count_like")[
        :, reader.genes.get_indexer(names)
    ].toarray()
    np.testing.assert_allclose(measured, arrays["current_expression"], atol=1e-6, rtol=0)
    pcs = {
        context: FrozenRNAProjection(
            paths["preprocessing"] / f"final_{context}_features.npz"
        ).transform(counts, reader.genes)
        for context in ["excluded", "recovered"]
    }
    np.savez_compressed(
        paths["preprocessing"] / "validation_predictors.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(names),
        current=arrays["current_expression"],
        pseudotime=arrays["pseudotime"][:, 0],
        excluded_pcs=pcs["excluded"],
        recovered_pcs=pcs["recovered"],
    )
    metrics, predictions = [], []
    for entry in registry:
        gene, task, model = entry["gene_id"], entry["task"], entry["model"]
        j = names.index(gene)
        features = feature_batch(ids, arrays, pcs[entry["context"]], j, "validation")
        with (paths["fitted_models"] / entry["filename"]).open("rb") as handle:
            fitted = pickle.load(handle)
        predicted = fitted.predict(features)
        values = regression_metrics(arrays[task][:, j], predicted)
        metrics.append(entry | values)
        predictions.append(
            pd.DataFrame(
                {
                    "cell_id": ids,
                    "gene_id": gene,
                    "task": task,
                    "model": model,
                    "experiment": entry["experiment"],
                    "observed_inferred_target": arrays[task][:, j],
                    "prediction": predicted,
                    "residual": arrays[task][:, j] - predicted,
                    "pseudotime": arrays["pseudotime"][:, 0],
                }
            )
        )
    metric_table = pd.DataFrame(metrics)
    prediction_table = pd.concat(predictions, ignore_index=True)
    prediction_table.to_parquet(
        paths["predictions"] / "validation_predictions.parquet", index=False, compression="zstd"
    )
    metric_table.to_csv(paths["tables"] / "per_gene_metrics.csv", index=False)
    summarize_metrics(metric_table).to_csv(paths["tables"] / "baseline_metrics.csv", index=False)
    model_comparison(metric_table).to_csv(paths["tables"] / "model_comparison.csv", index=False)
    return metric_table, prediction_table, table


def run(root, config, paths, snapshot, test_stats, run_fingerprint, guard):
    reader = Phase3Inputs(root)
    metadata = json.loads((reader.base / "target_metadata.json").read_text())
    names = metadata["selected_genes"]
    if len(names) != 10 or config["horizon"] != 0.1 or config["cv_folds"] != 5:
        raise ValueError(
            "This phase requires the fixed ten genes, horizon and five reference folds"
        )
    if (
        config["seed"] != 42
        or config["spline_degree"] != 3
        or config["rna"] != {"n_hvg": 2000, "n_components": 30, "primary_exclude_all_targets": True}
    ):
        raise ValueError(
            "Frozen feature protocol requires seed 42, cubic splines and target-excluded 30 PCs"
        )
    config = config | {"populations": list(("TAC-1", "Hair Shaft-cuticle.cortex"))}
    table = reader.targets("train")
    ids, arrays, pcs, fold_pcs, folds = prepare_training(reader, table, names, config, paths)
    registry, reference_config = fit_models(
        reader, ids, arrays, pcs, fold_pcs, folds, names, config, paths
    )
    identity = exact_identity(table, reader, reference_config)
    metrics, predictions, validation_table = evaluate(reader, registry, names, config, paths)
    identity += exact_identity(validation_table, reader, reference_config)
    pd.DataFrame(identity).to_csv(
        paths["tables"] / "exact_construction_diagnostic.csv", index=False
    )
    circularity = {
        "future_definition": "mu_g(t+0.10)",
        "change_definition": "mu_g(t+0.10)-current_expression",
        "M5_is_learned_model": False,
        "independent_biological_future_prediction_established": False,
        "independent_ATAC_information_established": False,
        "cv_limitation": (
            "Inner-fold refitting excludes query expression from HVG/PCA/scaling/models, "
            "but labels, gene selection and pseudotime remain conditional "
            "on all Stage 2B training cells."
        ),
        "reference_sensitivity": "Full-reference training labels use the same rows, features and "
        "primary hyperparameters; validation labels are unchanged.",
        "planning_access_exception": PLANNING_EXCEPTION,
        "primary_aggregate": summarize_metrics(metrics[metrics.experiment.eq("primary")]).to_dict(
            "records"
        ),
        "exact_identity_max_error": max(
            max(r["future_max_absolute_error"], r["change_max_absolute_error"]) for r in identity
        ),
        "training_mean_validation_R2_note": (
            "R2 uses the validation target mean in its denominator; "
            "a training-mean prediction need not achieve exactly zero validation R2."
        ),
    }
    write_json(paths["metrics"] / "circularity_analysis.json", circularity)
    if not artifacts_valid(root, snapshot) or test_file_stats(root) != test_stats:
        raise ValueError("Previous phase artifacts changed")
    manifest = {
        "status": "models_and_validation_predictions_executed",
        "fingerprint": run_fingerprint,
        "config": config,
        "versions": versions(),
        "code": code_state(root),
        "selected_genes": names,
        "n_supported_training": len(ids),
        "n_supported_validation": 633,
        "n_fitted_baselines": len(registry),
        "access_log": reader.log,
        "test_content_reads": 0,
        "test_prediction_metrics_computed": False,
        "test_file_stats": test_stats,
        "planning_access_exception": PLANNING_EXCEPTION,
        "blocked_test_accesses": guard.blocked,
        "prior_preservation": snapshot,
        "historical_test_artifact_hashes": json.loads(
            (reader.base / "test_completion.json").read_text()
        )["artifacts"],
        "optional_promoter_ATAC": {
            "status": "deferred",
            "reason": "No local validated TSS/assembly mapping",
        },
    }
    write_json(paths["data"] / "experiment_manifest.json", manifest)
    from cisreg.analysis.phase3_outputs import figures, report

    figures(paths, metrics, predictions, config)
    report(paths, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase3.yaml"))
    parser.add_argument("--rebuild", action="store_true", help="Rebuild Phase 3 outputs only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    root = args.root.resolve()
    config = yaml.safe_load((root / args.config).read_text())
    if config["execution"]["numerical_threads"] > 4 or config["execution"]["memory_budget_gib"] > 8:
        raise ValueError("Phase 3 is capped at four numerical threads and 8 GiB")
    paths = locations(root, config)
    guard = TestContentGuard(root)
    try:
        snapshot, test_stats = source_snapshot(root), test_file_stats(root)
        fp = fingerprint(config, snapshot, code_state(root))
        completed = paths["data"] / "completion.json"
        if completed.exists() and not args.rebuild:
            cached = json.loads(completed.read_text())
            if cached["fingerprint"] != fp or not artifacts_valid(root, cached["artifacts"]):
                raise ValueError("Phase 3 cache changed; --rebuild recomputes only Phase 3 outputs")
            if cached["test_file_stats"] != test_stats:
                raise ValueError("Test filesystem metadata changed")
            LOG.info("Reusing verified Phase 3 artifacts; no fitting or validation-target reads")
            return
        write_json(paths["data"] / "source_preservation.json", snapshot)
        with threadpool_limits(limits=config["execution"]["numerical_threads"]):
            run(root, config, paths, snapshot, test_stats, fp, guard)
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/validate_phase3_outputs.py"),
                "--config",
                str(args.config),
                "--checks",
            ],
            cwd=root,
            check=True,
        )
        from cisreg.analysis.phase3_outputs import report

        manifest = json.loads((paths["data"] / "experiment_manifest.json").read_text())
        report(paths, manifest)
        files = [p for p in paths["data"].rglob("*") if p.is_file() and p.name != "completion.json"]
        files += [
            p
            for p in paths["results"].rglob("*")
            if p.is_file() and p.name != "phase3_validation.json"
        ]
        files += [paths["report"]]
        write_json(
            completed,
            {"fingerprint": fp, "test_file_stats": test_stats, "artifacts": artifacts(root, files)},
        )
        LOG.info("Phase 3 complete: validation only, 260 fitted baselines, zero test-content reads")
    finally:
        guard.close()


if __name__ == "__main__":
    main()
