"""Independently reopen Phase 4 states, measured outcomes and validation predictions."""

import argparse
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase4_genomics import cis_mapping, parse_peaks
from cisreg.data.phase4_inputs import PairedMeasurements, Phase4Guard, verify_preservation
from cisreg.features.phase4_atac import CisEngine, technical_depth
from cisreg.features.phase4_rna import RidgeFit, RNAEngine, best_alphas, context_log
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase4 import code_state, locations


def close(actual, expected, *, atol=1e-9, rtol=1e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def validate(root, config, paths):
    data = paths["data"]
    prep = paths["preprocessing"]
    manifest = json.loads((data / "experiment_manifest.json").read_text())
    freeze = json.loads((data / "training_choices_freeze.json").read_text())
    assert freeze["validation_measurement_reads"] == freeze["test_reads"] == 0
    assert manifest["test_measurement_reads"] == manifest["future_target_reads"] == 0
    assert not manifest["test_metrics_computed"] and not manifest["validation_model_selection"]
    assert freeze["code"] == manifest["code"] == code_state(root)
    assert artifacts_valid(root, manifest["inputs"])
    assert artifacts_valid(root, freeze["artifacts"])
    verify_preservation(root, manifest["previous_preservation"])
    reader = PairedMeasurements(root)
    reader.frozen = True
    identities = {
        p: np.load(data / f"{p}_identity.npz", allow_pickle=False)
        for p in ["training", "validation"]
    }
    training = identities["training"]
    validation = identities["validation"]
    genes = reader.targets
    assert list(training["genes"]) == list(validation["genes"]) == genes
    train_ids = pd.Index(training["ids"])
    val_ids = pd.Index(validation["ids"])
    assert train_ids.is_unique and val_ids.is_unique and not train_ids.isin(val_ids).any()
    assert len(train_ids) == manifest["n_training"] and len(val_ids) == manifest["n_validation"]
    counts, access = reader.read(train_ids, purpose="fit")
    val_counts, val_access = reader.read(val_ids, purpose="independent_validation")
    for partition, ids, x, saved in [
        ("train", train_ids, counts, training),
        ("validation", val_ids, val_counts, validation),
    ]:
        raw = x[:, reader.genes.get_indexer(genes)].toarray().astype(float)
        totals = np.asarray(x.sum(axis=1)).ravel()
        expected = np.log1p(10000 * raw / totals[:, None])
        close(saved["y"], expected, atol=8e-7, rtol=3e-7)
        long = pd.read_parquet(
            data / f"{'training' if partition == 'train' else partition}_outcomes.parquet"
        )
        assert (
            long.partition.eq(partition).all() and not long.duplicated(["cell_id", "gene_id"]).any()
        )
        pivot = long.pivot(index="cell_id", columns="gene_id", values="measured_log_expression")
        close(pivot.loc[ids, genes], saved["y"])
    log, keep, eligible = context_log(counts, reader.genes, genes)
    val_log, val_keep, val_eligible = context_log(val_counts, reader.genes, genes)
    assert eligible.all() and val_eligible.all() and np.array_equal(keep, val_keep)
    assert np.array_equal(training["context_keep"], keep) and keep.sum() == len(reader.genes) - 10
    close(training["context_library"], np.asarray(counts[:, keep].sum(axis=1)).ravel())
    close(training["full_library"], np.asarray(counts.sum(axis=1)).ravel())
    with (prep / "rna_final.pkl").open("rb") as f:
        rna = pickle.load(f)
    with (prep / "atac_final.pkl").open("rb") as f:
        atac = pickle.load(f)
    close(rna["keep"], keep)
    transformer = rna["transformer"]
    assert not pd.Index(transformer.feature_ids_).isin(genes).any()
    all_rows = np.arange(len(train_ids))
    full_scope = RNAEngine.key(all_rows)
    numeric = np.load(prep / f"rna_context_{full_scope}.npz", allow_pickle=False)
    assert list(numeric["fit_ids"]) == list(train_ids)

    def context_scores(x):
        result = x[:, transformer.hvg_mask_] @ numeric["components"].T
        return np.asarray(result) - numeric["mean"] @ numeric["components"].T

    pcs = context_scores(log)
    val_pcs = context_scores(val_log)
    close(pcs, numeric["scores"], atol=2e-5, rtol=2e-5)
    close(
        val_pcs,
        transformer.transform(val_log, reader.genes[keep], state="log_normalized"),
        atol=2e-5,
        rtol=2e-5,
    )
    # Numeric scores reproduce fits exactly; the arithmetic reconstruction above is independent.
    pcs = numeric["scores"].astype(float)
    val_pcs = transformer.transform(val_log, reader.genes[keep], state="log_normalized")
    lsi = atac.transform(access, reader.peaks, state="count_like").astype(float)
    val_lsi = atac.transform(val_access, reader.peaks, state="count_like").astype(float)
    features_train = {
        "RNA": pcs,
        "HVG": log[:, transformer.hvg_mask_],
        "LSI": lsi,
        "DEPTH": technical_depth(access),
    }
    features_val = {
        "RNA": val_pcs,
        "HVG": val_log[:, transformer.hvg_mask_],
        "LSI": val_lsi,
        "DEPTH": technical_depth(val_access),
    }
    cis = None
    audit = json.loads((paths["annotations"] / "annotation_audit.json").read_text())
    if audit["status"] == "completed":
        assert (
            audit["unchanged_BED_matches"] == len(reader.peaks)
            and audit["start_plus_one_matches"] == 0
        )
        resources = {
            str((paths["annotations"] / r["filename"]).relative_to(root)): {
                "bytes": r["bytes"],
                "sha256": r["sha256"],
            }
            for r in audit["resources"]
        }
        assert artifacts_valid(root, resources)
        frame = parse_peaks(reader.peaks)
        sizes = dict(
            pd.read_csv(
                paths["annotations"] / "mm10.chrom.sizes", sep="\t", header=None
            ).itertuples(index=False, name=None)
        )
        tss = pd.read_csv(paths["tables"] / "gene_TSS_annotation.csv")
        mapping, annotation, pairs = cis_mapping(frame, tss, genes, sizes, config["cis"])
        saved = pd.read_csv(paths["tables"] / "peak_gene_mapping.csv")
        pd.testing.assert_frame_equal(pairs, saved, check_dtype=False)
        cis = CisEngine(access, reader.peaks, frame, mapping, config, RNAEngine.key)
    folds = (
        pd.read_csv(data / "CV_membership.csv")
        .set_index("cell_id")
        .loc[train_ids, "fold"]
        .to_numpy()
    )
    scopes = {}
    ledger = json.loads((prep / "rna_fitting_ledger.json").read_text())
    for item in ledger:
        ids = set(item["fit_ids"])
        assert ids <= set(train_ids)
        if item["kind"] == "RNA_context":
            scopes[item["scope"]] = ids
    for item in ledger:
        if item["kind"] != "RNA_ridge":
            continue
        parent = set(item["fit_ids"])
        queries = []
        for fold in item["cv"]:
            fitting = scopes[fold["fit_scope"]]
            query = set(fold["query_ids"])
            assert not fitting & query and fitting | query == parent
            queries += list(query)
        assert len(queries) == len(parent) and set(queries) == parent
        numeric_fit = np.load(
            prep / f"rna_ridge_{item['scope']}_{item['cv_folds']}.npz", allow_pickle=False
        )
        close(item["alphas"], best_alphas(numeric_fit["cv_mse"], 1, config))
    residuals = np.load(data / "rna_residuals.npz", allow_pickle=False)
    close(residuals["OOF_residual"], training["y"] - residuals["OOF_prediction"])
    for f in range(5):
        saved = np.load(prep / f"residual_scope_{f}.npz", allow_pickle=False)
        expected = train_ids[folds != f]
        query = train_ids[folds == f]
        assert list(saved["fit_ids"]) == list(expected) and list(saved["query_ids"]) == list(query)
        scope = RNAEngine.key(np.flatnonzero(folds != f))
        cross = np.load(prep / f"rna_oof_{scope}_3.npz", allow_pickle=False)
        close(saved["residual"], training["y"][folds != f] - cross["prediction"])
        close(residuals["OOF_prediction"][folds == f], saved["query_RNA_prediction"])
        assert any(
            i["kind"] == "RNA_ridge" and i["scope"] == scope and i["cv_folds"] == 3 for i in ledger
        )
    permutation_checks = 0
    for item in json.loads((prep / "atac_fitting_ledger.json").read_text()):
        ids = set(item["fit_ids"])
        assert ids <= set(train_ids)
        if item["kind"] != "within_RNA_state_permutation":
            continue
        state = np.load(prep / f"RNA_state_clusters_{item['scope']}.npz", allow_pickle=False)
        state_labels = pd.Series(state["labels"], index=state["fit_ids"])
        assert set(item["source_ids"]) == ids
        close(state_labels.loc[item["fit_ids"]], state_labels.loc[item["source_ids"]])
        sizes = state_labels.value_counts()
        for destination, source in zip(item["fit_ids"], item["source_ids"], strict=True):
            assert destination != source or sizes[state_labels[destination]] == 1
        permutation_checks += 1
    random_checks = 0
    for file in paths["selections"].glob("*.json"):
        for entry in json.loads(file.read_text()):
            specifications = [(item["spec"], scopes[item["fit_scope"]]) for item in entry["folds"]]
            specifications.append((entry["final_spec"], set(train_ids)))
            for spec, fitting in specifications:
                if spec is None:
                    continue
                rows = train_ids.get_indexer(sorted(fitting))
                frequencies = cis.detection(rows)
                if spec["random_control"]:
                    indices = spec["promoter"] + spec["distal"]
                    assert len(indices) == len(set(indices)) and not cis.exclude[indices].any()
                    assert len(indices) == len(spec["matches"])
                    assert (frequencies[spec["distal"]] >= config["cis"]["minimum_detection"]).all()
                    for match in spec["matches"]:
                        a = reader.peaks.get_loc(match["source_peak"])
                        b = reader.peaks.get_loc(match["random_peak"])
                        assert (
                            frequencies[a] == match["source_detected"]
                            and frequencies[b] == match["random_detected"]
                        )
                        assert (
                            frequencies[a] == frequencies[b] == 0
                            or 0 < frequencies[a] / 2 <= frequencies[b] <= frequencies[a] * 2
                        )
                    random_checks += 1
                else:
                    for role in ["distal", "individual_promoter"]:
                        assert (frequencies[spec[role]] >= config["cis"]["minimum_detection"]).all()
                    assert not set(spec["promoter"]) & set(spec["distal"])
    registry = json.loads((data / "model_registry.json").read_text())
    predictions = pd.read_parquet(data / "validation_predictions.parquet")
    metrics = pd.read_csv(paths["tables"] / "per_gene_metrics.csv")
    cv = pd.read_parquet(data / "CV_results.parquet")
    assert set(metrics.gene_id) == set(genes) and len(metrics) == len(registry)
    assert predictions.partition.eq("validation").all()
    assert not predictions.duplicated(["cell_id", "gene_id", "model", "replicate"]).any()
    r0_val = rna["ridge"].predict(val_pcs)
    max_prediction_error = 0.0
    refits = 0
    for entry in registry:
        key = (
            metrics.gene_id.eq(entry["gene_id"])
            & metrics.model.eq(entry["model"])
            & metrics.replicate.eq(entry["replicate"])
        )
        row = metrics[key].iloc[0]
        assert row.status == entry["status"]
        if entry["status"] != "completed":
            continue
        gene = entry["gene_id"]
        j = genes.index(gene)
        subset = (
            predictions[
                predictions.gene_id.eq(gene)
                & predictions.model.eq(entry["model"])
                & predictions.replicate.eq(entry["replicate"])
            ]
            .set_index("cell_id")
            .loc[val_ids]
        )
        assert len(subset) == len(val_ids)
        close(subset.measured_log_expression, validation["y"][:, j])
        with (paths["models"] / entry["filename"]).open("rb") as f:
            state = pickle.load(f)
        numeric = np.load(
            paths["models"] / entry["filename"].replace(".pkl", ".npz"), allow_pickle=False
        )
        if entry["kind"] == "calibration":
            prediction = r0_val[:, j] + state["correction"]
            close(state["correction"], residuals["OOF_residual"][:, j].mean())
        else:
            role = entry["feature"]
            if role in {"RNA", "HVG"}:
                x_train = features_train[role]
                x_val = features_val[role]
            else:
                if role in {"LSI", "DEPTH"}:
                    extra = features_train[role]
                    extra_val = features_val[role]
                else:
                    extra = cis.build(state["spec"], role)
                    extra_val = cis.build(state["spec"], role, counts=val_access)
                if entry["control"] == "permuted":
                    item = next(
                        v
                        for v in json.loads((prep / "atac_fitting_ledger.json").read_text())
                        if v["kind"] == "within_RNA_state_permutation"
                        and v["scope"] == full_scope
                        and v["replicate"] == entry["replicate"]
                    )
                    extra = extra[train_ids.get_indexer(item["source_ids"])]
                x_train = np.column_stack([pcs, extra]) if entry["kind"] == "joint" else extra
                x_val = (
                    np.column_stack([val_pcs, extra_val]) if entry["kind"] == "joint" else extra_val
                )
            ridge = state["ridge"]
            close(ridge.model_.coef_, numeric["coef"])
            close(ridge.scaler_.scale_, numeric["scale"])
            if not sparse.issparse(x_train):
                deviation = x_train.std(axis=0)
                close(
                    ridge.scaler_.scale_,
                    np.where(deviation > 1e-12, deviation, 1),
                    atol=2e-4,
                    rtol=2e-4,
                )
            # Reconstruct predictions from numeric state, separately from Ridge.predict.
            scaled = (
                x_val.multiply(1 / numeric["scale"])
                if sparse.issparse(x_val)
                else (x_val - numeric["mean"]) / numeric["scale"]
            )
            prediction = np.asarray(scaled @ numeric["coef"]) + numeric["intercept"]
            close(prediction, ridge.predict(x_val), atol=3e-6, rtol=2e-6)
            if entry["kind"] == "residual":
                prediction += r0_val[:, j]
            if gene in {"Krt35", "Dlx3", "Dsp"} and entry["replicate"] == -1:
                outcome = (
                    residuals["OOF_residual"][:, j]
                    if entry["kind"] == "residual"
                    else training["y"][:, j]
                )
                fitted = RidgeFit(state["alpha"], sparse_input=entry["kind"] == "hvg").fit(
                    x_train, outcome
                )
                close(fitted.model_.coef_, ridge.model_.coef_, atol=1e-7, rtol=1e-6)
                refits += 1
        difference = float(np.max(np.abs(prediction - subset.prediction)))
        max_prediction_error = max(max_prediction_error, difference)
        close(prediction, subset.prediction, atol=4e-6, rtol=2e-6)
        y = subset.measured_log_expression.to_numpy()
        close(
            [row.r2, row.mse, row.mae],
            [
                r2_score(y, subset.prediction),
                mean_squared_error(y, subset.prediction),
                mean_absolute_error(y, subset.prediction),
            ],
        )
        values = (
            cv[
                cv.gene_id.eq(gene)
                & cv.model.eq(entry["model"])
                & cv.replicate.eq(entry["replicate"])
            ]
            .set_index("alpha")
            .loc[config["alpha_grid"]]
            .reset_index()
        )
        selected = best_alphas(values.cv_mse.to_numpy(), 1, config)[0]
        close(selected, state["alpha"])
        chosen = np.load(
            paths["cv"] / f"{entry['model']}__{entry['replicate']}.npz", allow_pickle=False
        )
        column = list(chosen["genes"]).index(gene)
        close(
            np.mean((chosen["prediction"][:, column] - training["y"][:, j]) ** 2), entry["cv_mse"]
        )
    baseline = metrics[metrics.model.eq("R0")].set_index("gene_id")
    for _, row in metrics[metrics.status.eq("completed")].iterrows():
        close(row.delta_r2_vs_R0, row.r2 - baseline.loc[row.gene_id, "r2"])
        close(row.mse_reduction_vs_R0, baseline.loc[row.gene_id, "mse"] - row.mse)
    aggregate = pd.read_csv(paths["tables"] / "aggregate_metrics.csv")
    for _, row in aggregate.iterrows():
        group = metrics[metrics.model.eq(row.model) & metrics.replicate.eq(row.replicate)]
        close(
            [row.mean_r2, row.median_r2, row.mean_mse, row.mean_mae],
            [group.r2.mean(), group.r2.median(), group.mse.mean(), group.mae.mean()],
        )
    assert predictions.prediction.notna().all() and np.isfinite(predictions.prediction).all()
    assert len(predictions) == sum(e["status"] == "completed" for e in registry) * len(val_ids)
    assert len(list(paths["figures"].glob("*.pdf"))) == 6
    assert len(list(paths["figures"].glob("*.png"))) == 6
    for file in paths["results"].rglob("*"):
        if file.is_file():
            assert file.stat().st_size <= 5 * 1024**2, f"Oversized summary: {file.name}"
    verify_preservation(root, manifest["previous_preservation"])
    return {
        "status": "passed",
        "fingerprint": manifest["fingerprint"],
        "models_reopened": sum(e["status"] == "completed" for e in registry),
        "validation_prediction_rows": len(predictions),
        "maximum_numeric_prediction_error": max_prediction_error,
        "selected_final_ridge_refits": refits,
        "RNA_context_scopes": len(scopes),
        "within_state_permutations_checked": permutation_checks,
        "matched_peak_scopes_checked": random_checks,
        "test_content_reads": 0,
        "future_target_reference_reads": 0,
        "previous_artifacts_preserved": True,
        "fold_and_nested_residual_isolation": "passed",
        "measured_target_scale": "passed",
        "genomic_mapping": "passed" if cis else "blocked",
        "artifact_size_limit_MiB": 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    parser.add_argument("--checks", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    config = yaml.safe_load((root / args.config).read_text())
    paths = locations(root, config)
    guard = Phase4Guard(root)
    try:
        with threadpool_limits(limits=config["execution"]["numerical_threads"]):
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
                    [sys.executable, "-m", *command], cwd=root, text=True, capture_output=True
                )
                record["checks"][name] = {
                    "returncode": result.returncode,
                    "output": (result.stdout + result.stderr).replace(str(root), "<repository>"),
                }
                if result.returncode:
                    record["status"] = "failed"
        record["blocked_protected_payload_attempts"] = guard.blocked
        write_json(paths["metrics"] / "phase4_validation.json", record)
        print(json.dumps(record, indent=2))
        if record["status"] != "passed":
            raise SystemExit(1)
    finally:
        guard.close()


if __name__ == "__main__":
    main()
