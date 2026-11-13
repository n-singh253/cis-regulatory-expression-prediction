"""Observed-expression RNA/ATAC residual learning, with no frozen-test evaluation."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr, spearmanr
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase4_genomics import audit_genomics
from cisreg.analysis.phase4_learning import train_all
from cisreg.data.phase4_inputs import PairedMeasurements, Phase4Guard, preserve, verify_preservation
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.features.phase4_atac import ATACEngine, CisEngine, technical_depth
from cisreg.features.phase4_rna import RNAEngine, context_log, measured_outcomes
from cisreg.phase1 import artifacts, artifacts_valid, write_json
from cisreg.phase2 import versions as old_versions

LOG = logging.getLogger(__name__)


def versions():
    return old_versions() | {p: importlib.metadata.version(p) for p in ["matplotlib", "h5py"]}


def locations(root, config):
    paths = {key: (root / value).resolve() for key, value in config["paths"].items()}
    for key, suffix in [("data", "data/interim/mouse_skin/phase4"), ("results", "results/phase4")]:
        if not paths[key].is_relative_to(root / suffix):
            raise ValueError("Phase 4 outputs must be isolated")
    if paths["report"].parent != root / "reports/interim" or not paths["report"].name.startswith(
        "phase4"
    ):
        raise ValueError("Phase 4 report cannot overwrite previous phases")
    for name in ["tables", "metrics", "figures"]:
        paths[name] = paths["results"] / name
    for name in ["preprocessing", "models", "selections", "cv", "annotations"]:
        paths[name] = paths["data"] / name
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def code_state(root):
    files = list((root / "src/cisreg").rglob("*phase4*.py")) + list(
        (root / "tests").glob("*phase4*.py")
    )
    files += [
        root / "scripts/validate_phase4_outputs.py",
        root / "configs/phase4.yaml",
        root / "pyproject.toml",
    ]
    return artifacts(root, files)


def state_fingerprint(config, inputs, code):
    return hashlib.sha256(
        json.dumps(
            {"config": config, "inputs": inputs, "code": code, "versions": versions()},
            sort_keys=True,
        ).encode()
    ).hexdigest()


def annotation_callback(reader, counts, config, paths):
    try:
        frame, mapping, audit = audit_genomics(
            reader.peaks, reader.targets, config["cis"], paths["annotations"], paths["tables"]
        )
        return CisEngine(counts, reader.peaks, frame, mapping, config, RNAEngine.key)
    except (OSError, ValueError, KeyError) as exc:
        LOG.warning("Cis mapping blocked: %s", exc)
        write_json(
            paths["annotations"] / "annotation_audit.json",
            {"status": "blocked", "reason": str(exc)},
        )
        pd.DataFrame({"gene_id": reader.targets, "status": "blocked", "reason": str(exc)}).to_csv(
            paths["tables"] / "gene_annotation_summary.csv", index=False
        )
        pd.DataFrame(columns=["gene_id", "peak_id", "role"]).to_csv(
            paths["tables"] / "peak_gene_mapping.csv", index=False
        )
        return None


def save_targets(ids, y, names, partition, path):
    frames = [
        pd.DataFrame(
            {
                "cell_id": ids,
                "gene_id": gene,
                "partition": partition,
                "measured_log_expression": y[:, j],
            }
        )
        for j, gene in enumerate(names)
    ]
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False, compression="zstd")


def cohort_qc(reader, ids, counts, access, partition, paths):
    _, keep, eligible = context_log(counts, reader.genes, reader.targets)
    frame = pd.DataFrame(
        {
            "cell_id": ids,
            "partition": partition,
            "cell_type": reader.partitions.loc[ids, "cell_type"].to_numpy(dtype=str),
            "RNA_full_library": np.asarray(counts.sum(axis=1)).ravel(),
            "RNA_context_library": np.asarray(counts[:, keep].sum(axis=1)).ravel(),
            "ATAC_retained_peak_total": np.asarray(access.sum(axis=1)).ravel(),
            "ATAC_detected_peaks": np.asarray((access > 0).sum(axis=1)).ravel(),
            "context_zero_libraries": ~eligible,
        }
    )
    frame["ATAC_zero_libraries"] = frame.ATAC_retained_peak_total.eq(0)
    frame.to_csv(paths["data"] / f"{partition}_measurement_QC.csv", index=False)
    summary = (
        frame.groupby(["partition", "cell_type"])
        .agg(
            available_cells=("cell_id", "size"),
            context_zero_libraries=("context_zero_libraries", "sum"),
            ATAC_zero_libraries=("ATAC_zero_libraries", "sum"),
        )
        .reset_index()
    )
    summary["eligible_cells"] = summary.available_cells - summary.context_zero_libraries
    return summary


def validation_features(reader, rna, atac, cis, counts, atac_counts, paths):
    log, keep, eligible = context_log(counts, reader.genes, reader.targets)
    rows = np.arange(len(rna.ids))
    model = rna.context(rows)[0]
    pcs = model.transform(log, reader.genes[keep], state="log_normalized")
    hvg = log[:, model.hvg_mask_]
    lsi = atac.context(rows)[0].transform(atac_counts, reader.peaks, state="count_like")
    depth = technical_depth(atac_counts)
    r0 = rna.fit(rows, 5)[0].predict(pcs)
    np.savez_compressed(
        paths["data"] / "validation_features.npz", rna_pcs=pcs, atac_lsi=lsi, depth=depth
    )
    return {
        "pcs": pcs,
        "hvg": hvg,
        "lsi": lsi,
        "depth": depth,
        "r0": r0,
        "eligible": eligible,
        "atac_counts": atac_counts,
        "cis": cis,
    }


def predict_state(state, features):
    j = state["target_column"]
    if state["kind"] == "calibration":
        return features["r0"][:, j] + state["correction"]
    role = state["feature"]
    if role == "RNA":
        x = features["pcs"]
    elif role == "HVG":
        x = features["hvg"]
    else:
        if role == "LSI":
            extra = features["lsi"]
        elif role == "DEPTH":
            extra = features["depth"]
        else:
            extra = features["cis"].build(state["spec"], role, counts=features["atac_counts"])
        x = np.column_stack([features["pcs"], extra]) if state["kind"] == "joint" else extra
    prediction = state["ridge"].predict(x)
    return prediction + features["r0"][:, j] if state["kind"] == "residual" else prediction


def evaluate(reader, rna, atac, cis, registry, paths, config):
    frozen = json.loads((paths["data"] / "training_choices_freeze.json").read_text())
    if not artifacts_valid(reader.root, frozen["artifacts"]) or frozen["code"] != code_state(
        reader.root
    ):
        raise ValueError("Training choices changed before validation")
    reader.frozen = True
    ids = reader.selected_ids("validation")
    if len(ids) != 660:
        raise ValueError("Expected all 660 frozen validation lineage cells")
    counts, access = reader.read(ids, purpose="frozen_validation")
    cohort = cohort_qc(reader, ids, counts, access, "validation", paths)
    training_cohort = pd.read_csv(paths["tables"] / "cohort_summary.csv")
    pd.concat(
        [training_cohort[training_cohort.partition.eq("train")], cohort], ignore_index=True
    ).to_csv(paths["tables"] / "cohort_summary.csv", index=False)
    _, _, eligible = context_log(counts, reader.genes, reader.targets)
    pd.DataFrame(
        {
            "cell_id": ids,
            "eligible": eligible,
            "exclusion_reason": np.where(eligible, "", "zero_RNA_context_library"),
        }
    ).to_csv(paths["data"] / "validation_eligibility.csv", index=False)
    ids = ids[eligible]
    counts = counts[eligible]
    access = access[eligible]
    if not len(ids):
        raise ValueError("No eligible validation cells")
    y = measured_outcomes(counts, reader.genes, reader.targets)
    features = validation_features(reader, rna, atac, cis, counts, access, paths)
    save_targets(
        ids, y, reader.targets, "validation", paths["data"] / "validation_outcomes.parquet"
    )
    predictions = []
    metrics = []
    stratified = []
    populations = reader.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    for entry in registry:
        j = reader.targets.index(entry["gene_id"])
        if entry["status"] != "completed":
            metrics.append(entry | {"n_validation": len(ids), "r2": None, "mse": None, "mae": None})
            continue
        with (paths["models"] / entry["filename"]).open("rb") as f:
            state = pickle.load(f)
        state["target_column"] = j
        values = predict_state(state, features)
        result = regression_metrics(y[:, j], values)
        metrics.append(
            entry | result | {"negative_prediction_fraction": float(np.mean(values < 0))}
        )
        predictions.append(
            pd.DataFrame(
                {
                    "cell_id": ids,
                    "gene_id": entry["gene_id"],
                    "model": entry["model"],
                    "replicate": entry["replicate"],
                    "partition": "validation",
                    "cell_type": populations,
                    "measured_log_expression": y[:, j],
                    "prediction": values,
                    "RNA_prediction": features["r0"][:, j],
                    "correction": values - features["r0"][:, j],
                }
            )
        )
        for pop in sorted(set(populations)):
            mask = populations == pop
            if mask.sum() < 2:
                continue
            score = regression_metrics(y[mask, j], values[mask])
            if mask.sum() < 30:
                score["r2"] = None
                score["r2_undefined_reason"] = "fewer_than_30_cells"
            stratified.append(
                {
                    "gene_id": entry["gene_id"],
                    "model": entry["model"],
                    "replicate": entry["replicate"],
                    "cell_type": pop,
                }
                | score
            )
    table = pd.DataFrame(metrics)
    pred = pd.concat(predictions, ignore_index=True)
    baseline = table[table.model.eq("R0")][["gene_id", "r2", "mse"]].rename(
        columns={"r2": "R0_r2", "mse": "R0_mse"}
    )
    table = table.merge(baseline, on="gene_id", validate="many_to_one")
    table["delta_r2_vs_R0"] = table.r2 - table.R0_r2
    table["mse_reduction_vs_R0"] = table.R0_mse - table.mse
    table.to_csv(paths["tables"] / "per_gene_metrics.csv", index=False)
    table.to_csv(paths["tables"] / "model_comparison.csv", index=False)
    pd.DataFrame(stratified).to_csv(paths["tables"] / "population_metrics.csv", index=False)
    summary = (
        table.groupby(["model", "replicate"], sort=True)
        .agg(
            n_genes_requested=("gene_id", "size"),
            n_genes_available=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            mean_mae=("mae", "mean"),
            mean_delta_r2=("delta_r2_vs_R0", "mean"),
            median_delta_r2=("delta_r2_vs_R0", "median"),
        )
        .reset_index()
    )
    summary.to_csv(paths["tables"] / "aggregate_metrics.csv", index=False)
    pred.to_parquet(
        paths["data"] / "validation_predictions.parquet", index=False, compression="zstd"
    )
    control = (
        table[table.control.ne("none")]
        .groupby(["gene_id", "model"])
        .agg(
            n_replicates=("replicate", "size"),
            mean_delta_r2=("delta_r2_vs_R0", "mean"),
            median_delta_r2=("delta_r2_vs_R0", "median"),
            minimum_delta_r2=("delta_r2_vs_R0", "min"),
            maximum_delta_r2=("delta_r2_vs_R0", "max"),
        )
        .reset_index()
    )
    control.to_csv(paths["tables"] / "negative_control_summary.csv", index=False)
    np.savez_compressed(
        paths["data"] / "validation_identity.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(reader.targets),
        y=y,
    )
    return table, pred, summary


def run(root, config, paths, previous, fp, guard, inputs):
    reader = PairedMeasurements(root)
    ids = reader.selected_ids("train")
    if len(ids) != 3083:
        raise ValueError("Expected all 3083 frozen training lineage cells")
    counts, access = reader.read(ids, purpose="fit")
    cohort_qc(reader, ids, counts, access, "train", paths).to_csv(
        paths["tables"] / "cohort_summary.csv", index=False
    )
    write_json(
        paths["data"] / "input_identity.json",
        {
            "inputs": inputs,
            "fingerprint": fp,
            "gene_order_hash": hashlib.sha256("\n".join(reader.genes).encode()).hexdigest(),
            "peak_order_hash": hashlib.sha256("\n".join(reader.peaks).encode()).hexdigest(),
            "cache_binding": "exact fitting-ID scope plus this input/config/code/software identity",
        },
    )
    _, _, eligible = context_log(counts, reader.genes, reader.targets)
    pd.DataFrame(
        {
            "cell_id": ids,
            "eligible": eligible,
            "exclusion_reason": np.where(eligible, "", "zero_RNA_context_library"),
        }
    ).to_csv(paths["data"] / "training_eligibility.csv", index=False)
    ids = ids[eligible]
    counts = counts[eligible]
    access = access[eligible]
    y = measured_outcomes(counts, reader.genes, reader.targets)
    bytes_sparse = sum(m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in [counts, access])
    estimate = bytes_sparse * 16 + config["atac"]["n_components"] * access.shape[1] * 4 * 10
    if estimate > config["execution"]["memory_budget_gib"] * 1024**3:
        raise MemoryError("Required stages exceed the configured working-memory estimate")
    write_json(
        paths["metrics"] / "resource_estimate.json",
        {
            "estimated_working_bytes": estimate,
            "budget_GiB": config["execution"]["memory_budget_gib"],
            "full_matrix_densification": False,
        },
    )
    fold_table = pd.read_csv(
        root / "data/interim/mouse_skin/phase2b/reference_folds.csv", index_col="cell_id"
    )
    reader.log.append({"operation": "frozen_reference_fold_metadata", "expression_read": False})
    folds = fold_table.loc[ids, "reference_fold"].to_numpy(dtype=int)
    if set(folds) != set(range(5)):
        raise ValueError("Missing frozen main fold")
    labels = reader.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    pd.DataFrame({"cell_id": ids, "fold": folds, "cell_type": labels}).to_csv(
        paths["data"] / "CV_membership.csv", index=False
    )
    save_targets(ids, y, reader.targets, "train", paths["data"] / "training_outcomes.parquet")
    rna = RNAEngine(
        counts, reader.genes, reader.targets, ids, labels, y, config, paths["preprocessing"], folds
    )
    atac = ATACEngine(access, reader.peaks, ids, config, paths["preprocessing"], RNAEngine.key)
    registry, cis = train_all(
        rna, atac, lambda: annotation_callback(reader, access, config, paths), paths
    )
    # Persist full library/context totals separately for normalization auditing.
    np.savez_compressed(
        paths["data"] / "training_identity.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(reader.targets),
        y=y,
        context_keep=rna.keep,
        full_library=np.asarray(counts.sum(axis=1)).ravel(),
        context_library=np.asarray(counts[:, rna.keep].sum(axis=1)).ravel(),
    )
    lsi_scores = atac.context(np.arange(len(ids)))[1]
    depth = np.asarray(access.sum(axis=1)).ravel()
    detected = np.asarray((access > 0).sum(axis=1)).ravel()
    pd.DataFrame(
        {
            "component": np.arange(1, lsi_scores.shape[1] + 1),
            "spearman_with_retained_peak_counts": [
                spearmanr(lsi_scores[:, j], depth).statistic for j in range(lsi_scores.shape[1])
            ],
            "pearson_with_retained_peak_counts": [
                pearsonr(lsi_scores[:, j], depth).statistic for j in range(lsi_scores.shape[1])
            ],
            "spearman_with_detected_peaks": [
                spearmanr(lsi_scores[:, j], detected).statistic for j in range(lsi_scores.shape[1])
            ],
            "pearson_with_detected_peaks": [
                pearsonr(lsi_scores[:, j], detected).statistic for j in range(lsi_scores.shape[1])
            ],
        }
    ).to_csv(paths["tables"] / "training_LSI_depth_correlations.csv", index=False)
    write_json(
        paths["data"] / "training_choices_freeze.json",
        {
            "status": "frozen_before_validation_measurements",
            "config": config,
            "code": code_state(root),
            "versions": versions(),
            "training_ids": ids.tolist(),
            "genes": reader.targets,
            "annotation_status": json.loads(
                (paths["annotations"] / "annotation_audit.json").read_text()
            )["status"],
            "artifacts": artifacts(
                root,
                [
                    p
                    for p in paths["data"].rglob("*")
                    if p.is_file()
                    and p.name
                    not in {
                        "training_choices_freeze.json",
                        "completion.json",
                        "experiment_manifest.json",
                    }
                    and not p.name.startswith("validation")
                ],
            ),
            "validation_measurement_reads": 0,
            "test_reads": 0,
        },
    )
    metrics, predictions, summary = evaluate(reader, rna, atac, cis, registry, paths, config)
    verify_preservation(root, previous)
    manifest = {
        "status": "actual_data_executed",
        "fingerprint": fp,
        "inputs": inputs,
        "config": config,
        "code": code_state(root),
        "versions": versions(),
        "genes": reader.targets,
        "n_training": len(ids),
        "n_validation": int(metrics.n_validation.max()),
        "n_completed_models": int(metrics.status.eq("completed").sum()),
        "n_requested_models": len(registry),
        "annotation": json.loads((paths["annotations"] / "annotation_audit.json").read_text()),
        "access_log": reader.log,
        "test_measurement_reads": 0,
        "future_target_reads": 0,
        "test_metrics_computed": False,
        "previous_preservation": previous,
        "blocked_payload_reads": guard.blocked,
        "interpretation": (
            "Observed simultaneous log-normalized RNA, not future labels. "
            "Conditional association beyond chosen RNA representations, "
            "not causality or temporal precedence."
        ),
        "normalization_dependence": (
            "Outcomes use full measured library including target counts. "
            "Predictors normalize after excluding all ten targets; target perturbations "
            "cannot affect predictor normalization or PCA."
        ),
        "validation_model_selection": False,
        "permutation_p_values_computed": False,
    }
    write_json(paths["data"] / "experiment_manifest.json", manifest)
    from cisreg.analysis.phase4_outputs import figures, report

    figures(paths, metrics, predictions, summary, reader.targets)
    report(paths, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase4.yaml"))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    config = yaml.safe_load((root / args.config).read_text())
    paths = locations(root, config)
    if config["execution"]["numerical_threads"] > 4 or config["execution"]["memory_budget_gib"] > 8:
        raise ValueError("Phase 4 is capped at four threads and 8 GiB")
    if (
        config["main_folds"] != 5
        or config["inner_folds"] != 3
        or any(config[key]["normalization_target"] != 10000 for key in ["rna", "atac"])
    ):
        raise ValueError("The frozen protocol requires five/three folds and normalization to 10000")
    guard = Phase4Guard(root)
    try:
        previous = preserve(root)
        inputs = artifacts(
            root,
            [
                root / "data/processed/mouse_skin/rna_exploratory.h5ad",
                root / "data/processed/mouse_skin/atac_exploratory.h5ad",
                root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
                root / "data/interim/mouse_skin/phase2b/selected_genes.csv",
                root / "data/interim/mouse_skin/phase2b/reference_folds.csv",
            ],
        )
        for name in ["rna", "atac"]:
            historical = json.loads(
                (root / f"data/interim/mouse_skin/{name}_completion.json").read_text()
            )
            rel = f"data/processed/mouse_skin/{name}_exploratory.h5ad"
            if historical["artifacts"].get(rel) != inputs[rel]:
                raise ValueError("Validated Phase 1 measurement artifact changed")
        fp = state_fingerprint(config, inputs, code_state(root))
        completed = paths["data"] / "completion.json"
        if completed.exists() and not args.rebuild:
            saved = json.loads(completed.read_text())
            if saved["fingerprint"] != fp or not artifacts_valid(root, saved["artifacts"]):
                raise ValueError("Phase 4 cache differs; --rebuild only rebuilds Phase 4")
            verify_preservation(root, saved["previous_preservation"])
            LOG.info("Reusing verified Phase 4; no fitting or validation measurement access")
            return
        with threadpool_limits(limits=config["execution"]["numerical_threads"]):
            run(root, config, paths, previous, fp, guard, inputs)
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/validate_phase4_outputs.py"),
                "--checks",
                "--config",
                str(args.config),
            ],
            cwd=root,
            check=True,
        )
        from cisreg.analysis.phase4_outputs import report

        manifest = json.loads((paths["data"] / "experiment_manifest.json").read_text())
        report(paths, manifest)
        files = [p for p in paths["data"].rglob("*") if p.is_file() and p.name != "completion.json"]
        files += [
            p
            for p in paths["results"].rglob("*")
            if p.is_file() and p.name != "phase4_validation.json"
        ] + [paths["report"]]
        write_json(
            completed,
            {
                "fingerprint": fp,
                "artifacts": artifacts(root, files),
                "previous_preservation": previous,
            },
        )
        LOG.info("Phase 4 completed: actual measured RNA, validation only")
    finally:
        guard.close()


if __name__ == "__main__":
    main()
