"""Recovered Stage 2B: develop, validate, freeze, then generate test labels exactly once."""

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from cisreg.analysis.stage2b import (
    BRANCH,
    FrozenRNAProjection,
    attach_projection,
    exclusion_sensitivity,
    frozen_targets,
    load_reference,
    projected_cells,
    reference_agreement,
    select_genes,
    training_cells,
)
from cisreg.analysis.target_diagnostics import circularity_diagnostics, support_summary
from cisreg.analysis.targets import construct_targets
from cisreg.analysis.trajectory import PseudotimeProjector
from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import log_normalize
from cisreg.phase1 import artifacts, artifacts_valid, persist_frame, write_json
from cisreg.phase2 import PartitionReader, versions

LOG = logging.getLogger(__name__)


def locations(root):
    paths = {
        "data": root / "data/interim/mouse_skin/phase2b",
        "results": root / "results/phase2b",
        "report": root / "reports/interim/phase2b_summary.md",
    }
    for name in ["figures", "tables", "metrics"]:
        paths[name] = paths["results"] / name
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def read_json(path):
    return json.loads(path.read_text())


def code_state(root):
    files = list((root / "src/cisreg").rglob("*.py"))
    files += list((root / "tests").glob("*.py"))
    files += [
        root / "scripts/validate_phase2b_outputs.py",
        root / "configs/phase2b.yaml",
        root / "pyproject.toml",
    ]
    return artifacts(root, files)


def verify_sources(root, paths):
    recovery = root / "data/interim/mouse_skin/phase2a_recovery"
    completed = read_json(recovery / "completion.json")
    validation = read_json(root / "results/phase2a_recovery/metrics/validation.json")
    gate = read_json(recovery / BRANCH / "result.json")
    if completed["decision"] != "PASS" or not gate["passed"]:
        raise ValueError("Recovered trajectory has not passed")
    if validation["artifact_validation"] != "passed":
        raise ValueError("Recovery independent validation has not passed")
    snapshot = read_json(recovery / "preservation.json") | completed["artifacts"]
    extra = [p for p in recovery.rglob("*") if p.is_file()]
    extra += [p for p in (root / "results/phase2a_recovery").rglob("*") if p.is_file()]
    extra += [root / "reports/interim/phase2a_recovery.md", root / "configs/phase2a_recovery.yaml"]
    snapshot |= artifacts(root, extra)
    if not artifacts_valid(root, snapshot):
        raise ValueError("Protected raw/Phase 1/original Phase 2/recovery artifact mismatch")
    saved = paths["data"] / "preservation.json"
    if saved.exists() and read_json(saved) != snapshot:
        raise ValueError("Preserved source state changed since Stage 2B began")
    if not saved.exists():
        write_json(saved, snapshot)
    return gate


def inputs(root):
    source = root / "data/processed/mouse_skin/rna_exploratory.h5ad"
    obs, var = read_metadata(source)
    obs.index = pd.Index(obs.index.to_numpy(dtype=str), name="cell_id")
    genes = pd.Index(var.index.to_numpy(dtype=str))
    partitions = pd.read_csv(
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id"
    )
    if not partitions.index.equals(obs.index) or not partitions.cell_type.equals(
        obs.cell_type.astype(object)
    ):
        # Category/object dtype differences are irrelevant; exact values and IDs are required.
        if not partitions.index.equals(obs.index) or not np.array_equal(
            partitions.cell_type.to_numpy(dtype=str), obs.cell_type.to_numpy(dtype=str)
        ):
            raise ValueError("Phase 1 IDs/annotations disagree with frozen partitions")
    if not partitions.index.is_unique or not genes.is_unique:
        raise ValueError("Duplicated source identities")
    return source, obs, genes, partitions


def selected_ids(partitions, config, partition):
    return partitions.index[
        partitions.partition.eq(partition) & partitions.cell_type.isin(config["populations"])
    ].sort_values()


def development(root, paths, config, gate):
    source, obs, genes, partitions = inputs(root)
    reader = PartitionReader(source, obs.index, partitions)
    recovery = root / "data/interim/mouse_skin/phase2a_recovery" / BRANCH
    saved = np.load(recovery / "trajectory.npz", allow_pickle=False)
    ids = pd.Index(saved["ids"], name="cell_id")
    if not ids.equals(selected_ids(partitions, config, "train")):
        raise ValueError("Recovered training membership/order mismatch")
    counts = reader.read(ids, "gene_selection")
    features = FrozenRNAProjection(recovery / "training_features.npz")
    if not np.array_equal(features.state["training_ids"], ids):
        raise ValueError("Saved recovery transformer was fitted on different IDs")
    scores = features.transform(counts, genes)
    reconstruction = float(np.abs(scores - saved["scores"]).max())
    if reconstruction > 1e-5:
        raise ValueError(f"Recovered PCA reconstruction differs: {reconstruction}")
    cells = training_cells(partitions, ids, saved["pseudotime"])
    original = pd.read_csv(recovery / "assignments.csv", index_col="cell_id")
    if not np.allclose(cells.pseudotime, original.loc[ids].pseudotime, atol=1e-12):
        raise ValueError("Recovered pseudotime differs from persisted assignments")
    projector = PseudotimeProjector(
        neighbors=config["projection"]["neighbors"],
        maximum_dispersion=config["projection"]["maximum_dispersion"],
    ).fit(saved["scores"], cells.pseudotime.to_numpy(), ids)
    np.savez_compressed(
        paths["data"] / "projection_state.npz",
        scores=projector.scores_,
        times=projector.times_,
        ids=projector.cell_ids_,
        distance_threshold=projector.distance_threshold_,
    )
    LOG.info("Selecting genes using %s recovered training cells", len(cells))
    selected, shortlist, candidates = select_genes(counts, genes, cells, config)
    names = selected.gene_id.tolist()
    for frame, filename in [(selected, "selected_genes"), (shortlist, "candidate_genes")]:
        persist_frame(frame, paths["data"] / f"{filename}.csv", index=False)
        persist_frame(frame, paths["tables"] / f"{filename}.csv", index=False)
    persist_frame(candidates, paths["data"] / "all_gene_statistics.csv", index=False)
    log = log_normalize(counts, state="count_like")
    positions = genes.get_indexer(names)
    expression = log[:, positions].toarray()
    train_targets, models, ledger, folds = construct_targets(
        cells, expression, names, horizons=config["horizons"], reference_config=config["reference"]
    )
    train_targets = attach_projection(train_targets, cells)
    train_targets.to_parquet(
        paths["data"] / "training_targets.parquet", index=False, compression="zstd"
    )
    folds.to_csv(paths["data"] / "reference_folds.csv", index_label="cell_id")
    write_json(paths["data"] / "reference_ledger.json", ledger)
    for fold, model in models.items():
        model.save(paths["data"] / f"reference_{fold}.npz")
    domains = []
    grid = np.linspace(0, 1, 1001)
    for fold, model in models.items():
        support, _, _, _ = model.predict(grid, [BRANCH] * len(grid), delta=0)
        valid_grid = grid[support.supported]
        domains.append(
            {
                "reference_fold": fold,
                "reference_min": float(model.times_.min()),
                "reference_max": float(model.times_.max()),
                "supported_grid_min": float(valid_grid.min()),
                "supported_grid_max": float(valid_grid.max()),
                "grid_step": 0.001,
                "supported_grid_points": len(valid_grid),
                "interpretation": "query-specific support still required; gaps never filled",
            }
        )
    write_json(paths["metrics"] / "reference_domains.json", domains)
    val_ids = selected_ids(partitions, config, "validation")
    val_counts = reader.read(val_ids, "validation_projection_and_current_expression")
    val_scores = features.transform(val_counts, genes)
    val = projected_cells(partitions, val_ids, val_scores, projector)
    np.savez_compressed(
        paths["data"] / "validation_query_inputs.npz",
        ids=val_ids.to_numpy(dtype=str),
        scores=val_scores,
        target_gene_counts=val_counts[:, positions].toarray(),
        library_totals=np.asarray(val_counts.sum(axis=1)).ravel(),
    )
    val_x = log_normalize(val_counts, state="count_like")[:, positions].toarray()
    validation_targets = frozen_targets(val, val_x, models[-1], config["horizons"])
    validation_targets.to_parquet(
        paths["data"] / "validation_targets.parquet", index=False, compression="zstd"
    )
    development_cells = pd.concat([cells, val])
    development_cells.to_csv(paths["data"] / "development_assignments.csv")
    np.savez_compressed(
        paths["data"] / "training_expression.npz",
        ids=ids.to_numpy(dtype=str),
        genes=np.asarray(names),
        expression=expression,
    )
    targets = pd.concat([train_targets, validation_targets], ignore_index=True)
    summary = support_summary(targets)
    summary.to_csv(paths["tables"] / "target_support.csv", index=False)
    reasons = targets.groupby(["partition", "horizon", "unsupported_reason"], dropna=False).size()
    reasons.rename("n_gene_cell_rows").to_csv(paths["tables"] / "support_reasons.csv")
    agreement = reference_agreement(train_targets, models[-1])
    agreement.to_csv(paths["tables"] / "crossfit_full_agreement.csv", index=False)
    circularity = circularity_diagnostics(targets, models)
    write_json(paths["metrics"] / "circularity.json", circularity)
    LOG.info("Refitting training trajectory with selected genes excluded: %s", names)
    sensitivity, markers, comparisons = exclusion_sensitivity(
        counts, genes, cells, names, config, paths["data"]
    )
    markers.to_csv(paths["tables"] / "exclusion_marker_trends.csv", index=False)
    # Quantify sensitivity of supported inferred labels, not prediction performance.
    alternative = cells.copy()
    alternative["pseudotime"] = comparisons.exclusion_pseudotime_aligned
    alternative["eligible"] = np.isfinite(alternative.pseudotime)
    alt_targets, _, _, _ = construct_targets(
        alternative,
        expression,
        names,
        horizons=config["horizons"],
        reference_config=config["reference"],
    )
    key = ["cell_id", "gene_id", "horizon"]
    comparison = train_targets.merge(alt_targets, on=key, suffixes=("_primary", "_excluded"))
    rows = []
    for (gene, horizon), group in comparison.groupby(["gene_id", "horizon"]):
        both = group[group.supported_primary & group.supported_excluded]
        rows.append(
            {
                "gene_id": gene,
                "horizon": horizon,
                "common_supported": len(both),
                "primary_supported": int(group.supported_primary.sum()),
                "excluded_supported": int(group.supported_excluded.sum()),
                "future_mean_absolute_change": float(
                    (both.future_expression_primary - both.future_expression_excluded).abs().mean()
                ),
            }
        )
    pd.DataFrame(rows).to_csv(paths["tables"] / "exclusion_target_sensitivity.csv", index=False)
    population_counts = (
        partitions[partitions.cell_type.isin(config["populations"])]
        .groupby(["partition", "cell_type"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    population_counts.to_csv(paths["tables"] / "partition_counts.csv", index=False)
    metadata = {
        "stage": "development_complete_test_not_accessed",
        "config": config,
        "trajectory": BRANCH,
        "recovery_gate": gate,
        "primary_root_unchanged": gate["root"],
        "PCA_reconstruction_max_abs_error": reconstruction,
        "reference_method": "Epanechnikov local mean; observed zeros retained; no extrapolation",
        "distance_threshold": projector.distance_threshold_,
        "test_expression_accesses": 0,
        "selected_genes": names,
        "training_ids": ids.tolist(),
        "training_cells": len(cells),
        "validation_cells": len(val),
        "validation_reliable": int(val.eligible.sum()),
        "test_cells_metadata_only": len(selected_ids(partitions, config, "test")),
        "normalization_genes": len(genes),
        "versions": versions(),
        "access_log": reader.access_log,
        "exclusion_sensitivity": sensitivity,
        "models_trained": False,
        "phase3_baselines": [
            "training mean per gene",
            "pseudotime-only frozen mean curve",
            "pseudotime plus branch and reference-fold identity (exact future construction)",
            "current expression only for change",
            "pseudotime plus current expression",
            "exact curve plus current expression (exact change construction)",
            "RNA and ATAC comparisons conditioned on the same RNA information;"
            " no independent-future claim",
        ],
    }
    write_json(paths["data"] / "target_metadata.json", metadata)
    write_json(
        paths["metrics"] / "development.json",
        {key: value for key, value in metadata.items() if key != "training_ids"},
    )
    from cisreg.analysis.stage2b_outputs import make_figures, write_report

    make_figures(
        paths,
        saved,
        cells,
        expression,
        models,
        targets,
        comparisons,
        summary,
        agreement,
        circularity,
    )
    write_report(paths, metadata)
    files = [
        p
        for p in paths["data"].rglob("*")
        if p.is_file() and p.name != "development_completion.json"
    ]
    files += [
        p
        for p in paths["results"].rglob("*")
        if p.is_file() and p.name not in {"development_validation.json", "validation.json"}
    ]
    files += [paths["report"]]
    write_json(
        paths["data"] / "development_completion.json",
        {"code": code_state(root), "versions": versions(), "artifacts": artifacts(root, files)},
    )


def assert_development(root, paths):
    manifest = read_json(paths["data"] / "development_completion.json")
    # The final report and support table are extended after test, not frozen fitted state.
    if manifest["code"] != code_state(root) or manifest["versions"] != versions():
        raise ValueError("Code/environment changed; development must be rerun before freezing")
    if not artifacts_valid(root, manifest["artifacts"]):
        raise ValueError("Development outputs changed or are incomplete")


def freeze(root, paths, config):
    assert_development(root, paths)
    evidence = read_json(paths["metrics"] / "development_validation.json")
    if evidence["status"] != "passed" or not all(e["returncode"] == 0 for e in evidence["checks"]):
        raise ValueError("Development independent validation and full checks must pass first")
    fitted = [
        paths["data"] / name
        for name in [
            "selected_genes.csv",
            "reference_folds.csv",
            "reference_ledger.json",
            "projection_state.npz",
            "target_metadata.json",
            "development_assignments.csv",
            "training_targets.parquet",
            "validation_targets.parquet",
            "exclusion_features.npz",
            "exclusion_trajectory.npz",
        ]
    ]
    fitted += list(paths["data"].glob("reference_*.npz"))
    recovered = root / "data/interim/mouse_skin/phase2a_recovery" / BRANCH
    fitted += [recovered / n for n in ["training_features.npz", "trajectory.npz", "result.json"]]
    fitted += [root / "data/interim/mouse_skin/phase2/cell_partitions.csv"]
    manifest = {
        "status": "frozen_before_test_expression_access",
        "config": config,
        "chosen_trajectory": BRANCH,
        "selected_genes": read_json(paths["data"] / "target_metadata.json")["selected_genes"],
        "training_ids": read_json(paths["data"] / "target_metadata.json")["training_ids"],
        "root": read_json(paths["data"] / "target_metadata.json")["primary_root_unchanged"],
        "code": code_state(root),
        "versions": versions(),
        "fitted_state": artifacts(root, fitted),
        "development_validation": artifacts(
            root, [paths["metrics"] / "development_validation.json"]
        ),
        "preservation": sha256(paths["data"] / "preservation.json"),
        "test_generation_policy": (
            "one exclusive journal; no test distribution inspection or tuning"
        ),
    }
    write_json(paths["data"] / "freeze_manifest.json", manifest)


def verify_freeze(root, paths):
    manifest = read_json(paths["data"] / "freeze_manifest.json")
    if manifest["code"] != code_state(root) or manifest["versions"] != versions():
        raise ValueError("Frozen code/environment changed; test generation cannot be repeated")
    if not artifacts_valid(root, manifest["fitted_state"] | manifest["development_validation"]):
        raise ValueError("Frozen fitting or validation state changed")
    return manifest


def finalize_test(root, paths):
    manifest = verify_freeze(root, paths)
    config = manifest["config"]
    complete = paths["data"] / "test_completion.json"
    if complete.exists():
        done = read_json(complete)
        if done["freeze_sha256"] != sha256(
            paths["data"] / "freeze_manifest.json"
        ) or not artifacts_valid(root, done["artifacts"]):
            raise ValueError("Final test artifacts do not match their one-time generation record")
        LOG.info("Reusing verified test targets; test expression will not be read again")
        return
    # Exclusive creation precedes any test read; an interrupted attempt requires an audit.
    journal = paths["data"] / "test_generation_started.json"
    with journal.open("x") as handle:
        json.dump(
            {
                "freeze_sha256": sha256(paths["data"] / "freeze_manifest.json"),
                "status": "started; never automatically retry a partial test generation",
            },
            handle,
        )
    source, obs, genes, partitions = inputs(root)
    reader = PartitionReader(source, obs.index, partitions)
    reader.training_frozen = True
    ids = selected_ids(partitions, config, "test")
    counts = reader.read(ids, "frozen_test_projection_and_current_expression_once")
    recovery = root / "data/interim/mouse_skin/phase2a_recovery" / BRANCH
    features = FrozenRNAProjection(recovery / "training_features.npz")
    state = np.load(paths["data"] / "projection_state.npz", allow_pickle=False)
    projector = PseudotimeProjector(
        neighbors=config["projection"]["neighbors"],
        maximum_dispersion=config["projection"]["maximum_dispersion"],
    ).fit(state["scores"], state["times"], state["ids"])
    if projector.distance_threshold_ != float(state["distance_threshold"]):
        raise ValueError("Training projection threshold changed")
    scores = features.transform(counts, genes)
    cells = projected_cells(partitions, ids, scores, projector)
    model = load_reference(paths["data"] / "reference_-1.npz", config["reference"])
    expression = log_normalize(counts, state="count_like")[
        :, genes.get_indexer(model.gene_ids_)
    ].toarray()
    np.savez_compressed(
        paths["data"] / "test_query_inputs.npz",
        ids=ids.to_numpy(dtype=str),
        scores=scores,
        target_gene_counts=counts[:, genes.get_indexer(model.gene_ids_)].toarray(),
        library_totals=np.asarray(counts.sum(axis=1)).ravel(),
    )
    targets = frozen_targets(cells, expression, model, config["horizons"])
    targets.to_parquet(paths["data"] / "test_targets.parquet", index=False, compression="zstd")
    cells.to_csv(paths["data"] / "test_assignments.csv")
    # Technical counts only; support_summary deliberately leaves test outcome variances null.
    summary = support_summary(targets)
    summary.to_csv(paths["tables"] / "test_support.csv", index=False)
    done = {
        "status": "test_targets_generated_once",
        "test_cells": len(cells),
        "reliable_cells": int(cells.eligible.sum()),
        "access_log": reader.access_log,
        "freeze_sha256": sha256(paths["data"] / "freeze_manifest.json"),
    }
    done["artifacts"] = artifacts(
        root,
        [
            paths["data"] / "test_targets.parquet",
            paths["data"] / "test_assignments.csv",
            paths["data"] / "test_query_inputs.npz",
            paths["tables"] / "test_support.csv",
            journal,
        ],
    )
    write_json(complete, done)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["develop", "finalize-test", "all"], default="all")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.resolve()
    paths = locations(root)
    config = yaml.safe_load((root / "configs/phase2b.yaml").read_text())
    gate = verify_sources(root, paths)
    with threadpool_limits(limits=4):
        frozen = (paths["data"] / "freeze_manifest.json").exists()
        if args.stage in ["develop", "all"] and not frozen:
            completion = paths["data"] / "development_completion.json"
            valid = completion.exists() and read_json(completion)["code"] == code_state(root)
            valid = valid and artifacts_valid(root, read_json(completion)["artifacts"])
            if valid:
                LOG.info("Reusing verified development outputs")
            else:
                development(root, paths, config, gate)
        if args.stage == "all" and not frozen:
            subprocess.run(
                [
                    sys.executable,
                    str(root / "scripts/validate_phase2b_outputs.py"),
                    "--development",
                    "--checks",
                ],
                cwd=root,
                check=True,
            )
            freeze(root, paths, config)
        if args.stage in ["all", "finalize-test"]:
            finalize_test(root, paths)
            subprocess.run(
                [sys.executable, str(root / "scripts/validate_phase2b_outputs.py")],
                cwd=root,
                check=True,
            )
            from cisreg.analysis.stage2b_outputs import write_report

            write_report(
                paths,
                read_json(paths["data"] / "target_metadata.json"),
                read_json(paths["data"] / "test_completion.json"),
            )
        elif frozen:
            verify_freeze(root, paths)
            LOG.info("Frozen development reused; no refitting is permitted")


if __name__ == "__main__":
    main()
