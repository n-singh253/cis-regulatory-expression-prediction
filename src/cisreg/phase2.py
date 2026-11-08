"""Mouse-only Phase 2 runner with a hard scientific trajectory gate."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import sparse_dataset
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

from cisreg.analysis.lineage import (
    TACS,
    TERMINALS,
    branch_support,
    connectivity_summary,
    primary_branch_mask,
    training_graph,
)
from cisreg.analysis.phase2_plots import target_figures, trajectory_figures
from cisreg.analysis.phase2_report import phase2_report
from cisreg.analysis.target_diagnostics import (
    circularity_diagnostics,
    gene_candidates,
    support_summary,
)
from cisreg.analysis.targets import construct_targets
from cisreg.analysis.trajectory import (
    PseudotimeProjector,
    candidate_roots,
    fit_dpt,
    marker_matrix,
    standardized_marker_scores,
    trajectory_gate,
)
from cisreg.data.inventory import read_metadata, sha256
from cisreg.data.preprocess import align_paired, log_normalize
from cisreg.data.splits import make_partitions, validate_partitions
from cisreg.features.preprocessing import TrainingRNAFeatures
from cisreg.phase1 import (
    artifacts,
    artifacts_valid,
    persist_frame,
    write_json,
)
from cisreg.phase1 import (
    versions as phase1_versions,
)

LOG = logging.getLogger("cisreg.phase2")


def versions():
    """Include the Parquet dependency without altering Phase 1 provenance utilities."""
    return phase1_versions() | {"pyarrow": importlib.metadata.version("pyarrow")}


def paths_for(root):
    paths = {
        "data": root / "data/interim/mouse_skin/phase2",
        "trajectory": root / "results/figures/trajectory",
        "targets": root / "results/figures/targets",
        "tables": root / "results/tables",
        "metrics": root / "results/metrics",
        "report": root / "reports/interim/phase2_summary.md",
    }
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def preserve_phase1(root, destination):
    """Snapshot all raw/Phase 1 artifacts, excluding only newly named Phase 2 artifacts."""
    validation = json.loads((root / "results/metrics/phase1_validation.json").read_text())
    if validation["status"] != "passed":
        raise ValueError("Phase 1 validation has not passed")
    inventory = json.loads((root / "results/metrics/dataset_inventory.json").read_text())
    files = []
    for dataset in inventory.values():
        for item in dataset.values():
            path = root / item["path"]
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Raw checksum mismatch: {path}")
            files.append(path)
    for name in ["mouse_skin", "bone_marrow"]:
        manifest = json.loads((root / f"data/interim/{name}/completion.json").read_text())
        if not artifacts_valid(root, manifest["artifacts"]):
            raise ValueError(f"Phase 1 artifact integrity failed: {name}")
        files.extend(root / p for p in manifest["artifacts"])
    files.extend(
        root / name
        for name in [
            "reports/interim/phase1_summary.md",
            "results/metrics/phase1_validation.json",
            "results/metrics/dataset_inventory.json",
            "results/metrics/qc_summary.json",
            "results/metrics/cache_validation.json",
            "results/metrics/execution_status.json",
        ]
    )
    recorded = artifacts(root, files)
    if destination.exists():
        previous = json.loads(destination.read_text())
        if previous != recorded:
            raise ValueError("Raw/Phase 1 artifacts changed since the Phase 2 snapshot")
    else:
        write_json(destination, recorded)
    mouse = inventory["mouse_skin"]
    # Discover processed paths from the validated result, not a filename assumption.
    result = json.loads((root / "data/interim/mouse_skin/phase1_result.json").read_text())
    rna = root / result["embeddings"]["rna"]["processed_path"]
    atac = root / result["embeddings"]["atac"]["processed_path"]
    rna_obs, genes = read_metadata(rna)
    atac_obs, _ = read_metadata(atac)
    if not np.array_equal(align_paired(rna_obs, atac_obs), np.arange(len(rna_obs))):
        raise ValueError("Processed paired row order changed")
    if not all(v["matrices"]["X"]["integer_valued"] for v in mouse.values()):
        raise ValueError("Mouse count-like representation was not validated")
    return rna, rna_obs, genes, recorded


class PartitionReader:
    """Restrict expression reads to training until explicit training-state freezing."""

    def __init__(self, path, source_ids, partitions):
        self.path = path
        self.source_ids = pd.Index(source_ids)
        self.partitions = partitions
        self.training_frozen = False
        self.access_log = []

    def read(self, cell_ids, purpose):
        ids = pd.Index(cell_ids)
        if not ids.is_unique:
            raise ValueError("Duplicate read IDs")
        membership = self.partitions.loc[ids, "partition"]
        if (
            purpose in {"fit", "gene_selection", "reference_fit"}
            and not membership.eq("train").all()
        ):
            raise ValueError("Training-only expression access violated")
        if membership.eq("test").any() and not self.training_frozen:
            raise ValueError("Test expression access before training choices were frozen")
        positions = self.source_ids.get_indexer(ids)
        if (positions < 0).any():
            raise ValueError("Unknown cell IDs")
        self.access_log.append(
            {
                "purpose": purpose,
                "n_cells": len(ids),
                "partitions": membership.value_counts().to_dict(),
                "training_frozen": self.training_frozen,
            }
        )
        with h5py.File(self.path, "r") as f:
            return sparse_dataset(f["layers/counts"])[positions]


def freeze_partitions(obs, config, path):
    expected = make_partitions(obs, seed=config["seed"], group_key=config["split"]["group_key"])
    if path.exists():
        existing = pd.read_csv(path, index_col="cell_id")
        if not existing.index.equals(expected.index) or not existing.partition.equals(
            expected.partition
        ):
            raise ValueError(
                "Existing frozen partitions differ; use a new protocol output directory"
            )
        validate_partitions(existing, group_key=config["split"]["group_key"])
    else:
        persist_frame(expected, path)
    return expected


def state_fingerprint(root, config, preserved, partitions):
    code = {str(p.relative_to(root)): sha256(p) for p in (root / "src/cisreg").rglob("*.py")}
    payload = {
        "config": config,
        "inputs": preserved,
        "code": code,
        "versions": versions(),
        "partition_ids": partitions.partition.to_dict(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def fit_trajectory_stage(reader, partitions, genes, config, paths):
    """Build all branch/root/configuration decisions exclusively from training expression."""
    ids = partitions.index[partitions.partition.eq("train")]
    obs = partitions.loc[ids].copy()
    counts = reader.read(ids, "fit")
    feature_ids = genes.index
    joint_features = TrainingRNAFeatures(**config["rna"], seed=config["seed"]).fit(
        counts, feature_ids, ids
    )
    joint_scores = joint_features.transform(counts, feature_ids)
    joint_features.save(paths["data"] / "joint_training_preprocessing.npz")
    supports, connectivities, graphs = {}, [], {}
    for k in config["neighbors"]:
        LOG.info("Training-only joint graph k=%s", k)
        graph = training_graph(joint_scores, n_neighbors=k, seed=config["seed"])
        supports[k], components = branch_support(graph.obsp["connectivities"], obs.cell_type)
        summary = connectivity_summary(graph.obsp["connectivities"], obs.cell_type)
        summary["neighbors"] = k
        connectivities.append(summary)
        graphs[k] = graph
    mask = primary_branch_mask(
        obs.cell_type, supports, minimum=config["branch_minimum_probability"]
    )
    branch_table = pd.DataFrame(index=ids)
    branch_table["cell_type"] = obs.cell_type
    branch_table["eligible_primary_branch"] = mask
    for k, probability in supports.items():
        for j, terminal in enumerate(TERMINALS):
            branch_table[f"k{k}_{terminal}"] = probability[:, j]
    persist_frame(branch_table, paths["data"] / "training_branch_support.csv")
    connectivity = pd.concat(connectivities, ignore_index=True)
    persist_frame(connectivity, paths["tables"] / "phase2_branch_connectivity.csv", index=False)
    primary_ids, primary_obs = ids[mask], obs.loc[ids[mask]].copy()
    if isinstance(primary_obs.cell_type.dtype, pd.CategoricalDtype):
        primary_obs["cell_type"] = primary_obs.cell_type.cat.remove_unused_categories()
    if len(primary_ids) < 12 or not primary_obs.cell_type.isin(TACS).any():
        raise ValueError("No supported TAC-to-hair-shaft primary branch")
    LOG.info(
        "Primary branch contains %s training cells: %s",
        len(primary_ids),
        primary_obs.cell_type.value_counts().to_dict(),
    )
    primary_counts = counts[mask]
    features = TrainingRNAFeatures(**config["rna"], seed=config["seed"]).fit(
        primary_counts, feature_ids, primary_ids
    )
    scores = features.transform(primary_counts, feature_ids)
    features.save(paths["data"] / "primary_training_preprocessing.npz")
    expression = log_normalize(primary_counts, state="count_like")
    markers = marker_matrix(expression, feature_ids)
    marker_scores = standardized_marker_scores(markers)
    roots, chosen = candidate_roots(
        scores, primary_obs.cell_type, primary_ids, marker_scores, seed=config["seed"]
    )
    root_evidence = pd.DataFrame(roots)
    for gene in markers:
        root_evidence[f"expression_{gene}"] = [float(markers[gene].iloc[r["row"]]) for r in roots]
    persist_frame(root_evidence, paths["tables"] / "phase2_root_candidates.csv", index=False)
    marker_summary = []
    for population in primary_obs.cell_type.unique():
        selected = primary_obs.cell_type.eq(population).to_numpy()
        for gene in markers:
            values = markers[gene].to_numpy()[selected]
            marker_summary.append(
                {
                    "population": population,
                    "gene": gene,
                    "mean_expression": float(values.mean()),
                    "detection_rate": float((values > 0).mean()),
                }
            )
    persist_frame(
        pd.DataFrame(marker_summary), paths["tables"] / "phase2_marker_evidence.csv", index=False
    )
    trajectories, primary_graphs, root_records = {}, {}, []
    for k in config["neighbors"]:
        graph = training_graph(scores, n_neighbors=k, seed=config["seed"])
        primary_graphs[k] = graph
        for root in roots:
            LOG.info("Training DPT k=%s root=%s (%s)", k, root["population"], root["kind"])
            try:
                t, coords, component, scale = fit_dpt(graph, root["row"], seed=config["seed"])
                trajectories[(k, root["cell_id"])] = t, coords, component, scale
            except ValueError as exc:
                root_records.append({"neighbors": k, **root, "error": str(exc)})
    key = (config["primary_neighbors"], chosen["cell_id"])
    if key not in trajectories:
        raise ValueError("The biologically selected root has no valid diffusion trajectory")
    time_values, coords, component, scale = trajectories[key]
    stability_rows = []
    for k in config["neighbors"]:
        for root in roots:
            alternative = trajectories.get((k, root["cell_id"]))
            t = alternative[0] if alternative is not None else np.full(len(primary_ids), np.nan)
            common = np.isfinite(t) & np.isfinite(time_values)
            comparable = (
                common.sum() >= 20 and np.ptp(t[common]) > 0 and np.ptp(time_values[common]) > 0
            )
            rho = (
                float(spearmanr(t[common], time_values[common]).statistic) if comparable else np.nan
            )
            hair = primary_obs.cell_type.eq(TERMINALS[0]).to_numpy()
            early = primary_obs.cell_type.eq(root["population"]).to_numpy()
            direction = (
                bool(np.nanmedian(t[hair]) > np.nanmedian(t[early])) if comparable else False
            )
            stability_rows.append(
                {
                    "neighbors": k,
                    "root_id": root["cell_id"],
                    "root_population": root["population"],
                    "root_kind": root["kind"],
                    "spearman": rho,
                    "comparable": comparable and (k, root["cell_id"]) != key,
                    "direction_agrees": direction,
                    "common_cells": int(common.sum()),
                    "root_component_fraction": float(np.isfinite(t).mean()),
                }
            )
    stability = pd.DataFrame(stability_rows)
    gate = trajectory_gate(
        time_values,
        primary_obs.cell_type,
        chosen,
        markers,
        marker_scores,
        stability,
        config["gate"],
    )
    primary_obs["early_score"] = marker_scores.early_score.to_numpy()
    primary_obs["terminal_score"] = marker_scores.terminal_score.to_numpy()
    primary_obs["pseudotime"] = time_values
    primary_obs["eligible"] = component & np.isfinite(time_values)
    primary_obs["branch"] = "hair_shaft_conditioned"
    primary_obs["exclusion_reason"] = np.where(primary_obs.eligible, "", "disconnected_from_root")
    persist_frame(primary_obs, paths["data"] / "training_trajectory_assignments.csv")
    persist_frame(stability, paths["tables"] / "trajectory_diagnostics.csv", index=False)
    np.savez_compressed(
        paths["data"] / "training_trajectory.npz",
        ids=np.asarray(primary_ids, dtype=str),
        scores=scores,
        diffusion=coords,
        pseudotime=time_values,
    )
    trajectory_figures(
        scores,
        coords,
        time_values,
        primary_obs,
        chosen,
        markers,
        connectivity[connectivity.neighbors.eq(config["primary_neighbors"])],
        stability,
        paths,
    )
    projector = PseudotimeProjector(**config["projection"]).fit(scores, time_values, primary_ids)
    metadata = {
        "status": "passed" if gate["passed"] else "scientifically_blocked",
        "gate": gate,
        "root": chosen,
        "roots_considered": roots,
        "chosen_root_marker_expression": {
            gene: float(markers[gene].iloc[chosen["row"]]) for gene in markers
        },
        "root_errors": root_records,
        "scale": scale,
        "primary_training_cells": len(primary_ids),
        "primary_population_counts": primary_obs.cell_type.value_counts().to_dict(),
        "candidate_training_cells": len(ids),
        "excluded_training_cells": int((~mask).sum()),
        "branching": "Terminal-anchor support distinguishes annotated endpoints; not "
        "independently observed fates.",
        "projection_distance_threshold": projector.distance_threshold_,
        "no_biological_replicates": True,
        "test_expression_accessed": False,
    }
    write_json(paths["data"] / "trajectory_metadata.json", metadata)
    return {
        "metadata": metadata,
        "joint_features": joint_features,
        "joint_scores": joint_scores,
        "joint_ids": ids,
        "supports": supports,
        "features": features,
        "scores": scores,
        "primary_obs": primary_obs,
        "counts": primary_counts,
        "expression": expression,
        "projector": projector,
        "graph": primary_graphs[config["primary_neighbors"]],
        "root": chosen,
        "markers": markers,
        "stability": stability,
    }


def project_cells(stage, reader, partitions, feature_ids, partition, config):
    """Project one held-out partition using exclusively frozen training references."""
    ids = partitions.index[partitions.partition.eq(partition)]
    counts = reader.read(ids, "projection")
    joint = stage["joint_features"].transform(counts, feature_ids)
    index = NearestNeighbors(n_neighbors=min(15, len(stage["joint_ids"])), algorithm="brute").fit(
        stage["joint_scores"]
    )
    distances, neighbors = index.kneighbors(joint)
    weights = 1 / np.maximum(distances, 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    projected_support = {
        k: np.sum(np.nan_to_num(p[neighbors], nan=0) * weights[:, :, None], axis=1)
        for k, p in stage["supports"].items()
    }
    obs = partitions.loc[ids].copy()
    branch_ok = primary_branch_mask(
        obs.cell_type, projected_support, minimum=config["branch_minimum_probability"]
    )
    scores = stage["features"].transform(counts, feature_ids)
    projection = stage["projector"].transform(scores)
    projection.index = ids
    obs = pd.concat([obs, projection], axis=1)
    obs["branch_support"] = projected_support[config["primary_neighbors"]][:, 0]
    obs["branch"] = np.where(branch_ok, "hair_shaft_conditioned", "unassigned")
    obs["eligible"] = branch_ok & obs.projection_reliable
    obs["exclusion_reason"] = np.where(
        ~branch_ok,
        "outside_or_ambiguous_primary_branch",
        np.where(obs.projection_reliable, "", "unreliable_projection"),
    )
    return obs


def select_target_genes(stage, feature_ids, config, paths):
    cells = stage["primary_obs"]
    valid = cells.eligible.to_numpy()
    cells = cells.loc[valid].copy()
    expression = stage["expression"][valid]
    all_genes, candidates = gene_candidates(
        expression, feature_ids, cells.pseudotime.to_numpy(), config["gene_selection"]
    )
    candidate_ids = candidates.gene_id.tolist()
    if len(candidate_ids) < 5:
        persist_frame(all_genes, paths["data"] / "candidate_gene_statistics.csv", index=False)
        return [], {
            "status": "insufficient_gene_support",
            "reason": "Fewer than five eligible expression trends",
        }
    candidate_x = expression[:, pd.Index(feature_ids).get_indexer(candidate_ids)]
    targets, _, _, _ = construct_targets(
        cells, candidate_x, candidate_ids, horizons=(0.1,), reference_config=config["reference"]
    )
    summary = support_summary(targets)
    check = summary[summary.partition.eq("train")].set_index("gene_id")
    candidates = candidates.copy()
    candidates["valid_training_target_fraction"] = candidates.gene_id.map(check.valid_fraction)
    candidates["future_curve_variance"] = candidates.gene_id.map(check.future_variance)
    supported = candidates[
        (candidates.valid_training_target_fraction >= 0.5)
        & (candidates.future_curve_variance > config["gene_selection"]["minimum_curve_variance"])
    ]
    preferred = supported[supported.literature_supported].head(4)
    rest = supported[~supported.gene_id.isin(preferred.gene_id)].sort_values(
        ["absolute_association", "gene_id"], ascending=[False, True]
    )
    selected = pd.concat([preferred, rest]).head(8).copy()
    selected["selection_rationale"] = np.where(
        selected.literature_supported,
        "training trend/support plus literature relevance",
        "training trend/support; biological function unverified",
    )
    selected["identifier_type"] = (
        "dataset feature identifier (gene symbol); Ensembl mapping unavailable"
    )
    persist_frame(all_genes, paths["data"] / "candidate_gene_statistics.csv", index=False)
    persist_frame(candidates, paths["tables"] / "phase2_gene_candidate_shortlist.csv", index=False)
    persist_frame(selected, paths["tables"] / "target_gene_selection.csv", index=False)
    if len(selected) < 5:
        return [], {
            "status": "insufficient_gene_support",
            "reason": "Fewer than five genes meet curve/support requirements",
        }
    persist_frame(selected, paths["data"] / "selected_genes.csv", index=False)
    return selected.gene_id.tolist(), {"status": "passed", "n_selected": len(selected)}


def exclusion_sensitivity(stage, feature_ids, selected, config, paths):
    """Keep primary membership/root fixed; refit a diagnostic manifold without target genes."""
    obs = stage["primary_obs"]
    transform = TrainingRNAFeatures(**config["rna"], seed=config["seed"], excluded_genes=selected)
    transform.fit(stage["counts"], feature_ids, obs.index)
    scores = transform.transform(stage["counts"], feature_ids)
    graph = training_graph(scores, n_neighbors=config["primary_neighbors"], seed=config["seed"])
    times, _, component, _ = fit_dpt(graph, stage["root"]["row"], seed=config["seed"])
    valid = np.isfinite(times) & np.isfinite(obs.pseudotime)
    rho = float(spearmanr(times[valid], obs.pseudotime.to_numpy()[valid]).statistic)
    sensitivity_obs = obs.copy()
    sensitivity_obs["pseudotime"] = times
    sensitivity_obs["eligible"] &= component
    gene_x = stage["expression"][:, pd.Index(feature_ids).get_indexer(selected)]
    alternate, _, _, _ = construct_targets(
        sensitivity_obs, gene_x, selected, reference_config=config["reference"]
    )
    baseline, _, _, _ = construct_targets(
        obs, gene_x, selected, reference_config=config["reference"]
    )
    joined = baseline.merge(
        alternate, on=["cell_id", "gene_id", "horizon"], suffixes=("_primary", "_excluded")
    )
    rows = []
    for gene, group in joined.groupby("gene_id"):
        available = group.supported_primary & group.supported_excluded
        rows.append(
            {
                "gene_id": gene,
                "paired_supported_targets": int(available.sum()),
                "future_label_mean_absolute_difference": float(
                    np.abs(
                        group.loc[available, "future_expression_primary"]
                        - group.loc[available, "future_expression_excluded"]
                    ).mean()
                )
                if available.any()
                else None,
            }
        )
    transform.save(paths["data"] / "target_excluded_preprocessing.npz")
    persist_frame(
        pd.DataFrame({"pseudotime": times}, index=obs.index),
        paths["data"] / "target_excluded_pseudotime.csv",
    )
    persist_frame(
        pd.DataFrame(rows), paths["tables"] / "phase2_target_exclusion_sensitivity.csv", index=False
    )
    return {
        "status": "completed",
        "pseudotime_spearman": rho,
        "root_component_fraction": float(component.mean()),
        "target_genes_excluded_from_features": selected,
        "primary_analysis_replaced": False,
        "caveat": "Removing target genes from features does not remove correlated RNA "
        "information or deterministic reference-curve circularity",
    }


def target_stage(stage, reader, partitions, genes, config, paths, fingerprint):
    if not stage["metadata"]["gate"]["passed"]:
        return {"status": "scientifically_blocked", "reason": "Stage 2A gate failed"}
    LOG.info("Selecting target genes using training RNA only")
    selected, selection = select_target_genes(stage, genes.index, config, paths)
    if not selected:
        return selection
    LOG.info("Diagnostic trajectory excluding selected targets: %s", selected)
    sensitivity = exclusion_sensitivity(stage, genes.index, selected, config, paths)
    # All choices are frozen BEFORE opening test expression, including target-gene sensitivity.
    frozen = {
        "fingerprint": fingerprint,
        "root": stage["root"],
        "selected_genes": selected,
        "config": config,
        "sensitivity": sensitivity,
        "training_ids": stage["primary_obs"].index.tolist(),
        "test_outcomes_used_for_decisions": False,
    }
    write_json(paths["data"] / "training_choices_frozen.json", frozen)
    reader.training_frozen = True
    validation = project_cells(stage, reader, partitions, genes.index, "validation", config)
    test = project_cells(stage, reader, partitions, genes.index, "test", config)
    assignments = assemble_assignments(stage, partitions, validation, test)
    persist_frame(assignments, paths["data"] / "trajectory_assignments.csv")
    candidate_ids = partitions.index[partitions.partition.ne("excluded")]
    counts = reader.read(candidate_ids, "target_queries_after_freeze")
    expression = log_normalize(counts, state="count_like")
    gene_x = expression[:, genes.index.get_indexer(selected)]
    targets, models, ledger, folds = construct_targets(
        assignments.loc[candidate_ids], gene_x, selected, reference_config=config["reference"]
    )
    targets.to_parquet(
        paths["data"] / "gene_targets.parquet", engine="pyarrow", compression="zstd", index=False
    )
    persist_frame(folds, paths["data"] / "reference_folds.csv")
    write_json(paths["data"] / "reference_membership.json", ledger)
    for fold, model in models.items():
        model.save(paths["data"] / f"reference_fold_{fold}.npz")
    support = support_summary(targets)
    persist_frame(support, paths["tables"] / "target_support_summary.csv", index=False)
    circularity = circularity_diagnostics(targets, models)
    circularity["target_gene_exclusion_sensitivity"] = sensitivity
    write_json(paths["metrics"] / "phase2_circularity_diagnostics.json", circularity)
    target_figures(targets, paths)
    return {
        "status": "completed",
        "selected_genes": selected,
        "n_target_rows": len(targets),
        "valid_targets_by_partition": targets.groupby("partition").supported.sum().to_dict(),
        "horizons": [0.05, 0.1, 0.15],
        "test_expression_accessed_after_freeze_only": True,
        "sensitivity": sensitivity,
    }


def assemble_assignments(stage, partitions, validation=None, test=None):
    frame = partitions.copy()
    frame["pseudotime"] = np.nan
    frame["branch"] = "unassigned"
    frame["eligible"] = False
    frame["assignment_method"] = "not_assigned"
    frame["exclusion_reason"] = np.where(
        frame.partition.eq("excluded"),
        "outside_candidate_populations",
        "outside_or_ambiguous_primary_branch",
    )
    for obs in [stage["primary_obs"], validation, test]:
        if obs is None:
            continue
        for column in obs:
            if column not in frame:
                frame[column] = (
                    pd.Series(pd.NA, index=frame.index, dtype="boolean")
                    if pd.api.types.is_bool_dtype(obs[column])
                    else np.nan
                )
            # Assign each column separately to retain pandas-compatible column dtypes.
            if obs[column].dtype == object and frame[column].dtype != object:
                frame[column] = frame[column].astype(object)
            frame.loc[obs.index, column] = obs[column].to_numpy()
    train_ids = stage["primary_obs"].index
    frame.loc[train_ids, "assignment_method"] = "exact_training_DPT"
    frame.index.name = "cell_id"
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["trajectory", "targets", "all"], default="all")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--force", action="store_true", help="Recompute derived Phase 2 stages")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.resolve()
    paths = paths_for(root)
    config = yaml.safe_load((root / "configs/mouse_skin.yaml").read_text())["phase2"]
    started = time.monotonic()
    rna, obs, genes, preserved = preserve_phase1(root, paths["data"] / "phase1_preservation.json")
    partitions = freeze_partitions(obs, config, paths["data"] / "cell_partitions.csv")
    fingerprint = state_fingerprint(root, config, preserved, partitions)
    protocol_path = paths["data"] / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text())["config"] != config:
            raise SystemExit(
                "Frozen Phase 2 configuration changed; archive outputs for a new protocol"
            )
    if config["split"]["fractions"] != [0.7, 0.15, 0.15]:
        raise ValueError("This prespecified protocol uses 70/15/15 partitions")
    if config["horizons"] != [0.05, 0.1, 0.15] or config["main_horizon"] != 0.1:
        raise ValueError("This prespecified protocol uses horizons 0.05/0.10/0.15")
    previous_path = paths["data"] / "phase2_result.json"
    previous = json.loads(previous_path.read_text()) if previous_path.exists() else {}
    if (
        previous.get("targets", {}).get("status") == "completed"
        and previous.get("fingerprint") != fingerprint
    ):
        raise SystemExit(
            "Completed frozen targets have different provenance; archive before a new run"
        )
    manifest_path = paths["data"] / "completion.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    cache_stage_satisfied = (
        args.stage == "trajectory" or previous.get("targets", {}).get("status") != "not_run"
    )
    if (
        not args.force
        and manifest.get("fingerprint") == fingerprint
        and artifacts_valid(root, manifest.get("artifacts", {}))
        and cache_stage_satisfied
        and (args.stage != "targets" or previous.get("targets", {}).get("status") == "completed")
    ):
        LOG.info(
            "Reusing verified Phase 2 outputs. Stage 2A: %s; Stage 2B: %s",
            previous["trajectory"]["status"],
            previous["targets"]["status"],
        )
        return
    write_json(protocol_path, {"config": config, "fingerprint": fingerprint})
    reader = PartitionReader(rna, obs.index, partitions)
    existing = paths["data"] / "trajectory_metadata.json"
    if args.stage == "targets" and (
        not existing.exists()
        or not json.loads(existing.read_text())["gate"]["passed"]
        or previous.get("fingerprint") != fingerprint
    ):
        raise SystemExit("Stage 2B requires an existing passing Stage 2A; no targets generated")
    stage = fit_trajectory_stage(reader, partitions, genes, config, paths)
    result = {
        "trajectory": stage["metadata"],
        "targets": {"status": "not_run"},
        "fingerprint": fingerprint,
        "versions": versions(),
        "platform": platform.platform(),
    }
    # Validation projection is diagnostic only, after root/graph choices are already frozen.
    validation = project_cells(stage, reader, partitions, genes.index, "validation", config)
    assignments = assemble_assignments(stage, partitions, validation=validation)
    persist_frame(assignments, paths["data"] / "trajectory_assignments.csv")
    projection_summary = (
        validation.groupby(["cell_type", "eligible"], observed=True)
        .size()
        .rename("n_cells")
        .reset_index()
    )
    persist_frame(
        projection_summary, paths["tables"] / "phase2_validation_projection.csv", index=False
    )
    result["validation_projection"] = {
        "n_cells": len(validation),
        "eligible_cells": int(validation.eligible.sum()),
        "reliable_projection_fraction": float(validation.projection_reliable.mean()),
        "median_dispersion": float(validation.projection_dispersion.median()),
        "median_distance": float(validation.projection_distance.median()),
    }
    if not stage["metadata"]["gate"]["passed"]:
        result["targets"] = {
            "status": "scientifically_blocked",
            "reason": "Prespecified Stage 2A gate failed",
        }
        write_json(
            paths["metrics"] / "phase2_circularity_diagnostics.json",
            {
                "status": "not_run",
                "reason": "Stage 2A scientific gate failed",
                "numeric_target_diagnostics_computed": False,
                "structural_caveat": "Frozen reference targets would be deterministic from "
                "pseudotime, branch,"
                " reference fold, and (for change) current expression.",
            },
        )
    elif args.stage != "trajectory":
        result["targets"] = target_stage(
            stage, reader, partitions, genes, config, paths, fingerprint
        )
    if not artifacts_valid(root, preserved):
        raise RuntimeError("Raw/Phase 1 artifact preservation check failed")
    result["raw_and_phase1_unchanged"] = True
    result["access_log"] = reader.access_log
    result["elapsed_seconds"] = time.monotonic() - started
    write_json(paths["data"] / "phase2_result.json", result)
    write_json(paths["metrics"] / "phase2_execution.json", result)
    phase2_report(root, paths, result)
    files = list(paths["data"].glob("*")) + list(paths["trajectory"].glob("*.png"))
    files += list(paths["targets"].glob("*.png"))
    files += list(paths["tables"].glob("phase2_*.csv"))
    files += [
        paths["tables"] / "trajectory_diagnostics.csv",
        paths["report"],
        paths["metrics"] / "phase2_execution.json",
        paths["metrics"] / "phase2_circularity_diagnostics.json",
    ]
    if result["targets"]["status"] == "completed":
        files += [
            paths["tables"] / "target_gene_selection.csv",
            paths["tables"] / "target_support_summary.csv",
        ]
    write_json(
        manifest_path,
        {
            "fingerprint": fingerprint,
            "artifacts": artifacts(root, [p for p in files if p != manifest_path]),
        },
    )
    LOG.info(
        "Phase 2A: %s; Phase 2B: %s", result["trajectory"]["status"], result["targets"]["status"]
    )
    LOG.info("Finished in %.1f seconds", result["elapsed_seconds"])


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4):
        main()
