"""Phase 5A: guarded raw-RNA velocity feasibility and gated conditional ATAC models."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import pickle
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import sparse_dataset
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase4_genomics import parse_peaks
from cisreg.analysis.phase5a_learning import VelocityLearning, families
from cisreg.analysis.phase5a_velocity import RNAOnlyVelocity, dynamical_diagnostic, velocity_qc
from cisreg.data.phase5a_inputs import (
    SOURCES,
    Phase4Guard,
    SplicingInputs,
    alignment_metadata,
    canonical_ids,
    previous_snapshot,
    recovery_audit,
    retrieve_sources,
    verify_previous,
)
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.features.phase4_atac import ATACEngine, CisEngine, technical_depth
from cisreg.features.phase4_rna import RNAEngine, context_log
from cisreg.phase1 import artifacts, artifacts_valid, write_json

LOG = logging.getLogger(__name__)


def versions():
    return {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "scipy",
            "anndata",
            "scanpy",
            "scvelo",
            "scikit-learn",
            "h5py",
            "pyarrow",
            "matplotlib",
        ]
    }


def locations(root, config):
    paths = {k: (root / v).resolve() for k, v in config["paths"].items()}
    for key, base in [
        ("raw", "data/raw/mouse_skin/phase5a"),
        ("data", "data/interim/mouse_skin/phase5a"),
        ("results", "results/phase5a"),
    ]:
        if not paths[key].is_relative_to(root / base):
            raise ValueError("Phase 5A outputs must be isolated")
    if paths["report"] != root / "reports/interim/phase5a_feasibility.md":
        raise ValueError("The Phase 5A report must not overwrite earlier reports")
    for name in ["tables", "figures", "metrics"]:
        paths[name] = paths["results"] / name
    for k, p in paths.items():
        (p.parent if k == "report" else p).mkdir(parents=True, exist_ok=True)
    return paths


def code_state(root):
    files = list((root / "src/cisreg").rglob("*phase5a*.py")) + list(
        (root / "tests").glob("*phase5a*.py")
    )
    files += [
        root / "scripts/validate_phase5a_outputs.py",
        root / "configs/phase5a.yaml",
        root / "requirements-phase5a-lock.txt",
    ]
    return artifacts(root, files)


def inputs(root, paths):
    files = [
        root / "data/processed/mouse_skin/rna_exploratory.h5ad",
        root / "data/processed/mouse_skin/atac_exploratory.h5ad",
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
        root / "data/interim/mouse_skin/phase2b/selected_genes.csv",
        root / "data/interim/mouse_skin/phase2b/reference_folds.csv",
    ]
    files += [paths["raw"] / record[2] for record in SOURCES.values()]
    files += [paths["raw"] / "GSM4156597_skin_celltype.txt.gz"]
    return artifacts(root, files)


def fingerprint(root, config, paths):
    return hashlib.sha256(
        json.dumps(
            {
                "config": config,
                "inputs": inputs(root, paths),
                "code": code_state(root),
                "versions": versions(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def feasibility(root, config, paths):
    recovery = recovery_audit(paths["data"])
    retrieve_sources(paths["raw"], paths["data"])
    reader = SplicingInputs(root, paths["raw"])
    original_genes = reader.paired.genes
    annotation = pd.read_csv(root / "results/phase4/tables/gene_annotation_summary.csv").set_index(
        "gene_id"
    )
    universe = []
    cohort = []
    coverage = []
    matrices = []
    annotation_rows = []
    for name, (_, _, filename) in SOURCES.items():
        path = paths["raw"] / filename
        obs, var = alignment_metadata(path)
        ids = canonical_ids(
            obs.index, "ATAC" if name.startswith("multivelo") else "RNA", reader.crosswalk
        )
        common = ids.intersection(reader.paired.ids, sort=False)
        matched = reader.paired.partitions.loc[common]
        present = ids.isin(common)
        author = reader.crosswalk.set_index("rna.bc")["celltype"]
        bare = [v.removesuffix("__skin.late.anagen") for v in ids[present]]
        frozen = reader.paired.partitions.loc[ids[present], "cell_type"].to_numpy(dtype=str)
        if not np.array_equal(author.loc[bare].to_numpy(dtype=str), frozen):
            raise ValueError("Frozen biological labels conflict with the original author crosswalk")
        if "celltype" in obs:
            published = obs.loc[obs.index[present], "celltype"].to_numpy(dtype=str)
            comparison = pd.DataFrame(
                {"source": name, "published_cell_type": published, "frozen_cell_type": frozen}
            )
            annotation_rows.append(
                comparison.groupby(list(comparison.columns)).size().rename("cells").reset_index()
            )
        universe.append(
            {
                "source": name,
                "cells": len(ids),
                "genes_or_gene_activities": len(var),
                "shared_original_genes": int(var.index.isin(original_genes).sum()),
                "source_only_genes": int((~var.index.isin(original_genes)).sum()),
                "original_genes_absent": int((~original_genes.isin(var.index)).sum()),
                "cells_matched_to_repository": len(common),
                "unmatched_source_cells": len(ids) - len(common),
            }
        )
        pd.DataFrame(
            {"source_id": obs.index, "cell_id": ids, "in_repository": ids.isin(reader.paired.ids)}
        ).to_csv(paths["data"] / f"{name}_alignment.csv", index=False)
        for (cell_type, partition), group in matched.groupby(["cell_type", "partition"]):
            cohort.append(
                {
                    "source": name,
                    "cell_type": cell_type,
                    "partition": partition,
                    "cells": len(group),
                    "measurement_read": False,
                }
            )
        for gene in reader.paired.targets:
            stable = str(annotation.loc[gene, "annotation_gene_id"]).split(".")[0]
            external = (
                var.get("Accession", pd.Series("", index=var.index))
                .astype(str)
                .str.split(".")
                .str[0]
            )
            aliases = var.index[external.eq(stable)].tolist()
            coverage.append(
                {
                    "source": name,
                    "gene_id": gene,
                    "native_symbol_present": gene in var.index,
                    "verified_annotation_id": stable,
                    "external_ID_matching_symbols": ";".join(aliases),
                    "raw_splicing_available": name == "ocelli_rna" and gene in var.index,
                    "reason": "missing_native_symbol_and_annotation_ID"
                    if gene not in var.index and not aliases
                    else "",
                }
            )
        allowed = matched.index[
            matched.partition.eq("train")
            & matched.cell_type.isin(["TAC-1", "Hair Shaft-cuticle.cortex"])
        ]
        sample = ids.get_indexer(allowed[:100])
        with h5py.File(path, "r") as f:
            for key in ["spliced", "unspliced", "Ms", "Mu", "Mc"]:
                if key not in f["layers"]:
                    continue
                group = f["layers"][key]
                row = {
                    "source": name,
                    "layer": key,
                    "storage": group.attrs.get("encoding-type"),
                    "shape": str(
                        tuple(
                            group.attrs.get(
                                "shape", group.shape if isinstance(group, h5py.Dataset) else ()
                            )
                        )
                    ),
                    "sample_partition": "train",
                    "sample_cells": 0,
                    "matrix_payload_read": False,
                }
                if key in {"spliced", "unspliced"}:
                    x = sparse_dataset(group)[sample]
                    row |= {
                        "sample_cells": len(sample),
                        "matrix_payload_read": True,
                        "noninteger_fraction": float(np.mean(x.data != np.rint(x.data))),
                        "finite": bool(np.isfinite(x.data).all()),
                        "nonnegative": bool((x.data >= 0).all()),
                    }
                matrices.append(row)
    pd.DataFrame(universe).to_csv(paths["tables"] / "source_inventory.csv", index=False)
    pd.DataFrame(cohort).to_csv(paths["tables"] / "source_cohort_overlap.csv", index=False)
    pd.DataFrame(coverage).to_csv(paths["tables"] / "gene_coverage.csv", index=False)
    pd.DataFrame(matrices).to_csv(paths["tables"] / "layer_representation_audit.csv", index=False)
    pd.concat(annotation_rows, ignore_index=True).to_csv(
        paths["tables"] / "published_annotation_comparison.csv", index=False
    )
    reader.log.append(
        {
            "operation": "published_source_audit",
            "sample_partition": "train",
            "sample_cells_per_RNA_source": 100,
            "published_moments_and_ATAC_payloads_read": False,
            "test_metadata_only": True,
        }
    )
    return reader, recovery


def velocity_stage(reader, config, paths):
    ids = reader.selected_ids("train")
    spliced, unspliced = reader.read(ids, purpose="fit")
    counts = reader.original_rna(ids, purpose="fit")
    sparse_bytes = sum(
        x.data.nbytes + x.indices.nbytes + x.indptr.nbytes for x in [spliced, unspliced, counts]
    )
    estimate = sparse_bytes * 16
    if estimate > config["execution"]["memory_budget_gib"] * 1024**3:
        raise MemoryError("Training velocity stages exceed the configured memory estimate")
    write_json(
        paths["metrics"] / "resource_estimate.json",
        {
            "estimated_velocity_working_bytes": estimate,
            "memory_budget_GiB": config["execution"]["memory_budget_gib"],
            "numerical_threads": config["execution"]["numerical_threads"],
            "whole_matrix_densification": False,
            "dense_target_columns_only": True,
        },
    )
    _, _, context_eligible = context_log(counts, reader.paired.genes, reader.paired.targets)
    s_total = np.asarray(spliced.sum(axis=1)).ravel()
    u_total = np.asarray(unspliced.sum(axis=1)).ravel()
    eligible = (s_total > 0) & (u_total > 0) & context_eligible
    reasons = [
        ";".join(
            reason
            for bad, reason in [
                (s_total[i] <= 0, "zero_spliced_library"),
                (u_total[i] <= 0, "zero_unspliced_library"),
                (not context_eligible[i], "zero_RNA_context_library"),
            ]
            if bad
        )
        for i in range(len(ids))
    ]
    pd.DataFrame({"cell_id": ids, "eligible": eligible, "exclusion_reason": reasons}).to_csv(
        paths["data"] / "training_eligibility.csv", index=False
    )
    ids = ids[eligible]
    spliced = spliced[eligible]
    unspliced = unspliced[eligible]
    counts = counts[eligible]
    settings = config["velocity"]
    records = {}
    models = {}
    for estimator, percentiles in [
        ("primary", settings["primary_percentiles"]),
        ("p98", settings["sensitivity_percentiles"]),
    ]:
        model = RNAOnlyVelocity(percentiles, settings["target_sum"]).fit(
            spliced, unspliced, reader.genes, reader.paired.targets, ids
        )
        qc, bootstrap = velocity_qc(
            model, spliced, unspliced, reader.genes, settings, config["seed"]
        )
        qc.to_csv(paths["tables"] / f"{estimator}_velocity_QC.csv", index=False)
        with (paths["data"] / f"{estimator}_kinetics.pkl").open("wb") as f:
            pickle.dump(model, f, protocol=5)
        s, u = model.observations(spliced, unspliced, reader.genes)
        np.savez_compressed(
            paths["data"] / f"{estimator}_training_velocity.npz",
            ids=ids.to_numpy(dtype=str),
            genes=np.asarray(model.genes_),
            S=s,
            U=u,
            gamma=model.gamma_,
            velocity=u - model.gamma_ * s,
            bootstrap_gamma=bootstrap,
            spliced_library=s_total[eligible],
            unspliced_library=u_total[eligible],
        )
        records[estimator] = qc
        models[estimator] = model
    reference = pd.read_csv(
        reader.root / "data/interim/mouse_skin/phase2b/reference_folds.csv", index_col="cell_id"
    )
    folds = reference.loc[ids, "reference_fold"].to_numpy(dtype=int)
    if set(folds) != set(range(5)):
        raise ValueError("Missing saved training folds")
    pd.DataFrame(
        {
            "cell_id": ids,
            "fold": folds,
            "cell_type": reader.paired.partitions.loc[ids, "cell_type"].to_numpy(),
        }
    ).to_csv(paths["data"] / "CV_membership.csv", index=False)
    scope_records = []
    stability = []
    for estimator, model in models.items():
        full = model.transform(spliced, unspliced, reader.genes)
        for fold in range(5):
            fitting = np.flatnonzero(folds != fold)
            query = np.flatnonzero(folds == fold)
            scoped = RNAOnlyVelocity(model.percentiles, settings["target_sum"]).fit(
                spliced[fitting],
                unspliced[fitting],
                reader.genes,
                reader.paired.targets,
                ids[fitting],
            )
            value = scoped.transform(spliced[query], unspliced[query], reader.genes)
            np.savez_compressed(
                paths["data"] / f"{estimator}_fold_{fold}.npz",
                fit_ids=ids[fitting].to_numpy(dtype=str),
                query_ids=ids[query].to_numpy(dtype=str),
                gamma=scoped.gamma_,
                query_velocity=value,
            )
            scope_records.append(
                {
                    "estimator": estimator,
                    "fold": fold,
                    "fit_ids": ids[fitting].tolist(),
                    "query_ids": ids[query].tolist(),
                    "positive_finite_rates": bool(
                        np.isfinite(scoped.gamma_).all() and (scoped.gamma_ > 0).all()
                    ),
                }
            )
            for j, gene in enumerate(model.genes_):
                stability.append(
                    {
                        "estimator": estimator,
                        "fold": fold,
                        "gene_id": gene,
                        "gamma": scoped.gamma_[j],
                        "spearman_with_full_training_labels": spearmanr(
                            value[:, j], full[query, j]
                        ).statistic,
                        "label_shift_RMSE": float(
                            np.sqrt(np.mean((value[:, j] - full[query, j]) ** 2))
                        ),
                        "sign_agreement": float(
                            np.mean(np.sign(value[:, j]) == np.sign(full[query, j]))
                        ),
                    }
                )
    write_json(paths["data"] / "kinetic_scope_ledger.json", scope_records)
    pd.DataFrame(stability).to_csv(paths["tables"] / "kinetic_fold_stability.csv", index=False)
    primary = models["primary"]
    p98 = models["p98"]
    first = primary.transform(spliced, unspliced, reader.genes)
    population = reader.paired.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    sn, un = primary.observations(spliced, unspliced, reader.genes)
    pop_rows = []
    for j, gene in enumerate(primary.genes_):
        for pop in np.unique(population):
            mask = population == pop
            pop_rows.append(
                {
                    "gene_id": gene,
                    "cell_type": pop,
                    "partition": "train",
                    "n_cells": int(mask.sum()),
                    "spliced_detection_fraction": float(np.mean(sn[mask, j] > 0)),
                    "unspliced_detection_fraction": float(np.mean(un[mask, j] > 0)),
                    "velocity_mean": float(first[mask, j].mean()),
                    "velocity_sd": float(first[mask, j].std()),
                }
            )
    pd.DataFrame(pop_rows).to_csv(
        paths["tables"] / "training_population_splicing_QC.csv", index=False
    )
    second = p98.transform(spliced, unspliced, reader.genes)
    pd.DataFrame(
        [
            {
                "gene_id": g,
                "primary_gamma": primary.gamma_[j],
                "p98_gamma": p98.gamma_[j],
                "spearman": spearmanr(first[:, j], second[:, j]).statistic,
                "sign_agreement": np.mean(np.sign(first[:, j]) == np.sign(second[:, j])),
            }
            for j, g in enumerate(primary.genes_)
        ]
    ).to_csv(paths["tables"] / "quantile_sensitivity.csv", index=False)
    try:
        dynamic, derivative, state = dynamical_diagnostic(
            spliced, unspliced, reader.genes, primary, settings
        )
        dynamic["likelihood_below_0.001"] = dynamic.fit_likelihood.lt(0.001)
        missing = [g for g in reader.paired.targets if g not in primary.genes_]
        if missing:
            dynamic = pd.concat(
                [
                    dynamic,
                    pd.DataFrame(
                        {
                            "gene_id": missing,
                            "status": "unavailable",
                            "reason": "absent_from_raw_splicing_gene_universe",
                        }
                    ),
                ],
                ignore_index=True,
            )
        dynamic.to_csv(paths["tables"] / "dynamical_sensitivity.csv", index=False)
        state.write_h5ad(paths["data"] / "training_dynamical_state.h5ad", compression="gzip")
        np.savez_compressed(
            paths["data"] / "training_dynamical_velocity.npz",
            ids=ids.to_numpy(dtype=str),
            genes=np.asarray(primary.genes_),
            velocity=derivative,
        )
        dynamic_status = "completed"
    except (ValueError, RuntimeError, AttributeError, KeyError, TypeError) as exc:
        LOG.warning("Dynamical diagnostic unavailable: %s", exc)
        pd.DataFrame({"gene_id": primary.genes_, "status": "blocked", "reason": str(exc)}).to_csv(
            paths["tables"] / "dynamical_sensitivity.csv", index=False
        )
        dynamic_status = "blocked"
    active = records["primary"].loc[records["primary"].qualified, "gene_id"].tolist()
    gate = {
        "status": "passed"
        if len(active) >= settings["minimum_genes"]
        else "scientifically_blocked",
        "qualified_genes": active,
        "n_qualified": len(active),
        "minimum_genes": settings["minimum_genes"],
        "reason": ""
        if len(active) >= settings["minimum_genes"]
        else "fewer_than_five_genes_pass_prespecified_training_velocity_QC",
        "automatic_threshold_relaxation": False,
        "dynamical_diagnostic": dynamic_status,
        "n_training": len(ids),
        "n_validation_metadata_overlap": len(reader.selected_ids("validation")),
        "splicing_feature_universe": len(reader.genes),
        "full_training_layers_validated": True,
        "validation_measurements_read": False,
        "test_measurements_read": False,
        ("scvelo_argument_semantics"): (
            "0.3.4 no-intercept LinearRegression([5,95]) uses upper 95th quantile "
            "only; [5,98] uses upper 98th"
        ),
        "primary_method": "RNA-only unsmoothed U - gamma*S; beta=1; separately normalized S/U",
    }
    write_json(paths["data"] / "training_gate.json", gate)
    return ids, spliced, unspliced, counts, folds, models, records, gate


def blocked_metrics(reader, config, paths, gate, status="scientifically_blocked"):
    rows = []
    for estimator in ["primary", "p98"]:
        for family in families(config):
            for gene in reader.paired.targets:
                rows.append(
                    {
                        "estimator": estimator,
                        "gene_id": gene,
                        "model": family.name,
                        "replicate": family.replicate,
                        "control": family.control,
                        "status": status,
                        "reason": gate["reason"] or "prediction_stage_not_requested",
                        "partition": "validation",
                        "n_validation": None,
                        "r2": None,
                        "mse": None,
                        "mae": None,
                        "delta_r2_vs_V0": None,
                        "source_gene_available": gene in reader.genes,
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(paths["tables"] / "per_gene_metrics.csv", index=False)
    table.to_csv(paths["tables"] / "model_comparison.csv", index=False)
    overlap = paths["tables"] / "source_cohort_overlap.csv"
    population = []
    if overlap.exists():
        cohort = pd.read_csv(overlap)
        for pop in ["TAC-1", "Hair Shaft-cuticle.cortex"]:
            n = int(
                cohort[
                    cohort.source.eq("ocelli_rna")
                    & cohort.partition.eq("validation")
                    & cohort.cell_type.eq(pop)
                ].cells.sum()
            )
            population.extend(
                [r | {"cell_type": pop, "n_validation_metadata_overlap": n} for r in rows]
            )
    pd.DataFrame(
        population, columns=list(table.columns) + ["cell_type", "n_validation_metadata_overlap"]
    ).to_csv(paths["tables"] / "population_metrics.csv", index=False)
    pd.DataFrame(
        [
            {
                "estimator": e,
                "status": status,
                "n_usable_genes": gate["n_qualified"],
                "n_fitted_models": 0,
                "mean_validation_r2": None,
                "median_validation_r2": None,
                "mean_validation_mse": None,
            }
            for e in ["primary", "p98"]
        ]
    ).to_csv(paths["tables"] / "aggregate_metrics.csv", index=False)


def mapping_from_phase4(reader, counts, config):
    pair = reader.paired
    table = pd.read_csv(reader.root / "results/phase4/tables/peak_gene_mapping.csv")
    mapping = {}
    for gene in pair.targets:
        frame = table[table.gene_id.eq(gene)]
        if frame.empty:
            continue
        mapping[gene] = {
            "promoter": frame.loc[frame.role.eq("promoter"), "peak_position"].to_numpy(dtype=int),
            "distal": frame.loc[frame.role.eq("distal_candidate"), "peak_position"].to_numpy(
                dtype=int
            ),
        }
    if set(mapping) != set(pair.targets):
        raise ValueError("All-ten cis exclusion regions must be verified")
    return CisEngine(counts, pair.peaks, parse_peaks(pair.peaks), mapping, config, RNAEngine.key)


def fit_prediction_models(reader, training, config, paths):
    """Construct both estimator experiments before any validation outcome access."""
    ids, s, u, counts, folds, models, qcs, gate = training
    if gate["status"] != "passed":
        blocked_metrics(reader, config, paths, gate)
        return None
    _, access = reader.paired.read(ids, purpose="fit")
    states = {}
    labels = reader.paired.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
    for estimator in ["primary", "p98"]:
        active = gate["qualified_genes"]
        root = paths["data"] / estimator
        for sub in ["preprocessing", "models", "selections"]:
            (root / sub).mkdir(parents=True, exist_ok=True)
        rna = RNAEngine(
            counts,
            reader.paired.genes,
            reader.paired.targets,
            ids,
            labels,
            np.zeros((len(ids), len(reader.paired.targets))),
            config,
            root / "preprocessing",
            folds,
        )
        atac = ATACEngine(
            access, reader.paired.peaks, ids, config, root / "preprocessing", RNAEngine.key
        )
        cis = mapping_from_phase4(reader, access, config)
        learn = VelocityLearning(
            rna,
            atac,
            cis,
            s,
            u,
            reader.genes,
            active,
            config,
            root / "preprocessing",
            models[estimator].percentiles,
        )
        learn.rna_depth = technical_depth(counts[:, rna.keep])
        registry, base = learn.train(root / "models", root / "selections")
        with (root / "frozen_state.pkl").open("wb") as f:
            pickle.dump(
                {
                    "rna": rna.context(np.arange(len(ids)))[0],
                    "rna_keep": rna.keep,
                    "atac": atac.context(np.arange(len(ids)))[0],
                    "kinetics": learn.kinetic(np.arange(len(ids))),
                    "base": base,
                    "genes": active,
                },
                f,
                protocol=5,
            )
        write_json(root / "model_registry.json", registry)
        write_json(root / "preprocessing/context_ledger.json", rna.ledger)
        states[estimator] = (learn, registry, root)
    return states


def evaluate_models(reader, states, config, paths):
    freeze = json.loads((paths["data"] / "training_choices_freeze.json").read_text())
    if not artifacts_valid(reader.root, freeze["artifacts"]):
        raise ValueError("Training choices changed")
    reader.frozen = True
    reader.paired.frozen = True
    ids = reader.selected_ids("validation")
    s, u = reader.read(ids, purpose="frozen_validation")
    counts, access = reader.paired.read(ids, purpose="frozen_validation")
    _, _, context = context_log(counts, reader.paired.genes, reader.paired.targets)
    eligible = (
        (np.asarray(s.sum(axis=1)).ravel() > 0) & (np.asarray(u.sum(axis=1)).ravel() > 0) & context
    )
    pd.DataFrame(
        {
            "cell_id": ids,
            "eligible": eligible,
            "reason": np.where(eligible, "", "zero_splicing_or_context_library"),
        }
    ).to_csv(paths["data"] / "validation_eligibility.csv", index=False)
    ids = ids[eligible]
    s = s[eligible]
    u = u[eligible]
    counts = counts[eligible]
    access = access[eligible]
    metrics = []
    predictions = []
    population = []
    for estimator, (learn, registry, root) in states.items():
        with (root / "frozen_state.pkl").open("rb") as f:
            frozen = pickle.load(f)
        kinetic = frozen["kinetics"]
        current = kinetic.spliced_features(s, reader.genes)
        y = kinetic.transform(s, u, reader.genes)
        log, keep, _ = context_log(counts, reader.paired.genes, reader.paired.targets)
        pcs = frozen["rna"].transform(log, reader.paired.genes[keep], state="log_normalized")
        lsi = frozen["atac"].transform(access, reader.paired.peaks, state="count_like")
        base = np.column_stack(
            [
                m.predict(np.column_stack([pcs, current[:, j, :]]))
                for j, m in enumerate(frozen["base"])
            ]
        )
        pops = reader.paired.partitions.loc[ids, "cell_type"].to_numpy(dtype=str)
        for entry in registry:
            if entry["status"] != "completed":
                metrics.append(entry | {"estimator": estimator})
                continue
            j = frozen["genes"].index(entry["gene_id"])
            with (root / "models" / entry["filename"]).open("rb") as f:
                state = pickle.load(f)
            role = state["role"]
            if role == "SUBTRACTION":
                value = state["correction"] - kinetic.gamma_[j] * current[:, j, 0]
            elif role == "CALIBRATION":
                value = base[:, j] + state["correction"]
            else:
                if role == "LSI":
                    extra = lsi
                elif role == "ATAC_DEPTH":
                    extra = technical_depth(access)
                elif role == "RNA_DEPTH":
                    extra = technical_depth(counts[:, keep])
                elif role in {"P", "PD"}:
                    extra = learn.cis.build(state["spec"], role, counts=access)
                else:
                    extra = np.zeros((len(ids), 0))
                x = extra if state["residual"] else np.column_stack([pcs, current[:, j, :], extra])
                value = state["ridge"].predict(x)
                if state["residual"]:
                    value += base[:, j]
            metrics.append(
                entry
                | {"estimator": estimator, "partition": "validation"}
                | regression_metrics(y[:, j], value)
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "cell_id": ids,
                        "gene_id": entry["gene_id"],
                        "estimator": estimator,
                        "model": entry["model"],
                        "replicate": entry["replicate"],
                        "partition": "validation",
                        "observed_velocity": y[:, j],
                        "prediction": value,
                    }
                )
            )
            for pop in np.unique(pops):
                mask = pops == pop
                score = regression_metrics(y[mask, j], value[mask])
                if mask.sum() < 30:
                    score["r2"] = None
                    score["r2_undefined_reason"] = "fewer_than_30_cells"
                population.append(entry | {"estimator": estimator, "cell_type": pop} | score)
        np.savez_compressed(
            root / "validation_outcomes.npz",
            ids=ids.to_numpy(dtype=str),
            genes=np.asarray(frozen["genes"]),
            velocity=y,
        )
        for gene in reader.paired.targets:
            if gene not in frozen["genes"]:
                for family in families(config):
                    metrics.append(
                        {
                            "estimator": estimator,
                            "gene_id": gene,
                            "model": family.name,
                            "replicate": family.replicate,
                            "control": family.control,
                            "status": "unavailable",
                            "reason": "training_velocity_QC_or_source_gene_unavailable",
                        }
                    )
    table = pd.DataFrame(metrics)
    baseline = table[table.model.eq("V0")][["estimator", "gene_id", "r2"]].rename(
        columns={"r2": "V0_r2"}
    )
    table = table.merge(baseline, on=["estimator", "gene_id"], validate="many_to_one")
    table["delta_r2_vs_V0"] = table.r2 - table.V0_r2
    table.to_csv(paths["tables"] / "per_gene_metrics.csv", index=False)
    table.to_csv(paths["tables"] / "model_comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(
        paths["data"] / "validation_predictions.parquet", index=False
    )
    pd.DataFrame(population).to_csv(paths["tables"] / "population_metrics.csv", index=False)
    table.groupby(["estimator", "model", "replicate"]).agg(
        n_available_genes=("r2", "count"),
        mean_validation_r2=("r2", "mean"),
        median_validation_r2=("r2", "median"),
        mean_validation_mse=("mse", "mean"),
    ).reset_index().to_csv(paths["tables"] / "aggregate_metrics.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["feasibility", "velocity", "models", "all"], default="all"
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, default=Path("configs/phase5a.yaml"))
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    config = yaml.safe_load((root / args.config).read_text())
    paths = locations(root, config)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    if versions()["scvelo"] != "0.3.4":
        raise ValueError("Use the isolated scVelo 0.3.4 environment")
    if config["execution"]["memory_budget_gib"] > 8 or config["execution"]["numerical_threads"] > 4:
        raise ValueError("Phase 5A is capped at 8 GiB and four threads")
    guard = Phase4Guard(root)
    np.random.seed(config["seed"])
    try:
        completed = paths["data"] / "completion.json"
        if completed.exists() and not args.rebuild:
            old = json.loads(completed.read_text())
            if old["fingerprint"] != fingerprint(root, config, paths) or not artifacts_valid(
                root, old["artifacts"]
            ):
                raise ValueError("Phase 5A cache changed; --rebuild affects Phase 5A only")
            verify_previous(root, old["previous_preservation"])
            LOG.info(
                "Reusing verified Phase 5A cache; no fitting, validation or test measurement reads"
            )
            return
        previous = previous_snapshot(root)
        if args.rebuild:
            completed.unlink(missing_ok=True)
        write_json(paths["data"] / "prior_preservation.json", previous)
        with threadpool_limits(limits=config["execution"]["numerical_threads"]):
            reader, recovery = feasibility(root, config, paths)
            fp = fingerprint(root, config, paths)
            if args.stage == "feasibility":
                write_json(
                    paths["metrics"] / "feasibility_status.json",
                    {
                        "status": "completed",
                        "fingerprint": fp,
                        "n_training_metadata": len(reader.selected_ids("train")),
                        "n_validation_metadata": len(reader.selected_ids("validation")),
                        "next_stage": "training-only velocity QC",
                    },
                )
                from cisreg.analysis.phase4_outputs import markdown

                paths["report"].write_text(
                    "# Phase 5A: source feasibility inspection\n\n"
                    "Source inspection completed. Training velocity QC and prediction stages "
                    "have not run in this command. No validation/test expression was read.\n\n"
                    + markdown(pd.read_csv(paths["tables"] / "source_inventory.csv"))
                    + "\n\nRun `PYTHONPATH=src .venv-phase5a/bin/python "
                    "-m cisreg.phase5a --stage all` "
                    "to execute the prespecified training gate and any supported comparisons.\n"
                )
                verify_previous(root, previous)
                return
            training = velocity_stage(reader, config, paths)
            gate = training[-1]
            states = (
                fit_prediction_models(reader, training, config, paths)
                if args.stage != "velocity"
                else None
            )
            write_json(
                paths["data"] / "training_choices_freeze.json",
                {
                    "status": "frozen_before_validation_outcomes",
                    "fingerprint": fp,
                    "config": config,
                    "code": code_state(root),
                    "versions": versions(),
                    "gate": gate,
                    "training_ids": training[0].tolist(),
                    "validation_outcome_reads": 0,
                    "test_reads": 0,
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
                },
            )
            if states is not None:
                evaluate_models(reader, states, config, paths)
            elif args.stage == "velocity":
                blocked_metrics(
                    reader,
                    config,
                    paths,
                    gate,
                    status="scientifically_blocked"
                    if gate["status"] != "passed"
                    else "not_requested",
                )
        verify_previous(root, previous)
        manifest = {
            "status": "prediction_completed"
            if states is not None
            else ("velocity_completed" if gate["status"] == "passed" else gate["status"]),
            "fingerprint": fp,
            "stage": args.stage,
            "config": config,
            "versions": versions(),
            "code": code_state(root),
            "inputs": inputs(root, paths),
            "gate": gate,
            "recovery": recovery,
            "access_log": reader.log + reader.paired.log,
            "test_measurement_reads": 0,
            "future_reference_reads": 0,
            "ATAC_used_for_labels": False,
            "validation_outcomes_read": states is not None,
            "validation_model_selection": False,
            "previous_preservation": previous,
            "blocked_protected_payload_attempts": guard.blocked,
        }
        write_json(paths["data"] / "experiment_manifest.json", manifest)
        from cisreg.analysis.phase5a_outputs import figures, report

        figures(paths, manifest)
        report(paths, manifest)
        subprocess.run(
            [sys.executable, str(root / "scripts/validate_phase5a_outputs.py"), "--checks"],
            cwd=root,
            check=True,
            env=None,
        )
        report(paths, manifest)
        files = [p for p in paths["data"].rglob("*") if p.is_file() and p.name != "completion.json"]
        files += [
            p
            for p in paths["results"].rglob("*")
            if p.is_file() and p.name != "phase5a_validation.json"
        ] + [paths["report"]]
        write_json(
            completed
            if args.stage in {"models", "all"} or gate["status"] != "passed"
            else paths["data"] / "velocity_completion.json",
            {
                "fingerprint": fp,
                "artifacts": artifacts(root, files),
                "previous_preservation": previous,
            },
        )
        LOG.info(
            "Phase 5A finished: %s, %s qualifying genes", manifest["status"], gate["n_qualified"]
        )
    finally:
        guard.close()


if __name__ == "__main__":
    main()
