"""Reproducible local-only Phase 1 runner: python -m cisreg.phase1 --dataset all."""

import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import shutil
import time
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import read_elem, sparse_dataset

from cisreg.analysis.embeddings import depth_correlations, exploratory_umap
from cisreg.analysis.phase1_plots import (
    bar_plot,
    correlation_plot,
    donor_plot,
    embedding_plot,
    qc_plot,
)
from cisreg.data.inventory import (
    locate_inputs,
    organize_input,
    read_metadata,
    read_sparse,
    sha256,
)
from cisreg.data.preprocess import RNATransformer, align_paired, log_normalize
from cisreg.data.qc import calculate_qc, metadata_summary
from cisreg.features.atac import ATACTransformer

LOG = logging.getLogger("cisreg.phase1")
DATASETS = ("mouse_skin", "bone_marrow")
SOURCE = "https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/"


def clean_json(value):
    """Produce strict JSON: unavailable numeric values are null, never NaN."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def versions():
    packages = ["anndata", "scanpy", "numpy", "scipy", "scikit-learn", "umap-learn", "pandas"]
    return {"python": platform.python_version()} | {
        name: importlib.metadata.version(name) for name in packages
    }


def persist_frame(frame, path, *, index=True):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)


def output_dirs(root, dataset):
    dirs = {
        "interim": root / "data/interim" / dataset,
        "processed": root / "data/processed" / dataset,
        "tables": root / "results/tables",
        "metrics": root / "results/metrics",
        "qc": root / "results/figures/qc",
        "embeddings": root / "results/figures/embeddings",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def combined_obs(obs, qc):
    result = obs.copy()
    for column in qc:
        if column in result:
            raise ValueError(f"Refusing to overwrite existing QC annotation {column}")
        result[column] = qc[column].reindex(result.index)
    return result


def verify_saved(path, expected_cells, expected_features):
    """Reopen outputs using backed mode and verify full feature retention and finite scores."""
    obs, var = read_metadata(path)
    if not obs.index.equals(pd.Index(expected_cells)) or not var.index.equals(
        pd.Index(expected_features)
    ):
        raise RuntimeError(f"Saved cell/feature identifiers changed: {path}")
    with h5py.File(path, "r") as f:
        if tuple(f["X"].attrs["shape"]) != (len(obs), len(var)):
            raise RuntimeError("Saved matrix dimensions disagree")
        provenance = read_elem(f["uns/phase1"])
        if provenance["purpose"] != "exploratory_only":
            raise RuntimeError("Saved output missing exploratory provenance")
        for key in f["obsm"]:
            if not key.startswith("X_"):
                continue
            scores = f["obsm"][key][:]
            eligible = obs["phase1_embedding_eligible"].to_numpy()
            if not np.isfinite(scores[eligible]).all():
                raise RuntimeError(f"Nonfinite eligible embedding {key}")
    return True


def _save_mouse_modality(
    root, dataset, modality, path, obs, var, qc, config, fingerprint, row_order=None
):
    dirs = output_dirs(root, dataset)
    prep = config["preprocessing"]
    interim = dirs["interim"]
    LOG.info("Loading mouse %s counts", modality)
    counts = read_sparse(path)
    if row_order is not None:
        counts = counts[row_order]
    eligible = qc.cells.phase1_detected_features.gt(0).to_numpy()
    if "phase1_pair_eligible" in obs:
        eligible &= obs.phase1_pair_eligible.to_numpy()
    obs = combined_obs(obs, qc.cells)
    obs["phase1_embedding_eligible"] = eligible
    feature_qc = qc.features.copy()
    for k in feature_qc:
        var[k] = feature_qc[k]
    if modality == "rna":
        transformer = RNATransformer(
            n_hvg=prep["rna"]["n_highly_variable_genes"],
            n_components=prep["rna"]["n_pcs"],
            target_sum=prep["rna"]["normalization_target_sum"],
            seed=config["random_seed"],
        )
        LOG.info("Fitting exploratory RNA HVGs/PCA on %s eligible cells", eligible.sum())
        transformer.fit(counts[eligible], var.index, state="count_like", purpose="exploratory")
        scores = transformer.transform(
            counts[eligible], var.index, state="count_like", purpose="exploratory"
        ).astype(np.float32)
        coordinates = exploratory_umap(
            scores, seed=config["random_seed"], **config["embedding"]["rna"]
        )
        representation = log_normalize(
            counts, state="count_like", target_sum=prep["rna"]["normalization_target_sum"]
        )
        obj = ad.AnnData(representation, obs=obs, var=var)
        obj.layers["counts"] = counts
        obj.var["phase1_highly_variable"] = transformer.hvg_mask_
        component_name, method = "X_pca", "library-normalize/log1p; Seurat HVG; centered ARPACK PCA"
        np.savez_compressed(
            interim / "rna_pca_diagnostics.npz",
            variance=transformer.pca_.explained_variance_ratio_,
            hvg_mask=transformer.hvg_mask_,
        )
    else:
        transformer = ATACTransformer(
            n_components=prep["atac"]["n_lsi_components"],
            seed=config["random_seed"],
            n_iter=prep["atac"]["svd_iterations"],
        )
        LOG.info("Fitting exploratory ATAC TF-IDF/LSI on %s eligible cells", eligible.sum())
        transformer.fit(counts[eligible], var.index, state="count_like", purpose="exploratory")
        scores = transformer.transform(
            counts[eligible], var.index, state="count_like", purpose="exploratory"
        ).astype(np.float32)
        depths = {"phase1_total_counts": obs.phase1_total_counts.to_numpy()[eligible]}
        if "total_counts" in obs:
            depths["inherited_total_counts"] = obs.total_counts.to_numpy()[eligible]
        correlations = depth_correlations(scores, depths)
        persist_frame(correlations, dirs["tables"] / "mouse_skin_lsi_depth.csv", index=False)
        correlation_plot(correlations, dirs["qc"] / "mouse_skin_lsi_depth.png")
        LOG.info("Computing exploratory ATAC UMAP")
        coordinates = exploratory_umap(
            scores, seed=config["random_seed"], **config["embedding"]["atac"]
        )
        obj = ad.AnnData(counts, obs=obs, var=var)
        component_name, method = "X_lsi", "TF=count/row sum; IDF=log1p(n/(1+df)); randomized SVD"
    all_scores = np.full((len(obs), scores.shape[1]), np.nan, dtype=np.float32)
    all_umap = np.full((len(obs), 2), np.nan, dtype=np.float32)
    all_scores[eligible], all_umap[eligible] = scores, coordinates
    obj.obsm[component_name], obj.obsm["X_umap"] = all_scores, all_umap
    obj.uns["phase1"] = {
        "purpose": "exploratory_only",
        "fit_population": "all eligible paired cells",
        "fingerprint": fingerprint,
        "method": method,
        "seed": config["random_seed"],
        "input_state": "count_like; complete preprocessing history unavailable",
        "output_state": "log_normalized" if modality == "rna" else "count_like",
        "all_components_retained": True,
        "all_features_retained": True,
        "versions_json": json.dumps(versions()),
        "configuration_json": json.dumps(config),
    }
    output = dirs["processed"] / f"{modality}_exploratory.h5ad"
    LOG.info("Writing %s", output)
    temporary = output.with_suffix(".h5ad.tmp")
    with ad.settings.override(allow_write_nullable_strings=True):
        obj.write_h5ad(temporary, compression="gzip")
    temporary.replace(output)
    verify_saved(output, obs.index, var.index)
    export = pd.DataFrame(
        all_scores, index=obs.index, columns=[f"component_{i + 1}" for i in range(scores.shape[1])]
    )
    export.index.name = "cell_id"
    export[["umap_1", "umap_2"]] = all_umap
    persist_frame(export, interim / f"{modality}_coordinates.csv.gz")
    fields = ["cell_type", "stage", "phase1_total_counts", "phase1_detected_features"]
    if modality == "rna":
        fields.append("phase1_pct_counts_mt")
    fields.extend(k for k in ["batch", "replicate"] if k in obs)
    embedding_plot(
        all_umap,
        obs,
        fields,
        f"Mouse {modality.upper()} — exploratory only",
        dirs["embeddings"] / f"mouse_skin_{modality}_umap.png",
    )
    candidates = {"TAC-1", "TAC-2", "Hair Shaft-cuticle.cortex", "IRS", "Medulla"}
    candidate_obs = obs.copy()
    candidate_obs["candidate_population"] = candidate_obs.cell_type.astype(object).where(
        candidate_obs.cell_type.isin(candidates), "Other cells"
    )
    embedding_plot(
        all_umap,
        candidate_obs,
        ["candidate_population"],
        f"Mouse {modality.upper()} candidate populations — no trajectory inferred",
        dirs["embeddings"] / f"mouse_skin_{modality}_candidates.png",
    )
    LOG.info("Completed mouse %s", modality)
    return {
        "status": "completed",
        "components": scores.shape[1],
        "eligible_cells": int(eligible.sum()),
        "excluded_zero_library_cells": int((~eligible).sum()),
        "processed_path": str(output.relative_to(root)),
        "method": method,
        "purpose": "exploratory_only",
        "existing": False,
    }


def mouse_analysis(root, paths, config, fingerprint, stage_callback):
    dirs = output_dirs(root, "mouse_skin")
    rna_obs, rna_var = read_metadata(paths["rna"])
    atac_obs, atac_var = read_metadata(paths["atac"])
    positions = align_paired(rna_obs, atac_obs)
    atac_obs = atac_obs.iloc[positions].copy()
    mapping = pd.DataFrame(
        {"cell_id": rna_obs.index, "rna_row": np.arange(len(rna_obs)), "atac_row": positions}
    )
    persist_frame(mapping, dirs["interim"] / "paired_cell_mapping.csv.gz", index=False)
    results, qcs = {}, {}
    for modality, obs, var in [("rna", rna_obs, rna_var), ("atac", atac_obs, atac_var)]:
        LOG.info("Calculating mouse %s QC", modality)
        matrix = read_sparse(paths[modality])
        if modality == "atac":
            matrix = matrix[positions]
        qc = calculate_qc(
            matrix,
            state="count_like",
            cell_ids=obs.index,
            feature_ids=var.index,
            mitochondrial=var["mt"] if modality == "rna" and "mt" in var else None,
        )
        del matrix
        qcs[modality] = qc
        persist_frame(qc.cells, dirs["interim"] / f"{modality}_cell_qc.csv.gz")
        persist_frame(qc.features, dirs["interim"] / f"{modality}_feature_qc.csv.gz")
        merged = combined_obs(obs, qc.cells)
        qc_plot(
            merged,
            f"Mouse {modality.upper()} QC — retained features",
            dirs["qc"] / f"mouse_skin_{modality}.png",
            group_keys=["cell_type", "stage"],
        )
        if "total_counts" in obs:
            delta = obs.total_counts.to_numpy() - qc.cells.phase1_total_counts.to_numpy()
            qc.summary["inherited_total_counts_comparison"] = {
                "matching_cells": int(np.isclose(delta, 0).sum()),
                "n_cells": len(obs),
                "difference_existing_minus_current": pd.Series(delta).describe().to_dict(),
                "interpretation": (
                    "Different feature universes or earlier processing are possible; "
                    "cause unverified."
                ),
            }
        qc.summary["before_cells"] = len(obs)
        qc.summary["after_cells"] = len(obs)
        qc.summary["biological_filtering"] = "none; report-first policy"
        qc.summary["metadata"] = metadata_summary(
            obs, ["cell_type", "stage", "batch", "replicate", "donor"]
        )
    eligible = qcs["rna"].cells.phase1_detected_features.gt(0) & qcs[
        "atac"
    ].cells.phase1_detected_features.gt(0)
    rna_obs["phase1_pair_eligible"] = eligible
    atac_obs["phase1_pair_eligible"] = eligible
    persist_frame(
        pd.DataFrame({"retained": True, "embedding_eligible": eligible}),
        dirs["interim"] / "cell_masks.csv.gz",
    )
    for modality, obs, var in [("rna", rna_obs, rna_var), ("atac", atac_obs, atac_var)]:
        if stage_callback(modality, check=True):
            results[modality] = stage_callback(modality, read=True)
            LOG.info("Reusing completed mouse %s embedding", modality)
        else:
            results[modality] = _save_mouse_modality(
                root,
                "mouse_skin",
                modality,
                paths[modality],
                obs,
                var.copy(),
                qcs[modality],
                config,
                fingerprint,
                row_order=positions if modality == "atac" else None,
            )
            stage_callback(modality, result=results[modality])
    counts = rna_obs.cell_type.value_counts().rename_axis("cell_type").rename("n_cells")
    persist_frame(counts, dirs["tables"] / "mouse_skin_celltypes.csv")
    bar_plot(
        counts, "Mouse skin annotated cell populations", dirs["qc"] / "mouse_skin_celltypes.png"
    )
    populations = ["TAC-1", "TAC-2", "Hair Shaft-cuticle.cortex", "IRS", "Medulla"]
    lineage = pd.DataFrame(
        {"population": populations, "n_cells": [int(counts.get(k, 0)) for k in populations]}
    )
    lineage["candidate_role"] = [
        "candidate progenitor; root requires validation",
        "candidate progenitor; root requires validation",
        "hair-shaft branch endpoint",
        "inner-root-sheath branch endpoint",
        "medulla branch endpoint",
    ]
    lineage["source"] = SOURCE
    lineage["status"] = "literature-supported candidate; no fitted trajectory or ordering"
    persist_frame(lineage, dirs["tables"] / "mouse_skin_candidate_lineages.csv", index=False)
    return {
        "dataset": "mouse_skin",
        "status": "completed",
        "matched_cells": len(rna_obs),
        "n_cell_types": int(rna_obs.cell_type.nunique()),
        "embeddings": results,
        "qc": {k: v.summary for k, v in qcs.items()},
        "existing_split_counts": rna_obs.split.value_counts().to_dict(),
        "candidate_populations": dict(zip(populations, lineage.n_cells, strict=True)),
        "lineage_recommendation": (
            "TAC-1/TAC-2 plus hair-shaft cells, with IRS and medulla as candidate "
            "alternative branches; validate root and branches before Phase 2."
        ),
        "missing_biological_information": [
            "biological replicate/donor identity",
            "verified root and branch markers",
            "complete preprocessing provenance",
            "genome-build provenance for peak coordinates",
        ],
    }


def _append_csr(group, matrix, row_start):
    """Append sparse payload and write row pointers into a pre-sized AnnData CSR group."""
    matrix = matrix.tocsr()
    offset = group["data"].shape[0]
    for key, array in [("data", matrix.data), ("indices", matrix.indices)]:
        dataset = group[key]
        dataset.resize((offset + len(array),))
        dataset[offset:] = array
    group["indptr"][row_start : row_start + matrix.shape[0] + 1] = matrix.indptr + offset


def bone_analysis(root, path, config, fingerprint):
    """Stream count-based QC and processed outputs; reuse only inherited coordinates."""
    from scipy import sparse

    dirs = output_dirs(root, "bone_marrow")
    obs, var = read_metadata(path)
    if "feature_types" not in var or set(var.feature_types.unique()) != {"GEX", "ATAC"}:
        raise ValueError("Bone marrow requires verified GEX/ATAC feature metadata")
    required = ["DonorID", "DonorNumber", "Site", "batch", "cell_type"]
    metadata = metadata_summary(obs, required)
    if not all(metadata[k]["present"] for k in required):
        raise ValueError("Required donor/site/cell-type metadata missing")
    donor_mapping = obs.groupby("DonorNumber", observed=True).DonorID.nunique()
    reverse_mapping = obs.groupby("DonorID", observed=True).DonorNumber.nunique()
    if (donor_mapping != 1).any() or (reverse_mapping != 1).any():
        raise ValueError("DonorNumber and DonorID do not define a one-to-one identity mapping")
    donor_site = pd.crosstab(obs.DonorNumber, obs.Site)
    donor_types = pd.crosstab(obs.DonorNumber, obs.cell_type)
    persist_frame(donor_site, dirs["tables"] / "bone_marrow_donor_site.csv")
    persist_frame(donor_types, dirs["tables"] / "bone_marrow_donor_celltypes.csv")
    persist_frame(
        obs.DonorNumber.value_counts().rename("n_cells"), dirs["tables"] / "bone_marrow_donors.csv"
    )
    persist_frame(
        obs.Site.value_counts().rename("n_cells"), dirs["tables"] / "bone_marrow_sites.csv"
    )
    persist_frame(pd.DataFrame(metadata).T, dirs["tables"] / "bone_marrow_missing_metadata.csv")
    donor_plot(donor_types, dirs["qc"] / "bone_marrow_donor_celltypes.png")
    bar_plot(
        obs.DonorNumber.value_counts(),
        "Bone marrow cells per donor",
        dirs["qc"] / "bone_marrow_donors.png",
    )
    bar_plot(
        obs.Site.value_counts(),
        "Bone marrow cells per sequencing site",
        dirs["qc"] / "bone_marrow_sites.png",
    )
    # Group membership is provisional, not an inferred temporal ordering.
    lineage_groups = {
        "erythroid_candidate": [
            "HSC",
            "MK/E prog",
            "Proerythroblast",
            "Erythroblast",
            "Normoblast",
        ],
        "myeloid_candidate": ["HSC", "G/M prog", "CD14+ Mono", "CD16+ Mono"],
        "b_cell_candidate": ["HSC", "Lymph prog", "Transitional B", "Naive CD20+ B"],
    }
    candidate_rows = []
    for name, members in lineage_groups.items():
        coverage = donor_types.reindex(columns=members, fill_value=0)
        for donor, row in coverage.iterrows():
            candidate_rows.append(
                {
                    "candidate_group": name,
                    "donor": donor,
                    "total_cells": int(row.sum()),
                    "minimum_population_cells": int(row.min()),
                    "populations_present": int((row > 0).sum()),
                    "populations_expected": len(members),
                    "all_populations_present": bool((row > 0).all()),
                    "status": "coverage screen only; biological ordering unvalidated",
                }
            )
    candidates = pd.DataFrame(candidate_rows).sort_values(
        ["candidate_group", "all_populations_present", "minimum_population_cells", "total_cells"],
        ascending=[True, False, False, False],
    )
    persist_frame(candidates, dirs["tables"] / "bone_marrow_candidate_lineages.csv", index=False)
    persist_frame(
        donor_types.sum(axis=1).sort_values(ascending=False).rename("n_cells"),
        dirs["tables"] / "bone_marrow_heldout_candidate_counts.csv",
    )
    result = {
        "dataset": "bone_marrow",
        "status": "completed",
        "matched_cells": len(obs),
        "n_cell_types": int(obs.cell_type.nunique()),
        "n_donors": int(obs.DonorID.nunique()),
        "n_sites": int(obs.Site.nunique()),
        "metadata": metadata,
        "donor_identity_consistent": True,
        "donor_sites": (donor_site > 0).sum(axis=1).to_dict(),
        "qc": {},
        "embeddings": {},
        "preprocessing_provenance": (
            "Counts retained; X RNA is size-factor normalized and X ATAC binary; "
            "verified numerically during streaming. Original filtering history unavailable."
        ),
        "existing_pseudotime": "preserved in metadata; not used or recomputed",
    }
    chunk_size = config["execution"]["chunk_cells"]
    with h5py.File(path, "r") as source:
        original_counts = sparse_dataset(source["layers/counts"])
        original_x = sparse_dataset(source["X"])
        masks = {
            "rna": var.feature_types.eq("GEX").to_numpy(),
            "atac": var.feature_types.eq("ATAC").to_numpy(),
        }
        # Load only requested small dense embeddings, never ATAC_gene_activity.
        inherited = {
            "rna": {"X_pca": source["obsm/GEX_X_pca"][:], "X_umap": source["obsm/GEX_X_umap"][:]},
            "atac": {
                "X_lsi": source["obsm/ATAC_lsi_full"][:],
                "X_lsi_red": source["obsm/ATAC_lsi_red"][:],
                "X_umap": source["obsm/ATAC_umap"][:],
            },
        }
        result["inherited_embedding_validation"] = {}
        invalid_rows = []
        for modality, embeddings in inherited.items():
            for key, values in list(embeddings.items()):
                valid_shape = values.shape[0] == len(obs)
                invalid = ~np.isfinite(values).all(axis=1)
                entry = {
                    "shape": list(values.shape),
                    "nonfinite_values": int((~np.isfinite(values)).sum()),
                    "invalid_rows": int(invalid.sum()),
                    "reused": bool(valid_shape and not invalid.any()),
                }
                result["inherited_embedding_validation"][f"{modality}/{key}"] = entry
                if not valid_shape or invalid.any():
                    if key != "X_lsi_red":
                        raise ValueError(
                            f"Required inherited embedding is invalid: {modality}/{key}"
                        )
                    LOG.warning("Omitting invalid optional reduced LSI: %s", entry)
                    invalid_rows.append(
                        pd.DataFrame(
                            {
                                "cell_id": obs.index[invalid],
                                "embedding": key,
                                "nonfinite_components": (~np.isfinite(values[invalid])).sum(axis=1),
                            }
                        )
                    )
                    del embeddings[key]
        if invalid_rows:
            persist_frame(
                pd.concat(invalid_rows),
                dirs["interim"] / "inherited_embedding_invalid_rows.csv.gz",
                index=False,
            )
        for modality, mask in masks.items():
            LOG.info("Streaming bone marrow %s counts, QC, and processed output", modality)
            features = var.loc[mask].copy()
            # Symbols in the actual GEX var index provide mitochondrial annotation.
            mt = features.index.str.startswith("MT-") if modality == "rna" else None
            parts, detection = [], np.zeros(mask.sum(), dtype=np.int64)
            total_nnz = 0
            output = dirs["processed"] / f"{modality}_exploratory.h5ad"
            temporary = output.with_suffix(".h5ad.tmp")
            skeleton = ad.AnnData(
                sparse.csr_matrix((len(obs), mask.sum()), dtype=np.float32),
                obs=obs.copy(),
                var=features,
            )
            if modality == "rna":
                skeleton.layers["counts"] = skeleton.X.copy()
            for key, coordinates in inherited[modality].items():
                skeleton.obsm[key] = coordinates
            skeleton.obs["phase1_embedding_eligible"] = True
            skeleton.uns["phase1"] = {
                "purpose": "exploratory_only",
                "embedding_source": "inherited from raw file",
                "fit_population": "unknown original fit population",
                "fingerprint": fingerprint,
                "provenance_limitation": (
                    "Inherited embedding fitting details unavailable; no supervised reuse"
                ),
                "output_state": "log1p(counts/GEX_size_factors)" if modality == "rna" else "counts",
                "all_features_retained": True,
                "versions_json": json.dumps(versions()),
            }
            with ad.settings.override(allow_write_nullable_strings=True):
                skeleton.write_h5ad(temporary, compression="gzip")
            del skeleton
            max_discrepancy, matches = 0.0, True
            with h5py.File(temporary, "r+") as target:
                groups = [target["X"]]
                if modality == "rna":
                    groups.append(target["layers/counts"])
                # Use 64-bit pointers even when the empty skeleton was encoded as int32.
                for group in groups:
                    del group["indptr"]
                    group.create_dataset(
                        "indptr", shape=(len(obs) + 1,), dtype="int64", compression="gzip"
                    )
                for start in range(0, len(obs), chunk_size):
                    end = min(start + chunk_size, len(obs))
                    counts = original_counts[start:end][:, mask].astype(np.float32)
                    observed_x = original_x[start:end][:, mask]
                    current = obs.iloc[start:end]
                    qc = calculate_qc(
                        counts,
                        state="counts",
                        cell_ids=current.index,
                        feature_ids=features.index,
                        mitochondrial=mt if mt is not None and mt.any() else None,
                    )
                    parts.append(qc.cells)
                    detection += qc.features.phase1_detection_count.to_numpy()
                    total_nnz += qc.summary["nnz"]
                    if modality == "rna":
                        factors = current.GEX_size_factors.to_numpy(dtype=float)
                        if not np.isfinite(factors).all() or (factors <= 0).any():
                            raise ValueError("Invalid supplied GEX size factors")
                        normalized = counts.multiply((1 / factors)[:, None]).tocsr()
                        delta = observed_x - normalized
                        if delta.nnz:
                            max_discrepancy = max(max_discrepancy, float(np.abs(delta.data).max()))
                        tolerance = normalized.copy()
                        tolerance.data = np.abs(tolerance.data) * 1e-5 + 1e-6
                        residual = abs(delta) - tolerance
                        matches &= not (residual.data > 0).any()
                        normalized.data = np.log1p(normalized.data)
                        _append_csr(target["X"], normalized.astype(np.float32), start)
                        _append_csr(target["layers/counts"], counts, start)
                    else:
                        binary = counts.copy()
                        binary.data[:] = 1
                        matches &= (observed_x - binary).nnz == 0
                        _append_csr(target["X"], counts, start)
            if not matches:
                raise ValueError(f"Bone marrow {modality} X does not match expected representation")
            cells = pd.concat(parts)
            qc_obs = combined_obs(obs, cells)
            eligible = cells.phase1_detected_features.gt(0)
            qc_obs["phase1_embedding_eligible"] = eligible
            # Replace small annotations only, never reload the large written matrices.
            from anndata.io import write_elem

            with ad.settings.override(allow_write_nullable_strings=True):
                with h5py.File(temporary, "r+") as target:
                    del target["obs"]
                    write_elem(target, "obs", qc_obs)
                    features["phase1_detection_count"] = detection
                    features["phase1_detection_fraction"] = detection / len(obs)
                    del target["var"]
                    write_elem(target, "var", features)
            temporary.replace(output)
            verify_saved(output, obs.index, features.index)
            persist_frame(cells, dirs["interim"] / f"{modality}_cell_qc.csv.gz")
            persist_frame(
                features[["phase1_detection_count", "phase1_detection_fraction"]],
                dirs["interim"] / f"{modality}_feature_qc.csv.gz",
            )
            persist_frame(
                pd.DataFrame({"retained": True, "embedding_eligible": eligible}),
                dirs["interim"] / f"{modality}_cell_masks.csv.gz",
            )
            qc_plot(
                qc_obs,
                f"Bone marrow {modality.upper()} count-based QC",
                dirs["qc"] / f"bone_marrow_{modality}.png",
                group_keys=["DonorNumber", "Site", "cell_type"],
            )
            embedding_plot(
                inherited[modality]["X_umap"],
                qc_obs,
                ["cell_type", "DonorNumber", "Site", "phase1_total_counts"],
                f"Bone marrow {modality.upper()} — inherited exploratory coordinates",
                dirs["embeddings"] / f"bone_marrow_{modality}_umap.png",
            )
            scores_key = "X_pca" if modality == "rna" else "X_lsi"
            coords = pd.DataFrame(
                inherited[modality][scores_key],
                index=obs.index,
                columns=[
                    f"component_{i + 1}" for i in range(inherited[modality][scores_key].shape[1])
                ],
            )
            coords[["umap_1", "umap_2"]] = inherited[modality]["X_umap"]
            persist_frame(coords, dirs["interim"] / f"{modality}_coordinates.csv.gz")
            if modality == "atac":
                correlations = depth_correlations(
                    inherited[modality]["X_lsi"], {"phase1_total_counts": cells.phase1_total_counts}
                )
                persist_frame(
                    correlations, dirs["tables"] / "bone_marrow_lsi_depth.csv", index=False
                )
                correlation_plot(correlations, dirs["qc"] / "bone_marrow_lsi_depth.png")
            result["qc"][modality] = {
                "n_cells": len(obs),
                "before_cells": len(obs),
                "after_cells": len(obs),
                "n_features": int(mask.sum()),
                "nnz": total_nnz,
                "sparsity": float(1 - total_nnz / (len(obs) * mask.sum())),
                "state": "counts",
                "zero_library_cells": int((~eligible).sum()),
                "biological_filtering": "none; report-first policy",
                "cell_metrics": cells.describe().to_dict(),
                "X_representation_verified_all_rows": matches,
                "X_normalized_counts_max_absolute_error": max_discrepancy
                if modality == "rna"
                else None,
                "mitochondrial_annotation": "MT- prefix on measured gene symbols"
                if modality == "rna"
                else "not applicable",
            }
            result["embeddings"][modality] = {
                "status": "completed",
                "existing": True,
                "purpose": "exploratory_only",
                "components": inherited[modality][scores_key].shape[1],
                "processed_path": str(output.relative_to(root)),
                "eligible_cells": int(eligible.sum()),
                "method": "inherited; original fitting provenance incomplete",
            }
            LOG.info("Completed bone marrow %s", modality)
    return result


def artifacts(root, paths):
    return {
        str(p.relative_to(root)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(set(paths))
        if p.is_file() and not p.name.endswith(".tmp")
    }


def artifacts_valid(root, recorded):
    return bool(recorded) and all(
        (root / p).is_file()
        and (root / p).stat().st_size == info["bytes"]
        and sha256(root / p) == info["sha256"]
        for p, info in recorded.items()
    )


def source_fingerprint(root, inventory, config):
    code = {
        str(p.relative_to(root)): sha256(p) for p in sorted((root / "src/cisreg").rglob("*.py"))
    }
    payload = {
        "inputs": {k: v["sha256"] for k, v in inventory.items()},
        "config": config,
        "versions": versions(),
        "code": code,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def cached_inputs(root, dataset, force=False):
    """Hash on every run, but reuse full structural validation for unchanged bytes."""
    dirs = output_dirs(root, dataset)
    cache_path = dirs["interim"] / "input_inventory.json"
    old = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    paths, inventory = {}, {}
    for role, path in locate_inputs(root, dataset).items():
        cached = old.get(role)
        if (
            not force
            and cached
            and cached["path"] == str(path.relative_to(root))
            and cached["sha256"] == sha256(path)
        ):
            LOG.info("Reusing full input validation for unchanged %s", path.name)
            paths[role], inventory[role] = path, cached
        else:
            LOG.info("Validating full matrices and relocating %s", path.name)
            paths[role], inventory[role] = organize_input(path, root, dataset)
            if cached and cached["sha256"] == inventory[role]["sha256"]:
                inventory[role]["original_path"] = cached["original_path"]
            write_json(cache_path, inventory)
    write_json(cache_path, inventory)
    return paths, inventory


def estimate_resources(inventory, config):
    largest = max(v["matrices"]["X"]["storage_bytes"] for v in inventory.values())
    is_mouse = "rna" in inventory
    estimate = largest * 5 + 512 * 1024**2 if is_mouse else 512 * 1024**2
    budget = config["execution"]["memory_budget_gib"] * 1024**3
    if estimate > budget:
        raise MemoryError(f"Estimated {estimate / 1024**3:.2f} GiB exceeds configured budget")
    disk_need = sum(v["matrices"]["X"]["storage_bytes"] for v in inventory.values()) * 3
    return {
        "estimated_working_bytes": int(estimate),
        "budget_bytes": int(budget),
        "estimated_output_disk_bytes": int(disk_need),
    }


def run_dataset(root, dataset, force=False):
    dirs = output_dirs(root, dataset)
    config = yaml.safe_load((root / "configs" / f"{dataset}.yaml").read_text())
    paths, inventory = cached_inputs(root, dataset, force=force)
    resources = estimate_resources(inventory, config)
    if shutil.disk_usage(root).free < resources["estimated_output_disk_bytes"]:
        raise OSError("Insufficient disk capacity for processed outputs")
    fingerprint = source_fingerprint(root, inventory, config)
    result_path = dirs["interim"] / "phase1_result.json"
    manifest_path = dirs["interim"] / "completion.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if (
        not force
        and manifest.get("fingerprint") == fingerprint
        and artifacts_valid(root, manifest.get("artifacts", {}))
        and result_path.exists()
    ):
        LOG.info(
            "Reusing complete %s analysis: inputs, code, configuration, versions and "
            "artifacts match",
            dataset,
        )
        return json.loads(result_path.read_text()), inventory
    # A failed recomputation must not leave an old result appearing current.
    result_path.unlink(missing_ok=True)

    def stage(name, *, check=False, read=False, result=None):
        stage_path = dirs["interim"] / f"{name}_completion.json"
        cached = json.loads(stage_path.read_text()) if stage_path.exists() else {}
        if check:
            return (
                not force
                and cached.get("fingerprint") == fingerprint
                and artifacts_valid(root, cached.get("artifacts", {}))
            )
        if read:
            return cached["result"]
        stage_files = [
            dirs["processed"] / f"{name}_exploratory.h5ad",
            dirs["interim"] / f"{name}_coordinates.csv.gz",
        ]
        stage_files += list(dirs["embeddings"].glob(f"mouse_skin_{name}_*.png"))
        if name == "atac":
            stage_files += [
                dirs["tables"] / "mouse_skin_lsi_depth.csv",
                dirs["qc"] / "mouse_skin_lsi_depth.png",
            ]
        else:
            stage_files += [dirs["interim"] / "rna_pca_diagnostics.npz"]
        write_json(
            stage_path,
            {
                "fingerprint": fingerprint,
                "result": result,
                "artifacts": artifacts(root, stage_files),
            },
        )

    if dataset == "mouse_skin":
        result = mouse_analysis(root, paths, config, fingerprint, stage)
    else:
        result = bone_analysis(root, paths["multiome"], config, fingerprint)
    result["resources"] = resources
    result["configuration"] = config
    result["versions"] = versions()
    result["fingerprint"] = fingerprint
    for role, path in paths.items():
        if sha256(path) != inventory[role]["sha256"]:
            raise RuntimeError(f"Raw input changed during analysis: {path}")
    result["raw_checksums_verified_after_execution"] = True
    result["saved_outputs_reopened_and_verified"] = True
    write_json(result_path, result)
    files = list(dirs["interim"].glob("*")) + list(dirs["processed"].glob("*"))
    for key in ["tables", "qc", "embeddings"]:
        files += list(dirs[key].glob(f"{dataset}*"))
    files = [p for p in files if p != manifest_path and not p.name.endswith("_completion.json")]
    write_json(manifest_path, {"fingerprint": fingerprint, "artifacts": artifacts(root, files)})
    return result, inventory


def _markdown_table(frame):
    """Render compact Markdown without adding the optional tabulate dependency."""

    def display(value):
        if pd.isna(value):
            return "N/A"
        if isinstance(value, (float, np.floating)):
            return f"{value:,.0f}" if value.is_integer() else f"{value:.4g}"
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return f"{value:,}"
        return str(value)

    columns = [str(k) for k in frame.columns]
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    rows += [
        "| " + " | ".join(display(v) for v in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join(rows)


def aggregate_outputs(root):
    """Generate cross-dataset tables and a report solely from completed analysis records."""
    results, inventories = {}, {}
    for dataset in DATASETS:
        result_path = root / "data/interim" / dataset / "phase1_result.json"
        inv_path = root / "data/interim" / dataset / "input_inventory.json"
        if result_path.exists():
            results[dataset] = json.loads(result_path.read_text())
        if inv_path.exists():
            inventories[dataset] = json.loads(inv_path.read_text())
    write_json(root / "results/metrics/dataset_inventory.json", inventories)
    write_json(root / "results/metrics/qc_summary.json", results)
    rows = []
    for dataset, result in results.items():
        for modality, qc in result["qc"].items():
            rows.append(
                {
                    "dataset": dataset,
                    "modality": modality,
                    "original_cells": qc["before_cells"],
                    "retained_cells": qc["after_cells"],
                    "features": qc["n_features"],
                    "matched_cells": result["matched_cells"],
                    "sparsity": qc["sparsity"],
                    "annotated_cell_types": result["n_cell_types"],
                    "n_donors": result.get("n_donors"),
                    "n_sites": result.get("n_sites"),
                    "embedding_source": "inherited"
                    if result["embeddings"][modality]["existing"]
                    else "new",
                    "median_retained_feature_counts": qc["cell_metrics"]["phase1_total_counts"][
                        "50%"
                    ],
                    "median_detected_features": qc["cell_metrics"]["phase1_detected_features"][
                        "50%"
                    ],
                }
            )
    summary = pd.DataFrame(rows)
    persist_frame(summary, root / "results/tables/dataset_summary.csv", index=False)
    write_json(root / "results/tables/dataset_summary.json", rows)
    files = []
    for dataset, inventory in inventories.items():
        for role, item in inventory.items():
            files.append(
                {
                    "dataset": dataset,
                    "role": role,
                    "original_file": Path(item["original_path"]).name,
                    "size_bytes": item["bytes"],
                    "final_path": item["path"],
                    "opened": item["opened"],
                    "fully_validated": item["matrices"]["X"]["full_validation"],
                }
            )
    file_table = pd.DataFrame(files)
    report = [
        "# Phase 1: Dataset Validation, Quality Control, and Exploratory Analysis",
        "\n## Execution status\n",
        "This report is generated from executed analysis records. Completed datasets: "
        + ", ".join(results)
        + ".",
        "All raw files were validated in chunks, moved without content changes, "
        "and SHA-256 checked after execution. "
        "No datasets were downloaded. No trajectories, prediction targets, "
        "models, or regulatory associations were fitted.",
        "\n## Dataset overview\n",
        _markdown_table(file_table),
        "",
        _markdown_table(summary),
        "\nSources: mouse SHARE-seq "
        "[GSE140203](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE140203); "
        "human Multiome [GSE194122](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE194122). "
        "They are analyzed separately. Counts here refer to measured/retained "
        "features, not unfiltered sequencing libraries.",
        "\n## Preprocessing and quality control\n",
        "No additional biological QC filters were applied. Every input cell and "
        "feature was retained. "
        "Zero-library cells, if present, are explicitly flagged and excluded only"
        " from new embedding fitting. "
        "Count-like values do not establish raw-data provenance: these are "
        "already curated files, and their earlier "
        "gene/peak selection and cell filtering are incompletely documented. No "
        "raw counts were reconstructed.",
    ]
    if "mouse_skin" in results:
        mouse = results["mouse_skin"]
        mismatch = mouse["qc"]["atac"]["inherited_total_counts_comparison"]
        report += [
            f"\n### Mouse skin\n\nExact one-to-one pairing verified for "
            f"**{mouse['matched_cells']:,} cells**, "
            "including identical cell types, stage and existing split labels. "
            "Matrices are nonnegative integer-valued "
            "count-like CSR data in float32 storage. No raw layer, normalization "
            "metadata, HVG flags, or embeddings were present.",
            "New RNA processing uses per-cell normalization to 10,000 counts, one "
            "log1p transform, up to 2,000 Seurat HVGs, "
            "and up to 50 centered ARPACK PCA components without gene scaling. Every "
            "gene remains available, with counts in a layer. "
            "ATAC uses TF=count/row sum and IDF=log1p(n_cells/(1+detection_count)), "
            "followed by 50-component randomized SVD "
            "with seven iterations. All LSI components were retained and their depth "
            "correlations reported. "
            "UMAP uses seed 42, 15 neighbors, min_dist 0.3; RNA uses Euclidean "
            "distance and ATAC uses cosine distance.",
            "Existing ATAC totals match the current retained-feature matrix for "
            f"**{mismatch['matching_cells']:,} / "
            f"{mismatch['n_cells']:,}** cells. The median inherited-minus-current difference is "
            f"**{mismatch['difference_existing_minus_current']['50%']}**. "
            "Existing annotations were preserved; "
            "fresh QC uses phase1-prefixed fields. A different earlier peak universe "
            "is possible but unverified. "
            "Mouse mitochondrial percentages use the supplied boolean gene annotation.",
            "Existing splits were retained without adoption as final evaluation partitions: "
            f"{mouse['existing_split_counts']}.",
            "\n![Mouse RNA QC](../../results/figures/qc/mouse_skin_rna.png)\n"
            "![Mouse ATAC QC](../../results/figures/qc/mouse_skin_atac.png)\n"
            "![Mouse RNA UMAP](../../results/figures/embeddings/mouse_skin_rna_umap.png)\n"
            "![Mouse ATAC UMAP](../../results/figures/embeddings/mouse_skin_atac_umap.png)",
            "\n### Candidate hair-follicle populations\n",
            _markdown_table(
                pd.DataFrame(
                    mouse["candidate_populations"].items(), columns=["Population", "Cells"]
                )
            ),
            "\nThe strongest starting candidate is TAC-1/TAC-2 with hair-shaft cells; "
            "IRS and medulla provide candidate "
            "alternative branches. This is a literature-supported hypothesis from the "
            f"[original SHARE-seq study]({SOURCE}), "
            "not a trajectory fitted here. TAC-1 and TAC-2 are not assumed to form a "
            "simple ordered chain. "
            "Validate roots, branch-specific markers, replicate structure and lineage"
            " membership before Phase 2. "
            "The single late-anagen stage is not a time series. UMAP distances do not"
            " establish differentiation order.",
            "\n![RNA candidates](../../results/figures/embeddings/mouse_skin_rna_candidates.png)\n"
            "![ATAC candidates](../../results/figures/embeddings/mouse_skin_atac_candidates.png)",
        ]
    if "bone_marrow" in results:
        bone = results["bone_marrow"]
        multi_site = {d: n for d, n in bone["donor_sites"].items() if n > 1}
        report += [
            f"\n### Human bone marrow\n\n**{bone['n_donors']} donors, {bone['n_sites']} sites, "
            f"{bone['n_cell_types']} annotated cell types.** "
            "DonorNumber and DonorID map one-to-one. "
            f"Donors spanning sites: {multi_site}. "
            "Donor and site are therefore not interchangeable. "
            "Missingness is explicitly tabulated for each donor/site/batch/cell-type field.",
            "Full streaming comparison verifies RNA X as counts/GEX_size_factors (not"
            " log1p), and ATAC X as binary "
            "accessibility of the count-layer matrix. RNA processed X uses log1p of "
            "this verified normalized expression; "
            "the count layer is preserved. ATAC processed X preserves peak counts. "
            "Feature masks come from GEX/ATAC "
            "metadata, not column positions or name guessing. Mitochondrial QC uses "
            "MT- symbols among retained genes; "
            "it is not an estimate over unmeasured genes.",
            "RNA PCA/UMAP and full ATAC LSI/UMAP were inherited, validated "
            "and exported, not recomputed. "
            "Their original fitting provenance is incomplete. Existing gene-activity "
            "and pseudotime fields were neither "
            "used to create features nor analyzed for ordering. The original file "
            "preserves those fields unchanged.",
            "Inherited embedding validation:\n\n"
            + _markdown_table(
                pd.DataFrame(
                    [
                        {
                            "Embedding": name,
                            "Components": item["shape"][1],
                            "Invalid rows": item["invalid_rows"],
                            "Nonfinite values": item["nonfinite_values"],
                            "Reused": item["reused"],
                        }
                        for name, item in bone["inherited_embedding_validation"].items()
                    ]
                )
            )
            + "\n\nThe optional reduced ATAC LSI was omitted; affected cell IDs "
            "are recorded under data/interim/bone_marrow. Missing coordinates are not imputed.",
            "Candidate erythroid, myeloid and B-cell groups are coverage screens, not"
            " inferred lineages. "
            "The candidate table ranks donor coverage using presence, minimum "
            "per-population cell count, and total cells; "
            "it sets no biological adequacy cutoff. No held-out donors or "
            "train/validation/test partitions were selected.",
            "\n![Donor composition](../../results/figures/qc/bone_marrow_donor_celltypes.png)\n"
            "![Bone RNA UMAP](../../results/figures/embeddings/bone_marrow_rna_umap.png)\n"
            "![Bone ATAC UMAP](../../results/figures/embeddings/bone_marrow_atac_umap.png)",
        ]
    report += [
        "\n## Methodological considerations\n",
        "All new embeddings were fit on the full eligible exploratory mouse "
        "population. They must not be reused "
        "as held-out prediction features. Future splits must precede gene "
        "selection, scaling, PCA, IDF/LSI and any "
        "learned regulatory links. Reusable transformers support fit on training "
        "cells and transform on validation/test "
        "cells, requiring identical feature identities and order. "
        "Exploratory-fitted instances reject supervised transforms.",
        "The future task is per-gene downstream expression-change prediction, "
        "comparing RNA-only against added "
        "genome-wide, promoter, and promoter/distal ATAC representations. "
        "Downstream targets inferred from RNA-derived "
        "pseudotime can be circular; include pseudotime/branch controls, "
        "target-gene exclusion sensitivity, train-fitted "
        "trajectory mapping and leakage-aware smoothing. These proxy targets do "
        "not observe future states of the same cells. "
        "Donor-held-out human evaluation is essential, with site confounding and "
        "lineage coverage reported separately.",
        "\n## Reproduction and validation\n",
        "```bash\nsource .venv/bin/activate\npython -m cisreg.phase1 --dataset all\n"
        "python -m ruff check .\npython -m ruff format --check .\n"
        "python -m pytest\npython -m pip check\n```",
        "Use --dataset mouse_skin or --dataset bone_marrow for one dataset; "
        "--force recomputes derived analysis. "
        "Completed stages are reused only when input checksums, source code, "
        "resolved configuration, package versions "
        "and output artifact checksums agree. Raw checksums are checked again "
        "after execution. Saved outputs were "
        "reopened and checked for dimensions, identifiers, feature retention, "
        "exploratory provenance and finite coordinates. "
        "Tests and visual review are recorded separately in "
        "results/metrics/phase1_validation.json when performed.",
        "\n## Next steps\n",
        "Validate a candidate differentiation trajectory and biological root; "
        "establish leakage-resistant partitions; "
        "fit trajectories on training cells and map held-out cells; select "
        "initial differentiation-associated genes "
        "on training data; construct per-gene change targets; implement regression baselines. "
        "Do not finalize these steps from Phase 1 UMAP geometry alone.",
    ]
    report_path = root / "reports/interim/phase1_summary.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n\n".join(report) + "\n")
    for base in [root / "results", root / "reports/interim"]:
        for path in base.rglob("*"):
            if (
                path.is_file()
                and path.suffix in {".csv", ".json", ".png", ".pdf", ".md"}
                and path.stat().st_size > 5 * 1024**2
            ):
                raise RuntimeError(f"Summary artifact exceeds 5 MiB: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--force", action="store_true", help="Recompute derived stages")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    root = args.root.resolve()
    selected = DATASETS if args.dataset == "all" else (args.dataset,)
    started = time.monotonic()
    failures = {}
    for dataset in selected:
        try:
            run_dataset(root, dataset, force=args.force)
        except Exception as exc:
            LOG.exception("%s failed; completed stages remain available", dataset)
            failures[dataset] = {"status": "blocked", "error": str(exc), "type": type(exc).__name__}
        aggregate_outputs(root)
    write_json(
        root / "results/metrics/execution_status.json",
        {
            "datasets": {d: failures.get(d, {"status": "completed"}) for d in selected},
            "elapsed_seconds": time.monotonic() - started,
            "versions": versions(),
        },
    )
    LOG.info("Finished in %.1f seconds", time.monotonic() - started)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    # Cap BLAS work through threadpoolctl in addition to documented shell settings.
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4):
        main()
