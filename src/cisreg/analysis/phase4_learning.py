"""Nested RNA residual fitting and prespecified conditional accessibility comparisons."""

import logging
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cisreg.features.phase4_rna import RidgeFit, best_alphas, ridge_grid
from cisreg.phase1 import write_json

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    model: str
    kind: str
    feature: str
    replicate: int = -1
    control: str = "none"


def variants(config):
    result = [
        Variant("R0", "joint", "RNA"),
        Variant("R0-HVG", "hvg", "HVG"),
        Variant("R1", "joint", "LSI"),
        Variant("R2-aggregate", "joint", "P"),
        Variant("R2-individual", "joint", "I"),
        Variant("R3-promoter_distal", "joint", "PD"),
        Variant("R3-distal", "joint", "D"),
        Variant("CRRL-promoter", "residual", "P"),
        Variant("CRRL-distal", "residual", "D"),
        Variant("CRRL-promoter_distal", "residual", "PD"),
        Variant("RNA-depth", "joint", "DEPTH"),
        Variant("CRRL-depth", "residual", "DEPTH"),
        Variant("RNA-calibration", "calibration", "NONE"),
    ]
    for rep in range(config["controls"]["random_sets"]):
        result += [
            Variant("R3-random", "joint", "PD", rep, "random"),
            Variant("CRRL-random", "residual", "PD", rep, "random"),
        ]
    for rep in range(config["controls"]["permutations"]):
        result += [
            Variant("R1-permuted", "joint", "LSI", rep, "permuted"),
            Variant("R3-permuted", "joint", "PD", rep, "permuted"),
            Variant("CRRL-permuted", "residual", "PD", rep, "permuted"),
        ]
    return result


def cis_required(variant):
    return variant.feature in {"P", "I", "D", "PD"}


def design(variant, rows, gene_index, residual, rna, atac, cis):
    """Selection and clustering see fitting rows only; returned queries are transformations."""
    _, scores, hvg = rna.context(rows)
    perm = rows
    if variant.control == "permuted":
        perm = atac.permute(rows, scores, variant.replicate)
    spec = None
    if variant.feature == "RNA":
        extra = np.zeros((len(rna.ids), 0))
    elif variant.feature == "HVG":
        return hvg[rows], hvg, None, rows
    elif variant.feature == "LSI":
        extra = atac.context(rows)[1]
    elif variant.feature == "DEPTH":
        extra = atac.depth
    elif cis_required(variant):
        gene = rna.targets[gene_index]
        spec = cis.select(
            rows,
            gene,
            residual[:, gene_index],
            permuted_rows=perm if variant.control == "permuted" else None,
        )
        if variant.control == "random":
            seed = (
                rna.config["seed"]
                + 10000 * variant.replicate
                + 101 * gene_index
                + int(rna.key(rows)[:6], 16)
            )
            spec = cis.matched(rows, spec, seed)
        extra = cis.build(spec, variant.feature)
    else:
        extra = np.zeros((len(rna.ids), 0))
    all_features = np.column_stack([scores, extra]) if variant.kind == "joint" else extra
    training = (
        np.column_stack([scores[rows], extra[perm]]) if variant.kind == "joint" else extra[perm]
    )
    return training, all_features, spec, perm


def fit_family(variant, rna, atac, cis, rows, outer, residuals, query_predictions, paths):
    """Tune a fixed family across main folds, then refit without validation access."""
    n = len(rows)
    config = rna.config
    grid = config["alpha_grid"]
    records = []
    cv_tables = []
    cv_predictions = []
    selection = []
    for j, gene in enumerate(rna.targets):
        available = not cis_required(variant) or cis is not None and gene in cis.mapping
        entry = {
            "gene_id": gene,
            "model": variant.model,
            "kind": variant.kind,
            "feature": variant.feature,
            "replicate": variant.replicate,
            "control": variant.control,
            "n_training": n,
        }
        if not available:
            records.append(
                entry | {"status": "blocked", "reason": "unverified_or_missing_gene_coordinates"}
            )
            continue
        all_predictions = np.full((n, len(grid)), np.nan)
        selected_folds = []
        try:
            for fold, (training, query) in enumerate(outer):
                if variant.kind == "calibration":
                    value = query_predictions[fold][j] + residuals[fold][:, j].mean()
                    all_predictions[query] = np.repeat(value[:, None], len(grid), axis=1)
                    continue
                x, query_matrix, spec, perm = design(
                    variant, training, j, residuals[fold], rna, atac, cis
                )
                y = residuals[fold][:, j] if variant.kind == "residual" else rna.y[training, j]
                predictions = ridge_grid(
                    x, y, query_matrix[query], grid, sparse_input=variant.kind == "hvg"
                )[:, 0, :]
                if variant.kind == "residual":
                    predictions += query_predictions[fold][j][:, None]
                all_predictions[query] = predictions
                selected_folds.append(
                    {
                        "fold": fold,
                        "fit_scope": rna.key(training),
                        "query_ids": rna.ids[query].tolist(),
                        "spec": spec,
                        "permutation_sources": rna.ids[perm].tolist()
                        if variant.control == "permuted"
                        else None,
                    }
                )
            if not np.isfinite(all_predictions).all():
                raise ValueError("Incomplete main-fold predictions")
            errors = ((all_predictions - rna.y[:, j, None]) ** 2).sum(axis=0)
            alpha = float(best_alphas(errors, n, config)[0])
            chosen = grid.index(alpha)
            stem = f"{variant.model}__{variant.replicate}__{gene}"
            if variant.kind == "calibration":
                state = entry | {
                    "ridge": None,
                    "correction": float(residuals[-1][:, j].mean()),
                    "spec": None,
                }
                spec = None
                x = None
            else:
                x, _, spec, perm = design(variant, rows, j, residuals[-1], rna, atac, cis)
                y = residuals[-1][:, j] if variant.kind == "residual" else rna.y[:, j]
                ridge = RidgeFit(alpha, sparse_input=variant.kind == "hvg").fit(x, y)
                state = entry | {"ridge": ridge, "spec": spec, "correction": None}
            state |= {"alpha": alpha, "fit_scope": rna.key(rows)}
            filename = stem + ".pkl"
            with (paths["models"] / filename).open("wb") as f:
                pickle.dump(state, f, protocol=5)
            numeric = {
                "alpha": alpha,
                "gene_id": gene,
                "model": variant.model,
                "replicate": variant.replicate,
            }
            if state["ridge"] is not None:
                ridge = state["ridge"]
                numeric |= {
                    "coef": ridge.model_.coef_,
                    "intercept": ridge.model_.intercept_,
                    "scale": ridge.scaler_.scale_,
                    "mean": ridge.scaler_.mean_,
                }
            else:
                numeric["correction"] = state["correction"]
            np.savez_compressed(paths["models"] / (stem + ".npz"), **numeric)
            reason = ""
            if (
                x is not None
                and variant.kind != "hvg"
                and variant.feature not in {"RNA", "LSI", "DEPTH"}
            ):
                local = x[:, 30:] if variant.kind == "joint" else x
                if local.shape[1] == 0 or not np.any(np.ptp(local, axis=0) > 0):
                    reason = "no_variable_cis_features; RNA_equivalent_or_calibration_only"
            records.append(
                entry
                | {
                    "status": "completed",
                    "reason": reason,
                    "alpha": alpha,
                    "filename": filename,
                    "cv_mse": float(errors[chosen] / n),
                    "n_predictor_features": 0 if x is None else x.shape[1],
                }
            )
            cv_predictions.append(all_predictions[:, chosen])
            cv_tables += [
                entry | {"alpha": float(a), "cv_mse": float(e / n), "n_query": n}
                for a, e in zip(grid, errors, strict=True)
            ]
            selection.append(
                {
                    "gene_id": gene,
                    "model": variant.model,
                    "replicate": variant.replicate,
                    "folds": selected_folds,
                    "final_spec": spec,
                }
            )
        except ValueError as exc:
            if variant.control != "random":
                raise
            records.append(entry | {"status": "unavailable", "reason": str(exc)})
    write_json(paths["selections"] / f"{variant.model}__{variant.replicate}.json", selection)
    if cv_predictions:
        # Columns are registry entries with completed fits, in gene order.
        completed = [r["gene_id"] for r in records if r["status"] == "completed"]
        np.savez_compressed(
            paths["cv"] / f"{variant.model}__{variant.replicate}.npz",
            ids=rna.ids,
            genes=np.asarray(completed),
            prediction=np.column_stack(cv_predictions),
        )
    return records, cv_tables


def train_all(rna, atac, cis, paths):
    rows = np.arange(len(rna.ids))
    outer = rna.splits(rows, 5)
    LOG.info("Generating nested RNA OOF residuals; no validation measurements have been read")
    rna.save_final(rows)
    residuals = {}
    query_predictions = {}
    for fold, (training, query) in enumerate(outer):
        LOG.info("Nested nuisance fitting for main fold %s", fold)
        prediction = rna.predict(training, query, k=3)
        query_predictions[fold] = prediction.T
        residuals[fold] = rna.y[training] - rna.oof(training, 3)
        np.savez_compressed(
            paths["preprocessing"] / f"residual_scope_{fold}.npz",
            fit_ids=rna.ids[training],
            residual=residuals[fold],
            query_ids=rna.ids[query],
            query_RNA_prediction=prediction,
        )
    oof = rna.oof(rows, 5)
    residuals[-1] = rna.y - oof
    final = rna.predict(rows, rows, k=5)
    np.savez_compressed(
        paths["data"] / "rna_residuals.npz",
        ids=rna.ids,
        y=rna.y,
        OOF_prediction=oof,
        OOF_residual=residuals[-1],
        final_training_prediction=final,
    )
    summary = []
    for j, gene in enumerate(rna.targets):
        difference = oof[:, j] - final[:, j]
        summary.append(
            {
                "gene_id": gene,
                "OOF_RNA_mse": float(np.mean(residuals[-1][:, j] ** 2)),
                "final_in_sample_RNA_mse": float(np.mean((rna.y[:, j] - final[:, j]) ** 2)),
                "OOF_residual_mean": float(residuals[-1][:, j].mean()),
                "OOF_vs_final_mean_absolute_difference": float(np.abs(difference).mean()),
            }
        )
    pd.DataFrame(summary).to_csv(paths["tables"] / "rna_crossfit_diagnostics.csv", index=False)
    registry = []
    cv = []
    for variant in variants(rna.config):
        if cis_required(variant) and callable(cis):
            cis = cis()
        LOG.info("Fitting %s replicate %s", variant.model, variant.replicate)
        records, scores = fit_family(
            variant, rna, atac, cis, rows, outer, residuals, query_predictions, paths
        )
        registry += records
        cv += scores
    pd.DataFrame(cv).to_parquet(
        paths["data"] / "CV_results.parquet", index=False, compression="zstd"
    )
    write_json(paths["data"] / "model_registry.json", registry)
    write_json(paths["preprocessing"] / "rna_fitting_ledger.json", rna.ledger)
    write_json(paths["preprocessing"] / "atac_fitting_ledger.json", atac.ledger)
    with (paths["preprocessing"] / "atac_final.pkl").open("wb") as f:
        pickle.dump(atac.context(rows)[0], f, protocol=5)
    return registry, cis
