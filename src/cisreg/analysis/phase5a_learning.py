"""Fold-local velocity labels and honest conditional ATAC residual prediction."""

import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cisreg.analysis.phase5a_velocity import RNAOnlyVelocity, linear_normalize
from cisreg.features.phase4_rna import RidgeFit, best_alphas, ridge_grid
from cisreg.phase1 import write_json


@dataclass(frozen=True)
class Family:
    name: str
    role: str
    residual: bool = False
    replicate: int = -1
    control: str = "none"


def families(config):
    result = [
        Family("V0", "RNA"),
        Family("V1", "LSI"),
        Family("V2", "P"),
        Family("V3", "PD"),
        Family("V4", "PD", True),
        Family("V-RNA-depth", "RNA_DEPTH"),
        Family("V-ATAC-depth", "ATAC_DEPTH"),
        Family("V-residual-depth", "ATAC_DEPTH", True),
        Family("V-calibration", "CALIBRATION", True),
        Family("V-subtraction", "SUBTRACTION"),
    ]
    for rep in range(config["controls"]["random_sets"]):
        result.extend(
            [
                Family("V3-random", "PD", False, rep, "matched_random"),
                Family("V4-random", "PD", True, rep, "matched_random"),
            ]
        )
    return result


class VelocityLearning:
    """All reference-fitted labels, preprocessing and tuning exclude query fitting rows."""

    def __init__(
        self, rna, atac, cis, spliced, unspliced, source_genes, genes, config, path, percentiles
    ):
        self.rna, self.atac, self.cis = rna, atac, cis
        self.s, self.u = spliced, unspliced
        self.source_genes = source_genes
        self.genes = list(genes)
        self.config = config
        self.path = path
        self.percentiles = percentiles
        self.kinetics = {}
        self.base_models = {}
        self.oofs = {}
        self.ledger = []
        # A predictor-only transform takes spliced counts, never unspliced counts or totals.
        normalized, _ = linear_normalize(self.s, config["velocity"]["target_sum"])
        current = normalized[:, pd.Index(source_genes).get_indexer(genes)].toarray()
        self.current = np.stack([current, np.log1p(current)], axis=-1)
        # Context depth is recomputed from original count inputs by the caller, not log sums.
        self.rna_depth = None

    def kinetic(self, rows):
        key = self.rna.key(rows)
        if key not in self.kinetics:
            model = RNAOnlyVelocity(self.percentiles, self.config["velocity"]["target_sum"]).fit(
                self.s[rows], self.u[rows], self.source_genes, self.genes, self.rna.ids[rows]
            )
            if not np.isfinite(model.gamma_).all() or (model.gamma_ <= 0).any():
                raise ValueError("Required fitting subset has invalid kinetic estimates")
            self.kinetics[key] = model
            np.savez_compressed(
                self.path / f"kinetics_{key}.npz",
                fit_ids=model.fit_ids_,
                genes=np.asarray(model.genes_),
                gamma=model.gamma_,
                percentiles=self.percentiles,
            )
            self.ledger.append(
                {"kind": "kinetic_fit", "scope": key, "fit_ids": model.fit_ids_.tolist()}
            )
        return self.kinetics[key]

    def labels(self, reference, query):
        return self.kinetic(reference).transform(self.s[query], self.u[query], self.source_genes)

    def base_features(self, rows, j):
        scores = self.rna.context(rows)[1]
        return np.column_stack([scores, self.current[:, j, :]])

    def base_fit(self, rows, k=3):
        key = (self.rna.key(rows), k)
        if key not in self.base_models:
            errors = np.zeros((len(self.genes), len(self.config["alpha_grid"])))
            folds = []
            for fitting, query in self.rna.splits(rows, k):
                labels_fit = self.labels(fitting, fitting)
                labels_query = self.labels(fitting, query)
                for j in range(len(self.genes)):
                    x = self.base_features(fitting, j)
                    prediction = ridge_grid(
                        x[fitting], labels_fit[:, j], x[query], self.config["alpha_grid"]
                    )[:, 0, :]
                    errors[j] += ((prediction - labels_query[:, j, None]) ** 2).sum(axis=0)
                folds.append(
                    {"fit_scope": self.rna.key(fitting), "query_ids": self.rna.ids[query].tolist()}
                )
            alpha = best_alphas(errors, len(rows), self.config)
            y = self.labels(rows, rows)
            models = [
                RidgeFit(alpha[j]).fit(self.base_features(rows, j)[rows], y[:, j])
                for j in range(len(self.genes))
            ]
            self.base_models[key] = (models, alpha)
            self.ledger.append(
                {
                    "kind": "RNA_ridge",
                    "scope": key[0],
                    "cv_folds": k,
                    "fit_ids": self.rna.ids[rows].tolist(),
                    "cv": folds,
                    "alphas": alpha.tolist(),
                }
            )
        return self.base_models[key]

    def base_predict(self, reference, query, k=3):
        models, _ = self.base_fit(reference, k)
        return np.column_stack(
            [m.predict(self.base_features(reference, j)[query]) for j, m in enumerate(models)]
        )

    def oof(self, rows, k=3):
        key = (self.rna.key(rows), k)
        if key not in self.oofs:
            prediction = np.zeros((len(rows), len(self.genes)))
            truth = prediction.copy()
            positions = {int(r): i for i, r in enumerate(rows)}
            ledgers = []
            for fitting, query in self.rna.splits(rows, k):
                local = [positions[int(q)] for q in query]
                prediction[local] = self.base_predict(fitting, query, 3)
                truth[local] = self.labels(fitting, query)
                ledgers.append(
                    {"fit_scope": self.rna.key(fitting), "query_ids": self.rna.ids[query].tolist()}
                )
            self.oofs[key] = (truth - prediction, prediction, truth)
            np.savez_compressed(
                self.path / f"honest_oof_{key[0]}_{k}.npz",
                ids=self.rna.ids[rows],
                residual=truth - prediction,
                prediction=prediction,
                truth=truth,
            )
            self.ledger.append(
                {
                    "kind": "honest_OOF",
                    "scope": key[0],
                    "fit_ids": self.rna.ids[rows].tolist(),
                    "cv": ledgers,
                }
            )
        return self.oofs[key]

    def extra(self, family, rows, j, residual):
        role = family.role
        spec = None
        if role == "LSI":
            values = self.atac.context(rows)[1]
        elif role == "ATAC_DEPTH":
            values = self.atac.depth
        elif role == "RNA_DEPTH":
            if self.rna_depth is None:
                raise ValueError("Raw target-excluded RNA depth is required")
            values = self.rna_depth
        elif role in {"P", "PD"}:
            gene = self.genes[j]
            spec = self.cis.select(rows, gene, residual[:, j])
            if family.control == "matched_random":
                seed = (
                    self.config["seed"]
                    + 10000 * family.replicate
                    + 101 * self.rna.targets.index(gene)
                    + int(self.rna.key(rows)[:6], 16)
                )
                spec = self.cis.matched(rows, spec, seed)
            values = self.cis.build(spec, role)
        else:
            values = np.zeros((len(self.rna.ids), 0))
        return values, spec

    def train(self, model_path, selection_path):
        rows = np.arange(len(self.rna.ids))
        outer = self.rna.splits(rows, 5)
        residuals = {}
        base_queries = {}
        query_labels = {}
        for f, (fitting, query) in enumerate(outer):
            residuals[f] = self.oof(fitting, 3)[0]
            base_queries[f] = self.base_predict(fitting, query, 3)
            query_labels[f] = self.labels(fitting, query)
        residuals[-1], oof, truth = self.oof(rows, 5)
        final_base, _ = self.base_fit(rows, 5)
        final_truth = self.labels(rows, rows)
        np.savez_compressed(
            self.path / "OOF_vs_final_labels.npz",
            ids=self.rna.ids,
            OOF_truth=truth,
            final_truth=final_truth,
            OOF_RNA_prediction=oof,
            honest_residual=residuals[-1],
            label_shift=truth - final_truth,
        )
        registry = []
        cv = []
        for family in families(self.config):
            selection = []
            for j, gene in enumerate(self.genes):
                entry = {
                    "gene_id": gene,
                    "model": family.name,
                    "replicate": family.replicate,
                    "control": family.control,
                    "role": family.role,
                    "residual": family.residual,
                }
                errors = np.zeros(len(self.config["alpha_grid"]))
                fold_specs = []
                try:
                    for f, (fitting, query) in enumerate(outer):
                        spec = None
                        if family.role == "SUBTRACTION":
                            kinetic = self.kinetic(fitting)
                            prediction = (
                                kinetic.unspliced_mean_[j]
                                - kinetic.gamma_[j] * self.current[query, j, 0]
                            )
                            prediction = np.repeat(prediction[:, None], len(errors), axis=1)
                        elif family.role == "CALIBRATION":
                            prediction = base_queries[f][:, j] + residuals[f][:, j].mean()
                            prediction = np.repeat(prediction[:, None], len(errors), axis=1)
                        else:
                            extra, spec = self.extra(family, fitting, j, residuals[f])
                            x = (
                                extra
                                if family.residual
                                else np.column_stack([self.base_features(fitting, j), extra])
                            )
                            outcome = (
                                residuals[f][:, j]
                                if family.residual
                                else self.labels(fitting, fitting)[:, j]
                            )
                            prediction = ridge_grid(
                                x[fitting], outcome, x[query], self.config["alpha_grid"]
                            )[:, 0, :]
                            if family.residual:
                                prediction += base_queries[f][:, j, None]
                        errors += ((prediction - query_labels[f][:, j, None]) ** 2).sum(axis=0)
                        fold_specs.append(
                            {
                                "fit_scope": self.rna.key(fitting),
                                "query_ids": self.rna.ids[query].tolist(),
                                "spec": spec,
                            }
                        )
                    alpha = float(best_alphas(errors, len(rows), self.config)[0])
                    spec = None
                    ridge = None
                    if family.role == "SUBTRACTION":
                        correction = self.kinetic(rows).unspliced_mean_[j]
                    elif family.role == "CALIBRATION":
                        correction = residuals[-1][:, j].mean()
                    else:
                        extra, spec = self.extra(family, rows, j, residuals[-1])
                        x = (
                            extra
                            if family.residual
                            else np.column_stack([self.base_features(rows, j), extra])
                        )
                        outcome = residuals[-1][:, j] if family.residual else final_truth[:, j]
                        ridge = RidgeFit(alpha).fit(x, outcome)
                        correction = None
                    state = entry | {
                        "ridge": ridge,
                        "alpha": alpha,
                        "correction": correction,
                        "spec": spec,
                    }
                    filename = f"{family.name}__{family.replicate}__{gene}.pkl"
                    with (model_path / filename).open("wb") as f:
                        pickle.dump(state, f, protocol=5)
                    registry.append(
                        entry
                        | {
                            "status": "completed",
                            "reason": "",
                            "filename": filename,
                            "alpha": alpha,
                        }
                    )
                    selection.append({"gene_id": gene, "folds": fold_specs, "final_spec": spec})
                    cv.extend(
                        [
                            entry | {"alpha": a, "pooled_MSE": float(e / len(rows))}
                            for a, e in zip(self.config["alpha_grid"], errors, strict=True)
                        ]
                    )
                except ValueError as exc:
                    if family.control != "matched_random":
                        raise
                    registry.append(entry | {"status": "unavailable", "reason": str(exc)})
            write_json(selection_path / f"{family.name}__{family.replicate}.json", selection)
        write_json(self.path / "fitting_ledger.json", self.ledger)
        pd.DataFrame(cv).to_parquet(self.path / "CV_results.parquet", index=False)
        return registry, final_base
