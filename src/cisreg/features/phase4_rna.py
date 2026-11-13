"""Protect target RNA before every predictor normalization/feature-selection operation."""

import hashlib
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from cisreg.data.preprocess import RNATransformer, check_features, log_normalize
from cisreg.data.qc import validate_matrix
from cisreg.phase1 import write_json


def context_log(counts, genes, protected):
    validate_matrix(counts, shape=(counts.shape[0], len(genes)), counts=True)
    if (
        not pd.Index(genes).is_unique
        or not pd.Index(protected).is_unique
        or not pd.Index(protected).isin(genes).all()
    ):
        raise ValueError("Protected/context features must be unique and measured")
    keep = ~pd.Index(genes).isin(protected)
    x = counts[:, keep]
    eligible = np.asarray(x.sum(axis=1)).ravel() > 0
    return log_normalize(x, state="count_like"), keep, eligible


def measured_outcomes(counts, genes, targets):
    if (
        not pd.Index(genes).is_unique
        or not pd.Index(targets).is_unique
        or not pd.Index(targets).isin(genes).all()
    ):
        raise ValueError("Outcome features must be unique and measured")
    return (
        log_normalize(counts, state="count_like")[:, pd.Index(genes).get_indexer(targets)]
        .toarray()
        .astype(float)
    )


class RNAContext:
    def __init__(self, n_hvg=2000, n_components=30, seed=42):
        self.n_hvg, self.n_components, self.seed = n_hvg, n_components, seed

    def fit(self, counts, genes, protected, ids):
        x, self.keep_, eligible = context_log(counts, genes, protected)
        if not eligible.all():
            raise ValueError("Zero context libraries must be recorded before fitting")
        self.genes_ = pd.Index(genes)
        self.ids_ = np.asarray(ids, dtype=str)
        self.model_ = RNATransformer(
            n_hvg=self.n_hvg, n_components=self.n_components, seed=self.seed
        ).fit(x, self.genes_[self.keep_], state="log_normalized")
        return self

    def transform(self, counts, genes):
        check_features(self.genes_, genes)
        x = log_normalize(counts[:, self.keep_], state="count_like")
        return self.model_.transform(x, self.genes_[self.keep_], state="log_normalized")


class RidgeFit:
    """Independent output-specific ridge fits, batched without sharing response coefficients."""

    def __init__(self, alpha=1.0, sparse_input=False):
        self.alpha = alpha
        self.sparse_input = sparse_input

    def fit(self, x, y):
        self.scaler_ = StandardScaler(with_mean=not self.sparse_input).fit(x)
        self.model_ = Ridge(
            alpha=self.alpha,
            solver="lsqr" if self.sparse_input else "svd",
            tol=1e-6,
            max_iter=10000,
        ).fit(self.scaler_.transform(x), y)
        return self

    def predict(self, x):
        return self.model_.predict(self.scaler_.transform(x))


def ridge_grid(x, y, query, alphas, *, sparse_input=False):
    """Batch alpha candidates as independent repeated responses; one dense SVD per design."""
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if sparse_input:
        return np.stack(
            [
                RidgeFit(float(a), True)
                .fit(x, y)
                .predict(query)
                .reshape(query.shape[0], y.shape[1])
                for a in alphas
            ],
            axis=-1,
        )
    alpha = np.tile(np.asarray(alphas, dtype=float), y.shape[1])
    model = RidgeFit(alpha).fit(x, np.repeat(y, len(alphas), axis=1))
    return model.predict(query).reshape(len(query), y.shape[1], len(alphas))


def best_alphas(errors, n, config):
    mse = np.asarray(errors) / n
    if mse.ndim == 1:
        mse = mse[None, :]
    result = []
    for row in mse:
        minimum = row.min()
        tied = row <= minimum + config["tie_absolute"] + config["tie_relative"] * minimum
        result.append(float(np.max(np.asarray(config["alpha_grid"])[tied])))
    return np.asarray(result)


class RNAEngine:
    """Cache nuisance fits by exact fitting rows, never by approximate cell population."""

    def __init__(self, counts, genes, targets, ids, labels, y, config, path, main_folds):
        self.genes = pd.Index(genes)
        self.targets = targets
        self.ids = np.asarray(ids, dtype=str)
        self.labels = np.asarray(labels, dtype=str)
        self.y = y
        self.config = config
        self.path = path
        self.main_folds = np.asarray(main_folds)
        self.x, self.keep, self.eligible = context_log(counts, genes, targets)
        if not self.eligible.all():
            raise ValueError("Unrecorded zero-context cells")
        self.contexts = {}
        self.models = {}
        self.oofs = {}
        self.ledger = []

    @staticmethod
    def key(rows):
        return hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()[:20]

    def splits(self, rows, k):
        rows = np.asarray(rows, dtype=int)
        if k == 5 and len(rows) == len(self.ids) and np.array_equal(rows, np.arange(len(self.ids))):
            return [(rows[self.main_folds != f], rows[self.main_folds == f]) for f in range(5)]
        split = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.config["seed"])
        return [(rows[a], rows[b]) for a, b in split.split(np.zeros(len(rows)), self.labels[rows])]

    def context(self, rows):
        rows = np.asarray(rows, dtype=int)
        key = self.key(rows)
        if key not in self.contexts:
            model = RNATransformer(
                n_hvg=self.config["rna"]["n_hvg"],
                n_components=self.config["rna"]["n_components"],
                seed=self.config["seed"],
            ).fit(self.x[rows], self.genes[self.keep], state="log_normalized")
            scores = model.transform(self.x, self.genes[self.keep], state="log_normalized").astype(
                float
            )
            hvg = self.x[:, model.hvg_mask_]
            self.contexts[key] = (model, scores, hvg)
            np.savez_compressed(
                self.path / f"rna_context_{key}.npz",
                fit_ids=self.ids[rows],
                feature_ids=self.genes.to_numpy(dtype=str),
                keep=self.keep,
                hvg_mask=model.hvg_mask_,
                components=model.pca_.components_,
                mean=model.pca_.mean_,
                scores=scores,
            )
            self.ledger.append(
                {"scope": key, "kind": "RNA_context", "fit_ids": self.ids[rows].tolist()}
            )
        return self.contexts[key]

    def fit(self, rows, k=3):
        rows = np.asarray(rows, dtype=int)
        key = (self.key(rows), k)
        if key not in self.models:
            errors = np.zeros((len(self.targets), len(self.config["alpha_grid"])))
            cv = []
            for training, query in self.splits(rows, k):
                _, scores, _ = self.context(training)
                prediction = ridge_grid(
                    scores[training], self.y[training], scores[query], self.config["alpha_grid"]
                )
                errors += ((prediction - self.y[query, :, None]) ** 2).sum(axis=0)
                cv.append({"fit_scope": self.key(training), "query_ids": self.ids[query].tolist()})
            alpha = best_alphas(errors, len(rows), self.config)
            _, scores, _ = self.context(rows)
            fit = RidgeFit(alpha).fit(scores[rows], self.y[rows])
            self.models[key] = (fit, alpha, errors / len(rows))
            np.savez_compressed(
                self.path / f"rna_ridge_{key[0]}_{k}.npz",
                fit_ids=self.ids[rows],
                alpha=alpha,
                cv_mse=errors / len(rows),
                coef=fit.model_.coef_,
                intercept=fit.model_.intercept_,
                mean=fit.scaler_.mean_,
                scale=fit.scaler_.scale_,
            )
            self.ledger.append(
                {
                    "scope": key[0],
                    "kind": "RNA_ridge",
                    "cv_folds": k,
                    "fit_ids": self.ids[rows].tolist(),
                    "cv": cv,
                    "alphas": alpha.tolist(),
                }
            )
        return self.models[key]

    def predict(self, rows, query, k=3):
        fit, _, _ = self.fit(rows, k)
        return fit.predict(self.context(rows)[1][query])

    def oof(self, rows, k=3):
        rows = np.asarray(rows, dtype=int)
        key = (self.key(rows), k)
        if key not in self.oofs:
            result = np.zeros((len(rows), len(self.targets)))
            positions = {int(row): i for i, row in enumerate(rows)}
            for training, query in self.splits(rows, k):
                result[[positions[int(q)] for q in query]] = self.predict(training, query, k=3)
            self.oofs[key] = result
            np.savez_compressed(
                self.path / f"rna_oof_{key[0]}_{k}.npz", ids=self.ids[rows], prediction=result
            )
        return self.oofs[key]

    def save_final(self, rows):
        rows = np.asarray(rows, dtype=int)
        fit, alpha, cv = self.fit(rows, 5)
        model, scores, _ = self.context(rows)
        with (self.path / "rna_final.pkl").open("wb") as f:
            pickle.dump(
                {
                    "transformer": model,
                    "genes": self.genes,
                    "keep": self.keep,
                    "ridge": fit,
                    "ids": self.ids[rows],
                    "alpha": alpha,
                },
                f,
                protocol=5,
            )
        write_json(self.path / "rna_fitting_ledger.json", self.ledger)
        return fit, alpha, cv, scores
