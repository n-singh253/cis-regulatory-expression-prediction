"""RNA-only fitted kinetics, raw query derivatives, and prespecified velocity support."""

import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr

from cisreg.data.preprocess import check_features
from cisreg.data.qc import validate_matrix


def linear_normalize(counts, target_sum=10000):
    """Separate retained-gene library scaling; never log-transform a kinetic input."""
    validate_matrix(counts, counts=True)
    x = sparse.csr_matrix(counts, dtype=np.float64, copy=True)
    totals = np.asarray(x.sum(axis=1)).ravel()
    scale = np.divide(target_sum, totals, out=np.zeros_like(totals), where=totals > 0)
    return x.multiply(scale[:, None]).tocsr(), totals


def slope(spliced, unspliced, percentiles):
    """Exactly the pinned scVelo 0.3.4 deterministic slope, without gene-flag fallback."""
    from scvelo.core import LinearRegression

    with np.errstate(divide="ignore", invalid="ignore"):
        fit = LinearRegression(percentile=list(percentiles), fit_intercept=False).fit(
            spliced, unspliced
        )
    return np.atleast_1d(fit.coef_).astype(float)


def phase_r2(s, u, gamma):
    residual = u - gamma * s
    total = np.sum((u - u.mean(axis=0)) ** 2, axis=0)
    return np.divide(
        total - np.sum(residual**2, axis=0), total, out=np.full_like(total, np.nan), where=total > 0
    )


class RNAOnlyVelocity:
    def __init__(self, percentiles=(5, 95), target_sum=10000):
        self.percentiles = tuple(percentiles)
        self.target_sum = target_sum

    def fit(self, spliced, unspliced, feature_ids, target_genes, fit_ids, *, state="raw_counts"):
        if state != "raw_counts":
            raise ValueError("Velocity fitting requires declared raw splicing counts")
        validate_matrix(spliced, shape=(len(fit_ids), len(feature_ids)), counts=True)
        validate_matrix(unspliced, shape=spliced.shape, counts=True)
        if not pd.Index(feature_ids).is_unique or not pd.Index(fit_ids).is_unique:
            raise ValueError("Unique fitting cell and feature IDs are required")
        if not pd.Index(target_genes).is_unique:
            raise ValueError("Duplicated target genes")
        self.feature_ids_ = pd.Index(feature_ids).copy()
        self.input_state_ = "raw_counts"
        self.output_state_ = "separately_library_normalized_linear_velocity"
        self.normalization_ = {
            "target_sum": self.target_sum,
            "separate_S_U_libraries": True,
            "log_transformed": False,
            "fitted_feature_universe": len(feature_ids),
        }
        self.fit_ids_ = np.asarray(fit_ids, dtype=str)
        self.requested_genes_ = list(target_genes)
        self.genes_ = [g for g in target_genes if g in self.feature_ids_]
        self.indices_ = self.feature_ids_.get_indexer(self.genes_)
        if not self.genes_:
            raise ValueError("No measured frozen target genes")
        s, st = linear_normalize(spliced, self.target_sum)
        u, ut = linear_normalize(unspliced, self.target_sum)
        if (st <= 0).any() or (ut <= 0).any():
            raise ValueError("Record/exclude zero splicing libraries before kinetic fitting")
        s = s[:, self.indices_].toarray()
        u = u[:, self.indices_].toarray()
        self.gamma_ = slope(s, u, self.percentiles)
        self.beta_ = np.ones(len(self.genes_))
        self.phase_r2_ = phase_r2(s, u, self.gamma_)
        self.unspliced_mean_ = u.mean(axis=0)
        return self

    def observations(self, spliced, unspliced, feature_ids, *, state="raw_counts"):
        if state != "raw_counts":
            raise ValueError("Query layers must be declared raw counts")
        check_features(self.feature_ids_, feature_ids)
        validate_matrix(unspliced, shape=spliced.shape, counts=True)
        s, st = linear_normalize(spliced, self.target_sum)
        u, ut = linear_normalize(unspliced, self.target_sum)
        if (st <= 0).any() or (ut <= 0).any():
            raise ValueError("Undefined zero-library query")
        return s[:, self.indices_].toarray(), u[:, self.indices_].toarray()

    def transform(self, spliced, unspliced, feature_ids, *, state="raw_counts"):
        s, u = self.observations(spliced, unspliced, feature_ids, state=state)
        return u - self.gamma_ * s

    def spliced_features(self, spliced, feature_ids):
        """Predictor construction cannot accept any unspliced values or totals."""
        check_features(self.feature_ids_, feature_ids)
        s, total = linear_normalize(spliced, self.target_sum)
        if (total <= 0).any():
            raise ValueError("Undefined spliced predictor library")
        s = s[:, self.indices_].toarray()
        return np.stack([s, np.log1p(s)], axis=-1)


def velocity_qc(model, spliced, unspliced, genes, config, seed=42):
    s, u = model.observations(spliced, unspliced, genes)
    n = len(s)
    rng = np.random.default_rng(seed)
    bootstrap = np.vstack(
        [
            slope(s[rows], u[rows], model.percentiles)
            for rows in [rng.integers(0, n, size=n) for _ in range(config["bootstraps"])]
        ]
    )
    mean = bootstrap.mean(axis=0)
    std = bootstrap.std(axis=0, ddof=1)
    cv = np.divide(std, np.abs(mean), out=np.full_like(std, np.inf), where=np.abs(mean) > 0)
    rows = []
    for gene in model.requested_genes_:
        if gene not in model.genes_:
            rows.append(
                {
                    "gene_id": gene,
                    "status": "unavailable",
                    "qualified": False,
                    "reason": "absent_from_raw_splicing_gene_universe",
                }
            )
            continue
        j = model.genes_.index(gene)
        sd = s[:, j] > 0
        ud = u[:, j] > 0
        velocity = u[:, j] - model.gamma_[j] * s[:, j]
        checks = {
            "spliced_detection_below_5_percent": sd.mean() < config["minimum_detection_fraction"],
            "unspliced_detection_below_5_percent": ud.mean() < config["minimum_detection_fraction"],
            "fewer_than_50_spliced_expressing_cells": sd.sum() < config["minimum_detected"],
            "fewer_than_50_unspliced_expressing_cells": ud.sum() < config["minimum_detected"],
            "fewer_than_20_joint_expressing_cells": np.sum(sd & ud)
            < config["minimum_joint_detection"],
            "invalid_gamma": not np.isfinite(model.gamma_[j]) or model.gamma_[j] <= 0,
            "phase_portrait_r2_below_0.01": not np.isfinite(model.phase_r2_[j])
            or model.phase_r2_[j] < config["minimum_phase_r2"],
            "unstable_bootstrap_gamma": not np.isfinite(cv[j])
            or cv[j] > config["maximum_gamma_bootstrap_cv"],
            "nonfinite_or_constant_velocity": not np.isfinite(velocity).all()
            or np.ptp(velocity) <= 0,
        }
        reasons = [k for k, v in checks.items() if v]
        rows.append(
            {
                "gene_id": gene,
                "status": "supported" if not reasons else "unreliable",
                "qualified": not reasons,
                "reason": ";".join(reasons),
                "n_training": n,
                "n_spliced_detected": int(sd.sum()),
                "n_unspliced_detected": int(ud.sum()),
                "n_joint_detected": int(np.sum(sd & ud)),
                "spliced_detection_fraction": sd.mean(),
                "unspliced_detection_fraction": ud.mean(),
                "gamma": model.gamma_[j],
                "phase_portrait_r2": model.phase_r2_[j],
                "gamma_bootstrap_mean": mean[j],
                "gamma_bootstrap_sd": std[j],
                "gamma_bootstrap_cv": cv[j],
                "gamma_bootstrap_2.5_percent": np.quantile(bootstrap[:, j], 0.025),
                "gamma_bootstrap_97.5_percent": np.quantile(bootstrap[:, j], 0.975),
                "velocity_mean": velocity.mean(),
                "velocity_sd": velocity.std(),
                "positive_velocity_fraction": np.mean(velocity > 0),
                "zero_velocity_fraction": np.mean(velocity == 0),
            }
        )
    return pd.DataFrame(rows), bootstrap


def dynamical_diagnostic(spliced, unspliced, genes, model, config):
    """Training-only unsmoothed scVelo dynamics; no global latent-time/ATAC input."""
    import anndata as ad
    import scvelo as scv
    from scvelo.tools._em_model_utils import get_reads, get_vars

    s, u = model.observations(spliced, unspliced, genes)
    info = ad.AnnData(sparse.csr_matrix(s), var=pd.DataFrame(index=model.genes_))
    info.layers["spliced"] = sparse.csr_matrix(s)
    info.layers["unspliced"] = sparse.csr_matrix(u)
    # use_raw means unsmoothed normalized splicing layers, not AnnData.raw or integer counts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        scv.tl.recover_dynamics(
            info,
            var_names=model.genes_,
            max_iter=config["dynamical_max_iter"],
            use_raw=True,
            fit_connected_states=False,
            n_jobs=1,
            show_progress_bar=False,
        )
    alpha, beta, gamma, scaling, _ = get_vars(info)
    u_scaled, s_scaled = get_reads(info, use_raw=True)
    derivative = np.asarray(u_scaled) * beta - np.asarray(s_scaled) * gamma
    primary = u - model.gamma_ * s
    rows = []
    for j, gene in enumerate(model.genes_):
        finite = np.isfinite(derivative[:, j])
        variable = finite.all() and np.ptp(derivative[:, j]) > 0
        active = finite & (np.abs(primary[:, j]) > 1e-12)
        rows.append(
            {
                "gene_id": gene,
                "status": "completed" if variable else "unreliable",
                "fit_alpha": alpha[j],
                "fit_beta": info.var["fit_beta"].iloc[j],
                "effective_beta": beta[j],
                "fit_gamma": gamma[j],
                "fit_scaling": scaling[j],
                "fit_likelihood": info.var.get(
                    "fit_likelihood", pd.Series(np.nan, index=info.var_names)
                ).iloc[j],
                "spearman_with_primary": spearmanr(primary[:, j], derivative[:, j]).statistic
                if variable
                else None,
                "sign_agreement_nonzero_primary": np.mean(
                    np.sign(primary[active, j]) == np.sign(derivative[active, j])
                )
                if active.any()
                else None,
                "n_finite": int(finite.sum()),
                "query_derivative_rule": "frozen rates: effective_beta * (U / scaling) - gamma * S",
            }
        )
    return pd.DataFrame(rows), derivative, info
