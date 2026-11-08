"""Gene-wise agreement with constructed labels; deterministic identities are separate."""

import numpy as np
from scipy.stats import pearsonr, spearmanr


def regression_metrics(observed, predicted):
    y, p = np.asarray(observed, dtype=float), np.asarray(predicted, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) < 2:
        raise ValueError("Metrics require aligned one-dimensional predictions")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Nonfinite metric inputs")
    residual = p - y
    total = float(np.sum((y - y.mean()) ** 2))
    variable_y, variable_p = np.ptp(y) > 0, np.ptp(p) > 0
    return {
        "n_validation": len(y),
        "r2": 1 - float(residual @ residual) / total if total > 0 else None,
        "mse": float(np.mean(residual**2)),
        "mae": float(np.mean(np.abs(residual))),
        "pearson": float(pearsonr(y, p).statistic) if variable_y and variable_p else None,
        "spearman": float(spearmanr(y, p).statistic) if variable_y and variable_p else None,
        "r2_undefined_reason": "" if variable_y else "constant_target",
        "correlation_undefined_reason": ""
        if variable_y and variable_p
        else ("constant_target" if not variable_y else "constant_prediction"),
    }


def summarize_metrics(metrics):
    keys = ["experiment", "task", "model"]
    return (
        metrics.groupby(keys, sort=True)
        .agg(
            n_genes=("gene_id", "size"),
            n_defined_r2=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            mean_mae=("mae", "mean"),
        )
        .reset_index()
    )


def model_comparison(metrics):
    primary = metrics[metrics.experiment.eq("primary")]
    result = metrics.copy()
    for baseline in ["M1", "M2"]:
        reference = primary[primary.model.eq(baseline)][["task", "gene_id", "r2", "mse", "mae"]]
        reference = reference.rename(columns={k: f"{k}_{baseline}" for k in ["r2", "mse", "mae"]})
        result = result.merge(reference, on=["task", "gene_id"], validate="many_to_one")
        result[f"r2_gain_vs_{baseline}"] = result.r2 - result[f"r2_{baseline}"]
        result[f"mse_reduction_vs_{baseline}"] = result[f"mse_{baseline}"] - result.mse
        result[f"relative_mse_reduction_vs_{baseline}"] = np.where(
            result[f"mse_{baseline}"] > 0, 1 - result.mse / result[f"mse_{baseline}"], np.nan
        )
    return result
