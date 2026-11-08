"""Training-only gene selection and construction-identity diagnostics; no prediction models."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from cisreg.analysis.trajectory import TERMINAL_MARKERS

LITERATURE_GENES = ("Lef1", "Hoxc13", "Wnt3", "Tchh", "Dlx3", "Shh", *TERMINAL_MARKERS[1:])


def gene_candidates(expression, gene_ids, time, config):
    """Rank training-only expression trends; never use ATAC or held-out expression."""
    genes = pd.Index(gene_ids)
    order = np.argsort(time, kind="stable")
    chunks = np.array_split(order, 20)
    means = np.vstack([np.asarray(expression[chunk].mean(axis=0)).ravel() for chunk in chunks])
    detection = np.asarray((expression > 0).sum(axis=0)).ravel()
    mean = np.asarray(expression.mean(axis=0)).ravel()
    variance = np.asarray(expression.power(2).mean(axis=0)).ravel() - mean**2
    amplitude = means.max(axis=0) - means.min(axis=0)
    time_means = np.asarray([np.mean(np.asarray(time)[chunk]) for chunk in chunks])
    association = np.zeros(len(genes))
    for j in np.flatnonzero((amplitude >= config["minimum_amplitude"]) & (variance > 1e-8)):
        association[j] = spearmanr(time_means, means[:, j]).statistic
    excluded = genes.str.match(r"(?i)^(mt-|rpl|rps)")
    frame = pd.DataFrame(
        {
            "gene_id": genes,
            "gene_symbol": genes,
            "mean_expression": mean,
            "detection_count": detection,
            "detection_rate": detection / len(time),
            "expression_variance": variance,
            "binned_trend_amplitude": amplitude,
            "pseudotime_association": association,
            "literature_supported": genes.isin(LITERATURE_GENES),
        }
    )
    frame["eligible"] = (
        (frame.detection_rate >= config["minimum_detection_rate"])
        & (frame.detection_count >= config["minimum_expressing_cells"])
        & (frame.expression_variance > 1e-8)
        & (frame.binned_trend_amplitude >= config["minimum_amplitude"])
        & ~excluded
    )
    frame["absolute_association"] = frame.pseudotime_association.abs()
    eligible = frame[frame.eligible].sort_values(
        ["absolute_association", "gene_id"], ascending=[False, True]
    )
    # Preserve up to four eligible literature genes inside the 50-gene shortlist.
    preferred = eligible[eligible.literature_supported].head(4)
    rest = eligible[~eligible.gene_id.isin(preferred.gene_id)]
    shortlist = pd.concat([preferred, rest]).head(config["maximum_candidates"])
    return frame, shortlist


def support_summary(targets):
    """Report all support counts; outcome distribution summaries exclude the frozen test set."""
    rows = []
    for (partition, gene, horizon), group in targets.groupby(
        ["partition", "gene_id", "horizon"], sort=True
    ):
        valid = group[group.supported]
        row = {
            "partition": partition,
            "gene_id": gene,
            "horizon": horizon,
            "n_queries": len(group),
            "n_valid": len(valid),
            "valid_fraction": len(valid) / len(group),
            "median_reference_count": float(valid.reference_count.median()) if len(valid) else None,
            "median_effective_reference_count": float(valid.effective_reference_count.median())
            if len(valid)
            else None,
            "future_variance": None,
            "delta_variance": None,
        }
        if partition != "test":
            row.update(
                future_variance=float(valid.future_expression.var()) if len(valid) > 1 else None,
                delta_variance=float(valid.delta_expression.var()) if len(valid) > 1 else None,
            )
        rows.append(row)
    return pd.DataFrame(rows)


def circularity_diagnostics(targets, models):
    """Known-reference reconstruction is an identity, not a trained baseline or discovery."""
    non_test = targets[targets.partition.ne("test") & targets.supported]
    output = {
        "interpretation": "Future labels are deterministic from pseudotime, branch and "
        "reference-fold identity; change labels additionally subtract current "
        "expression. Cross-fitting reference observations does not cross-fit "
        "trajectory or gene selection.",
        "conditional_ATAC_information_claim_supported": False,
        "genes": {},
    }
    for gene, table in non_test.groupby("gene_id"):
        main = table[np.isclose(table.horizon, 0.1)]
        bin_rows = []
        for width in [0.01, 0.02, 0.05]:
            for partition, rows in main.groupby("partition"):
                groups = rows.groupby(np.floor(rows.pseudotime / width))
                within = sum(
                    len(g) * float(g.future_expression.var(ddof=0)) for _, g in groups
                ) / len(rows)
                total = float(rows.future_expression.var(ddof=0))
                bin_rows.append(
                    {
                        "width": width,
                        "partition": partition,
                        "within_bin_variance": within,
                        "total_variance": total,
                        "within_total_ratio": within / total if total else None,
                    }
                )
        max_future_error, max_delta_error = 0.0, 0.0
        for (fold, horizon), group in table.groupby(["reference_fold", "horizon"]):
            model = models[int(fold)]
            j = list(model.gene_ids_).index(gene)
            _, predicted, _, _ = model.predict(group.pseudotime, group.branch, delta=horizon)
            max_future_error = max(
                max_future_error, float(np.max(np.abs(predicted[:, j] - group.future_expression)))
            )
            max_delta_error = max(
                max_delta_error,
                float(
                    np.max(
                        np.abs(predicted[:, j] - group.current_expression - group.delta_expression)
                    )
                ),
            )
        correlation = None
        if (
            len(main) > 2
            and main.current_expression.nunique() > 1
            and main.delta_expression.nunique() > 1
        ):
            correlation = float(spearmanr(main.current_expression, main.delta_expression).statistic)
        output["genes"][gene] = {
            "within_bin_variation": bin_rows,
            "current_vs_change_spearman": correlation,
            "construction_identity_future_max_error": max_future_error,
            "construction_identity_change_max_error": max_delta_error,
        }
        reference = models[-1]
        grid = np.linspace(reference.times_[0], reference.times_[-1], 201)
        curves = []
        j = list(reference.gene_ids_).index(gene)
        for model in models.values():
            _, values, _, _ = model.predict(grid, [model.branch_] * len(grid), delta=0)
            curves.append(values[:, j])
        curves = np.asarray(curves)
        shared = np.isfinite(curves).all(axis=0)
        adjacent = shared[:-1] & shared[1:]
        differences = np.diff(curves[0])[adjacent]
        output["genes"][gene].update(
            {
                "mean_reference_fold_curve_sd": float(curves[:, shared].std(axis=0).mean())
                if shared.any()
                else None,
                "mean_absolute_grid_increment": float(np.abs(differences).mean())
                if len(differences)
                else None,
                "grid_step": float(grid[1] - grid[0]),
            }
        )
    return output
