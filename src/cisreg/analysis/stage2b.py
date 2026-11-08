"""Frozen recovery projection and training-only target development utilities."""

import json

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from cisreg.analysis.lineage import training_graph
from cisreg.analysis.recovery import population_roots
from cisreg.analysis.target_diagnostics import gene_candidates
from cisreg.analysis.targets import KernelReference, construct_targets
from cisreg.analysis.trajectory import (
    binned_association,
    fit_dpt,
    marker_matrix,
    standardized_marker_scores,
)
from cisreg.data.preprocess import check_features, log_normalize
from cisreg.features.preprocessing import TrainingRNAFeatures

BRANCH = "tac1_to_hair_shaft"
POPULATIONS = ("TAC-1", "Hair Shaft-cuticle.cortex")


class FrozenRNAProjection:
    """Apply saved numeric PCA state without fitting on any query rows."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as state:
            self.state = {key: state[key].copy() for key in state.files}

    def transform(self, counts, genes):
        check_features(pd.Index(self.state["feature_ids"]), pd.Index(genes))
        log = log_normalize(counts, state="count_like")
        selected = log[:, self.state["keep"]][:, self.state["hvg_mask"]]
        components = self.state["pca_components"]
        return np.asarray(selected @ components.T) - self.state["pca_mean"] @ components.T


def training_cells(partitions, ids, times):
    """Check lineage/partition before attaching the recovered, unchanged ordering."""
    cells = partitions.loc[ids, ["partition", "cell_type"]].copy()
    if not cells.index.is_unique or not cells.partition.eq("train").all():
        raise ValueError("Expected unique frozen training IDs")
    if not cells.cell_type.isin(POPULATIONS).all():
        raise ValueError("Unexpected population in selected lineage")
    cells["pseudotime"] = times
    cells["branch"] = BRANCH
    cells["eligible"] = np.isfinite(times)
    cells["exclusion_reason"] = np.where(cells.eligible, "", "disconnected_training_cell")
    cells["projection_dispersion"] = np.nan
    cells["projection_distance"] = np.nan
    cells["projection_reliable"] = cells.eligible
    cells["assignment_method"] = "recovered_training_DPT"
    cells.index.name = "cell_id"
    return cells


def projected_cells(partitions, ids, scores, projector):
    cells = partitions.loc[ids, ["partition", "cell_type"]].copy()
    if not cells.cell_type.isin(POPULATIONS).all() or not cells.index.is_unique:
        raise ValueError("Projection query is outside the unique selected lineage")
    projected = projector.transform(scores)
    projected.index = cells.index
    cells = cells.join(projected)
    cells["branch"] = BRANCH
    cells["eligible"] = cells.projection_reliable & np.isfinite(cells.pseudotime)
    cells["exclusion_reason"] = np.where(cells.eligible, "", "unreliable_training_projection")
    cells.index.name = "cell_id"
    return cells


def attach_projection(targets, cells):
    columns = [
        "projection_dispersion",
        "projection_distance",
        "projection_reliable",
        "assignment_method",
    ]
    table = targets.merge(
        cells[columns], left_on="cell_id", right_index=True, validate="many_to_one"
    )
    table["curve_provenance"] = "phase2b/reference_" + table.reference_fold.astype(str) + ".npz"
    table["representation"] = "log1p_full_library_counts_per_10000"
    return table


def select_genes(counts, genes, cells, config):
    """All statistics, support, ranking and curve fits are confined to training rows."""
    if not cells.partition.eq("train").all() or not cells.eligible.all():
        raise ValueError("Gene selection requires eligible training cells only")
    log = log_normalize(counts, state="count_like")
    rules = config["selection"]
    candidates, _ = gene_candidates(log, genes, cells.pseudotime, rules)
    candidates["eligible"] &= (
        candidates.absolute_association >= rules["minimum_absolute_association"]
    )
    eligible = candidates[candidates.eligible].sort_values(
        ["absolute_association", "gene_id"], ascending=[False, True]
    )
    preferred = eligible[eligible.literature_supported].head(rules["maximum_literature_preferred"])
    shortlist = pd.concat([preferred, eligible[~eligible.gene_id.isin(preferred.gene_id)]])
    shortlist = shortlist.head(rules["maximum_candidates"]).copy()
    names = shortlist.gene_id.tolist()
    x = log[:, pd.Index(genes).get_indexer(names)].toarray()
    pilot, _, _, _ = construct_targets(
        cells, x, names, horizons=[config["primary_horizon"]], reference_config=config["reference"]
    )
    statistics = pilot.groupby("gene_id").agg(training_coverage=("supported", "mean"))
    statistics["future_curve_variance"] = (
        pilot[pilot.supported].groupby("gene_id").future_expression.var()
    )
    shortlist = shortlist.join(statistics, on="gene_id")
    shortlist["support_qualified"] = (
        shortlist.training_coverage >= rules["minimum_training_coverage"]
    ) & (shortlist.future_curve_variance >= rules["minimum_future_variance"])
    qualified = shortlist[shortlist.support_qualified]
    preferred = qualified[qualified.literature_supported].head(
        rules["maximum_literature_preferred"]
    )
    selected = (
        pd.concat([preferred, qualified[~qualified.gene_id.isin(preferred.gene_id)]])
        .head(rules["maximum_genes"])
        .copy()
    )
    if len(selected) < rules["minimum_genes"]:
        raise ValueError("Fewer than five genes have prespecified training target support")
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    selected["selection_rationale"] = np.where(
        selected.gene_id.isin(preferred.gene_id),
        "qualifying literature panel; training trend and support",
        "ranked absolute training binned association; training trend and support",
    )
    return selected, shortlist, candidates


def load_reference(path, config):
    with np.load(path, allow_pickle=False) as state:
        model = KernelReference(**config)
        for key in ["times", "expression", "cell_ids", "gene_ids"]:
            setattr(model, key + "_", state[key].copy())
        model.branch_ = str(state["branch"])
    return model


def frozen_targets(cells, expression, model, horizons):
    """Query a frozen full-training reference; never fit from validation/test inputs."""
    x = np.asarray(expression)
    if x.shape != (len(cells), len(model.gene_ids_)) or not np.isfinite(x).all():
        raise ValueError("Invalid frozen query expression")
    tables = []
    for horizon in horizons:
        support, future, expressing, errors = model.predict(
            cells.pseudotime, cells.branch, delta=horizon
        )
        for j, gene in enumerate(model.gene_ids_):
            table = cells[
                ["partition", "cell_type", "pseudotime", "branch", "eligible"]
            ].reset_index()
            table["gene_id"] = gene
            table["gene_symbol"] = gene
            table["reference_fold"] = -1
            table["horizon"] = horizon
            table["current_expression"] = x[:, j]
            for column in support:
                table[column] = support[column].to_numpy()
            table["supported"] &= table.eligible
            table.loc[~table.eligible, "unsupported_reason"] = cells.loc[
                ~cells.eligible, "exclusion_reason"
            ].to_numpy()
            table["future_expression"] = np.where(table.supported, future[:, j], np.nan)
            table["delta_expression"] = table.future_expression - table.current_expression
            table["expressing_reference_count"] = expressing[:, j]
            table["reference_standard_error"] = errors[:, j]
            tables.append(table)
    return attach_projection(pd.concat(tables, ignore_index=True), cells)


def reference_agreement(targets, full_model):
    """Compare actual OOF targets to full references at identical training queries."""
    rows = []
    for (gene, horizon), group in targets[targets.partition.eq("train")].groupby(
        ["gene_id", "horizon"]
    ):
        support, values, _, _ = full_model.predict(group.pseudotime, group.branch, delta=horizon)
        j = list(full_model.gene_ids_).index(gene)
        valid = group.supported.to_numpy() & support.supported.to_numpy()
        difference = group.future_expression.to_numpy()[valid] - values[valid, j]
        rows.append(
            {
                "gene_id": gene,
                "horizon": horizon,
                "n_common_supported": int(valid.sum()),
                "support_disagreements": int(
                    (group.supported.to_numpy() != support.supported.to_numpy()).sum()
                ),
                "mean_absolute_difference": float(np.abs(difference).mean()),
                "root_mean_square_difference": float(np.sqrt(np.mean(difference**2))),
                "max_absolute_difference": float(np.abs(difference).max()),
            }
        )
    return pd.DataFrame(rows)


def exclusion_sensitivity(counts, genes, cells, selected, config, output):
    """Fresh training-only exclusion fit; retain the recovery root-selection principle."""
    if not cells.partition.eq("train").all():
        raise ValueError("Exclusion fit requires training cells only")
    rules = config["exclusion"]
    features = TrainingRNAFeatures(
        n_hvg=rules["n_hvg"],
        n_components=rules["n_components"],
        seed=config["seed"],
        excluded_genes=selected,
    ).fit(counts, genes, cells.index)
    scores = features.transform(counts, genes)
    features.save(output / "exclusion_features.npz")
    roots = population_roots(scores, cells.cell_type, cells.index, "TAC-1", seed=config["seed"])
    graph = training_graph(scores, n_neighbors=rules["neighbors"], seed=config["seed"])
    time, diffusion, mask, scale = fit_dpt(graph, roots[0]["row"], seed=config["seed"])
    endpoint = cells.cell_type.eq(POPULATIONS[1]).to_numpy()
    separation = float(np.nanmedian(time[endpoint]) - np.nanmedian(time[~endpoint]))
    # Direction alignment uses training population semantics, never correlation maximization.
    reversed_orientation = separation < 0
    aligned = 1 - time if reversed_orientation else time.copy()
    finite = np.isfinite(time) & np.isfinite(cells.pseudotime)
    primary = cells.pseudotime.to_numpy()
    markers = marker_matrix(log_normalize(counts, state="count_like"), genes)
    module = standardized_marker_scores(markers).terminal_score.to_numpy()
    marker_trends = [
        {
            "gene": g,
            "primary_rho": binned_association(primary, markers[g]),
            "exclusion_rho": binned_association(aligned, markers[g]),
        }
        for g in markers
    ]
    comparisons = cells[["cell_type", "pseudotime"]].copy()
    comparisons["exclusion_pseudotime_raw"] = time
    comparisons["exclusion_pseudotime_aligned"] = aligned
    comparisons.to_csv(output / "exclusion_assignments.csv")
    np.savez_compressed(
        output / "exclusion_trajectory.npz",
        ids=cells.index.to_numpy(dtype=str),
        scores=scores,
        pseudotime=time,
        diffusion=diffusion,
    )
    tau = float(kendalltau(primary[finite], aligned[finite]).statistic)
    result = {
        "raw_spearman": float(spearmanr(primary[finite], time[finite]).statistic),
        "aligned_spearman": float(spearmanr(primary[finite], aligned[finite]).statistic),
        "kendall_tau_b": tau,
        "pairwise_concordance_from_tau": (tau + 1) / 2,
        "orientation_reversed": reversed_orientation,
        "orientation_rule": "reverse only if training hair-shaft median is below TAC-1 median",
        "primary_separation": float(np.median(primary[endpoint]) - np.median(primary[~endpoint])),
        "exclusion_separation_raw": separation,
        "exclusion_separation_aligned": abs(separation),
        "root_component_fraction": float(mask.mean()),
        "root": roots[0],
        "scale": scale,
        "primary_module_rho": binned_association(primary, module),
        "exclusion_module_rho": binned_association(aligned, module),
        "excluded_genes": list(selected),
        "training_cells": len(cells),
        "population_quantiles": {
            p: {
                "primary": np.quantile(primary[cells.cell_type.eq(p)], [0.1, 0.5, 0.9]).tolist(),
                "exclusion": np.nanquantile(
                    aligned[cells.cell_type.eq(p)], [0.1, 0.5, 0.9]
                ).tolist(),
            }
            for p in POPULATIONS
        },
        "substantial_change_flag": bool(
            abs(spearmanr(primary[finite], aligned[finite]).statistic) < 0.8
        ),
    }
    (output / "exclusion_diagnostics.json").write_text(json.dumps(result, indent=2))
    return result, pd.DataFrame(marker_trends), comparisons
