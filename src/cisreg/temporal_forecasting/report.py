"""Derive release tables, donor-weighted forecasts, and paper figures from saved rows."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data import write_json

MATCH = ["analysis", "panel", "fold", "donor", "source_day", "target_day", "gene"]
MODELS = {
    "persistence": "Persistence",
    "mean_change": "Training mean change",
    "rna": "RNA",
    "rna_depth": "RNA + depth",
    "global": "Global ATAC",
    "promoter": "Promoter ATAC",
    "cis": "Promoter + distal",
    "block_global": "Separate penalties",
    "residual_global": "Cross-fitted residual",
}
FAMILY = {
    "persistence": 1,
    "mean_change": 1,
    "mean_rate": 1,
    "rna_target": 2,
    "rna": 2,
    "rna_depth": 3,
    "rna_composition": 3,
    "global": 4,
    "global_composition": 4,
    "promoter": 5,
    "promoter_composition": 5,
    "cis": 6,
    "cis_composition": 6,
    **{f"block_{r}": 7 for r in ("global", "promoter", "cis")},
    **{f"residual_{r}": 8 for r in ("global", "promoter", "cis")},
}
PRIMARY_ATAC = (
    "global",
    "promoter",
    "cis",
    "block_global",
    "block_promoter",
    "block_cis",
    "residual_global",
    "residual_promoter",
    "residual_cis",
)
DONOR_CMAP = ("#0072B2", "#D55E00", "#009E73", "#8C568C")


def r_squared(actual, predicted):
    observed = np.asarray(actual)
    if len(observed) < 2:
        return np.nan
    denominator = np.sum((observed - observed.mean()) ** 2)
    return (
        float(1 - np.sum((observed - np.asarray(predicted)) ** 2) / denominator)
        if denominator > 1e-14
        else np.nan
    )


def prediction_frames(directory, fingerprint):
    paths = sorted(directory.glob("*/done.json"))
    completed = [
        p.parent
        for p in paths
        if (receipt := json.loads(p.read_text()))["fingerprint"] == fingerprint
        and receipt["status"] == "complete"
    ]
    prediction = pd.concat(
        [pd.read_csv(p / "predictions.csv", dtype={"donor": str}) for p in completed],
        ignore_index=True,
    )
    if prediction.duplicated([*MATCH, "model"]).any():
        raise ValueError("Duplicated prediction rows")
    regulatory = []
    for p in completed:
        f = p / "regulatory_features.csv"
        if f.stat().st_size > 1:
            regulatory.append(pd.read_csv(f))
    return prediction, pd.concat(regulatory, ignore_index=True), completed


def paired_errors(prediction):
    data = prediction.copy()
    error = data.predicted_future - data.observed_future
    data["ae"] = error.abs()
    data["se"] = error**2
    references = {
        "persistence": "over_persistence",
        "mean_change": "over_mean_change",
        "rna_depth": "over_rna_depth",
        "rna_composition": "over_rna_composition",
        "promoter": "over_promoter",
    }
    for model, tag in references.items():
        baseline = data.loc[data.model.eq(model), [*MATCH, "ae", "se"]]
        baseline = baseline.rename(columns={"ae": "baseline_ae", "se": "baseline_se"})
        data = data.merge(baseline, how="left", on=MATCH, validate="many_to_one")
        data[f"mae_{tag}"] = data.pop("baseline_ae") - data.ae
        data[f"mse_{tag}"] = data.pop("baseline_se") - data.se
    return data


def grouped_metrics(data, groups):
    metrics = ["ae", "se", *(c for c in data if c.startswith(("mae_", "mse_")))]
    # Equal weight to the genes within a donor/transition, then to transitions and donors.
    grain = list(dict.fromkeys([*groups, "fold", "donor", "source_day", "target_day"]))
    per_transition = data.groupby(grain, observed=True, dropna=False)[metrics].mean().reset_index()
    donor_grain = list(dict.fromkeys([*groups, "fold", "donor"]))
    per_donor = per_transition.groupby(donor_grain, observed=True, dropna=False)[metrics].mean()
    if "fold" not in groups:
        per_donor = per_donor.groupby(
            level=[*groups, "donor"] if "donor" not in groups else groups, dropna=False
        )[metrics].mean()
    result = per_donor.groupby(level=groups, dropna=False)[metrics].mean()
    counts = data.groupby(groups, dropna=False).agg(
        rows=("gene", "size"), donors=("donor", "nunique"), genes=("gene", "nunique")
    )
    result = result.join(counts).reset_index().rename(columns={"ae": "mae", "se": "mse"})
    return result


def add_r2(table, data, groups):
    rows = []
    grain = list(dict.fromkeys([*groups, "gene"]))
    for group, block in data.groupby(grain, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        rows.append(
            dict(zip(grain, group, strict=True))
            | {
                "r2_future": r_squared(block.observed_future, block.predicted_future),
                "r2_change": r_squared(block.observed_change, block.predicted_change),
            }
        )
    r2 = pd.DataFrame(rows)
    summary = (
        r2.groupby(groups)
        .agg(
            r2_future=("r2_future", "mean"),
            r2_change=("r2_change", "mean"),
            r2_future_gene_slices=("r2_future", "count"),
            r2_change_gene_slices=("r2_change", "count"),
        )
        .reset_index()
    )
    return table.merge(summary, on=groups, how="left", validate="one_to_one")


def control_table(data):
    controls = data.loc[~data.control.eq("observed")].copy()
    reference = data.loc[data.control.eq("observed"), [*MATCH, "base_model", "ae", "se"]]
    controls = controls.merge(
        reference.rename(columns={"ae": "obs_ae", "se": "obs_se"}),
        on=[*MATCH, "base_model"],
        validate="many_to_one",
    )
    controls["mae_observed_advantage"] = controls.ae - controls.obs_ae
    controls["mse_observed_advantage"] = controls.se - controls.obs_se
    return controls


def inputs_for(base):
    rep = next((name for name in ("global", "promoter", "cis") if name in base), None)
    labels = {"global": "global ATAC", "promoter": "promoter ATAC", "cis": "promoter/distal ATAC"}
    if rep:
        return f"earlier RNA, technical depth, {labels[rep]}" + (
            ", earlier composition" if "composition" in base else ""
        )
    if base == "persistence":
        return "earlier target RNA"
    if base in {"mean_change", "mean_rate"}:
        return "earlier target RNA and training mean change"
    if base == "rna_composition":
        return "earlier RNA, technical depth, earlier composition"
    if base == "rna_depth":
        return "earlier RNA and technical depth"
    return "earlier RNA"


def dataset_tables(qc, cache, cfg):
    rows, trajectories, contributions, composition = [], [], [], []
    for q in qc["files"]:
        args = q["donor"], q["day"]
        with np.load(cache / f"{args[0]}_{args[1]}.npz", allow_pickle=False) as bundle:
            ids, groups = pd.Index(bundle["rna_ids"]), list(bundle["groups"])
            counts, detection, n = bundle["rna"], bundle["rna_detected"], bundle["group_n"]
            peaks = bundle["atac"]
            states = [g for g in groups if g.startswith("state:")]
            totals = counts.sum(axis=1)
            expressed = []
            for gene in cfg["panel"]:
                idx = ids.get_loc(gene)
                measured = detection[0, idx] / n[0]
                if measured >= cfg["min_training_detection"]:
                    expressed.append(gene)
                trajectories.append(
                    {
                        "donor": args[0],
                        "day": args[1],
                        "gene": gene,
                        "rna_log_cpm": np.log1p(1e6 * counts[0, idx] / totals[0]),
                        "target_detection_fraction": measured,
                        "target_raw_counts": counts[0, idx],
                        "atac_in_peak_raw_count_total": peaks[0].sum(),
                    }
                )
                for state in states:
                    j = groups.index(state)
                    if n[j]:
                        contributions.append(
                            {
                                "donor": args[0],
                                "day": args[1],
                                "gene": gene,
                                "state": state[6:],
                                "rna_library_share": totals[j] / totals[0],
                                "state_gene_cpm": 1e6 * counts[j, idx] / max(totals[j], 1),
                            }
                        )
            for name in states:
                j = groups.index(name)
                composition.append(
                    {
                        "donor": args[0],
                        "day": args[1],
                        "state": name[6:],
                        "cells": n[j],
                        "cell_fraction": n[j] / n[0],
                    }
                )
            rows.append(
                {
                    "donor": args[0],
                    "day": args[1],
                    "native_library": q["source_native"]["library"],
                    "gsm": q["source_native"]["gsm"],
                    "paired_cells": q["paired_cells"],
                    "native_paired_cells": q["native_rna_cells"],
                    "rna_depth_p10": q["rna_depth_quantiles"][0],
                    "rna_depth_median": q["rna_depth_quantiles"][1],
                    "rna_depth_p90": q["rna_depth_quantiles"][2],
                    "atac_fragments_p10": q["fragment_depth_quantiles"][0],
                    "atac_fragments_median": q["fragment_depth_quantiles"][1],
                    "atac_fragments_p90": q["fragment_depth_quantiles"][2],
                    "rna_sparsity": q["rna_sparsity"],
                    "atac_sparsity": q["atac_sparsity"],
                    "flagged_rna_doublets": q["flagged_rna_doublets"],
                    "detectable_targets": ";".join(expressed),
                    "detectable_target_count": len(expressed),
                    "populations_100_cells": ";".join(
                        g[6:] for g in states if q["groups"][g] >= 100
                    ),
                }
            )
    for q in qc["unqualified"]:
        rows.append(
            {
                "donor": q["donor"],
                "day": q["day"],
                "native_library": q["library"],
                "gsm": q["gsm"],
                "native_paired_cells": q["native_paired_cells"],
                "exclusion": q["reason"],
            }
        )
    return (
        pd.DataFrame(rows).sort_values(["donor", "day"]),
        pd.DataFrame(trajectories),
        pd.DataFrame(composition),
        pd.DataFrame(contributions),
    )


def composition_decomposition(state_rna, cfg):
    # Exact midpoint decomposition in linear CPM, using RNA-library contributions as weights.
    output = []
    for (donor, gene), block in state_rna.groupby(["donor", "gene"]):
        for d, t in cfg["primary"] + cfg["secondary"]:
            source = block.loc[block.day.eq(d)].set_index("state")
            future = block.loc[block.day.eq(t)].set_index("state")
            if source.empty or future.empty:
                continue
            early, late = source.align(future, join="outer", axis=0)
            w0, w1 = [b.rna_library_share.fillna(0) for b in (early, late)]
            x0 = early.state_gene_cpm.fillna(late.state_gene_cpm)
            x1 = late.state_gene_cpm.fillna(early.state_gene_cpm)
            shift = float(((w1 - w0) * (x1 + x0) / 2).sum())
            within = float(((w1 + w0) * (x1 - x0) / 2).sum())
            total = float((w1 * x1 - w0 * x0).sum())
            if not np.isclose(shift + within, total):
                raise ValueError("Composition terms did not sum to measured change")
            output.append(
                {
                    "donor": donor,
                    "gene": gene,
                    "source_day": d,
                    "target_day": t,
                    "total_cpm_change": total,
                    "library_composition_cpm_change": shift,
                    "within_state_cpm_change": within,
                    "absent_states_at_either_time": int((w1.eq(0) | w0.eq(0)).sum()),
                }
            )
    return pd.DataFrame(output)


def saved_figure(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=210, bbox_inches="tight")
    plt.close(fig)


def figures(
    output, cfg, trajectories, family, donor, quadrant, genes, links, composition, by_state
):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#263746",
            "text.color": "#263746",
            "axes.edgecolor": "#9AA4AD",
            "pdf.fonttype": 42,
        }
    )
    output.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    boxes = (
        (0.16, "Earlier population\npaired RNA and ATAC"),
        (0.50, "Donor-held-out\nforecast"),
        (0.84, "Independently sampled later\npopulation, measured RNA"),
    )
    for x, label in boxes:
        ax.text(
            x,
            0.64,
            label,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.65", fc="#EAF3F8", ec="#4A798F"),
        )
    for x, y in ((0.29, 0.40), (0.60, 0.70)):
        ax.annotate("", (y, 0.64), (x, 0.64), arrowprops={"arrowstyle": "->", "lw": 1.4})
    ax.text(
        0.5, 0.27, "Culture-day transitions   2 → 3     3 → 7     7 → 10", ha="center", fontsize=12
    )
    ax.text(
        0.5,
        0.12,
        "Three training donors per fold · four outer held-out donors",
        ha="center",
        fontsize=10,
    )
    saved_figure(fig, output, "01_temporal_design")

    fig, axs = plt.subplots(2, 5, figsize=(11.2, 4.8), sharex=True, layout="constrained")
    for ax, gene in zip(axs.flat, cfg["panel"], strict=True):
        group = trajectories[trajectories.gene.eq(gene)]
        for color, (donor_id, block) in zip(DONOR_CMAP, group.groupby("donor"), strict=True):
            block = block.sort_values("day")
            main = block[~block.day.eq(4)]
            ax.plot(main.day, main.rna_log_cpm, marker="o", ms=3, lw=1, color=color, label=donor_id)
            day4 = block[block.day.eq(4)]
            ax.scatter(
                day4.day, day4.rna_log_cpm, marker="s", s=18, facecolors="none", edgecolors=color
            )
        ax.set_title(gene, loc="left", weight="bold")
        ax.set_xticks([2, 3, 7, 10])
    handles, labels = axs.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=4, frameon=False)
    fig.supxlabel("Experimental culture day")
    fig.supylabel("Measured pseudobulk RNA, log(1 + CPM)")
    saved_figure(fig, output, "02_observed_trajectories")

    primary_family = family.query("analysis == 'primary' and panel == 'original'")
    primary_donor = donor.query("analysis == 'primary' and panel == 'original'")
    fig, ax = plt.subplots(figsize=(8.1, 4.7), layout="constrained")
    for i, (key, _) in enumerate(MODELS.items()):
        ax.axhline(i, color="#E1E9ED", lw=0.55)
        block = primary_donor.loc[primary_donor.model.eq(key)].sort_values("donor")
        ax.scatter(block.mae, np.full(len(block), i), c=DONOR_CMAP, s=27, zorder=2)
        mean = primary_family.loc[primary_family.model.eq(key), "mae"].iloc[0]
        ax.scatter(mean, i, c="#182D39", s=30, marker="D", zorder=3)
    ax.set_yticks(range(len(MODELS)), MODELS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Held-out donor MAE in log(1 + CPM)")
    from matplotlib.lines import Line2D

    legend = [
        Line2D([], [], color=color, marker="o", lw=0, label=str(d))
        for color, d in zip(DONOR_CMAP, sorted(primary_donor.donor.unique()), strict=True)
    ]
    legend.append(Line2D([], [], color="#182D39", marker="D", lw=0, label="Donor-equal mean"))
    ax.legend(handles=legend, frameon=False, fontsize=8, loc="best")
    saved_figure(fig, output, "03_forecast_families")

    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.8), layout="constrained")
    base = primary_donor.loc[primary_donor.model.isin(PRIMARY_ATAC)]
    for i, key in enumerate(PRIMARY_ATAC):
        block = base[base.model.eq(key)].sort_values("donor")
        axs[0].scatter(block.mae_over_rna_depth, np.full(len(block), i), c=DONOR_CMAP, s=20)
    short = [
        "Global",
        "Promoter",
        "Cis",
        "Block global",
        "Block promoter",
        "Block cis",
        "Residual global",
        "Residual promoter",
        "Residual cis",
    ]
    axs[0].set_yticks(range(len(short)), short)
    axs[0].invert_yaxis()
    axs[0].set_xlabel("RNA + depth MAE minus observed ATAC MAE")
    axs[0].set_title("Held-out donors", loc="left", weight="bold")
    axs[0].legend(handles=legend[:-1], frameon=False, fontsize=7, loc="lower right")
    colors = {
        "random": "#56B4E9",
        "permutation": "#0072B2",
        "substitution": "#009E73",
        "shift": "#D55E00",
        "rna_capacity": "#8C568C",
    }
    view = quadrant.query(
        "analysis == 'primary' and panel == 'original' and base_model == 'global'"
    )
    for i, ((_d, _t), group) in enumerate(view.groupby(["source_day", "target_day"])):
        for offset, (tag, control) in enumerate(group.groupby("control")):
            axs[1].scatter(
                control.mae_observed_advantage,
                np.full(len(control), i + (offset - 2) * 0.13),
                color=colors[tag],
                s=22,
                label=tag.replace("_", " ") if i == 0 else "",
            )
    axs[1].set_yticks(range(len(cfg["primary"])), [f"{d} → {t}" for d, t in cfg["primary"]])
    axs[1].invert_yaxis()
    axs[1].set_xlabel("Control MAE minus observed global ATAC MAE")
    axs[1].set_title("Matched controls by transition", loc="left", weight="bold")
    axs[1].legend(frameon=False, fontsize=7, loc="best")
    for ax in axs:
        ax.axvline(0, color="#526471", lw=0.8)
    saved_figure(fig, output, "04_incremental_atac")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    for ix, panel in enumerate(("original", "expanded")):
        sub = genes.query("analysis == 'primary' and model == 'global' and panel == @panel")
        if ix == 0:
            sub = sub.set_index("gene").reindex(cfg["panel"])
            axs[ix].barh(
                sub.index,
                sub.mae_over_rna_depth,
                color=np.where(sub.mae_over_rna_depth > 0, "#0072B2", "#D55E00"),
            )
            axs[ix].invert_yaxis()
            axs[ix].axvline(0, lw=0.8, c="#526471")
        else:
            axs[ix].hist(sub.mae_over_rna_depth, bins=22, color="#7396A9", edgecolor="white")
            axs[ix].axvline(0, lw=0.8, c="#526471")
            axs[ix].set_ylabel("Genes represented in eligible folds")
        axs[ix].set_title(f"{panel.capitalize()} panel", loc="left", weight="bold")
        axs[ix].set_xlabel("RNA + depth MAE minus global ATAC MAE")
    saved_figure(fig, output, "05_gene_effects")

    local = links.query("analysis == 'primary' and panel == 'original'").drop_duplicates(
        ["gene", "region", "kind"]
    )
    if not local.empty:
        fig, ax = plt.subplots(figsize=(9, 4.9), layout="constrained")
        for i, name in enumerate(cfg["panel"]):
            block = local[local.gene.eq(name)]
            for kind, color in (("promoter", "#0072B2"), ("putative_distal", "#D55E00")):
                subset = block[block.kind.eq(kind)]
                bounds = subset.region.str.extract(r":(\d+)-(\d+)$").astype(float)
                for a, b, t in zip(bounds[0], bounds[1], subset.tss0, strict=True):
                    ax.hlines(
                        i + (0.11 if kind == "promoter" else -0.11),
                        (a - t) / 1000,
                        (b - t) / 1000,
                        linewidth=3,
                        colors=color,
                    )
        ax.axvspan(-2, 2, alpha=0.15, color="#0072B2")
        ax.axvline(0, color="#526471", lw=0.8)
        ax.set_yticks(range(len(cfg["panel"])), cfg["panel"])
        ax.invert_yaxis()
        ax.set_xlabel("Peak position relative to TSS (genomic kb)")
        ax.legend(
            handles=[
                Line2D([], [], color="#0072B2", lw=3, label="Promoter"),
                Line2D([], [], color="#D55E00", lw=3, label="Putative distal"),
            ],
            loc="best",
            frameon=False,
        )
        saved_figure(fig, output, "06_local_regulatory_features")

    if not by_state.empty:
        fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.6), layout="constrained")
        comp = composition.query("state in ['EryP', 'HSC']")
        for color, (_donor_id, block) in zip(DONOR_CMAP, comp.groupby("donor"), strict=True):
            for state, sub in block.groupby("state"):
                sub = sub.sort_values("day")
                axs[0].plot(
                    sub.day,
                    sub.cell_fraction,
                    marker="o",
                    ms=3,
                    c=color,
                    ls={"EryP": "-", "HSC": "--"}[state],
                )
        axs[0].set(xlabel="Culture day", ylabel="Fraction of earlier paired cells")
        axs[0].legend(
            handles=[
                Line2D([], [], color="#526471", ls="-", label="EryP"),
                Line2D([], [], color="#526471", ls="--", label="HSC"),
            ],
            frameon=False,
        )
        axs[0].set_title("Observed cell composition", loc="left", weight="bold")
        states = {"primary": "Whole population", "state_EryP": "EryP", "state_HSC": "HSC"}
        for i, _tag in enumerate(states):
            sub = by_state.query("analysis == @_tag and panel == 'original' and model == 'global'")
            for color, (_, row) in zip(
                DONOR_CMAP, sub.sort_values("donor").iterrows(), strict=True
            ):
                axs[1].scatter(row.mae_over_rna_depth, i, c=color, s=25)
        axs[1].axvline(0, color="#526471", lw=0.8)
        axs[1].set_yticks(range(3), states.values())
        axs[1].set_xlabel("RNA + depth MAE minus global ATAC MAE")
        axs[1].set_title("Forecast sensitivity by population", loc="left", weight="bold")
        saved_figure(fig, output, "07_composition")


def regulatory_signal(links, cache):
    result = []
    for folder, block in links.query("analysis == 'primary' and panel == 'original'").groupby(
        "fold"
    ):
        donor = folder.split("_test-")[-1]
        for day in (2, 3, 7):
            with np.load(cache / f"{donor}_{day}.npz", allow_pickle=False) as bundle:
                ids = pd.Index(bundle["atac_ids"])
                counts = bundle["atac"][0]
                total = counts.sum()
                for (gene, kind), g in block.groupby(["gene", "kind"]):
                    ix = ids.get_indexer(g.region)
                    if (ix < 0).any():
                        raise ValueError(
                            "A linked peak is absent in the held donor's native matrix"
                        )
                    result.append(
                        {
                            "fold": folder,
                            "donor": donor,
                            "source_day": day,
                            "gene": gene,
                            "feature_kind": kind,
                            "peaks": len(ix),
                            "total_in_peak_counts": total,
                            "mean_peak_log_cpm": np.log1p(1e6 * counts[ix] / total).mean(),
                            "raw_local_counts": counts[ix].sum(),
                        }
                    )
    return pd.DataFrame(result)


def add_control_summary(family, controls):
    keys = ["analysis", "panel", "base_model"]
    control_min = (
        controls.groupby(keys)
        .mae_observed_advantage.min()
        .rename("mae_observed_advantage_vs_strongest_matched_control")
    )
    row_count = controls.groupby(keys).model.nunique().rename("matched_control_runs")
    return family.merge(control_min.to_frame().join(row_count).reset_index(), on=keys, how="left")


def interpretation(family, donor, by_time, summary, data, cfg):
    output = []
    numerical_tolerance = 1e-12
    for panel in ("original", "expanded"):
        block = family.query("analysis == 'primary' and panel == @panel")
        practical = (
            data.loc[
                data.analysis.eq("primary") & data.panel.eq(panel),
                ["fold", "training_practical_mae"],
            ]
            .drop_duplicates()
            .training_practical_mae.mean()
        )
        for model in (
            *PRIMARY_ATAC,
            "global_composition",
            "promoter_composition",
            "cis_composition",
        ):
            row = block[block.model.eq(model)].iloc[0]
            reference = "rna_composition" if model.endswith("_composition") else "rna_depth"
            contrast = f"mae_over_{reference}"
            advantage = row[contrast]
            controls = summary.query(
                "analysis == 'primary' and panel == @panel and base_model == @model"
            )
            donors = donor.query("analysis == 'primary' and panel == @panel and model == @model")
            time = by_time.query("analysis == 'primary' and panel == @panel and model == @model")
            n_donor = int((donors[contrast] > numerical_tolerance).sum())
            n_time = int((time[contrast] > numerical_tolerance).sum())
            level1 = bool(advantage > numerical_tolerance)
            level2 = bool(
                level1
                and len(controls)
                and (controls.mae_observed_advantage > numerical_tolerance).all()
                and row.mae_over_rna_composition > numerical_tolerance
            )
            level3 = bool(
                level2
                and n_donor >= cfg["interpretation"]["consistent_minimum_primary_donors"]
                and n_time >= cfg["interpretation"]["consistent_minimum_primary_transitions"]
            )
            output.append(
                {
                    "panel": panel,
                    "model": model,
                    "level1_lower_mae": level1,
                    "level2_all_controls": level2,
                    "level3_consistent_and_controlled": level3,
                    "positive_donors": n_donor,
                    "positive_transitions": n_time,
                    "reference": reference,
                    "mae_gain_over_matched_reference": advantage,
                    "minimum_mae_gain_over_matched_controls": controls.mae_observed_advantage.min(),
                    "practical_mae_threshold": practical,
                    "meets_practical_threshold": bool(advantage >= practical),
                }
            )
    return pd.DataFrame(output)


def report(root, cfg):
    output = root / "results/temporal_forecasting"
    cache = root / "data/interim/temporal_forecasting/pseudobulk"
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    execution = json.loads((output / "execution_design.json").read_text())
    qc = json.loads((output / "download_qc.json").read_text())
    raw, links, completed = prediction_frames(output / "folds", execution["fingerprint"])
    data = paired_errors(raw)
    raw.to_csv(
        output / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    observed = data[data.control.eq("observed")]
    cdata = control_table(data)
    keys = ["analysis", "panel", "model", "base_model"]
    main_keys = [*keys, "target_form"]
    family = grouped_metrics(observed, main_keys)
    # Two-donor aggregate errors average related assignments, so no pooled R² across repeated rows.
    other = observed[~observed.analysis.eq("two_donor")]
    family = family.merge(
        add_r2(grouped_metrics(other, main_keys), other, main_keys)[
            [*main_keys, "r2_future", "r2_change", "r2_future_gene_slices", "r2_change_gene_slices"]
        ],
        on=main_keys,
        how="left",
        validate="one_to_one",
    )
    family["family"] = family.base_model.map(FAMILY)
    family["input_modalities"] = family.base_model.map(inputs_for)
    family["evaluation"] = np.where(
        family.analysis.eq("two_donor"), "all six 2/2", "donor held out"
    )
    transitions = observed.groupby("analysis").apply(
        lambda d: ";".join(
            f"{a}→{b}" for a, b in sorted(set(zip(d.source_day, d.target_day, strict=True)))
        ),
        include_groups=False,
    )
    family["transitions"] = family.analysis.map(transitions)
    controls = grouped_metrics(cdata, [*keys, "control", "seed"])
    family = add_control_summary(family, controls)
    donor = grouped_metrics(observed, [*keys, "donor"])
    by_time = grouped_metrics(observed, [*keys, "source_day", "target_day"])
    change_form = observed[observed.analysis.isin(["primary", "day4"])]
    donor_r2 = add_r2(grouped_metrics(change_form, [*keys, "donor"]), change_form, [*keys, "donor"])
    donor = donor.merge(
        donor_r2[[*keys, "donor", "r2_future", "r2_change"]],
        on=[*keys, "donor"],
        how="left",
        validate="one_to_one",
    )
    time_grain = [*keys, "source_day", "target_day"]
    time_r2 = add_r2(grouped_metrics(change_form, time_grain), change_form, time_grain)
    by_time = by_time.merge(
        time_r2[[*time_grain, "r2_future", "r2_change"]],
        on=time_grain,
        how="left",
        validate="one_to_one",
    )
    control_time = grouped_metrics(cdata, [*keys, "control", "seed", "source_day", "target_day"])
    control_donor = grouped_metrics(cdata, [*keys, "control", "seed", "donor"])
    control_donor_time = grouped_metrics(
        cdata, [*keys, "control", "seed", "donor", "source_day", "target_day"]
    )
    genes = add_r2(grouped_metrics(change_form, [*keys, "gene"]), change_form, [*keys, "gene"])
    control_gene = grouped_metrics(
        cdata[cdata.analysis.eq("primary")], [*keys, "control", "seed", "gene"]
    )
    primary_donors = observed[observed.analysis.eq("primary")]
    gene_donor = grouped_metrics(primary_donors, [*keys, "gene", "donor"])
    split = observed[observed.analysis.eq("two_donor")]
    splits = add_r2(grouped_metrics(split, [*keys, "fold"]), split, [*keys, "fold"])
    qtable, trajectories, composition, state_rna = dataset_tables(qc, cache, cfg)
    by_state = donor[donor.analysis.isin(["primary", "state_EryP", "state_HSC"])]
    practical = interpretation(family, donor, by_time, controls, data, cfg)
    frame_set = {
        "A_dataset_characteristics": qtable,
        "B_forecasting_comparison": family,
        "C_donor_results": donor,
        "D_transition_results": by_time,
        "E_gene_results": genes,
        "E_gene_donor_results": gene_donor,
        "E_gene_controls": control_gene,
        "F_regulatory_features": links,
        "F_observed_regulatory_accessibility": regulatory_signal(links, cache),
        "controls": controls,
        "controls_by_transition": control_time,
        "controls_by_donor": control_donor,
        "controls_by_donor_and_transition": control_donor_time,
        "two_donor_sensitivity": splits,
        "observed_trajectories": trajectories,
        "cell_composition": composition,
        "composition_decomposition": composition_decomposition(state_rna, cfg),
        "practical_effects": practical,
    }
    for name, frame in frame_set.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    figures(
        output / "figures",
        cfg,
        trajectories,
        family,
        donor,
        control_time,
        genes,
        links,
        composition,
        by_state,
    )
    write_json(
        output / "report_index.json",
        {
            "fingerprint": execution["fingerprint"],
            "completed_folds": len(completed),
            "prediction_rows": len(raw),
            "uncompressed_fold_predictions_saved": True,
            "tables": sorted(p.name for p in tables.glob("*.csv")),
            "figures": sorted(p.name for p in (output / "figures").glob("*.pdf")),
        },
    )
