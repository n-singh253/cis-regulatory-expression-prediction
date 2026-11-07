"""Headless, lightweight Phase 1 scientific figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def save_figure(fig, path):
    """Save a small PNG and release plotting memory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if path.stat().st_size > 5 * 1024**2:
        raise RuntimeError(f"Figure exceeds lightweight artifact limit: {path}")


def embedding_plot(coords, obs, fields, title, path):
    """Show categorical and continuous annotations with visible legends and units."""
    fields = [key for key in fields if key in obs]
    if not fields:
        return
    ncols = min(3, len(fields))
    nrows = (len(fields) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7 * ncols, 5.5 * nrows), squeeze=False)
    for ax, key in zip(axes.flat, fields, strict=False):
        values = obs[key]
        finite_coords = np.isfinite(coords).all(axis=1)
        if pd.api.types.is_numeric_dtype(values):
            points = ax.scatter(
                coords[finite_coords, 0],
                coords[finite_coords, 1],
                c=values.to_numpy(dtype=float)[finite_coords],
                s=1.2,
                cmap="viridis",
                rasterized=True,
            )
            fig.colorbar(points, ax=ax, shrink=0.75)
        else:
            labels = values.astype(object).fillna("Missing").astype(str)
            categories = sorted(labels.unique())
            colors = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
            if key == "candidate_population" and "Other cells" in categories:
                categories.remove("Other cells")
                context = labels.eq("Other cells").to_numpy() & finite_coords
                ax.scatter(
                    coords[context, 0],
                    coords[context, 1],
                    s=1,
                    color="lightgrey",
                    alpha=0.5,
                    label="Other cells",
                )
            for i, label in enumerate(categories):
                mask = labels.eq(label).to_numpy() & finite_coords
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=1.5,
                    color=colors[i % len(colors)],
                    label=label,
                )
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1, 1),
                fontsize=6,
                markerscale=4,
                frameon=False,
                borderaxespad=0,
            )
        ax.set(title=key, xlabel="UMAP 1", ylabel="UMAP 2")
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(fields) :]:
        ax.set_visible(False)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    save_figure(fig, path)


def qc_plot(obs, title, path, group_keys=()):
    """Histograms, depth/detection relationships, and observed group medians."""
    keys = [
        k
        for k in ["phase1_detected_features", "phase1_total_counts", "phase1_pct_counts_mt"]
        if k in obs
    ]
    groups = [key for key in group_keys if key in obs]
    panels = len(keys) + int("phase1_total_counts" in obs) + len(groups)
    if panels == 0:
        return
    fig, axes = plt.subplots((panels + 2) // 3, 3, figsize=(18, 4.5 * ((panels + 2) // 3)))
    axes = np.asarray(axes).ravel()
    j = 0
    for key in keys:
        v = obs[key].to_numpy(dtype=float)
        axes[j].hist(v[np.isfinite(v)], bins=60, color="steelblue")
        axes[j].set(title=key, ylabel="Cells", xlabel=key)
        j += 1
    if "phase1_total_counts" in obs:
        axes[j].hexbin(
            obs.phase1_total_counts,
            obs.phase1_detected_features,
            gridsize=65,
            mincnt=1,
            bins="log",
            cmap="viridis",
        )
        axes[j].set(xlabel="Counts in retained features", ylabel="Detected features")
        j += 1
    metric = "phase1_total_counts" if "phase1_total_counts" in obs else keys[0]
    for group in groups:
        medians = obs.groupby(group, observed=True, dropna=False)[metric].median().sort_values()
        axes[j].barh([str(v) for v in medians.index], medians.values, color="steelblue")
        axes[j].tick_params(axis="y", labelsize=6)
        axes[j].set(title=f"Median {metric} by {group}", xlabel=metric)
        j += 1
    for ax in axes[j:]:
        ax.set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    save_figure(fig, path)


def bar_plot(series, title, path):
    """Plot cell counts by annotation."""
    fig, ax = plt.subplots(figsize=(10, max(4, len(series) * 0.25)))
    series.sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set(title=title, xlabel="Cells", ylabel="")
    fig.tight_layout()
    save_figure(fig, path)


def donor_plot(crosstab, path):
    """Show donor-specific cell-type proportions without equating donors and sites."""
    proportions = crosstab.div(crosstab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(14, 7))
    palette = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors)
    proportions.plot.bar(stacked=True, ax=ax, color=palette[: len(crosstab.columns)], width=0.8)
    ax.set(
        title="Bone marrow cell-type composition by donor", ylabel="Cell fraction", xlabel="Donor"
    )
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, path)


def correlation_plot(table, path):
    """Display depth associations without discarding LSI components."""
    fig, ax = plt.subplots(figsize=(12, 4))
    for key, group in table.groupby("depth_metric"):
        ax.plot(group.component, group.spearman, label=key, linewidth=1)
    ax.axhline(0, color="grey", linewidth=0.5)
    ax.set(
        xlabel="LSI component (all retained)", ylabel="Spearman correlation", title="LSI and depth"
    )
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, path)
