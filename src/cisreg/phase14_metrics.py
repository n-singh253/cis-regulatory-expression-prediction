"""Metrics from saved measured-expression predictions, with matched controls."""

import numpy as np
import pandas as pd

from cisreg.analysis.phase10_outputs import score
from cisreg.phase1 import write_json
from cisreg.phase14_access import OUT, WORK


def score_mouse(f, floor):
    rows = []
    y = f["outcomes"]
    for name, pred in zip(f["models"], f["predictions"], strict=True):
        mse, r2, variance, reason = score(y, pred, floor)
        rows.append(
            pd.DataFrame(
                dict(
                    model=name,
                    gene=f["genes"],
                    r2=r2,
                    mse=mse,
                    variance=variance,
                    n_cells=len(y),
                    undefined_reason=reason,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def contrasts_mouse(table, pairs):
    values = table.set_index(["model", "gene"], verify_integrity=True)
    rows = []
    for a, b in pairs:
        actual, control = values.loc[a], values.loc[b]
        pd.testing.assert_index_equal(actual.index, control.index)
        rows.append(
            pd.DataFrame(
                dict(
                    model=a,
                    control=b,
                    gene=actual.index,
                    r2=actual.r2,
                    control_r2=control.r2,
                    delta_r2=actual.r2 - control.r2,
                    delta_mse=actual.mse - control.mse,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def bootstrap_mouse(f, groups, pairs, cfg):
    rng = np.random.default_rng(cfg["mouse_bootstrap_seed"])
    y = f["outcomes"]
    weights = np.zeros((cfg["mouse_bootstrap_replicates"], len(y)), dtype=float)
    for group in np.unique(groups):
        cells = np.flatnonzero(groups == group)
        weights[:, cells] = rng.multinomial(
            len(cells), np.full(len(cells), 1 / len(cells)), size=len(weights)
        )
    weights /= len(y)
    variance = weights @ (y * y) - (weights @ y) ** 2
    variance[variance <= cfg["mouse_r2_variance_floor"]] = np.nan
    errors = {
        name: (pred - y) ** 2 for name, pred in zip(f["models"], f["predictions"], strict=True)
    }
    rows = []
    for a, b in pairs:
        d = np.nanmean((weights @ (errors[b] - errors[a])) / variance, axis=1)
        low, median, high = np.nanquantile(d, [0.025, 0.50, 0.975])
        rows.append(
            dict(
                model=a,
                control=b,
                lower=low,
                median=median,
                upper=high,
                replicates=len(d),
                scope="conditional on sampled mouse cohort and fits",
            )
        )
    return pd.DataFrame(rows)


def mouse_outputs(root, cfg):
    for task in ("mouse_primary", "mouse_panel"):
        file = root / WORK / "predictions" / f"{task}.npz"
        output = root / OUT / task
        output.mkdir(exist_ok=True)
        with np.load(file, allow_pickle=False) as f:
            table = score_mouse(f, cfg["mouse_r2_variance_floor"])
            if task == "mouse_primary":
                pairs = [(name, "M-RD") for name in ("M-RDA", "M-RDA-P503", "M-RDA-P521")]
                pairs += [("M-RD", "M-R0"), ("M-RDA", "M-R0")]
                pairs += [("M-RDA", f"M-RDA-P{seed}") for seed in cfg["permutation_seeds"]]
            else:
                pairs = [
                    (name, f"RNA/{name.split('/')[-1]}")
                    for name in f["models"]
                    if not name.startswith("RNA/")
                ]
                for mode in ("block", "extended"):
                    controls = [
                        "RNA-depth",
                        *[f"Global-permuted-{s}" for s in cfg["permutation_seeds"]],
                    ]
                    pairs.extend((f"Global/{mode}", f"{name}/{mode}") for name in controls)
            deltas = contrasts_mouse(table, pairs)
            if task == "mouse_primary":
                bootstrap_mouse(f, f["cell_type"], pairs, cfg).to_csv(
                    output / "bootstrap.csv", index=False
                )
        table.to_csv(output / "per_gene.csv", index=False)
        deltas.to_csv(output / "contrasts.csv", index=False)
        table.groupby("model").agg(
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            genes=("gene", "size"),
            finite_genes=("r2", "count"),
            negative_r2=("r2", lambda x: int((x < 0).sum())),
        ).to_csv(output / "models.csv")
        deltas.groupby(["model", "control"]).agg(
            mean_delta=("delta_r2", "mean"),
            median_delta=("delta_r2", "median"),
            mean_delta_mse=("delta_mse", "mean"),
            p05=("delta_r2", lambda x: x.quantile(0.05)),
            p95=("delta_r2", lambda x: x.quantile(0.95)),
            n=("delta_r2", "count"),
            fraction_positive=("delta_r2", lambda x: (x.dropna() > 1e-10).mean()),
            fraction_practical=(
                "delta_r2",
                lambda x: (x.dropna() >= cfg["panel_practical_delta_r2"]).mean(),
            ),
        ).to_csv(output / "effects.csv")
        if task == "mouse_panel":
            from scipy.stats import spearmanr

            coverage = pd.read_csv(root / "results/phase13/panel/gene_coverage.csv")
            merged = deltas.merge(coverage, on="gene", validate="many_to_one")
            merged.to_csv(output / "gene_coverage_effects.csv", index=False)
            rows = []
            for (model, control), group in merged.groupby(["model", "control"]):
                for col in (
                    "detection_hair_shaft",
                    "detection_tac1",
                    "variance",
                    "linked_distal_peaks",
                    "distal_zero_fraction",
                ):
                    complete = group[[col, "delta_r2"]].dropna()
                    if len(complete) > 2:
                        rows.append(
                            dict(
                                model=model,
                                control=control,
                                covariate=col,
                                n=len(complete),
                                rho=spearmanr(*complete.to_numpy().T).statistic,
                            )
                        )
            pd.DataFrame(rows).to_csv(output / "effect_associations.csv", index=False)


def human_outputs(root, cfg):
    output = root / OUT / "human"
    output.mkdir(exist_ok=True)
    names = pd.read_csv(root / WORK / "predictions/human_models.csv")
    metadata = pd.read_csv(root / WORK / "predictions/human_cells.csv", index_col="cell_id")
    with np.load(root / WORK / "predictions/human.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["ids"], metadata.index)
        y = f["outcomes"][:, pd.Index(f["genes"]).get_indexer(names.gene)]
        pred = f["predictions"]
    groups = [("pooled", "all", np.arange(len(y)))]
    for axis, columns in (
        ("donor", ["DonorNumber"]),
        ("cell_type", ["cell_type"]),
        ("donor_cell_type", ["DonorNumber", "cell_type"]),
        ("site", ["Site"]),
        ("batch", ["batch"]),
    ):
        for label, rows in metadata.groupby(columns, observed=True).indices.items():
            if "cell_type" in axis and len(rows) < cfg["human_cell_type_minimum"]:
                continue
            groups.append((axis, "/".join(label) if isinstance(label, tuple) else label, rows))
    detailed = []
    for axis, group, rows in groups:
        mse, r2, var, reason = score(y[rows], pred[rows], cfg["human_r2_variance_floor"])
        detailed.append(
            names.assign(
                axis=axis,
                group=group,
                r2=r2,
                mse=mse,
                variance=var,
                undefined_reason=reason,
                n_cells=len(rows),
            )
        )
    metrics = pd.concat(detailed, ignore_index=True)
    metrics.to_csv(output / "per_gene.csv", index=False)
    match_keys = ["axis", "group", "gene", "seed"]
    models = metrics[metrics.algorithm.eq("mlp")]
    pairs = [(name, "H-M0") for name in ("H-M1", "H-MP503", "H-MP521")]
    pairs += [("H-M1", f"H-MP{seed}") for seed in cfg["permutation_seeds"]]
    paired = []
    for a, b in pairs:
        control = models[models.model.eq(b)].set_index(match_keys)
        actual = models[models.model.eq(a)].set_index(match_keys)
        control = control.loc[actual.index]
        paired.append(
            actual.assign(
                control=b, delta_r2=actual.r2 - control.r2, delta_mse=actual.mse - control.mse
            ).reset_index()
        )
    contrasts = pd.concat(paired, ignore_index=True)
    contrasts.to_csv(output / "paired_deltas.csv", index=False)
    for suffix, values in (("full", metrics), ("without_HBB", metrics[metrics.gene.ne("HBB")])):
        summaries = (
            values.groupby(["algorithm", "model", "axis", "group", "seed"])
            .agg(
                mean_r2=("r2", "mean"),
                mean_mse=("mse", "mean"),
                finite_genes=("r2", "count"),
                n_cells=("n_cells", "first"),
            )
            .reset_index()
        )
        macro = (
            summaries[summaries.axis.eq("donor")]
            .groupby(["algorithm", "model", "seed"])[["mean_r2", "mean_mse"]]
            .mean()
            .reset_index()
            .assign(axis="donor_macro", group="donors9+10")
        )
        pd.concat([summaries, macro], ignore_index=True).to_csv(
            output / f"models_{suffix}.csv", index=False
        )
    for suffix, values in (
        ("full", contrasts),
        ("without_HBB", contrasts[contrasts.gene.ne("HBB")]),
    ):
        deltas = (
            values.groupby(["model", "control", "axis", "group", "seed"])
            .agg(
                delta_r2=("delta_r2", "mean"),
                delta_mse=("delta_mse", "mean"),
                positive_genes=("delta_r2", lambda x: int((x > 1e-10).sum())),
                finite_genes=("delta_r2", "count"),
            )
            .reset_index()
        )
        macro = (
            deltas[deltas.axis.eq("donor")]
            .groupby(["model", "control", "seed"])[["delta_r2", "delta_mse"]]
            .mean()
            .reset_index()
            .assign(axis="donor_macro", group="donors9+10")
        )
        total = pd.concat([deltas, macro], ignore_index=True)
        total.to_csv(output / f"contrasts_{suffix}.csv", index=False)
        total.groupby(["model", "control", "axis", "group"]).agg(
            mean_delta_r2=("delta_r2", "mean"),
            seed_sd=("delta_r2", "std"),
            mean_delta_mse=("delta_mse", "mean"),
            seeds=("seed", "count"),
        ).to_csv(output / f"contrasts_summary_{suffix}.csv")
    write_json(
        output / "roster_summary.json",
        {
            "retained_cells": len(metadata),
            "donors": metadata.DonorNumber.value_counts().to_dict(),
            "sites": metadata.groupby(["DonorNumber", "Site"])
            .size()
            .rename("cells")
            .reset_index()
            .to_dict("records"),
            "batches": metadata.groupby(["DonorNumber", "batch"])
            .size()
            .rename("cells")
            .reset_index()
            .to_dict("records"),
        },
    )
