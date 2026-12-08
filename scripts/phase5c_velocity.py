"""Training-only RNA velocity recovery on the original or expanded SHARE-seq lineage."""

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scvelo as scv
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, roc_auc_score

from cisreg.data.phase11_bam import SUFFIX, file_digest
from cisreg.phase1 import write_json

BASE = Path("data/interim/phase11")
WORK = Path("data/interim/phase5c")
OUT = Path("results/phase5c")
SHAFT = "Hair Shaft-cuticle.cortex"


def load_training(expanded, roster):
    files = [(BASE / "recount_train.h5ad", BASE / "recount_complete.json", [SHAFT, "TAC-1"])]
    if expanded:
        files.append(
            (WORK / "additional.h5ad", WORK / "additional_counts.json", ["TAC-2", "IRS", "Medulla"])
        )
    cohorts = []
    for source, manifest, states in files:
        if file_digest(source) != json.loads(manifest.read_text())["sha256"]:
            raise ValueError("Count archive checksum mismatch")
        with_source = ad.read_h5ad(source, backed="r")
        ids = pd.Index([v.split(":")[-1].removesuffix("x") + SUFFIX for v in with_source.obs_names])
        expected = roster.index[roster.partition.eq("train") & roster.cell_type.isin(states)]
        if not ids.is_unique or set(ids) != set(expected):
            raise PermissionError("Count source does not exactly cover the authorized cells")
        with_source.file.close()
        frame = ad.read_h5ad(source)
        frame.obs_names = ids
        frame.obs["state"] = roster.loc[ids, "cell_type"].values
        if cohorts and not frame.var.equals(cohorts[0].var):
            raise ValueError("Gene annotation differs between cohorts")
        cohorts.append(frame)
    return ad.concat(cohorts, merge="same") if expanded else cohorts[0]


def normalized(matrix):
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Empty RNA library")
    return matrix.astype(np.float32).multiply((10000 / totals)[:, None]).tocsr()


def fit(data, candidates, all_names, config, compare):
    s, u = (normalized(data.layers[k]) for k in ("spliced", "unspliced"))
    context = ~data.var.Gene.isin(all_names).to_numpy() & (s.getnnz(axis=0) >= 5)
    graph = ad.AnnData(X=s[:, context].copy(), obs=data.obs.copy())
    sc.pp.log1p(graph)
    sc.pp.highly_variable_genes(graph, n_top_genes=config["hvg"], subset=True)
    sc.pp.pca(graph, n_comps=config["pcs"], random_state=config["seed"])
    sc.pp.neighbors(graph, n_neighbors=config["neighbors"], random_state=config["seed"])
    cols = [np.flatnonzero(data.var.Gene.eq(g))[0] for g in candidates]
    model = ad.AnnData(s[:, cols].copy(), obs=data.obs.copy(), var=pd.DataFrame(index=candidates))
    model.obsp = graph.obsp.copy()
    model.obsm["X_pca"] = graph.obsm["X_pca"]
    model.uns["neighbors"] = graph.uns["neighbors"].copy()
    model.layers["spliced"], model.layers["unspliced"] = s[:, cols], u[:, cols]
    scv.pp.moments(model, n_neighbors=None, n_pcs=None)
    if compare:
        for mode in ("deterministic", "stochastic"):
            scv.tl.velocity(model, mode=mode, vkey=mode, use_highly_variable=False)
    scv.tl.recover_dynamics(
        model, var_names=candidates, max_iter=20, n_jobs=1, use_raw=False, show_progress_bar=False
    )
    scv.tl.velocity(model, mode="dynamical", vkey="dynamic")
    return model


def quality(model, compare):
    from scvelo.core import SplicingDynamics

    rows = []
    for j, (gene, params) in enumerate(model.var.iterrows()):
        s, u = (model.layers[k][:, j] for k in ("Ms", "Mu"))
        scale = params.fit_scaling
        beta = params.fit_beta * scale
        t = model.layers["fit_t"][:, j]
        switch = params.fit_t_
        rates = [params.fit_alpha, beta, params.fit_gamma, scale]
        row = {
            "gene": gene,
            "likelihood": params.fit_likelihood,
            "valid_rates": bool(np.all(np.isfinite(rates)) and min(rates) > 0),
        }
        if row["valid_rates"] and np.isfinite(t).all():
            on = SplicingDynamics(*rates[:3])
            off = SplicingDynamics(0, beta, params.fit_gamma, initial_state=on.get_solution(switch))
            up, sp = on.get_solution(np.minimum(t, switch), stacked=False)
            post = t > switch
            if post.any():
                up[post], sp[post] = off.get_solution(t[post] - switch, stacked=False)
            velocity = model.layers["dynamic"][:, j]
            endpoints = model.obs.state.isin(["TAC-1", SHAFT])
            row.update(
                alpha_beta=rates[0] / beta,
                gamma_beta=params.fit_gamma / beta,
                curve_s_r2=r2_score(s, sp),
                curve_u_r2=r2_score(u, up * scale),
                direction_auc=roc_auc_score(model.obs.state[endpoints].eq(SHAFT), t[endpoints]),
                velocity_iqr=(
                    np.subtract(*np.percentile(velocity, [75, 25]))
                    if np.isfinite(velocity).all()
                    else np.nan
                ),
            )
        if compare:
            for mode in ("stochastic", "deterministic"):
                v = model.layers[mode][:, j]
                row[f"{mode}_velocity_sd"] = np.std(v)
                row[f"{mode}_moment_residual_r2"] = 1 - np.mean(v**2) / np.var(u)
        rows.append(row)
    return pd.DataFrame(rows).set_index("gene")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=["fixed", "expanded"])
    parser.add_argument("--output-root", type=Path, default=OUT)
    args = parser.parse_args()
    cohort = args.cohort
    out = args.output_root / cohort
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path("configs/phase5c.yaml").read_text())
    np.random.seed(config["seed"])
    roster = pd.read_csv("data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id")
    data = load_training(cohort == "expanded", roster)
    original = pd.read_csv("results/phase11/tables/primary_velocity_QC.csv").gene_id.tolist()
    names = original + config["candidate_markers"]
    coverage = []
    for g in names:
        positions = np.flatnonzero(data.var.Gene.eq(g))
        row = {"gene": g, "original": g in original, "unique_annotation": len(positions) == 1}
        if len(positions) == 1:
            s, u = (
                data.layers[k][:, positions[0]].toarray().ravel() for k in ("spliced", "unspliced")
            )
            row.update(
                spliced_fraction=np.mean(s > 0),
                unspliced_fraction=np.mean(u > 0),
                joint_cells=np.sum((s > 0) & (u > 0)),
            )
        coverage.append(row)
    table = pd.DataFrame(coverage).set_index("gene")
    table["coverage_pass"] = (
        table.spliced_fraction.ge(config["minimum_raw_detection"])
        & table.unspliced_fraction.ge(config["minimum_raw_detection"])
        & table.joint_cells.ge(config["minimum_joint_cells"])
    )
    genes = table.index[table.unique_annotation & (table.original | table.coverage_pass)].tolist()
    table.to_csv(out / "coverage.csv")
    full = fit(data, genes, names, config, True)
    full.write_h5ad(out / "training_fits.h5ad", compression="gzip")
    diagnostics = quality(full, True)
    refits = [diagnostics.assign(replicate="full")]
    for seed in config["resample_seeds"]:
        sample = (
            data.obs.groupby("state", observed=True)
            .sample(frac=config["resample_fraction"], random_state=seed)
            .index.sort_values()
        )
        fitted = fit(data[sample].copy(), genes, names, config, False)
        diag = quality(fitted, False)
        loc = full.obs_names.get_indexer(sample)
        diag["velocity_correlation"] = [
            spearmanr(full.layers["dynamic"][loc, j], fitted.layers["dynamic"][:, j]).statistic
            for j in range(len(genes))
        ]
        refits.append(diag.assign(replicate=str(seed)))
    repeats = pd.concat(refits)
    repeats.to_csv(out / "refits.csv")
    for k in ("alpha_beta", "gamma_beta"):
        grouped = repeats.groupby(level=0)[k]
        diagnostics[k + "_cv"] = (grouped.std() / grouped.mean()).where(grouped.count() == 4)
    correlations = repeats[repeats.replicate != "full"].groupby(level=0).velocity_correlation
    diagnostics["min_velocity_rho"] = correlations.min().where(correlations.count() == 3)
    table = table.join(diagnostics)
    table["qualified"] = (
        table.coverage_pass
        & table.valid_rates.eq(True)
        & table.likelihood.ge(config["minimum_likelihood"])
        & table.curve_s_r2.ge(config["minimum_portrait_r2_each_layer"])
        & table.curve_u_r2.ge(config["minimum_portrait_r2_each_layer"])
        & table.direction_auc.ge(config["minimum_direction_auc"])
        & table.velocity_iqr.gt(config["minimum_velocity_iqr"])
        & table.min_velocity_rho.ge(config["minimum_velocity_refit_spearman"])
        & table.alpha_beta_cv.le(config["maximum_rate_ratio_cv"])
        & table.gamma_beta_cv.le(config["maximum_rate_ratio_cv"])
    )
    table.to_csv(out / "quality.csv")
    write_json(
        out / "status.json",
        {
            "qualified": table.index[table.qualified].tolist(),
            "cells": data.n_obs,
            "states": data.obs.state.value_counts().to_dict(),
            "config_sha256": file_digest(Path("configs/phase5c.yaml")),
            "protocol_sha256": file_digest(Path("reports/interim/phase5c/protocol.md")),
            "test_cells": int(roster.loc[data.obs_names].partition.eq("test").sum()),
        },
    )
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), constrained_layout=True)
    for gene, ax in zip(original, axes.flat, strict=True):
        j = genes.index(gene)
        ax.scatter(
            full.layers["Ms"][:, j],
            full.layers["Mu"][:, j],
            c=full.layers["fit_t"][:, j],
            cmap="viridis",
            s=2,
            alpha=0.55,
        )
        ax.set(title=gene, xlabel="Spliced moment", ylabel="Unspliced moment")
    fig.suptitle(f"{cohort.capitalize()} training cohort · color from early to late fitted time")
    fig.savefig(out / "phase_portraits.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
