"""Validate Phase 5C fits, reference counting, and preprocessing sensitivity."""

import json
from pathlib import Path

import anndata as ad
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from phase5c_velocity import BASE, OUT, WORK, load_training
from scipy import sparse
from sklearn.metrics import r2_score

from cisreg.analysis.phase5a_velocity import phase_r2, slope
from cisreg.data.phase11_bam import SUFFIX, file_digest, read_identity
from cisreg.phase1 import write_json


def reference_counts():
    rust = ad.read_h5ad(BASE / "pilot/pilot.h5ad")
    with h5py.File(WORK / "reference/audit.loom") as f:
        genes = pd.Index(f["row_attrs/Accession"].asstr()[:])
        cells = pd.Index([s.split(":")[-1] for s in f["col_attrs/CellID"].asstr()[:]])
        rid = cells.get_indexer([s.split(":")[-1] for s in rust.obs_names])
        gid = genes.get_indexer(rust.var_names)
        assert genes.is_unique and cells.is_unique and min(rid) >= 0 and min(gid) >= 0
        assert rust.shape == (len(cells), len(genes))
        layers = {}
        for name in ("spliced", "unspliced", "ambiguous"):
            ref = sparse.csr_matrix(f[f"layers/{name}"][:].T)[rid][:, gid]
            diff = (rust.layers[name] != ref).nnz
            layers[name] = {"reference_total": int(ref.sum()), "mismatched_entries": int(diff)}
        assert all(item["mismatched_entries"] == 0 for item in layers.values())
        return {"cells": len(cells), "genes": len(genes), "layers": layers}


def check_tags(path, authorized, expected_records):
    import pysam

    whitelist = {cell.removesuffix(SUFFIX) for cell in authorized}
    verified = 0
    with pysam.AlignmentFile(path, "rb", threads=4) as bam:
        for read in bam.fetch(until_eof=True):
            bc, umi = read_identity(read.query_name)
            if bc not in whitelist:
                raise PermissionError("Filtered BAM includes an unauthorized barcode")
            if read.get_tag("CB") != bc or read.get_tag("UB") != umi or "N" in umi:
                raise ValueError("Input read identity differs from reconstructed molecule tags")
            verified += 1
    assert verified == expected_records
    return verified


def raw_diagnostics(data):
    qc = pd.read_csv("results/phase11/tables/primary_velocity_QC.csv").set_index("gene_id")
    g = qc.index
    cols = [np.flatnonzero(data.var.Gene.eq(k))[0] for k in g]
    layers = [data.layers[k] for k in ("spliced", "unspliced")]
    s, u = [x[:, cols].toarray().astype(float) for x in layers]
    st, ut = [np.asarray(x.sum(axis=1)).reshape(-1, 1) for x in layers]
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(16, 6), constrained_layout=True)
    for method, a, b in [
        ("integer", s, u),
        ("joint_library", s * 10000 / (st + ut), u * 10000 / (st + ut)),
        ("phase5b_separate", s * 10000 / st, u * 10000 / ut),
    ]:
        gamma = slope(a, b, [5, 95])
        r2 = phase_r2(a, b, gamma)
        residual = b - a * gamma
        if method == "phase5b_separate":
            np.testing.assert_allclose(r2, qc.phase_portrait_r2, atol=1e-9)
            np.testing.assert_allclose(gamma, qc.gamma, atol=1e-9)
        for j, gene in enumerate(g):
            rows.append(
                dict(
                    gene=gene,
                    method=method,
                    gamma=gamma[j],
                    phase_r2=r2[j],
                    residual_mean=residual[:, j].mean(),
                    residual_sd=residual[:, j].std(),
                    residual_zero_fraction=np.mean(residual[:, j] == 0),
                    residual_q05=np.quantile(residual[:, j], 0.05),
                    residual_q95=np.quantile(residual[:, j], 0.95),
                )
            )
            if method == "integer":
                ax = axes.flat[j]
                ax.scatter(a[:, j], b[:, j], color="teal", alpha=0.16, s=6)
                end = a[:, j].max()
                ax.plot([0, end], [0, gamma[j] * end], color="darkorange")
                ax.set(title=gene, xlabel="Spliced molecules", ylabel="Unspliced molecules")
    fig.savefig(OUT / "raw_phase_portraits.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT / "raw_residuals.csv", index=False)


def coverage_by_state(data, genes, path):
    rows = []
    for gene in genes:
        columns = np.flatnonzero(data.var.Gene.eq(gene))
        if len(columns) != 1:
            continue
        spliced, unspliced = [
            data.layers[layer][:, columns[0]].toarray().ravel() > 0
            for layer in ("spliced", "unspliced")
        ]
        for state in data.obs.state.unique():
            keep = data.obs.state.eq(state).to_numpy()
            rows.append(
                {
                    "gene": gene,
                    "state": state,
                    "cells": keep.sum(),
                    "spliced_detected": spliced[keep].sum(),
                    "unspliced_detected": unspliced[keep].sum(),
                    "joint_detected": (spliced[keep] & unspliced[keep]).sum(),
                }
            )
    pd.DataFrame(rows).to_csv(path / "coverage_by_state.csv", index=False)


def compare_raw_fits(fixed):
    """Score both dynamic curves against the very same unsmoothed training observations."""
    from scvelo.plotting.simulation import compute_dynamics

    path = BASE / "velocity_kinetics"
    old = ad.read_h5ad(path / "training_dynamical_state.h5ad")
    with np.load(path / "training_dynamical_velocity.npz") as saved:
        old.obs_names = saved["ids"]
    fixed = fixed[old.obs_names, old.var_names].copy()
    rows = []
    for j, gene in enumerate(old.var_names):
        for name, model in (("historical_unsmoothed", old), ("phase5c_moments", fixed)):
            _, u, s = compute_dynamics(model, gene, key="fit", sort=False)
            row = {"gene": gene, "fit": name}
            for layer, pred in (("spliced", s), ("unspliced", u)):
                original = old.layers[layer][:, j].toarray().ravel()
                np.testing.assert_allclose(
                    fixed.layers[layer][:, j].toarray().ravel(), original, rtol=1e-6
                )
                row[layer + "_raw_r2"] = r2_score(original, pred)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "matched_raw_dynamic_fits.csv", index=False)


def main():
    from scvelo.plotting.simulation import compute_dynamics

    cfg = yaml.safe_load(Path("configs/phase5c.yaml").read_text())
    roster = pd.read_csv("data/interim/mouse_skin/phase2/cell_partitions.csv", index_col="cell_id")
    summaries = {}
    for cohort in ("fixed", "expanded"):
        path = OUT / cohort
        fit = ad.read_h5ad(path / "training_fits.h5ad")
        data = load_training(cohort == "expanded", roster)
        assert fit.obs_names.is_unique and fit.obs_names.equals(data.obs_names)
        for name in ("spliced", "unspliced", "ambiguous"):
            counts = data.layers[name].data
            assert np.issubdtype(counts.dtype, np.integer) and np.all(counts >= 0)
        q = pd.read_csv(path / "quality.csv").set_index("gene")
        coverage_by_state(data, q.index, path)
        if cohort == "fixed":
            raw_diagnostics(data)
            compare_raw_fits(fit)
        phases = []
        for j, g in enumerate(fit.var_names):
            for state in fit.obs.state.unique():
                mask = fit.obs.state.eq(state)
                phase = fit.layers["fit_t"][mask, j]
                phases.append(
                    {
                        "gene": g,
                        "state": state,
                        "cells": len(phase),
                        "median_gene_time": np.median(phase),
                        "fitted_induction_fraction": np.mean(phase < fit.var.loc[g, "fit_t_"])
                        if np.isfinite(phase).all()
                        else np.nan,
                    }
                )
            if np.isfinite(fit.layers["fit_t"][:, j]).all() and q.loc[g, "valid_rates"]:
                _, u, s = compute_dynamics(fit, g, key="fit", sort=False)
                for key, estimate, col in [("Ms", s, "curve_s_r2"), ("Mu", u, "curve_u_r2")]:
                    np.testing.assert_allclose(
                        q.loc[g, col], r2_score(fit.layers[key][:, j], estimate), atol=2e-5
                    )
        pd.DataFrame(phases).to_csv(path / "phase_by_state.csv", index=False)
        passes = (
            (q.spliced_fraction >= cfg["minimum_raw_detection"])
            & (q.unspliced_fraction >= cfg["minimum_raw_detection"])
            & (q.joint_cells >= cfg["minimum_joint_cells"])
            & q.valid_rates.eq(True)
            & (q.likelihood >= cfg["minimum_likelihood"])
            & (q.curve_s_r2 >= cfg["minimum_portrait_r2_each_layer"])
            & (q.curve_u_r2 >= cfg["minimum_portrait_r2_each_layer"])
            & (q.direction_auc >= cfg["minimum_direction_auc"])
            & (q.velocity_iqr > cfg["minimum_velocity_iqr"])
            & (q.min_velocity_rho >= cfg["minimum_velocity_refit_spearman"])
            & (q.alpha_beta_cv <= cfg["maximum_rate_ratio_cv"])
            & (q.gamma_beta_cv <= cfg["maximum_rate_ratio_cv"])
        )
        assert np.array_equal(passes, q.qualified)
        status = json.loads((path / "status.json").read_text())
        assert status["qualified"] == q.index[passes].tolist()
        assert status["cells"] == fit.n_obs and status["test_cells"] == 0
        assert status["config_sha256"] == file_digest(Path("configs/phase5c.yaml"))
        assert status["protocol_sha256"] == file_digest(Path("reports/interim/phase5c/protocol.md"))
        repeat = pd.read_csv(WORK / "replicate" / cohort / "quality.csv").set_index("gene")
        pd.testing.assert_frame_equal(q, repeat, rtol=1e-6, atol=1e-7)
        summaries[cohort] = status
    tag_totals = {}
    for bam, ledger, states in [
        (
            BASE / "recount_train.bam",
            BASE / "recount_alignment_ledger.json",
            ["TAC-1", "Hair Shaft-cuticle.cortex"],
        ),
        (WORK / "additional.bam", WORK / "additional_alignment.json", ["TAC-2", "Medulla", "IRS"]),
    ]:
        ids = roster.index[roster.partition.eq("train") & roster.cell_type.isin(states)]
        tag_totals[bam.name] = check_tags(
            bam, ids, json.loads(ledger.read_text())["statistics"]["written"]
        )
    write_json(
        OUT / "verification.json",
        dict(
            cohorts=summaries,
            reference=reference_counts(),
            verified_tags=tag_totals,
            minimum_panel_size=cfg["minimum_panel"],
            cohorts_eligible_for_prediction=[
                cohort
                for cohort, status in summaries.items()
                if len(status["qualified"]) >= cfg["minimum_panel"]
            ],
            reproducibility="passed",
        ),
    )


if __name__ == "__main__":
    main()
