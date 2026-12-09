"""Read-only Phase 14 diagnostics from saved predictions and permitted training inputs."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.features.phase4_rna import measured_outcomes
from cisreg.phase1 import artifacts, artifacts_valid, versions
from cisreg.phase14 import verified_plan

P13 = Path("results/phase13")
P14 = Path("results/phase14")
W14 = Path("data/interim/phase14")
Q14 = P14 / "qualified_mouse"
QWORK = W14 / "qualified_mouse"
DEFAULT = Path("posthoc/phase14")
RNA_BASE = "M-RD"
ATAC = "M-RDA"
CONTROLS = ["M-RDA-P503", "M-RDA-P521"]
QC = {"phase1_total_counts": "total", "phase1_detected_features": "detected"}
EPS = 1e-10
REPS = 600
SEED = 81415


def read(path):
    return json.loads(path.read_text())


def integrity():
    plan, digest = verified_plan(Path.cwd())
    records = {}
    for prefix, filename, key in [
        (W14, "evidence_seal.json", "evidence"),
        (P14, "evidence_manifest.json", "artifacts"),
        (W14, "test_completed.json", "artifacts"),
        (QWORK, "test_completed.json", "artifacts"),
        (Q14, "evidence_seal.json", "artifacts"),
    ]:
        path = prefix / filename
        item = read(path)
        if item["plan_sha256"] != digest or not artifacts_valid(Path.cwd(), item[key]):
            raise ValueError(f"Historical seal or artifact mismatch: {path}")
        records.update(artifacts(Path.cwd(), [path.resolve()]))
    return plan, digest, records


def csv(out, name, data):
    data.to_csv(out / f"{name}.csv", index=False)


def qc_metadata(cohort, ids):
    """Read only frozen modality QC from obs, never a protected count matrix."""
    result = pd.DataFrame(index=ids)
    for modality in ("rna", "atac"):
        path = Path("data/processed") / cohort / f"{modality}_exploratory.h5ad"
        with h5py.File(path, "r") as f:
            obs = f["obs"]
            source = pd.Index(read_elem(obs[obs.attrs["_index"]]).astype(str))
            positions = source.get_indexer(ids)
            if positions.min() < 0 or not pd.Index(ids).is_unique:
                raise ValueError(f"Unmatched or duplicated QC identities: {path}")
            order = np.argsort(positions)
            for col, name in QC.items():
                result[f"{modality}_{name}"] = obs[col][positions[order]][np.argsort(order)]
    return result


def mouse_payload(task):
    with np.load(QWORK / "predictions" / f"{task}.npz", allow_pickle=False) as f:
        return (
            f["ids"],
            f["genes"],
            f["cell_type"],
            f["outcomes"],
            dict(zip(f["models"], f["predictions"], strict=True)),
        )


def pred_metrics(genes, y, pred, scope, group):
    var = y.var(axis=0)
    rows = []
    for model, fit in pred.items():
        mse = ((y - fit) ** 2).mean(axis=0)
        r2 = 1 - mse / np.where((var > 1e-12) & (len(y) > 1), var, np.nan)
        rows.append(
            pd.DataFrame(
                dict(
                    scope=scope,
                    group=str(group),
                    model=model,
                    gene=genes,
                    n=len(y),
                    variance=var,
                    r2=r2,
                    mse=mse,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def check_mouse_metrics(task, metrics):
    sealed = pd.read_csv(Q14 / task / "per_gene.csv").set_index(["model", "gene"])
    check = metrics.set_index(["model", "gene"])
    np.testing.assert_allclose(
        check[["r2", "mse"]], sealed.loc[check.index][["r2", "mse"]], atol=1e-12, rtol=0
    )


def associations(outcomes, metadata):
    rows = []
    for col in metadata.columns:
        x = metadata[col].to_numpy(dtype=float)
        for label, y in outcomes.items():
            take = np.isfinite(y) & np.isfinite(x)
            a, b = x[take], y[take]
            rho = (
                spearmanr(a, b).statistic
                if min(len(np.unique(a)), len(np.unique(b))) > 1
                else np.nan
            )
            rows.append(dict(metric=label, characteristic=col, n=int(take.sum()), rho=rho))
    return pd.DataFrame(rows)


def group_rows(labels):
    for group in pd.unique(labels):
        yield str(group), np.asarray(labels == group)


def mouse_train(plan):
    ids = plan["rosters"]["mouse"]["train"]
    reader = PairedMeasurements(Path.cwd())
    if reader.selected_ids("train").tolist() != ids:
        raise ValueError("Training roster mismatch")
    rna, atac = reader.read(ids, purpose="posthoc_training_descriptors")
    genes = list(dict.fromkeys([*reader.targets, *plan["dry_run"]["mouse_panel"]["genes"]]))
    expression = pd.DataFrame(measured_outcomes(rna, reader.genes, genes), index=ids, columns=genes)
    labels = reader.partitions.loc[ids].cell_type
    freeze = read(Path("data/interim/phase13/panel/training_freeze.json"))
    if freeze["fit_ids"] != ids:
        raise ValueError("Phase 13 training scope mismatch")
    lef1 = freeze["final_links"]["Lef1"]
    rows = []
    q = qc_metadata("mouse_skin", ids)
    for kind, take in group_rows(labels):
        rows.append(
            dict(
                cell_type=kind,
                n_train=int(take.sum()),
                lef1_train_mean=expression.loc[take, "Lef1"].mean(),
                lef1_train_detection=expression.loc[take, "Lef1"].gt(0).mean(),
                lef1_promoter_detection=(atac[take][:, lef1["promoter"]].getnnz(axis=1) > 0).mean(),
                lef1_distal_detection=(atac[take][:, lef1["distal"]].getnnz(axis=1) > 0).mean(),
                **{f"median_{key}": value for key, value in q.loc[take].median().items()},
            )
        )
    return expression, atac, labels, freeze, pd.DataFrame(rows)


def mouse_primary(out, training, train_summary):
    ids, genes, pop, y, pred = mouse_payload("mouse_primary")
    metrics = pred_metrics(genes, y, pred, "cohort", "all")
    check_mouse_metrics("mouse_primary", metrics)
    expression = pd.DataFrame(y, index=ids, columns=genes)
    wide = metrics.pivot(index="gene", columns="model", values=["r2", "mse"])
    wide.columns = ["_".join(x) for x in wide.columns]
    delta = wide[f"r2_{ATAC}"] - wide[f"r2_{RNA_BASE}"]
    for ctrl in CONTROLS:
        wide[f"observed_minus_{ctrl}"] = wide[f"r2_{ATAC}"] - wide[f"r2_{ctrl}"]
    wide = wide.assign(
        delta_r2=delta,
        contribution_to_panel_mean=delta / len(genes),
        leave_one_gene_out_mean_delta=(delta.sum() - delta) / (len(genes) - 1),
        held_out_variance=expression.var(ddof=0),
        held_out_detection=expression.gt(0).mean(),
        train_mean=training.mean(),
        train_variance=training.var(ddof=0),
        train_detection=training.gt(0).mean(),
    )
    csv(out, "A_mouse_gene_contributions", wide.loc[genes].reset_index())
    q = qc_metadata("mouse_skin", ids)
    perm = read(QWORK / "predictions/mouse_primary_permutations.json")[0]
    np.testing.assert_array_equal(perm["ids"], ids)
    state = np.asarray(perm["labels"])
    mse_gain = (y - pred[RNA_BASE]) ** 2 - (y - pred[ATAC]) ** 2
    lef = int(np.where(genes == "Lef1")[0][0])
    scope_rows = []
    group_sets = [("population", pop), ("training_RNA_state", state)]
    for col in q:
        group_sets.append((col, pd.qcut(q[col], 3, duplicates="drop").to_numpy()))
    cell_gain_rows = []
    for scope, labels in group_sets:
        for label, take in group_rows(labels):
            scope_rows.append(
                pred_metrics(genes, y[take], {k: p[take] for k, p in pred.items()}, scope, label)
            )
            cell_gain_rows.append(
                dict(
                    scope=scope,
                    group=label,
                    n=int(take.sum()),
                    pooled_mean_delta_r2_contribution=(mse_gain[take] / y.var(axis=0)).sum()
                    / (len(y) * len(genes)),
                    mean_mse_gain=mse_gain[take].mean(),
                    lef1_mean_mse_gain=mse_gain[take, lef].mean(),
                )
            )
    csv(out, "A_mouse_population_and_qc_scores", pd.concat(scope_rows, ignore_index=True))
    csv(out, "A_mouse_cell_group_contributions", pd.DataFrame(cell_gain_rows))
    csv(out, "A_mouse_lef1_training_context", train_summary)
    traits = q.assign(**{f"log1p_{col}": np.log1p(q[col]) for col in q}).drop(
        columns=list(q.columns)
    )
    traits["lef1_expression"] = y[:, lef]
    diagnostic_rows = []
    for label, mask in [("all", np.ones(len(y), dtype=bool)), *group_rows(pop)]:
        diagnostic_rows.append(
            associations(
                {
                    "panel_mse_gain": mse_gain.mean(axis=1)[mask],
                    "lef1_mse_gain": mse_gain[mask, lef],
                },
                traits.loc[mask],
            ).assign(population=label)
        )
    csv(out, "A_mouse_cell_associations", pd.concat(diagnostic_rows, ignore_index=True))
    expr_rows = []
    for j, gene in enumerate(genes):
        cutoff = training.loc[training[gene].gt(0), gene].median()
        labels = np.where(
            y[:, j] == 0, "zero", np.where(y[:, j] <= cutoff, "low detected", "high detected")
        )
        for label, take in group_rows(labels):
            expr_rows.append(
                dict(
                    gene=gene,
                    expression_bin=label,
                    train_positive_median=cutoff,
                    n=int(take.sum()),
                    mean_mse_gain=mse_gain[take, j].mean(),
                )
            )
    csv(out, "A_mouse_expression_strata", pd.DataFrame(expr_rows))
    ys = y[:, lef]
    baseline = (ys - pred[RNA_BASE][:, lef]) ** 2
    tail = baseline >= np.quantile(baseline, 0.90)
    slices = [
        ("all", np.ones(len(y), dtype=bool)),
        ("baseline_error_top_decile", tail),
        ("baseline_error_other_cells", ~tail),
        *group_rows(pop),
    ]
    residual_rows = []
    for label, take in slices:
        for model, fit in pred.items():
            res = (ys - fit[:, lef])[take]
            gain = baseline[take] - res**2
            residual_rows.append(
                dict(
                    group=label,
                    model=model,
                    n=int(take.sum()),
                    mse=np.mean(res**2),
                    mean_residual=np.mean(res),
                    median_residual=np.median(res),
                    p05_residual=np.quantile(res, 0.05),
                    p95_residual=np.quantile(res, 0.95),
                    median_absolute_error=np.median(np.abs(res)),
                    p90_absolute_error=np.quantile(np.abs(res), 0.90),
                    fraction_cells_improved=(gain > EPS).mean(),
                    total_squared_error_reduction=gain.sum(),
                    mean_squared_error_reduction=gain.mean(),
                )
            )
    csv(out, "A_mouse_lef1_residuals", pd.DataFrame(residual_rows))


def panel_properties(training, atac, freeze, genes):
    coverage = pd.read_csv(P13 / "panel/gene_coverage.csv").set_index("gene").loc[genes]
    penalties = pd.read_csv(P13 / "panel/penalties.csv").query("model=='RNA' and strategy=='block'")
    # Stored cross-validated MSE is pooled over original train folds.
    cv = penalties.set_index("gene").cv_mse
    expression = training.loc[:, genes]
    rows = []
    for g in genes:
        links = freeze["final_links"][g]
        promoter, distal = links["promoter"], links["distal"]
        folds = [set(fold["links"][g]["distal"]) for fold in freeze["folds"]]
        agreement = [len(a & b) / len(a | b) for a, b in combinations(folds, 2) if a or b]
        rows.append(
            dict(
                gene=g,
                train_mean=expression[g].mean(),
                train_detection=expression[g].gt(0).mean(),
                train_variance=expression[g].var(ddof=0),
                train_baseline_cv_r2=1 - cv.loc[g] / expression[g].var(ddof=0),
                train_promoter_accessibility=(atac[:, promoter].getnnz(axis=1) > 0).mean(),
                train_distal_accessibility=(atac[:, distal].getnnz(axis=1) > 0).mean(),
                train_link_stability=np.mean(agreement) if agreement else np.nan,
            )
        )
    return pd.DataFrame(rows).set_index("gene").join(coverage.drop(columns="variance"))


def bootstrap_delta(y, pred, groups, mode):
    rng = np.random.default_rng(SEED)
    weights = np.zeros((REPS, len(y)), dtype=float)
    for label in np.sort(np.unique(groups)):
        indices = np.flatnonzero(groups == label)
        n = len(indices)
        weights[:, indices] = rng.multinomial(n, np.full(n, 1 / n), size=REPS)
    weights /= len(y)
    variance = weights @ (y * y) - (weights @ y) ** 2
    gain = (y - pred[f"RNA/{mode}"]) ** 2 - (y - pred[f"Global/{mode}"]) ** 2
    return (weights @ gain) / np.where(variance > 1e-12, variance, np.nan)


def panel_analysis(out, training, atac, freeze):
    _, genes, pop, y, pred = mouse_payload("mouse_panel")
    metrics = pred_metrics(genes, y, pred, "cohort", "all")
    check_mouse_metrics("mouse_panel", metrics)
    props = panel_properties(training, atac, freeze, genes)
    r2 = metrics.pivot(index="gene", columns="model", values="r2").loc[genes]
    feature_cols = [
        "train_mean",
        "train_detection",
        "train_variance",
        "standardized_state_effect",
        "train_baseline_cv_r2",
        "train_promoter_accessibility",
        "train_distal_accessibility",
        "distal_zero_fraction",
        "linked_distal_peaks",
        "train_link_stability",
    ]
    effects, assoc, strata, paired = [], [], [], []
    for mode in ("block", "extended"):
        vals = pd.DataFrame(index=genes)
        vals.index.name = "gene"
        values = r2[f"Global/{mode}"]
        for comp in ["RNA", "RNA-depth", "Global-permuted-503", "Global-permuted-521"]:
            gap = values - r2[f"{comp}/{mode}"]
            vals[f"observed_minus_{comp}"] = gap
            paired.append(
                dict(
                    strategy=mode,
                    comparison=f"observed minus {comp}",
                    n=gap.count(),
                    mean=gap.mean(),
                    median=gap.median(),
                    p05=gap.quantile(0.05),
                    p95=gap.quantile(0.95),
                    n_observed_higher=int((gap > EPS).sum()),
                    n_tied=int((gap.abs() <= EPS).sum()),
                )
            )
        vals["depth_minus_RNA"] = r2[f"RNA-depth/{mode}"] - r2[f"RNA/{mode}"]
        for seed in (503, 521):
            vals[f"perm_{seed}_minus_RNA"] = (
                r2[f"Global-permuted-{seed}/{mode}"] - r2[f"RNA/{mode}"]
            )
        vals["observed_exceeds_both_permutations"] = vals["observed_minus_Global-permuted-503"].gt(
            EPS
        ) & vals["observed_minus_Global-permuted-521"].gt(EPS)
        effects.append(vals.join(props).assign(strategy=mode).reset_index())
        reps = bootstrap_delta(y, pred, pop, mode)
        effect = vals.observed_minus_RNA
        for col in feature_cols:
            x = props[col].to_numpy()
            use = np.isfinite(x)
            require_finite = np.isfinite(reps[:, use]).all(axis=1)
            ranks = rankdata(x[use])
            response = rankdata(reps[require_finite][:, use], axis=1)
            ranks -= ranks.mean()
            response -= response.mean(axis=1, keepdims=True)
            dist = (response @ ranks) / (np.linalg.norm(response, axis=1) * np.linalg.norm(ranks))
            low, high = np.quantile(dist, [0.025, 0.975])
            assoc.append(
                dict(
                    strategy=mode,
                    characteristic=col,
                    n_genes=int(use.sum()),
                    rho=spearmanr(x[use], effect.to_numpy()[use]).statistic,
                    conditional_low=low,
                    conditional_high=high,
                    valid_cell_bootstrap_draws=int(require_finite.sum()),
                )
            )
            groups = pd.cut(
                props[col].rank(method="average", pct=True),
                [0, 1 / 3, 2 / 3, 1],
                labels=["lower", "middle", "upper"],
                include_lowest=True,
            )
            for label, g in effect.groupby(groups, observed=True):
                strata.append(
                    dict(
                        strategy=mode,
                        characteristic=col,
                        training_stratum=label,
                        n=len(g),
                        mean=g.mean(),
                        median=g.median(),
                        fraction_positive=(g > EPS).mean(),
                    )
                )
    for name, table in [
        ("B_panel_gene_diagnostics", pd.concat(effects, ignore_index=True)),
        ("B_panel_rank_associations", pd.DataFrame(assoc)),
        ("B_panel_training_strata", pd.DataFrame(strata)),
        ("B_panel_matched_controls", pd.DataFrame(paired)),
    ]:
        csv(out, name, table)


def regularization(out):
    root = P13 / "ridge"
    summary = pd.read_csv(root / "summary.csv")
    penalties = pd.read_csv(root / "penalties.csv")
    norms = penalties.groupby(["model", "strategy"], as_index=False).agg(
        rna_norm_median=("rna_coef_norm", "median"),
        atac_norm_median=("atac_coef_norm", "median"),
        alpha_rna_min=("alpha_rna", "min"),
        alpha_rna_median=("alpha_rna", "median"),
        alpha_rna_max=("alpha_rna", "max"),
        alpha_atac_min=("alpha_atac", "min"),
        alpha_atac_median=("alpha_atac", "median"),
        alpha_atac_max=("alpha_atac", "max"),
        zero_atac_genes=("atac_coef_norm", lambda n: int(n.eq(0).sum())),
        mean_effective_df=("effective_df", "mean"),
        feature_width_median=("n_features", "median"),
    )
    csv(
        out,
        "C_regularization_summary",
        summary.merge(norms, on=["model", "strategy"], validate="one_to_one"),
    )
    csv(out, "C_regularization_coefficients", penalties)
    csv(out, "C_regularization_matched_controls", pd.read_csv(root / "matched_control_summary.csv"))


def human_payload():
    folder = W14 / "predictions"
    metadata = pd.read_csv(folder / "human_cells.csv", dtype={"DonorID": str}).set_index("cell_id")
    names = pd.read_csv(folder / "human_models.csv")
    with np.load(folder / "human.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(metadata.index, f["ids"])
        y = pd.DataFrame(f["outcomes"], index=metadata.index, columns=f["genes"])
        errors = f["predictions"] - y.loc[:, names.gene].to_numpy()
    index = pd.MultiIndex.from_frame(names[["model", "gene", "seed"]])
    return metadata, y, pd.DataFrame(errors, index=metadata.index, columns=index), names


def human_training(out):
    path = Path("results/phase10/tables")
    cv = pd.read_csv(path / "training_selected_fold_summary.csv").query("model=='H-depth'")
    val = pd.read_csv(path / "validation_models.csv").query("model=='H-depth'").copy()
    choices = pd.read_csv(path / "training_selections.csv").query("model=='H-depth'").copy()
    fits = pd.read_csv(path / "training_donor_cv.csv.gz").query(
        "model=='H-depth' and algorithm=='mlp'"
    )
    keys = ["gene", "candidate", "seed"]
    selected = choices.query("algorithm=='mlp'")[keys].drop_duplicates()
    chosen_fits = fits.merge(selected, on=keys, validate="many_to_one")
    curves = []
    jobs = Path("data/interim/bone_marrow/phase10/model_jobs")
    for gene, group in chosen_fits.groupby("gene"):
        history = pd.read_csv(jobs / f"mlp-H-depth-{gene}" / "history.csv.gz")
        cols = ["fold", "candidate", "seed"]
        picked = group[cols + ["best_epoch", "n_query"]].rename(columns={"best_epoch": "epoch"})
        rows = picked.merge(history, on=cols + ["epoch"], validate="one_to_one")
        if len(rows) != len(picked):
            raise ValueError(f"Incomplete selected epoch history for {gene}")
        curves.append(rows)
    csv(out, "D_human_capacity_cv_by_donor", cv)
    csv(out, "D_human_capacity_development_validation", val)
    csv(out, "D_human_capacity_training_choices", choices)
    csv(out, "D_human_selected_mlp_epoch_gaps", pd.concat(curves, ignore_index=True))


def human(out):
    meta, y, errors, names = human_payload()
    qc = qc_metadata("bone_marrow", meta.index)
    strata = meta.join(qc)
    stage_stats = (
        strata.groupby(["DonorNumber", "cell_type"], observed=True)
        .agg(
            cells=("DonorID", "size"),
            median_rna_total=("rna_total", "median"),
            median_atac_total=("atac_total", "median"),
            median_atac_detected=("atac_detected", "median"),
            median_rna_detected=("rna_detected", "median"),
        )
        .reset_index()
    )
    stage_stats["proportion_of_donor"] = stage_stats.cells / stage_stats.groupby(
        "DonorNumber"
    ).cells.transform("sum")
    csv(out, "D_human_stage_and_qc", stage_stats)
    donor_qc = (
        strata.groupby("DonorNumber", observed=True)
        .agg(
            cells=("DonorID", "size"),
            median_rna_total=("rna_total", "median"),
            median_atac_total=("atac_total", "median"),
            median_atac_detected=("atac_detected", "median"),
            median_rna_detected=("rna_detected", "median"),
            site=("Site", "first"),
            batch=("batch", "first"),
        )
        .reset_index()
    )
    csv(out, "D_human_donor_qc", donor_qc)
    effects, residuals, links = [], [], []
    recorded = (
        pd.read_csv(P14 / "human/per_gene.csv")
        .query("axis=='donor'")
        .set_index(["group", "model", "gene", "seed"])
    )
    for donor, take in group_rows(meta.DonorNumber):
        squared = errors.loc[take] ** 2
        mse = squared.mean().to_numpy()
        rr = names.assign(
            group=donor, mse=mse, r2=1 - mse / y.loc[take, names.gene].var(ddof=0).to_numpy()
        )
        idx = pd.MultiIndex.from_frame(rr[["group", "model", "gene", "seed"]])
        np.testing.assert_allclose(
            rr[["mse", "r2"]], recorded.loc[idx, ["mse", "r2"]], rtol=0, atol=1e-12
        )
        for stage, rows in [
            ("all", take),
            *[(s, take & meta.cell_type.eq(s)) for s in meta.cell_type.unique()],
        ]:
            subset = errors.loc[rows]
            all_stats = (
                pd.DataFrame(
                    dict(
                        mean_residual=subset.mean(),
                        median_abs_error=subset.abs().median(),
                        p90_abs_error=subset.abs().quantile(0.90),
                        mse=(subset**2).mean(),
                    )
                )
                .groupby(level=["model", "gene"], sort=True)
                .mean()
                .reset_index()
            )
            stats = all_stats.assign(donor=donor, stage=stage, n=int(rows.sum()))
            stats["variance"] = stats.gene.map(y.loc[rows].var(ddof=0))
            stats["detection"] = stats.gene.map(y.loc[rows].gt(0).mean())
            stats["r2"] = 1 - stats.mse / stats.variance.where(stats.variance > 1e-6)
            residuals.append(stats)
        avg = rr.groupby(["model", "gene"])[["r2", "mse"]].mean().unstack("model")
        result = pd.DataFrame(index=avg.index)
        result["variance"] = y.loc[take].var(ddof=0)
        result["detection"] = y.loc[take].gt(0).mean()
        result["baseline_r2"] = avg["r2"]["H-M0"]
        result["ridge_minus_mlp_r2"] = avg["r2"]["H-depth-ridge"] - avg["r2"]["H-M0"]
        for model in ["H-M1", "H-MP503", "H-MP521"]:
            result[f"{model}_minus_H-M0_r2"] = avg["r2"][model] - avg["r2"]["H-M0"]
        result["observed_mse_gain"] = avg["mse"]["H-M0"] - avg["mse"]["H-M1"]
        for control in ["H-MP503", "H-MP521"]:
            result[f"observed_minus_{control}_r2"] = avg["r2"]["H-M1"] - avg["r2"][control]
        result["observed_exceeds_both"] = result["observed_minus_H-MP503_r2"].gt(EPS) & result[
            "observed_minus_H-MP521_r2"
        ].gt(EPS)
        base = squared["H-M0"].mean(axis=1)
        observed = squared["H-M1"].mean(axis=1)
        for stage, mask in [
            ("all", np.ones(len(base), dtype=bool)),
            *group_rows(meta.loc[take, "cell_type"]),
        ]:
            links.append(
                associations(
                    {"cell_mean_mse_gain": (base - observed).to_numpy()[mask]},
                    np.log1p(qc.loc[base.index][mask]),
                ).assign(donor=donor, stage=stage)
            )
        effects.append(result.assign(donor=donor).reset_index())
    combined = pd.concat(effects, ignore_index=True)
    csv(out, "D_human_donor_gene_effects", combined)
    residual = pd.concat(residuals, ignore_index=True)
    csv(out, "D_human_donor_stage_residuals", residual)
    csv(out, "D_human_qc_associations", pd.concat(links, ignore_index=True))
    summary = []
    for donor, group in combined.groupby("donor"):
        for panel, table in [("full", group), ("without_HBB", group.query("gene!='HBB'"))]:
            for col in [
                "H-M1_minus_H-M0_r2",
                "observed_minus_H-MP503_r2",
                "observed_minus_H-MP521_r2",
            ]:
                summary.append(
                    dict(
                        donor=donor,
                        panel=panel,
                        contrast=col,
                        mean_delta_r2=table[col].mean(),
                        n_positive=int(table[col].gt(EPS).sum()),
                        n_observed_beats_both=int(table.observed_exceeds_both.sum()),
                    )
                )
    csv(out, "D_human_control_summary", pd.DataFrame(summary))
    stage = residual.query("stage!='all'").pivot(
        index=["donor", "stage", "gene"], columns="model", values="mse"
    )
    gain = (stage["H-M0"] - stage["H-M1"]).groupby(["donor", "stage"]).mean().unstack("stage")
    common = stage_stats.groupby("cell_type").cells.sum()
    weights = common / common.sum()
    standard = gain.assign(common_stage_weighted_mse_reduction=gain @ weights)
    csv(out, "D_human_stage_reweighted_mse", standard.reset_index())
    human_training(out)


def metacells(out):
    base = P13 / "metacells"
    for filename, output in [
        ("sparsity", "coverage"),
        ("matched_control_summary", "controls"),
        ("summary", "models"),
    ]:
        csv(
            out,
            f"E_metacell_{output}",
            pd.concat(
                [
                    pd.read_csv(base / str(size) / f"{filename}.csv").assign(target_group_size=size)
                    for size in (20, 40)
                ],
                ignore_index=True,
            ),
        )
    rows = []
    for size in (20, 40):
        for strategy, group in (
            pd.read_csv(base / str(size) / "per_gene.csv").query("model=='RNA'").groupby("strategy")
        ):
            rows.append(
                dict(
                    target_group_size=size,
                    strategy=strategy,
                    n_validation=group.n_validation.iloc[0],
                    mean_target_variance=group.variance.mean(),
                    median_target_variance=group.variance.median(),
                )
            )
    csv(out, "E_metacell_target_variance", pd.DataFrame(rows))


def input_artifacts():
    paths = [
        Path(__file__).resolve().relative_to(Path.cwd()),
        Path("scripts/posthoc_phase14_figures.py"),
        W14 / "plan.json",
        Path("configs/phase6.yaml"),
        Path("configs/phase10.yaml"),
        P13 / "panel/gene_coverage.csv",
        P13 / "panel/penalties.csv",
        QWORK / "predictions/mouse_primary_permutations.json",
        Path("data/interim/phase13/panel/training_freeze.json"),
    ]
    for folder, files in [
        (P13 / "ridge", ["summary.csv", "penalties.csv", "matched_control_summary.csv"]),
        (
            Path("results/phase10/tables"),
            [
                "training_selected_fold_summary.csv",
                "validation_models.csv",
                "training_selections.csv",
                "training_donor_cv.csv.gz",
            ],
        ),
        *(
            (
                P13 / f"metacells/{s}",
                ["sparsity.csv", "matched_control_summary.csv", "summary.csv", "per_gene.csv"],
            )
            for s in (20, 40)
        ),
    ]:
        paths.extend(folder / f for f in files)
    paths.extend(
        Path("data/interim/bone_marrow/phase10/model_jobs").glob("mlp-H-depth-*/history.csv.gz")
    )
    return artifacts(Path.cwd(), [Path.cwd() / p for p in paths])


def main():
    from posthoc_phase14_figures import figures

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to(Path.cwd() / P14) or out.is_relative_to(Path.cwd() / "data"):
        parser.error("Post-hoc outputs require a separate directory")
    out.mkdir(parents=True, exist_ok=False)
    plan, digest, seals = integrity()
    inputs = input_artifacts()
    with threadpool_limits(limits=4):
        training, a, _, freeze, train_summary = mouse_train(plan)
        mouse_primary(out, training, train_summary)
        panel_analysis(out, training, a, freeze)
        regularization(out)
        human(out)
        metacells(out)
    figures(out)
    if integrity()[2] != seals or not artifacts_valid(Path.cwd(), inputs):
        raise ValueError("Historical evidence or read-only diagnostic input changed")
    root = out
    manifest = dict(
        stage="exploratory_post_hoc_diagnostics",
        phase14_plan_sha256=digest,
        evidence_seals=seals,
        additional_inputs=inputs,
        training_only_mouse_descriptors=dict(cells=3083, source="frozen train RNA and ATAC rows"),
        held_out_covariates=(
            "saved Phase 1 obs QC summaries, sealed cell labels, detections from sealed outcomes"
        ),
        protected_matrix_reads=0,
        protected_inference_runs=0,
        model_refits=0,
        association_uncertainty=dict(
            seed=SEED,
            draws=REPS,
            scope=(
                "shared stratified cell resamples, fixed training covariates, "
                "conditional on this cohort"
            ),
        ),
        software=versions(),
        outputs=artifacts(root, list(out.rglob("*"))),
    )
    (out / "reproducibility.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
