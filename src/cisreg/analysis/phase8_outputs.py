"""Matched reference scores, regulatory diagnostics and figures for Phase 8."""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from cisreg.analysis.phase6_outputs import save_figure
from cisreg.data.phase8_inputs import INFERENCE, MATCH, REGULATORY
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.models.phase8_structured import replay

REFERENCE_MODELS = (
    "RNA",
    "Global",
    "P",
    "PD-original",
    "PD-revised",
    "D-aggregate",
    "PD-aggregate",
)
KEYS = ["model", "gene_id", "seed"]
POPULATIONS = {"TAC-1": "TAC-1", "Hair Shaft-cuticle.cortex": "Hair shaft"}


def infer_without(parts, mask):
    prediction = parts["rna"].astype(np.float32)
    for enabled, letter, branch in zip(mask, "pd", ["promoter", "distal"], strict=True):
        if enabled:
            prediction = prediction + parts[f"gate_{letter}"].astype(np.float32) * parts[
                branch
            ].astype(np.float32)
    return prediction.astype(float)


def score_populations(key, observed, prediction, groups):
    rows = []
    for population in np.unique(groups):
        mask = groups == population
        rows.append(
            key | {"population": population} | regression_metrics(observed[mask], prediction[mask])
        )
    return rows


def regulatory_diagnostics(name, key, pcs, parts, spec, y, groups, config):
    metrics, correlation = [], []
    if name not in REGULATORY or name == "S0":
        return metrics, correlation
    threshold = config["diagnostics"]
    actual = parts["prediction"]
    for i, (letter, branch) in enumerate(zip("pd", ["promoter", "distal"], strict=True)):
        if not spec[branch]:
            continue
        gate = parts[f"gate_{letter}"]
        raw = parts[branch]
        term = gate * raw
        masked = infer_without(parts, (i != 0, i != 1))
        for label in ["All", *np.unique(groups)]:
            within = np.ones(len(y), dtype=bool) if label == "All" else groups == label
            g, a, t = gate[within], raw[within], term[within]
            metrics.append(
                key
                | {
                    "branch": branch,
                    "population": label,
                    "n_cells": len(g),
                    "gate_mean": g.mean(),
                    "gate_sd": g.std(ddof=1),
                    "gate_p05": np.quantile(g, 0.05),
                    "gate_median": np.median(g),
                    "gate_p95": np.quantile(g, 0.95),
                    "gate_low_fraction": np.mean(g <= threshold["gate_low"]),
                    "gate_high_fraction": np.mean(g >= threshold["gate_high"]),
                    "mean_abs_rna_prediction": np.abs(parts["rna"][within]).mean(),
                    "mean_raw_correction": a.mean(),
                    "mean_abs_raw_correction": np.abs(a).mean(),
                    "mean_contribution": t.mean(),
                    "mean_abs_contribution": np.abs(t).mean(),
                    "rms_contribution": np.sqrt(np.mean(t**2)),
                    "small_contribution_fraction": np.mean(
                        np.abs(t) <= threshold["contribution_epsilon"]
                    ),
                    "mse_reduction_with_branch": np.mean(
                        (y[within] - masked[within]) ** 2 - (y[within] - actual[within]) ** 2
                    ),
                }
            )
            if spec["gated"]:
                x = pcs[within]
                centered = x - x.mean(axis=0)
                gs = g - g.mean()
                denom = np.linalg.norm(centered, axis=0) * np.linalg.norm(gs)
                r = np.divide(
                    centered.T @ gs, denom, where=denom > 0, out=np.full(x.shape[1], np.nan)
                )
                correlation.extend(
                    key | {"branch": branch, "population": label, "rna_pc": j + 1, "pearson": value}
                    for j, value in enumerate(r)
                )
    return metrics, correlation


def evaluate(paths, config, models, choices, ids, genes, y, inputs, groups):
    candidate = {c["id"]: c for c in config["candidates"]}
    records, populations, predictions, diagnostics, correlations = [], [], [], [], []
    for row in choices.to_dict("records"):
        name, gene, seed = (row[k] for k in KEYS)
        spec = models[name]
        y_true = y[:, genes.index(gene)]
        x = inputs[name, gene]
        comparisons = {name: (True, True)}
        if name == "S4":
            comparisons.update(INFERENCE)
        parts = None
        if row["status"] == "completed":
            path = paths["checkpoints"] / f"{name}__{gene}__{seed}.npz"
            with np.load(path, allow_pickle=False) as state:
                parts = replay(state, x, spec, candidate[row["candidate"]], config)
            if not all(np.isfinite(a).all() for a in parts.values()):
                parts = None
                row = row | {"status": "failed", "reason": "nonfinite_prediction"}
        if parts is not None:
            key = {"model": name, "gene_id": gene, "seed": seed}
            summary, rho = regulatory_diagnostics(
                name, key, x[:, :30], parts, spec, y_true, groups, config
            )
            diagnostics.extend(summary)
            correlations.extend(rho)
        for label, mask in comparisons.items():
            key = row | {
                "model": label,
                "parent_model": name,
                "family": spec["family"],
                "control": spec["control"] if name == label else "inference",
                "control_seed": spec["control_seed"],
            }
            if parts is None:
                records.append(key | {"r2": np.nan, "mse": np.nan, "n_validation": len(ids)})
                continue
            prediction = parts["prediction"] if label == name else infer_without(parts, mask)
            records.append(key | regression_metrics(y_true, prediction))
            population_key = {k: key[k] for k in KEYS + ["family", "control", "control_seed"]}
            populations.extend(score_populations(population_key, y_true, prediction, groups))
            cell_data = pd.DataFrame(
                {
                    "cell_id": ids,
                    "partition": "validation",
                    "population": groups,
                    "model": label,
                    "gene_id": gene,
                    "seed": seed,
                    "measured_log_expression": y_true,
                    "prediction": prediction,
                    "rna_prediction": parts["rna"],
                    "promoter_correction": parts["promoter"],
                    "distal_correction": parts["distal"],
                    "gate_p": parts["gate_p"],
                    "gate_d": parts["gate_d"],
                    "promoter_enabled": bool(mask[0] and row["n_promoter"]),
                    "distal_enabled": bool(mask[1] and row["n_distal"]),
                }
            )
            predictions.append(cell_data)
    pd.concat(predictions, ignore_index=True).to_parquet(
        paths["data"] / "validation_predictions.parquet", compression="zstd", index=False
    )
    pd.DataFrame(diagnostics).to_csv(
        paths["tables"] / "gate_and_correction_diagnostics.csv", index=False
    )
    pd.DataFrame(correlations).to_csv(paths["tables"] / "gate_rna_pc_correlation.csv", index=False)
    return pd.DataFrame(records), pd.DataFrame(populations)


def history(archive, regulatory, paths, ids, genes, y, designs, groups):
    archive_path = regulatory.result / "tables/per_gene_seed_metrics.csv"
    old_frame = regulatory.data / "validation_designs.npz"
    pred_paths = {
        "Ridge": regulatory.data / "ridge_validation_predictions.parquet",
        "MLP": regulatory.data / "validation_predictions.parquet",
    }
    regulatory.require(archive_path, old_frame, *pred_paths.values())
    source = pd.read_csv(archive_path)
    table = source[source.model.isin(REFERENCE_MODELS)].copy()
    if not table.status.eq("completed").all():
        raise ValueError("Historical reference has incomplete fits")
    with np.load(old_frame, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["ids"], ids)
        np.testing.assert_array_equal(saved["genes"], genes)
        np.testing.assert_array_equal(saved["y"], y)
        for name in REFERENCE_MODELS:
            for gene in genes:
                np.testing.assert_allclose(
                    saved[f"{name}__{gene}"], designs[name, gene], atol=2e-6, rtol=2e-6
                )
    refs = table[["model", "gene_id", "seed", "estimator", "n_validation", "r2", "mse"]].copy()
    refs["source"] = "Phase 7 matched replay"
    phase6_file = regulatory.result / "tables/phase6_reference_per_gene.csv"
    regulatory.require(phase6_file)
    phase6 = pd.read_csv(phase6_file).set_index(KEYS)
    for name, old_name in {
        "RNA": "MLP-R0",
        "Global": "MLP-R1",
        "P": "MLP-R2",
        "PD-original": "MLP-R3",
    }.items():
        current = refs[refs.estimator.eq("MLP") & refs.model.eq(name)]
        for row in current.itertuples():
            previous = phase6.loc[old_name, row.gene_id, row.seed]
            np.testing.assert_allclose([row.r2, row.mse], [previous.r2, previous.mse], atol=2e-7)
        refs.loc[current.index, "source"] = "Phase 6 verified through Phase 7 replay"
    cr_name = "CRRL-promoter_distal"
    phase4_table = archive.tables / "per_gene_metrics.csv"
    phase4_predictions = archive.data / "validation_predictions.parquet"
    archive.require(phase4_table, phase4_predictions)
    crrl = pd.read_csv(phase4_table).query("model == @cr_name and replicate == -1")
    crrl = crrl[["model", "gene_id", "n_validation", "r2", "mse"]].assign(
        estimator="CRRL", seed=-1, source="Phase 4"
    )
    refs = pd.concat([refs, crrl], ignore_index=True)
    pred_paths["CRRL"] = phase4_predictions
    populations = []
    max_error = 0.0
    for estimator, path in pred_paths.items():
        names = [cr_name] if estimator == "CRRL" else list(REFERENCE_MODELS)
        predicted = pd.read_parquet(path, filters=[("model", "in", names)])
        if not predicted.partition.eq("validation").all():
            raise ValueError("Historical prediction partition mismatch")
        if estimator != "MLP":
            predicted["seed"] = -1
        scores = refs[refs.estimator.eq(estimator)].set_index(KEYS, verify_integrity=True)
        by = predicted.groupby(KEYS, sort=False)
        if set(by.groups) != set(scores.index):
            raise ValueError("Historical prediction registry differs")
        for (model, gene, seed), rows in by:
            if rows.cell_id.nunique() != len(ids) or set(ids) != set(rows.cell_id):
                raise ValueError("Historical validation identities differ")
            rows = rows.set_index("cell_id", verify_integrity=True).loc[ids]
            target = y[:, genes.index(gene)]
            np.testing.assert_array_equal(rows.measured_log_expression, target)
            p = rows.prediction.to_numpy()
            result = regression_metrics(target, p)
            prior = scores.loc[model, gene, seed]
            np.testing.assert_allclose(
                [prior.r2, prior.mse], [result["r2"], result["mse"]], atol=1e-12
            )
            if prior.n_validation != len(ids):
                raise ValueError("Historical score used a different validation size")
            max_error = max(max_error, abs(prior.r2 - result["r2"]))
            populations.extend(
                score_populations(
                    {"estimator": estimator, "model": model, "gene_id": gene, "seed": seed},
                    target,
                    p,
                    groups,
                )
            )
    refs.to_csv(paths["tables"] / "historical_per_gene.csv", index=False)
    grouped = (
        refs.groupby(["estimator", "model", "seed"])
        .agg(
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
        )
        .reset_index()
    )
    summary = (
        grouped.groupby(["estimator", "model"])
        .agg(
            mean_r2=("mean_r2", "mean"),
            sd_r2=("mean_r2", "std"),
            median_r2=("median_r2", "mean"),
            mean_mse=("mean_mse", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(paths["tables"] / "historical_summary.csv", index=False)
    pd.DataFrame(populations).to_csv(paths["tables"] / "historical_population.csv", index=False)
    return (
        refs,
        summary,
        {
            "historical_gene_seed_scores_verified": len(refs),
            "maximum_historical_r2_error": max_error,
        },
    )


def metrics_tables(paths, metrics, populations, references):
    main = metrics.set_index(KEYS, verify_integrity=True).r2
    metrics["delta_vs_S0"] = [
        row.r2 - main.loc["S0", row.gene_id, row.seed] for row in metrics.itertuples()
    ]
    metrics["delta_vs_S3"] = [
        row.r2 - main.loc["S3", row.gene_id, row.seed] for row in metrics.itertuples()
    ]
    metrics["delta_vs_family"] = [
        row.r2 - main.loc[row.family, row.gene_id, row.seed] for row in metrics.itertuples()
    ]
    metrics["matched_reference"] = metrics.family.map(MATCH)
    for label, source, name in [
        ("matched_ridge", "Ridge", None),
        ("matched_mlp", "MLP", None),
        ("global_mlp", "MLP", "Global"),
        ("CRRL", "CRRL", "CRRL-promoter_distal"),
    ]:
        sub = references[references.estimator.eq(source)].set_index(KEYS).r2
        metrics[f"delta_vs_{label}"] = [
            row.r2
            - sub.loc[
                name or row.matched_reference, row.gene_id, row.seed if source == "MLP" else -1
            ]
            for row in metrics.itertuples()
        ]
    metrics.to_csv(paths["tables"] / "per_gene_seed_metrics.csv", index=False)
    per_run = (
        metrics.groupby(["model", "family", "control", "control_seed", "seed"])
        .agg(
            n_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            delta_vs_S0=("delta_vs_S0", "mean"),
            delta_vs_S3=("delta_vs_S3", "mean"),
            delta_vs_family=("delta_vs_family", "mean"),
            delta_vs_matched_ridge=("delta_vs_matched_ridge", "mean"),
            delta_vs_matched_mlp=("delta_vs_matched_mlp", "mean"),
            delta_vs_global_mlp=("delta_vs_global_mlp", "mean"),
            delta_vs_CRRL=("delta_vs_CRRL", "mean"),
        )
        .reset_index()
    )
    per_run.to_csv(paths["tables"] / "per_run_comparison.csv", index=False)
    complete = per_run[per_run.n_genes.eq(metrics.gene_id.nunique())].copy()
    complete["comparison"] = np.where(
        complete.control.isin(["none", "inference"]),
        complete.model,
        complete.family + "-" + complete.control,
    )
    aggregate = (
        complete.groupby(["comparison", "family", "control"])
        .agg(
            n_runs=("mean_r2", "size"),
            mean_r2=("mean_r2", "mean"),
            sd_r2=("mean_r2", "std"),
            median_r2=("median_r2", "mean"),
            mean_mse=("mean_mse", "mean"),
            delta_vs_S0=("delta_vs_S0", "mean"),
            sd_delta_vs_S0=("delta_vs_S0", "std"),
            delta_vs_S3=("delta_vs_S3", "mean"),
            delta_vs_family=("delta_vs_family", "mean"),
            delta_vs_matched_ridge=("delta_vs_matched_ridge", "mean"),
            delta_vs_matched_mlp=("delta_vs_matched_mlp", "mean"),
            delta_vs_global_mlp=("delta_vs_global_mlp", "mean"),
            delta_vs_CRRL=("delta_vs_CRRL", "mean"),
        )
        .reset_index()
    )
    aggregate.to_csv(paths["tables"] / "aggregate_comparison.csv", index=False)
    aggregate[~aggregate.control.isin(["none", "inference"])].to_csv(
        paths["tables"] / "control_comparison.csv", index=False
    )
    gene = (
        metrics.groupby(["model", "gene_id"])
        .agg(
            n_seeds=("r2", "count"),
            mean_r2=("r2", "mean"),
            sd_r2=("r2", "std"),
            mean_mse=("mse", "mean"),
            delta_vs_S0=("delta_vs_S0", "mean"),
            delta_vs_S3=("delta_vs_S3", "mean"),
            delta_vs_family=("delta_vs_family", "mean"),
        )
        .reset_index()
    )
    gene.to_csv(paths["tables"] / "gene_comparison.csv", index=False)
    populations.to_csv(paths["tables"] / "population_per_gene_seed.csv", index=False)
    population_run = (
        populations.groupby(["model", "population", "seed"])
        .agg(
            n_genes=("r2", "count"),
            mean_r2=("r2", "mean"),
            median_r2=("r2", "median"),
            mean_mse=("mse", "mean"),
            cells=("n_validation", "min"),
        )
        .reset_index()
    )
    population = (
        population_run.groupby(["model", "population"])
        .agg(
            n_seeds=("mean_r2", "count"),
            mean_r2=("mean_r2", "mean"),
            sd_r2=("mean_r2", "std"),
            median_r2=("median_r2", "mean"),
            mean_mse=("mean_mse", "mean"),
            cells=("cells", "min"),
        )
        .reset_index()
    )
    population.to_csv(paths["tables"] / "population_comparison.csv", index=False)
    return aggregate, gene, population


def architecture_figure(path):
    fig, ax = plt.subplots(figsize=(9, 4.1), layout="constrained")
    ax.set(xlim=(0, 10), ylim=(0, 5))
    ax.axis("off")
    ink, rna, atac, gate = "#25313C", "#D9EAF6", "#DDEEE7", "#F4E8D5"

    def box(x, y, w, label, color):
        x0, y0 = x - w / 2, y - 0.33
        item = FancyBboxPatch(
            (x0, y0),
            w,
            0.66,
            boxstyle="round,pad=0.04,rounding_size=0.1",
            facecolor=color,
            edgecolor=ink,
            lw=0.8,
            zorder=2,
        )
        ax.add_patch(item)
        ax.text(x, y, label, va="center", ha="center", fontsize=9, color=ink, zorder=3)

    def edge(x, y, a, b, style="-"):
        ax.annotate(
            "",
            (a, b),
            (x, y),
            arrowprops={
                "arrowstyle": "->",
                "lw": 1.1,
                "color": ink,
                "linestyle": style,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=1,
        )

    for level, name, hidden, color in [
        (4, "30 RNA PCs", "RNA encoder\n64 → 32", rna),
        (2.7, "Promoter\naccessibility", "Promoter encoder\n8 units", atac),
        (1.2, "Distal\naggregate", "Distal encoder\n4 units", atac),
    ]:
        box(1, level, 1.6, name, color)
        box(3.1, level, 1.8, hidden, color)
        edge(1.85, level, 2.16, level)
    box(5.3, 4, 1.7, "RNA prediction", rna)
    box(5.3, 2.7, 1.7, "Promoter correction", atac)
    box(5.3, 1.2, 1.7, "Distal correction", atac)
    for level in [4, 2.7, 1.2]:
        edge(4.04, level, 4.4, level)
    box(7.25, 3.45, 1.85, "RNA-conditioned\nsigmoid gates", gate)
    ax.plot([3.1, 3.1, 7.25], [4.37, 4.62, 4.62], "--", color=ink, lw=1.0)
    edge(7.25, 4.62, 7.25, 3.84, "--")
    edge(7.25, 3.08, 7.25, 2.93, "--")
    ax.plot([8.22, 8.22, 7.72], [3.45, 1.77, 1.77], "--", color=ink, lw=1.0)
    edge(7.72, 1.77, 7.72, 1.57, "--")
    box(7.25, 2.55, 1.5, "Gate × correction", gate)
    box(7.25, 1.2, 1.5, "Gate × correction", gate)
    edge(6.2, 2.7, 6.46, 2.55)
    edge(6.2, 1.2, 6.46, 1.2)
    box(9.15, 2.4, 1.4, "Additive\nprediction", rna)
    ax.plot([6.2, 9.15], [4, 4], color=ink, lw=1.1)
    edge(9.15, 4, 9.15, 2.78)
    edge(8.06, 2.55, 8.41, 2.45)
    edge(8.06, 1.2, 8.62, 2.02)
    ax.text(5, 0.29, "Either regulatory term can be masked at inference.", ha="center", color=ink)
    save_figure(fig, path / "01_structured_architecture")


def performance_figures(path, aggregate, gene, population, references):
    order = list(REGULATORY) + ["S4-no-ATAC"]
    table = aggregate.set_index("comparison").loc[order]
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 4.7), layout="constrained", gridspec_kw={"width_ratios": [1.1, 1]}
    )
    ax = axes[0]
    rows = np.arange(len(order))
    ax.errorbar(table.mean_r2, rows, xerr=table.sd_r2, fmt="o", capsize=3, color="#006C78")
    line_colors = ["#75848E", "#B3612D", "#616229"]
    for (estimator, name, label), color in zip(
        [
            ("Ridge", "RNA", "RNA ridge"),
            ("MLP", "Global", "Global ATAC MLP"),
            ("CRRL", "CRRL-promoter_distal", "Phase 4 CRRL"),
        ],
        line_colors,
        strict=True,
    ):
        ref = references[
            references.estimator.eq(estimator) & references.model.eq(name)
        ].mean_r2.item()
        ax.axvline(ref, lw=1, ls="--", color=color, label=label)
    ax.set(yticks=rows, yticklabels=order, xlabel="Mean validation R²")
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=8)
    ax = axes[1]
    controls = aggregate[aggregate.family.isin(["S2", "S3", "S4"])].set_index("comparison")
    for offset, (kind, label, color) in zip(
        [-0.24, -0.08, 0.08, 0.24],
        [
            ("none", "Observed", "#006C78"),
            ("random", "Matched random", "#8B6914"),
            ("permuted", "RNA-state permuted", "#788487"),
            ("depth", "Depth", "#B3612D"),
        ],
        strict=True,
    ):
        keys = [s if kind == "none" else f"{s}-{kind}" for s in ["S2", "S3", "S4"]]
        values = controls.loc[keys]
        ax.errorbar(
            values.delta_vs_S0,
            np.arange(3) + offset,
            xerr=values.sd_delta_vs_S0,
            fmt="o",
            capsize=2,
            color=color,
            label=label,
        )
    ax.axvline(0, lw=0.8, color="#333333")
    ax.set(yticks=range(3), yticklabels=["S2", "S3", "S4"], xlabel="ΔR² vs. structured RNA only")
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2, frameon=False, fontsize=8)
    save_figure(fig, path / "02_validation_and_controls")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    ax = axes[0]
    point = gene.pivot(index="gene_id", columns="model", values="mean_r2")
    values = np.vstack([point.S4 - point.S0, point.S4 - point.S3, point.S5 - point.S4])
    limit = max(0.005, float(np.nanmax(np.abs(values))))
    heat = ax.imshow(values, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    ax.set(yticks=range(3), yticklabels=["S4 vs. S0", "S4 vs. S3", "S5 vs. S4"])
    ax.set_xticks(range(len(point)), point.index, rotation=55, ha="right")
    fig.colorbar(heat, ax=ax, label="Gene-wise ΔR²")
    ax = axes[1]
    x = np.arange(len(order))
    for dx, (name, simple), color in zip(
        [-0.09, 0.09], POPULATIONS.items(), ["#006C78", "#A55934"], strict=True
    ):
        data = population[population.population.eq(name)].set_index("model").loc[order]
        ax.errorbar(
            x + dx,
            data.mean_r2,
            yerr=data.sd_r2,
            color=color,
            fmt="o",
            capsize=2,
            label=f"{simple} (n={data.cells.iloc[0]})",
        )
    ax.axhline(0, lw=0.8, color="#333333")
    ax.set_ylabel("Mean gene-wise R² within population")
    ax.set_xticks(x, order, rotation=50, ha="right")
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, path / "03_gene_and_population_performance")


def gate_figure(paths):
    df = pd.read_csv(paths["tables"] / "gate_and_correction_diagnostics.csv").query(
        "model == 'S4' and population != 'All'"
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True, layout="constrained")
    for i, branch in enumerate(["promoter", "distal"]):
        for pop, label in POPULATIONS.items():
            data = (
                df[df.branch.eq(branch) & df.population.eq(pop)]
                .groupby("gene_id")
                .mean(numeric_only=True)
            )
            axes[0, i].plot(data.index, data.gate_mean, marker="o", markersize=3, lw=1, label=label)
            axes[1, i].plot(data.index, data.mean_abs_contribution, marker="o", markersize=3, lw=1)
        axes[0, i].set_title(branch.capitalize())
        axes[0, i].set_ylim(0, 1)
        axes[1, i].tick_params(axis="x", labelrotation=55)
    axes[0, 0].set_ylabel("Mean gate")
    axes[1, 0].set_ylabel("Mean |weighted correction|")
    axes[0, 0].legend(frameon=False, fontsize=8)
    save_figure(fig, paths["figures"] / "04_gate_and_correction_diagnostics")


def selected_loss_diagnostics(paths, cv, choices):
    keys = ["model", "gene_id", "candidate", "seed", "fold"]
    chosen = choices[["model", "gene_id", "candidate"]].dropna().drop_duplicates()
    summary = cv[cv.status.eq("completed")].merge(chosen, on=keys[:3], validate="many_to_one")
    curves = pd.read_parquet(paths["data"] / "training_history.parquet")
    summary = summary.merge(
        curves.rename(columns={"epoch": "best_epoch"}),
        on=[*keys, "best_epoch"],
        validate="one_to_one",
    )
    summary["query_minus_fit_mse"] = summary.query_mse - summary.fit_mse
    summary.to_csv(paths["tables"] / "selected_cv_loss_diagnostics.csv", index=False)


def run_outputs(
    root,
    archive,
    regulatory,
    paths,
    config,
    models,
    choices,
    cv,
    ids,
    y,
    inputs,
    historical_designs,
    groups,
):
    genes = list(choices.gene_id.unique())
    reference, reference_summary, metadata = history(
        archive, regulatory, paths, ids, genes, y, historical_designs, groups
    )
    scored, groups_scored = evaluate(paths, config, models, choices, ids, genes, y, inputs, groups)
    aggregate, gene, population = metrics_tables(paths, scored, groups_scored, reference)
    cv.groupby(["model", "candidate", "reason"]).agg(
        n_fits=("seed", "size"),
        median_best_epoch=("best_epoch", "median"),
        median_epochs_run=("epochs_run", "median"),
    ).reset_index().to_csv(paths["tables"] / "early_stopping_diagnostics.csv", index=False)
    selected_loss_diagnostics(paths, cv, choices)
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    )
    architecture_figure(paths["figures"])
    performance_figures(paths["figures"], aggregate, gene, population, reference_summary)
    gate_figure(paths)
    return metadata | {
        "completed_evaluations": int(scored.status.eq("completed").sum()),
        "attempted_evaluations": len(scored),
    }
