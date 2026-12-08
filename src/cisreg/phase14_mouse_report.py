"""Audit sealed mouse predictions and assemble the qualified test evidence."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from cisreg import phase14_evidence, phase14_metrics
from cisreg.data.phase10_inputs import sha
from cisreg.phase1 import artifacts, artifacts_valid
from cisreg.phase14 import save_prediction
from cisreg.phase14_access import OUT, write_exclusive
from cisreg.phase14_mouse import (
    ADDENDUM_SHA,
    MOUSE_OUT,
    MOUSE_WORK,
    checked_freeze,
    panels,
    read,
    require,
    verify_permutations,
)

MOUSE_LABEL = "Qualified within-cohort cell holdout"
HUMAN_LABEL = "Donor-held-out confirmatory test"


def compute(root, config, work, out):
    with patch.multiple(phase14_metrics, WORK=work, OUT=out):
        phase14_metrics.mouse_outputs(root, config)


def expected_pairs(task, models, seeds):
    if task == "mouse_primary":
        controls = [f"M-RDA-P{seed}" for seed in seeds]
        return (
            {(name, "M-RD") for name in ["M-RDA", *controls]}
            | {("M-RD", "M-R0"), ("M-RDA", "M-R0")}
            | {("M-RDA", name) for name in controls}
        )
    return {
        (name, f"RNA/{name.split('/')[-1]}") for name in models if not name.startswith("RNA/")
    } | {
        (f"Global/{mode}", f"{name}/{mode}")
        for mode in ("block", "extended")
        for name in ["RNA-depth", *[f"Global-permuted-{seed}" for seed in seeds]]
    }


def independent(path, table_path, task, roster, config, genes, models):
    with np.load(path, allow_pickle=False) as f:
        ordered = pd.Index(roster).get_indexer(f["ids"])
        require(
            len(ordered) > 1 and ordered.min() >= 0 and np.all(np.diff(ordered) > 0),
            f"{task}: prediction IDs must be an ordered subset of the frozen roster",
        )
        np.testing.assert_array_equal(f["models"], models)
        np.testing.assert_array_equal(f["genes"], genes)
        y, pred = f["outcomes"], f["predictions"]
    require(
        pred.shape == (len(models), len(ordered), len(genes))
        and y.shape == pred.shape[1:]
        and np.isfinite(y).all()
        and np.isfinite(pred).all(),
        f"{task}: invalid prediction dimensions or nonfinite values",
    )
    sqerr = np.square(y[None, :, :] - pred).sum(axis=1)
    tss = np.square(y - y.mean(axis=0)).sum(axis=0)
    defined = tss > config["mouse_r2_variance_floor"] * len(y)
    mse = pd.DataFrame(sqerr / len(y), index=models, columns=genes)
    r2 = pd.DataFrame(1 - sqerr / np.where(defined, tss, np.nan), index=models, columns=genes)
    cell_gene = pd.read_csv(table_path / "per_gene.csv")
    np.testing.assert_array_equal(cell_gene.model, np.repeat(models, len(genes)))
    np.testing.assert_array_equal(cell_gene.gene, genes * len(models))
    np.testing.assert_allclose(cell_gene.mse, mse.to_numpy().ravel(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(cell_gene.r2, r2.to_numpy().ravel(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(cell_gene.variance, np.tile(tss / len(y), len(models)), atol=1e-12)
    np.testing.assert_array_equal(cell_gene.undefined_reason.isna(), np.tile(defined, len(models)))
    np.testing.assert_array_equal(cell_gene.n_cells, np.full(len(cell_gene), len(y)))
    summary = pd.read_csv(table_path / "models.csv").set_index("model").loc[models]
    for col, series in {
        "mean_r2": r2.mean(axis=1),
        "median_r2": r2.median(axis=1),
        "mean_mse": mse.mean(axis=1),
        "finite_genes": r2.notna().sum(axis=1),
        "negative_r2": (r2 < 0).sum(axis=1),
    }.items():
        np.testing.assert_allclose(summary[col], series, atol=1e-12, rtol=0)
    pairs = expected_pairs(task, models, config["permutation_seeds"])
    paired = pd.read_csv(table_path / "contrasts.csv")
    effects = pd.read_csv(table_path / "effects.csv").set_index(
        ["model", "control"], verify_integrity=True
    )
    require(
        set(zip(paired.model, paired.control, strict=True)) == pairs
        and set(effects.index) == pairs,
        f"{task}: frozen contrast list differs",
    )
    for (a, b), group in paired.groupby(["model", "control"]):
        np.testing.assert_array_equal(group.gene, genes)
        delta = r2.loc[a] - r2.loc[b]
        errors = mse.loc[a] - mse.loc[b]
        np.testing.assert_allclose(group.delta_r2, delta, atol=1e-12, rtol=0)
        np.testing.assert_allclose(group.delta_mse, errors, atol=1e-12, rtol=0)
        finite = delta.dropna()
        expected = [
            delta.mean(),
            delta.median(),
            errors.mean(),
            delta.quantile(0.05),
            delta.quantile(0.95),
            len(finite),
            (finite > 1e-10).mean(),
            (finite >= config["panel_practical_delta_r2"]).mean(),
        ]
        np.testing.assert_allclose(effects.loc[a, b], expected, atol=1e-12, rtol=0)
    return {
        "cells": len(y),
        "genes": len(genes),
        "model_families": len(models),
        "contrasts": len(pairs),
        "undefined_genes": int((~defined).sum()),
    }


def smoke(root, plan, reader, outputs):
    from cisreg.analysis.phase10_outputs import score

    cfg = plan["configuration"]
    y = np.column_stack([np.arange(6, dtype=float), np.ones(6)])
    _, r2, _, reason = score(y, np.zeros_like(y), cfg["mouse_r2_variance_floor"])
    require(r2[0] < 0 and np.isnan(r2[1]) and reason[1] != "", "R² edge-case contract")
    roster = plan["rosters"]["mouse"]["validation"]
    with TemporaryDirectory() as directory:
        work, output = Path(directory) / "work", Path(directory) / "out"
        (work / "predictions").mkdir(parents=True)
        output.mkdir()
        for task, (ix, target, pred, _) in outputs.items():
            genes, models = panels(plan)[task]
            ids = np.asarray(roster)[ix]
            save_prediction(
                work / "predictions" / f"{task}.npz",
                ids=ids,
                genes=np.asarray(genes),
                models=np.asarray(models),
                outcomes=target,
                predictions=np.stack([pred[m] for m in models]),
                cell_type=reader.partitions.loc[ids].cell_type.to_numpy(str),
            )
        compute(root, cfg, work, output)
        for task, (genes, models) in panels(plan).items():
            independent(
                work / "predictions" / f"{task}.npz",
                output / task,
                task,
                roster,
                cfg,
                genes,
                models,
            )


def checked_run(root):
    plan, _, freeze, digest = checked_freeze(root)
    work = root / MOUSE_WORK
    start = read(work / "test_started.json")
    done = read(work / "test_completed.json")
    for record in (start, done):
        require(
            record["plan_sha256"] == freeze["plan_sha256"]
            and record["freeze_sha256"] == digest
            and record["addendum_sha256"] == ADDENDUM_SHA,
            "Execution journal hash mismatch",
        )
    require(
        start["authorized_datasets"] == ["mouse"]
        and done["status"] == "completed"
        and done["execution_count"] == 1,
        "Invalid execution scope or count",
    )
    require(artifacts_valid(root, done["artifacts"]), "Sealed mouse prediction or journal changed")
    led = [json.loads(line) for line in (work / "test_access.jsonl").read_text().splitlines()]
    require(
        [row["modality"] for row in led] == ["rna", "atac"], "Mouse one-read-per-modality contract"
    )
    for row in led:
        require(
            row["dataset"] == "mouse"
            and row["partition"] == "test"
            and row["ids"] == plan["rosters"]["mouse"]["test"]
            and row["n_cells"] == 662
            and row["plan_sha256"] == freeze["plan_sha256"]
            and freeze["sealed_at"] <= start["timestamp"] <= row["timestamp"] <= done["timestamp"],
            "Invalid measurement ledger",
        )
    return plan, freeze, digest


def validate(root):
    plan, freeze, digest = checked_run(root)
    work, out = root / MOUSE_WORK, root / MOUSE_OUT
    require(not out.exists(), "Qualified mouse metrics already exist")
    cfg = plan["configuration"]
    with TemporaryDirectory(dir=out.parent) as tmp:
        scored = Path(tmp) / out.name
        scored.mkdir()
        compute(root, cfg, work, scored)
        with patch.multiple(phase14_evidence, WORK=work, OUT=scored):
            phase14_evidence.mouse_independent(root, plan)
        verification = {}
        for task, (genes, models) in panels(plan).items():
            path = work / "predictions" / f"{task}.npz"
            is_primary = task == "mouse_primary"
            perm = (
                read(path.with_name(f"{task}_permutations.json"))
                if is_primary
                else pd.read_csv(path.with_name(f"{task}_permutations.csv"))
            )
            with np.load(path, allow_pickle=False) as f:
                verify_permutations(f["ids"], perm, is_primary, cfg["permutation_seeds"])
            verification[task] = independent(
                path, scored / task, task, plan["rosters"]["mouse"]["test"], cfg, genes, models
            )
        boot = pd.read_csv(scored / "mouse_primary/bootstrap.csv")
        require(
            boot.replicates.eq(cfg["mouse_bootstrap_replicates"]).all()
            and set(zip(boot.model, boot.control, strict=False))
            == expected_pairs(
                "mouse_primary", cfg["mouse_primary_models"], cfg["permutation_seeds"]
            ),
            "Bootstrap scope differs",
        )
        os.rename(scored, out)
    files = [f for f in out.rglob("*.csv")]
    for f in files:
        f.chmod(0o444)
    write_exclusive(
        out / "independent_validation.json",
        {
            "status": "passed_qualified_mouse_holdout",
            "plan_sha256": freeze["plan_sha256"],
            "addendum_sha256": ADDENDUM_SHA,
            "freeze_sha256": digest,
            "test_reads": {"mouse_rna": 1, "mouse_atac": 1, "human": 0},
            "original_zero_prior_read_requirement_satisfied": False,
            "historical_mouse_access": freeze["historical_mouse_access"],
            "human_evidence_preserved": True,
            "historical_artifact_preservation_verified": True,
            "target_exclusion_and_training_membership_verified_in_preflight": True,
            "prediction_metric_and_control_recomputation_passed": True,
            "tasks": verification,
            "metrics": artifacts(root, files),
        },
    )
    print("Independent qualified mouse audit passed.")


def figure_a(figures, mouse, primary):
    import matplotlib.pyplot as plt

    names = ["M-R0", "M-RD", "M-RDA", "M-RDA-P503", "M-RDA-P521"]
    labels = ["RNA", "RNA + depth", "+ observed ATAC", "+ permuted 503", "+ permuted 521"]
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.barh(
        labels,
        mouse.set_index("model").loc[names].mean_r2,
        color=["#7c8793", "#4e6277", "#176c83", "#997443", "#bd9b68"],
    )
    ax.invert_yaxis()
    ax.set(
        xlabel="Mean gene-wise test R²",
        title=f"Mouse skin · {primary['cells']} cells",
        ylabel="Frozen model",
    )
    fig.suptitle("Qualified cell holdout with prior RNA processing", fontsize=11)
    fig.savefig(figures / "A_mouse_measured_expression.pdf")
    plt.close(fig)


def figure_b(figures, table):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9, 4), layout="constrained")
    kinds = ["Global", "RNA-depth", "Global-permuted-503", "Global-permuted-521"]
    labels = ["Observed ATAC", "Sequencing depth", "Permuted 503", "Permuted 521"]
    for ax, mode, title in zip(
        axs, ["extended", "block"], ["Shared penalty", "Separate penalties"], strict=True
    ):
        colors = ["#176c83", "#4e6277", "#997443", "#bd9b68"]
        for kind, label, color in zip(kinds, labels, colors, strict=True):
            v = table.loc[
                table.model.eq(f"{kind}/{mode}") & table.control.eq(f"RNA/{mode}"), "delta_r2"
            ]
            v = np.sort(v.dropna())
            if len(v):
                ax.step(
                    np.r_[v[0], v],
                    np.arange(len(v) + 1) / len(v),
                    where="post",
                    label=label,
                    color=color,
                )
        ax.axvline(0, color=".4", lw=0.8)
        ax.axvline(0.01, color=".4", lw=0.8, ls=":")
        ax.set(title=title, xlabel="Gene-wise ΔR² relative to RNA")
    axs[0].set_ylabel("Cumulative fraction of genes")
    axs[1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Mouse 250-gene panel · qualified cell holdout")
    fig.savefig(figures / "B_mouse_panel_distribution.pdf")
    plt.close(fig)


def figure_c(figures, mouse, human):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(9.4, 3), layout="constrained")
    labels = ["Observed ATAC", "Permutation 503", "Permutation 521"]
    for ax, data, names, title, xlabel in [
        (
            axes[0],
            mouse,
            ["M-RDA", "M-RDA-P503", "M-RDA-P521"],
            "Mouse · qualified cell holdout",
            "ΔR² relative to RNA + depth ridge",
        ),
        (
            axes[1],
            human,
            ["H-M1", "H-MP503", "H-MP521"],
            "Human · donor-held-out test",
            "Donor-macro ΔR² relative to RNA + depth MLP",
        ),
    ]:
        values = data.set_index("model").loc[names].effect
        ax.barh(labels, values, color=["#176c83", "#997443", "#bd9b68"])
        ax.axvline(0, color=".3", lw=0.8)
        ax.set(title=title, xlabel=xlabel)
    axes[0].invert_yaxis()
    fig.suptitle("Observed and permuted ATAC increments")
    fig.savefig(figures / "C_mouse_human_atac_increments.pdf")
    plt.close(fig)


def report(root):
    _, freeze, digest = checked_run(root)
    out = root / MOUSE_OUT
    audit = read(out / "independent_validation.json")
    require(
        audit["freeze_sha256"] == digest and artifacts_valid(root, audit["metrics"]),
        "Qualified mouse metric artifacts differ",
    )
    require(not (out / "evidence_seal.json").exists(), "Qualified mouse evidence already sealed")
    mouse_models = pd.read_csv(out / "mouse_primary/models.csv")
    panel_models = pd.read_csv(out / "mouse_panel/models.csv")
    human_models = pd.read_csv(root / OUT / "human/models_full.csv").query("axis=='donor_macro'")
    human_models = human_models.groupby("model", as_index=False)[["mean_r2", "mean_mse"]].mean()
    combined = pd.concat(
        [
            mouse_models.assign(dataset="mouse", panel="original_10", evaluation=MOUSE_LABEL),
            panel_models.assign(dataset="mouse", panel="expanded_250", evaluation=MOUSE_LABEL),
            human_models.assign(dataset="human", panel="original_10", evaluation=HUMAN_LABEL),
        ],
        ignore_index=True,
    )
    combined.to_csv(out / "table_A_test_models.csv", index=False)
    mouse = pd.read_csv(out / "mouse_primary/effects.csv").query("control=='M-RD'")
    mouse = mouse.assign(effect=mouse.mean_delta, dataset="mouse", evaluation=MOUSE_LABEL)
    human = pd.read_csv(root / OUT / "human/contrasts_summary_full.csv").query(
        "axis=='donor_macro' and control=='H-M0'"
    )
    human = human.assign(effect=human.mean_delta_r2, dataset="human", evaluation=HUMAN_LABEL)
    pd.concat([mouse, human], ignore_index=True)[
        ["dataset", "evaluation", "model", "control", "effect"]
    ].to_csv(out / "table_B_atac_increments.csv", index=False)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    os.environ["SOURCE_DATE_EPOCH"] = str(int(pd.Timestamp(freeze["sealed_at"]).timestamp()))
    figure_a(figures, mouse_models, audit["tasks"]["mouse_primary"])
    figure_b(figures, pd.read_csv(out / "mouse_panel/contrasts.csv"))
    figure_c(figures, mouse, human)
    paths = [p for p in out.rglob("*") if p.is_file()]
    for p in paths:
        p.chmod(0o444)
    write_exclusive(
        out / "evidence_seal.json",
        {
            "status": "sealed_qualified_mouse_evidence",
            "plan_sha256": freeze["plan_sha256"],
            "freeze_sha256": digest,
            "addendum_sha256": ADDENDUM_SHA,
            "mouse_execution_sha256": sha(root / MOUSE_WORK / "test_completed.json"),
            "sealed_human_evidence_sha256": freeze["human_evidence"]["seal_sha256"],
            "phase9_status": "exploratory validation on RNA-derived targets",
            "artifacts": artifacts(root, paths),
        },
    )
    print("Qualified mouse tables, vector figures, and evidence seal saved.")
