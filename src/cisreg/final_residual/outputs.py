"""Seal candidates and score matched development and exploratory predictions."""

import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from cisreg.data.phase10_inputs import sha
from cisreg.final_residual.baselines import Archives
from cisreg.final_residual.correction import arms
from cisreg.final_residual.experiment import lsi_floor, predict
from cisreg.final_tuning.features import (
    DATASETS,
    Cohort,
    atomic_json,
    dump,
    frozen_json,
    project,
    read_json,
)
from cisreg.final_tuning.outputs import aggregate, score

CV = "training_cv"
VAL = "historical_validation_exploratory"


def freeze(root, out, cfg):
    previous = root / "results/final_tuning"
    manifests, procedure = {}, {}
    for dataset in DATASETS:
        folder = out / dataset
        training = read_json(folder / "trained.json")
        for file, expected in training["sha256"].items():
            rel = f"{dataset}/{file}"
            if sha(out / rel) != expected:
                raise ValueError(f"Frozen training result changed: {rel}")
            manifests[rel] = expected
        procedure[dataset] = {
            "baseline": read_json(folder / "rna_baselines.json"),
            "final_corrections": read_json(folder / "choices.json")["final"],
        }
    frozen = dict(
        selections=procedure,
        input_files=manifests,
        protocol_sha256=sha(out / "protocol.json"),
        inherited_registry_sha256=sha(previous / "frozen_candidates.json"),
        inherited_validation_receipt_sha256=sha(previous / "validation_complete.json"),
        alpha=cfg["alpha"],
        permutation_seeds=cfg["permutation_seeds"],
        random_peak_seeds=cfg["random_peak_seeds"],
        neural_seeds=cfg["seeds"],
        code_sha256={
            str(path.relative_to(root)): sha(path)
            for path in sorted((root / "src/cisreg/final_residual").glob("*.py"))
            if path.name != "report.py"
        },
    )
    frozen_json(out / "frozen_candidates.json", frozen)


def add_reference(root, dataset, section, groups, cfg):
    if dataset == "panel":
        return
    src = root / "results/final_tuning"
    key = "gate/global" if dataset == "mouse" else "early/global"
    tag = "reference/gated-global" if dataset == "mouse" else "reference/direct-global"
    archive = read_json(src / "frozen_candidates.json")
    if section == CV:
        oof_file = src / dataset / "neural_cv_predictions.joblib"
        ridge_file = src / dataset / "ridge_cv_predictions.joblib"
        for path in (oof_file, ridge_file):
            if sha(path) != archive["input_files"][str(path.relative_to(src))]:
                raise ValueError(f"Archived training predictions changed: {path}")
        selected = joblib.load(oof_file)[key]
        reference = joblib.load(ridge_file)
    else:
        path = src / dataset / "exploratory_predictions.joblib"
        if sha(path) != read_json(src / "validation_complete.json")["predictions"][dataset]:
            raise ValueError("Archived historical validation predictions changed")
        reference = joblib.load(path)
        selected = {
            f: {s: b["predictions"][f"neural/{key}/seed{s}"] for s in cfg["seeds"]}
            for f, b in reference.items()
        }
    if set(groups) != set(reference):
        raise ValueError("Comparison uses unmatched training or historical validation folds")
    for fold, block in groups.items():
        np.testing.assert_array_equal(block["ids"], reference[fold]["ids"])
        np.testing.assert_array_equal(block["y"], reference[fold]["y"])
        block["predictions"][tag] = np.mean([selected[fold][s] for s in cfg["seeds"]], axis=0)


def validate(root, out, archive, tuning_cfg, registry_sha):
    dataset, folder = archive.dataset, archive.path
    path = folder / "validation_predictions.joblib"
    if path.exists():
        return joblib.load(path)
    query_path = folder / "validation_features.joblib"
    if query_path.exists():
        queries = joblib.load(query_path)
    else:
        cohort = Cohort(root, out, dataset, registry=out / "frozen_candidates.json")
        rows = cohort.rows("validation")
        final = joblib.load(archive.checked("final_projection.joblib"))
        groups = np.unique(rows.donors) if dataset == "human" else ["historical_validation"]
        queries = {
            g: project(
                final,
                rows.subset(rows.donors == g) if dataset == "human" else rows,
                cohort,
                tuning_cfg,
                i,
            )
            for i, g in enumerate(groups, 1)
        }
        dump(query_path, queries)
    selected = joblib.load(folder / "corrections_final.joblib")
    checkpoint = archive.forecasts(())["checkpoints"]
    lsi, _ = lsi_floor(archive)
    blocks = {}
    for group, side in queries.items():
        projection = {k: archive.predict(state, side, k) for k, state in checkpoint.items()}
        blocks[group] = predict(
            selected["choices"], selected["states"], side, projection, lsi, archive.cfg["seeds"]
        )
    add_reference(root, dataset, VAL, blocks, archive.cfg)
    dump(path, blocks)
    frozen_json(
        folder / "validation_receipt.json",
        {
            "frozen_registry_sha256": registry_sha,
            "prediction_sha256": sha(path),
            "query_sizes": {k: len(v["ids"]) for k, v in blocks.items()},
            "scope": "historical exploratory validation",
        },
    )
    return blocks


def disaggregate(dataset, section, blocks, genes, cfg):
    if dataset != "mouse":
        return pd.DataFrame()
    tables = []
    for label in sorted(set(np.concatenate([b["labels"] for b in blocks.values()]))):
        grouped = {}
        for f, b in blocks.items():
            keep = b["labels"] == label
            grouped[f] = {
                "y": b["y"][keep],
                "predictions": {m: p[keep] for m, p in b["predictions"].items()},
            }
        tables.append(score(dataset, section, grouped, genes, cfg).assign(population=label))
    return pd.concat(tables, ignore_index=True)


def contrasts(metrics, cfg):
    results = []
    for dataset, area in metrics.groupby("dataset"):
        cols = ["section", "fold", "gene"]
        by_model = area.set_index([*cols, "model"]).r2.unstack()
        observed = sorted(k for k in by_model if k.endswith("/observed"))
        for observed_name in observed:
            kind, family, design, arm = observed_name.split("/")
            baseline = f"{kind}/baseline"
            comparisons = {arm: f"{kind}/{family}/{design}/{arm}" for arm in arms(cfg)[1:]}
            comparisons["baseline"] = baseline
            tag = "reference/gated-global" if dataset == "mouse" else "reference/direct-global"
            if tag in by_model:
                comparisons["direct_fusion"] = tag
            for name, comparison in comparisons.items():
                diff = (by_model[observed_name] - by_model[comparison]).rename("delta_r2")
                results.append(
                    diff.reset_index().assign(
                        dataset=dataset,
                        baseline=kind,
                        family=family,
                        representation=design,
                        contrast=name,
                        observed=observed_name,
                        reference=comparison,
                    )
                )
            for arm, comparison in comparisons.items():
                if arm == "baseline":
                    continue
                diff = (by_model[comparison] - by_model[baseline]).rename("delta_r2")
                results.append(
                    diff.reset_index().assign(
                        dataset=dataset,
                        baseline=kind,
                        family=family,
                        representation=design,
                        contrast=f"{arm}_vs_baseline",
                        observed=comparison,
                        reference=baseline,
                    )
                )
    return pd.concat(results, ignore_index=True)


def panel_summary(archive, contrasts):
    panel = contrasts[(contrasts.dataset == "panel")]
    keys = ["section", "representation", "contrast"]
    by_gene = panel.groupby([*keys, "gene"], as_index=False).delta_r2.mean()
    side = archive.block(())["fit"]
    y = side["y"]
    populations = np.unique(side["labels"])
    contrast = y[side["labels"] == populations[0]].mean(0) - y[
        side["labels"] == populations[1]
    ].mean(0)
    descriptions = pd.DataFrame(
        dict(
            gene=archive.genes,
            mean_expression=y.mean(0),
            detection_fraction=(y > 0).mean(0),
            variance=y.var(0),
            state_contrast=np.abs(contrast) / y.std(0),
        )
    )
    rows = []
    for tags, group in by_gene.groupby(keys):
        if tags[-1] != "baseline":
            continue
        merged = group.merge(descriptions, on="gene", validate="one_to_one")
        for column in descriptions.columns[1:]:
            rho = (
                spearmanr(merged.delta_r2, merged[column]).statistic
                if merged.delta_r2.nunique() > 1
                else np.nan
            )
            rows.append(dict(zip(keys, tags, strict=True)) | dict(characteristic=column, rho=rho))
    pd.DataFrame(rows).to_csv(archive.out / "expanded_panel_associations.csv", index=False)
    by_gene.merge(descriptions, on="gene").to_csv(
        archive.out / "expanded_gene_effects.csv", index=False
    )
    threshold = archive.cfg["gene_practical_delta_r2"]
    return (
        by_gene.groupby(keys)
        .delta_r2.agg(
            n_genes="count",
            mean="mean",
            median="median",
            fraction_positive=lambda v: np.mean(v > 1e-8),
            fraction_ge_001=lambda v: np.mean(v >= threshold),
            p05=lambda v: v.quantile(0.05),
            p95=lambda v: v.quantile(0.95),
        )
        .reset_index()
    )


def access_audit(root, out, archive, val):
    path = archive.path / "cohort_access.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    cohort = Cohort(root, out, archive.dataset)
    external = 0
    for record in records:
        name = record["partition"]
        if name not in {"train", "validation"} or set(record["ids"]) != set(cohort.split[name]):
            raise ValueError("Residual run accessed a row outside its authorized roster")
        if name == "validation":
            external += 1
            if record["freeze_sha256"] != sha(out / "frozen_candidates.json"):
                raise ValueError("Historical validation predates the frozen registry")
    if external != int(val):
        raise ValueError("Unexpected number of historical-validation measurement accesses")
    led = read_json(archive.path / "crossfit_audit.json")
    frozen_cv = read_json(archive.path / "trained.json")
    return {
        "crossfit_verified": led["verified"],
        "outer_folds": dict(
            zip(archive.folds, [len(archive.fold_ids[f]) for f in archive.folds], strict=True)
        ),
        "training_only_accesses": len(records) - external,
        "exploratory_accesses": external,
        "human_donor_isolation": archive.dataset == "human",
        "inner_scopes": frozen_cv["inner_scopes"],
        "procedures": frozen_cv["procedures"],
        "protected_measurement_accesses": 0,
    }


def finish(root, out, cfg, *, evaluate):
    torch.set_num_threads(1)
    freeze(root, out, cfg)
    registry_sha = sha(out / "frozen_candidates.json")
    journal = out / "validation_started.json"
    if evaluate and not journal.exists():
        with journal.open("x") as handle:
            json.dump(
                dict(frozen_registry_sha256=registry_sha, utc=datetime.now(UTC).isoformat()),
                handle,
                indent=2,
            )
    if journal.exists() and read_json(journal)["frozen_registry_sha256"] != registry_sha:
        raise ValueError("Frozen candidate file changed after exploratory access")
    if not evaluate and (out / "validation_complete.json").exists():
        receipt = read_json(out / "validation_complete.json")
        if receipt["frozen_registry_sha256"] != registry_sha or any(
            sha(out / f"{d}/validation_predictions.joblib") != digest
            for d, digest in receipt["predictions"].items()
        ):
            raise ValueError("Exploratory evidence changed")
    metrics, populations, audits = [], [], {}
    tuning = read_json(root / "results/final_tuning/search_protocol.json")["config"]["search"]
    for dataset in DATASETS:
        archive = Archives(root, out, dataset, cfg)
        cv = joblib.load(archive.path / "cv_predictions.joblib")
        for fold, block in cv.items():
            np.testing.assert_array_equal(block["ids"], archive.roster["folds"][fold])
        add_reference(root, dataset, CV, cv, cfg)
        data = {CV: cv}
        if evaluate or (archive.path / "validation_predictions.joblib").exists():
            data[VAL] = validate(root, out, archive, tuning, registry_sha)
        for section, blocks in data.items():
            metrics.append(score(dataset, section, blocks, archive.genes, cfg))
            populations.append(disaggregate(dataset, section, blocks, archive.genes, cfg))
        audits[dataset] = access_audit(root, out, archive, VAL in data)
        if dataset == "panel":
            panel = archive
    scores = pd.concat(metrics, ignore_index=True)
    summary, per_fold = aggregate(scores)
    effects = contrasts(scores, cfg)
    pop = pd.concat(populations, ignore_index=True)
    keys = ["dataset", "section", "baseline", "family", "representation", "contrast"]
    fold = effects.groupby([*keys, "fold"], as_index=False).delta_r2.mean()
    stability = (
        fold.groupby(keys)
        .delta_r2.agg(
            mean="mean",
            fold_sd="std",
            min_fold="min",
            max_fold="max",
            positive_folds=lambda z: int((z > 1e-8).sum()),
            n_folds="count",
        )
        .reset_index()
    )
    panel_table = panel_summary(panel, effects)
    for name, table in (
        ("performance", summary),
        ("per_fold_donor_metrics", per_fold),
        ("paired_contrast_stability", stability),
        ("expanded_panel_summary", panel_table),
    ):
        table.to_csv(out / f"{name}.csv", index=False)
    scores.to_parquet(out / "gene_wise_metrics.parquet", index=False)
    effects.to_parquet(out / "matched_effects.parquet", index=False)
    pop.to_parquet(out / "mouse_population_sensitivity.parquet", index=False)
    atomic_json(
        out / "reproducibility_audit.json",
        {
            "datasets": audits,
            "independent_metric_rows": len(scores) + len(pop),
            "independent_metric_oracle": "scikit-learn MSE and R²",
            "historic_artifacts": "existing file identity and seal digest checks",
            "frozen_registry_sha256": registry_sha,
        },
    )
    from cisreg.final_residual.report import render

    render(root, out, summary, stability, panel_table, fold, cfg)
    if evaluate:
        frozen_json(
            out / "validation_complete.json",
            {
                "frozen_registry_sha256": registry_sha,
                "predictions": {
                    d: sha(out / d / "validation_predictions.joblib") for d in DATASETS
                },
            },
        )
    print(f"Verified final residual experiment written to {out}", flush=True)
