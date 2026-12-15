"""Freeze, score, independently verify, and summarize the tuning campaign."""

import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score

from cisreg.data.phase10_inputs import sha
from cisreg.final_tuning import neural, ridge
from cisreg.final_tuning.features import (
    DATASETS,
    Cohort,
    atomic_json,
    dump,
    frozen_json,
    project,
    read_json,
)


def cv_predictions(path, dataset, cfg):
    roster = read_json(path / "folds.json")
    ridge_cv = joblib.load(path / "ridge_cv_predictions.joblib")
    for fold, data in ridge_cv.items():
        np.testing.assert_array_equal(data["ids"], roster["folds"][fold])
    if dataset != "panel":
        for model, folded in joblib.load(path / "neural_cv_predictions.joblib").items():
            for fold, seeds in folded.items():
                if set(seeds) != set(cfg["neural_seeds"]):
                    raise ValueError("Neural seed ensemble is incomplete")
                predictions = ridge_cv[fold]["predictions"]
                for seed, prediction in seeds.items():
                    predictions[f"neural/{model}/seed{seed}"] = prediction
                predictions[f"neural/{model}/ensemble"] = np.mean(list(seeds.values()), axis=0)
    return ridge_cv


def score(dataset, section, predictions, genes, cfg):
    floor = cfg["variance_floor_human"] if dataset == "human" else 0
    result = []
    for fold, block in predictions.items():
        y = block["y"]
        for model, pred in block["predictions"].items():
            r2, mse = ridge.metric(y, pred, floor)
            other_mse = mean_squared_error(y, pred, multioutput="raw_values")
            other_r2 = r2_score(y, pred, multioutput="raw_values")
            other_r2[np.var(y, axis=0) <= floor] = np.nan
            np.testing.assert_allclose(mse, other_mse, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(r2, other_r2, rtol=1e-10, atol=1e-12)
            result.append(
                pd.DataFrame(
                    dict(
                        dataset=dataset,
                        section=section,
                        fold=fold,
                        model=model,
                        gene=genes,
                        r2=r2,
                        mse=mse,
                        n=len(y),
                        variance=np.var(y, axis=0),
                    )
                )
            )
    return pd.concat(result, ignore_index=True)


def audit(root, out, dataset):
    path = out / dataset
    roster = read_json(path / "folds.json")
    cohort = Cohort(root, out, dataset)
    original_train = set(cohort.split["train"])
    original_validation = set(cohort.split["validation"])
    fit_folds = {f: set(ids) for f, ids in roster["folds"].items()}
    all_fit = set().union(*fit_folds.values())
    if sum(map(len, fit_folds.values())) != len(all_fit) or not all_fit <= original_train:
        raise ValueError("Train fold cells are duplicated or outside permitted training")
    if all_fit != original_train - set(read_json(path / "train_exclusions.json")):
        raise ValueError("Training membership differs from the documented QC")
    if all_fit & original_validation:
        raise ValueError("Historical validation entered the training folds")
    if dataset == "human":
        for donor, ids in fit_folds.items():
            if set(cohort.meta.loc[list(ids), "DonorNumber"]) != {donor}:
                raise ValueError("A human donor entered another donor's fold")
    else:
        if any(
            {roster["labels"][cell] for cell in ids} != set(roster["labels"].values())
            for ids in fit_folds.values()
        ):
            raise ValueError("Mouse populations were lost in a fold")
    n_scopes, n_shuffles, n_fixed = 0, 0, 0
    for file in sorted(path.glob("features_*.joblib")):
        block = joblib.load(file)
        scopes = set(block["held_groups"])
        held = set().union(*(fit_folds[g] for g in scopes))
        assert set(block["fit"]["ids"]) == all_fit - held
        assert set(block["fit_groups"]) == set(fit_folds) - scopes
        assert not set(roster["genes"]) & set(block["rna_features"])
        for group, side in block["held"].items():
            assert set(side["ids"]) == fit_folds[group]
        for side in [block["fit"], *block["held"].values()]:
            for source in side["permutations"].values():
                order = np.arange(len(source))
                np.testing.assert_array_equal(np.sort(source), order)
                np.testing.assert_array_equal(side["strata"], side["strata"][source])
                np.testing.assert_array_equal(side["donors"], side["donors"][source])
                n_shuffles += len(source)
                n_fixed += int(np.count_nonzero(source == order))
        n_scopes += 1
    expected = 1 + len(fit_folds) + len(fit_folds) * (len(fit_folds) - 1) // 2
    if n_scopes != expected:
        raise ValueError("Missing frozen preprocessing scopes")
    accessed = [
        json.loads(line) for line in (path / "cohort_access.jsonl").read_text().splitlines()
    ]
    for record in accessed:
        if record["partition"] == "train":
            assert set(record["ids"]) == original_train
        elif record["partition"] == "validation":
            assert set(record["ids"]) == original_validation and record["freeze_sha256"]
        else:
            raise PermissionError("Forbidden measurement access recorded")
    return {
        "training_cells": len(all_fit),
        "training_qc_exclusions": len(original_train) - len(all_fit),
        "training_folds": {f: len(ids) for f, ids in fit_folds.items()},
        "preprocessing_scopes": n_scopes,
        "permuted_row_instances": n_shuffles,
        "singleton_unshuffled_instances": n_fixed,
        "historical_validation_accesses": sum(a["partition"] == "validation" for a in accessed),
        "target_panel_excluded_from_rna_context": True,
        "protected_holdout_accesses": 0,
    }


def aggregate(metrics):
    group = ["dataset", "section", "model"]
    unit = metrics.groupby([*group, "fold"], as_index=False).agg(
        fold_r2=("r2", "mean"), fold_mse=("mse", "mean"), genes=("r2", "count")
    )
    stats = unit.groupby(group, as_index=False).agg(
        mean_r2=("fold_r2", "mean"),
        sd_r2=("fold_r2", "std"),
        min_r2=("fold_r2", "min"),
        max_r2=("fold_r2", "max"),
        mean_mse=("fold_mse", "mean"),
        n_folds=("fold", "size"),
    )
    gene = metrics.groupby([*group, "gene"]).r2.mean().groupby(group).median()
    return stats.merge(gene.rename("median_gene_r2").reset_index(), on=group), unit


def best_model(table, prefix, *, neural_only=False):
    if neural_only:
        q = table.loc[
            table.model.str.startswith(f"neural/{prefix}") & table.model.str.endswith("/ensemble")
        ]
    else:
        q = table.loc[table.model.str.startswith(prefix + "/")]
        if prefix not in {"rna", "depth"}:
            q = q.loc[~q.model.str.endswith("/historical")]
    return q.sort_values(["mean_r2", "model"], ascending=[False, True]).iloc[0].model


def freeze_candidates(out, cv, cfg):
    manifest, chosen = {}, {}
    for dataset in DATASETS:
        path = out / dataset
        ridge_state = joblib.load(path / "ridge_selected.joblib")
        files = [
            "ridge_selected.joblib",
            "ridge_cv_predictions.joblib",
            "folds.json",
            "final_projection.joblib",
        ]
        table = cv.loc[cv.dataset.eq(dataset)]
        decisions = {
            role: best_model(table, model)
            for role, model in (
                ("ridge_rna", "rna"),
                ("ridge_depth", "depth"),
                ("ridge_global", "global"),
                ("ridge_promoter", "promoter"),
                ("ridge_local", "local"),
                ("ridge_aggregate", "aggregate"),
            )
        }
        files += [p.name for p in sorted(path.glob("features_*.joblib"))]
        if dataset != "panel":
            state = joblib.load(path / "neural_selected.joblib")
            files += ["neural_selected.joblib", "neural_cv_predictions.joblib"]
            decisions.update(
                {
                    "mlp_rna": best_model(table, "early/rna/", neural_only=True),
                    "mlp_depth": best_model(table, "early/depth/", neural_only=True),
                    "mlp_global": best_model(table, "early/global/", neural_only=True),
                }
            )
            queries = {
                "best_fusion": [
                    f"neural/{s}/global/ensemble" for s in ("early", "late", "gate", "shrink")
                ],
                "best_structured": [
                    f"neural/{s}/ensemble"
                    for s in state["roster"]
                    if (s.startswith("struct") and "-perm-" not in s and "-random-" not in s)
                ],
            }
            queries["best_standard"] = [
                f"neural/early/{design}/ensemble"
                for design in ("rna", "depth", "global-rna", "global")
            ]
            for key, names in queries.items():
                decisions[key] = (
                    table.loc[table.model.isin(names)]
                    .sort_values(["mean_r2", "model"], ascending=[False, True])
                    .iloc[0]
                    .model
                )
            chosen[dataset] = {
                "roles": decisions,
                "neural": {
                    model: {
                        "candidate": s["candidate"],
                        "fit": s["fit"],
                        "refit_epochs": {str(k): v for k, v in s["refit_epochs"].items()},
                    }
                    for model, s in state["selections"].items()
                },
            }
        else:
            chosen[dataset] = {"roles": decisions}
        for file in files:
            manifest[f"{dataset}/{file}"] = sha(path / file)
        chosen[dataset]["ridge"] = {
            name: [[mode, a, b if np.isfinite(b) else "ATAC excluded"] for mode, a, b in settings]
            for name, settings in ridge_state["selections"].items()
        }
        chosen[dataset]["genes"] = read_json(path / "folds.json")["genes"]
    registry = {
        "selection": "training CV only",
        "candidates": chosen,
        "input_files": manifest,
        "protocol_sha256": sha(out / "search_protocol.json"),
        "seeds": {
            k: cfg[k] for k in ("seed", "neural_seeds", "permutation_seeds", "random_peak_seeds")
        },
    }
    path = out / "frozen_candidates.json"
    frozen_json(path, registry)
    return registry


def validate_inputs(out, registry):
    for name, expected in registry["input_files"].items():
        if sha(out / name) != expected:
            raise ValueError(f"Frozen candidate input changed: {name}")
    if sha(out / "search_protocol.json") != registry["protocol_sha256"]:
        raise ValueError("Frozen protocol changed")


def exploratory(root, out, dataset, cfg):
    folder = out / dataset
    result = folder / "exploratory_predictions.joblib"
    if result.exists():
        return joblib.load(result)
    cohort = Cohort(root, out, dataset, registry=out / "frozen_candidates.json")
    cache = folder / "exploratory_features.joblib"
    if cache.exists():
        data = joblib.load(cache)
    else:
        rows = cohort.rows("validation")
        state = joblib.load(folder / "final_projection.joblib")
        groups = np.unique(rows.donors) if dataset == "human" else ["historical_validation"]
        data = {}
        for i, group in enumerate(groups, 1):
            sub = rows.subset(rows.donors == group) if dataset == "human" else rows
            data[group] = project(state, sub, cohort, cfg, i)
        dump(cache, data)
    models = joblib.load(folder / "ridge_selected.joblib")
    n_state = None if dataset == "panel" else joblib.load(folder / "neural_selected.joblib")
    neural.torch.set_num_threads(1)
    output = {}
    for group, side in data.items():
        predictions = {}
        for model, state in models["checkpoints"].items():
            design = model.split("/")[0]
            predictions[model] = ridge.predict(state, side, design, models["models"][design])
        if n_state is not None:
            for model, state in n_state["checkpoints"].items():
                forecasts = []
                for seed, checkpoint in state.items():
                    value = neural.predict(checkpoint, side)
                    predictions[f"neural/{model}/seed{seed}"] = value
                    forecasts.append(value)
                predictions[f"neural/{model}/ensemble"] = np.mean(forecasts, axis=0)
        output[group] = dict(ids=side["ids"], y=side["y"], predictions=predictions)
    dump(result, output)
    return output


def pairs(dataset, cfg, roles):
    baseline = roles["ridge_depth"]
    for role in ("ridge_global", "ridge_local", "ridge_aggregate", "ridge_promoter"):
        observed = roles[role]
        design, strategy = observed.split("/")
        yield role, observed, baseline, "depth"
        if design != "promoter":
            for kind, key in (("perm", "permutation_seeds"), ("random", "random_peak_seeds")):
                for seed in cfg[key]:
                    control = f"{design}-{kind}-{seed}/{strategy}"
                    yield role, observed, control, f"{kind}-{seed}"
                    yield role, control, baseline, f"{kind}-{seed}-vs-depth"
    if dataset == "panel":
        return
    depth = roles["mlp_depth"]
    for mode in ("early", "late", "gate", "shrink", "struct-fixed", "struct-gate"):
        structure = mode.startswith("struct")
        modal = "aggregate" if structure else "global"
        observed = f"neural/{mode}/{modal}/ensemble"
        reference = "neural/structured-rna/depth/ensemble" if structure else depth
        yield mode, observed, reference, "depth"
        for kind, key in (("perm", "permutation_seeds"), ("random", "random_peak_seeds")):
            for seed in cfg[key]:
                control = f"neural/{mode}/{modal}-{kind}-{seed}/ensemble"
                yield mode, observed, control, f"{kind}-{seed}"
                yield mode, control, reference, f"{kind}-{seed}-vs-depth"
    yield "early", "neural/early/global/ensemble", "neural/early/capacity/ensemble", "capacity"
    yield (
        "promoter",
        "neural/structured-promoter/promoter/ensemble",
        ("neural/structured-rna/depth/ensemble"),
        "depth",
    )


def contrasts(metrics, registry, cfg):
    results = []
    for dataset, area in metrics.groupby("dataset"):
        index = ["section", "fold", "gene"]
        data = area.set_index([*index, "model"]).r2.unstack("model")
        choices = registry["candidates"][dataset]["roles"]
        for family, observed, reference, kind in pairs(dataset, cfg, choices):
            delta = (data[observed] - data[reference]).rename("delta_r2").reset_index()
            results.append(
                delta.assign(
                    dataset=dataset,
                    family=family,
                    observed=observed,
                    reference=reference,
                    comparison=kind,
                )
            )
    return pd.concat(results, ignore_index=True)


def panel_effects(out, deltas, threshold):
    items = deltas[deltas.dataset.eq("panel") & deltas.comparison.eq("depth")]
    per_gene = items.groupby(["section", "family", "gene"], as_index=False).delta_r2.mean()
    train = joblib.load(out / "panel/features_final.joblib")["fit"]
    roster = read_json(out / "panel/folds.json")
    genes = roster["genes"]
    y = train["y"]
    traits = pd.DataFrame(
        dict(
            gene=genes,
            training_variance=y.var(0),
            training_mean=y.mean(0),
            training_detection=(y > 0).mean(0),
        )
    )
    a, b = [y[train["labels"] == label].mean(0) for label in np.unique(train["labels"])]
    traits["absolute_state_contrast"] = np.abs(a - b) / np.maximum(y.std(0), 1e-9)
    data = per_gene.merge(traits, on="gene")
    correlations = []
    for (section, family), values in data.groupby(["section", "family"]):
        for characteristic in traits.columns[1:]:
            if values.delta_r2.nunique() > 1:
                rho = spearmanr(values.delta_r2, values[characteristic]).statistic
                correlations.append(
                    dict(
                        section=section,
                        family=family,
                        characteristic=characteristic,
                        spearman_rho=rho,
                    )
                )
    data.to_csv(out / "expanded_gene_effects.csv", index=False)
    pd.DataFrame(correlations).to_csv(out / "expanded_trait_associations.csv", index=False)
    return (
        data.groupby(["section", "family"])
        .delta_r2.agg(
            genes="count",
            mean="mean",
            median="median",
            fraction_positive=lambda v: np.mean(v > 1e-8),
            fraction_ge_threshold=lambda v: np.mean(v >= threshold),
            q05=lambda v: v.quantile(0.05),
            q95=lambda v: v.quantile(0.95),
        )
        .reset_index()
    )


def computational_summary(out):
    rows = []
    for dataset in DATASETS:
        path = out / dataset
        r = joblib.load(path / "ridge_selected.joblib")
        rows.append(
            dict(
                dataset=dataset,
                stage="ridge candidate-gene solves",
                fits=r["path_candidate_gene_fits"],
                seconds=r["elapsed_seconds"],
            )
        )
        rows.append(
            dict(
                dataset=dataset,
                stage="ridge refit-gene solves",
                fits=r["refit_gene_fits"],
                seconds=np.nan,
            )
        )
        times = [joblib.load(p)["seconds"] for p in path.glob("features_*.joblib")]
        rows.append(
            dict(dataset=dataset, stage="feature fitting", fits=len(times), seconds=sum(times))
        )
        if dataset == "panel":
            continue
        trials = pd.read_parquet(path / "neural_search_history.parquet")
        for phase, phase_rows in trials.groupby("stage"):
            rows.append(
                dict(
                    dataset=dataset,
                    stage=f"neural {phase}",
                    fits=len(phase_rows),
                    seconds=phase_rows.seconds.sum(),
                    failed=phase_rows.failure.ne("").sum(),
                    configurations=len(phase_rows[["model", "candidate"]].drop_duplicates()),
                )
            )
        n = joblib.load(path / "neural_selected.joblib")
        rows.append(
            dict(
                dataset=dataset,
                stage="neural final refits",
                fits=sum(len(r) for r in n["checkpoints"].values()),
                seconds=np.nan,
            )
        )
    return pd.DataFrame(rows)


def write_diagnostics(out, metrics, deltas):
    contrasts = ["dataset", "section", "family", "comparison"]
    pa = deltas.groupby([*contrasts, "fold"], as_index=False).delta_r2.mean()
    stability = pa.groupby(contrasts).delta_r2.agg(
        mean_delta="mean",
        fold_sd="std",
        minimum_fold_delta="min",
        maximum_fold_delta="max",
        positive_folds=lambda v: (v > 0).sum(),
        compared_folds="count",
    )
    stability.to_csv(out / "paired_effect_stability.csv")

    ridge_frames, sensitivities = [], []
    for dataset in DATASETS:
        path = out / dataset
        coefs = pd.read_parquet(path / "ridge_coefficients.parquet")
        joined = coefs.merge(
            metrics[metrics.dataset.eq(dataset) & metrics.section.eq("training_cv")][
                ["model", "fold", "gene", "r2"]
            ],
            on=["model", "fold", "gene"],
            how="left",
        ).assign(dataset=dataset)
        ridge_frames.append(joined)
        if dataset == "panel":
            continue
        state = joblib.load(path / "neural_selected.joblib")
        trials = pd.read_parquet(path / "neural_search_history.parquet")
        trials = trials[trials.stage.eq("broad") & trials.failure.eq("")]
        # Compare levels inside each model and broad-stage fold to remove their mean offsets.
        trials["centered_cv_r2"] = trials.cv_r2 - trials.groupby(["model", "fold"]).cv_r2.transform(
            "mean"
        )
        fields = ["activation", "norm", "optimizer", "batch", "dropout", "lsi", "schedule"]
        for (name, candidate), rows in trials.groupby(["model", "candidate"]):
            family = state["roster"][name][0]
            settings = state["spaces"][family][candidate]
            groups = {k: str(settings[k]) for k in fields}
            groups["max_width"] = str(max(settings["widths"]))
            groups["layers"] = str(len(settings["widths"]))
            groups["lr_band"] = "≤ 0.001" if settings["lr"] <= 0.001 else "> 0.001"
            groups["wd_band"] = "≤ 0.001" if settings["wd"] <= 0.001 else "> 0.001"
            for field, value in groups.items():
                sensitivities.append(
                    dict(
                        dataset=dataset,
                        family=family,
                        parameter=field,
                        level=value,
                        centered_r2=rows.centered_cv_r2.mean(),
                    )
                )
    pd.concat(ridge_frames, ignore_index=True).to_parquet(
        out / "ridge_performance_by_feature_count.parquet", index=False
    )
    frame = pd.DataFrame(sensitivities)
    (
        frame.groupby(["dataset", "family", "parameter", "level"])
        .centered_r2.agg(trial_count="size", mean_centered_cv_r2="mean", sd_centered_cv_r2="std")
        .reset_index()
        .to_csv(out / "neural_hyperparameter_sensitivity.csv", index=False)
    )


def run(root, out, stage, cfg):
    stack, audit_record = [], {}
    for dataset in DATASETS:
        folder = out / dataset
        audit_record[dataset] = audit(root, out, dataset)
        cv = cv_predictions(folder, dataset, cfg)
        genes = read_json(folder / "folds.json")["genes"]
        stack.append(score(dataset, "training_cv", cv, genes, cfg))
    scores = pd.concat(stack, ignore_index=True)
    summary, _ = aggregate(scores)
    registry = freeze_candidates(out, summary, cfg)
    validate_inputs(out, registry)
    if stage == "evaluate" and not (out / "validation_started.json").exists():
        state = {
            "utc": datetime.now(UTC).isoformat(),
            "label": "exploratory historical validation",
            "freeze_sha256": sha(out / "frozen_candidates.json"),
        }
        with (out / "validation_started.json").open("x") as handle:
            json.dump(state, handle, indent=2)
    if (out / "validation_started.json").exists():
        receipt = read_json(out / "validation_started.json")
        assert receipt["freeze_sha256"] == sha(out / "frozen_candidates.json")
        for dataset in DATASETS:
            folder = out / dataset
            if stage == "report" and not (folder / "exploratory_predictions.joblib").exists():
                continue
            data = exploratory(root, out, dataset, cfg)
            stack.append(
                score(
                    dataset,
                    "historical_validation_exploratory",
                    data,
                    registry["candidates"][dataset]["genes"],
                    cfg,
                )
            )
            audit_record[dataset] = audit(root, out, dataset)
    metrics = pd.concat(stack, ignore_index=True)
    summary, per_fold = aggregate(metrics)
    seed_scores = summary[summary.model.str.contains(r"/seed\d+$", regex=True)].copy()
    seed_scores["model"] = seed_scores.model.str.replace(r"/seed\d+$", "", regex=True)
    ensemble_scores = summary[summary.model.str.endswith("/ensemble")].copy()
    ensemble_scores["model"] = ensemble_scores.model.str.removesuffix("/ensemble")
    grouping = ["dataset", "section", "model"]
    ensemble_diff = ensemble_scores[grouping + ["mean_r2"]].merge(
        seed_scores.groupby(grouping, as_index=False).mean_r2.agg(
            mean_single_seed="mean", sd_single_seed="std"
        ),
        on=grouping,
        validate="one_to_one",
    )
    ensemble_diff["ensemble_increment_r2"] = ensemble_diff.mean_r2 - ensemble_diff.mean_single_seed
    ensemble_diff.to_csv(out / "ensemble_effects.csv", index=False)
    deltas = contrasts(metrics, registry, cfg)
    expanded = panel_effects(out, deltas, cfg["panel_practical_delta_r2"])
    compute = computational_summary(out)
    for name, frame in (
        ("performance", summary),
        ("fold_donor_performance", per_fold),
        ("expanded_panel_summary", expanded),
        ("computation", compute),
    ):
        frame.to_csv(out / f"{name}.csv", index=False)
    metrics.to_parquet(out / "gene_wise_metrics.parquet", index=False)
    deltas.to_parquet(out / "matched_atac_effects.parquet", index=False)
    contrast_summary = (
        deltas.groupby(["dataset", "section", "family", "comparison"], as_index=False)
        .delta_r2.agg(["mean", "median", "min", "max", "count"])
        .reset_index(drop=True)
    )
    contrast_summary.to_csv(out / "matched_atac_summary.csv", index=False)
    write_diagnostics(out, metrics, deltas)
    atomic_json(
        out / "leakage_audit.json",
        {
            "datasets": audit_record,
            "metrics_recomputed": len(metrics),
            "independent_metric_check": "sklearn passed",
            "validation_started": (out / "validation_started.json").exists(),
            "historical_integrity": "metadata plus existing Phase 14 seal file hashes",
        },
    )
    history = {}
    for dataset in DATASETS:
        path = out / dataset
        if dataset != "panel":
            history[dataset] = joblib.load(path / "neural_selected.joblib")["spaces"]
    atomic_json(out / "neural_candidate_spaces.json", history)
    atomic_json(
        out / "implementation_sha256.json",
        {
            str(p.relative_to(root)): sha(p)
            for p in sorted((root / "src/cisreg/final_tuning").glob("*.py"))
        },
    )
    from cisreg.final_tuning.report import figures, report

    figures(out, summary, per_fold, deltas, expanded)
    report(root, out, registry, summary, per_fold, expanded, contrast_summary, compute, cfg)
    if stage == "evaluate":
        frozen_json(
            out / "validation_complete.json",
            {
                "registry_sha256": sha(out / "frozen_candidates.json"),
                "predictions": {
                    d: sha(out / d / "exploratory_predictions.joblib") for d in DATASETS
                },
            },
        )
    print(f"Report and audited tables written to {out}", flush=True)
