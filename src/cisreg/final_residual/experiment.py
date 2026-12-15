"""Nested inner selection and outer evaluation of residual corrections."""

import itertools
import time

import joblib
import numpy as np
import pandas as pd

from cisreg.data.phase10_inputs import sha
from cisreg.final_residual import correction as c
from cisreg.final_residual.baselines import block_name
from cisreg.final_tuning.features import dump, frozen_json
from cisreg.final_tuning.ridge import metric


def designs(archive):
    for kind in archive.kinds:
        for design, arm in itertools.product(
            archive.cfg["linear_representations"], c.arms(archive.cfg)
        ):
            yield (kind, "linear", design, arm)
    if archive.dataset != "panel":
        kind = archive.settings["primary"]
        design = archive.cfg["nonlinear"]["representation"]
        for arm in c.arms(archive.cfg):
            yield (kind, "nonlinear", design, arm)


def lsi_floor(archive):
    cfg = archive.cfg
    return (
        cfg["global_lsi"][archive.dataset],
        cfg["variance_floor_human"] if archive.dataset == "human" else 0.0,
    )


def inner_search(archive, excluded, roster):
    path = archive.path / f"inner_{block_name(excluded)}.joblib"
    if path.exists():
        return joblib.load(path)
    start = time.perf_counter()
    data = archive.block(excluded)
    fit, held = data["fit"], data["held"]
    cfg = archive.cfg
    lsi, floor = lsi_floor(archive)
    yrna = archive.forecasts(excluded)["predictions"]
    residuals = {k: archive.residuals(excluded, k) for k in archive.kinds}
    results, epochs, learning = {}, {}, {}
    for key in roster:
        k, family, design, arm = key
        r, _ = residuals[k]
        if family == "linear":
            results[key] = c.linear_evaluate(fit, held, r, yrna[k], design, arm, cfg, lsi, floor)
            continue
        predictions = {f: [] for f in held}
        epochs[key], learning[key] = {}, {}
        for seed in cfg["seeds"]:
            forecasts, curves = c.nonlinear_fit(
                fit, held, r, yrna[k], arm, cfg["nonlinear"], seed, lsi
            )
            learning[key][seed] = curves
            for fold, (_, epoch, forecast) in forecasts.items():
                epochs[key].setdefault(fold, {})[seed] = epoch
                predictions[fold].append(forecast)
        results[key] = {}
        alpha = np.asarray(cfg["alpha"])
        for fold, side in held.items():
            mean = np.mean(predictions[fold], axis=0)
            results[key][fold] = np.column_stack(
                [
                    c.candidate_delta(y, b, a[:, None], alpha, floor)
                    for y, b, a in zip(side["y"].T, yrna[k][fold].T, mean.T, strict=True)
                ]
            )
    record = {
        "effects": results,
        "epochs": epochs,
        "curves": learning,
        "crossfit": {k: v[1] for k, v in residuals.items()},
        "seconds": time.perf_counter() - start,
    }
    dump(path, record)
    print(f"{archive.dataset} {block_name(excluded)}: paired inner search complete", flush=True)
    return record


def selected_candidates(archive, excluded, inner, roster):
    output = {}
    queries = [f for f in archive.folds if f not in excluded]
    cfg = archive.cfg
    for key in roster:
        k, family, _, _ = key
        curves = [inner[tuple(sorted((*excluded, f)))]["effects"][key][f] for f in queries]
        effects = np.stack([np.nanmean(row, axis=1) for row in curves])
        grid = (
            c.linear_grid(cfg)
            if family == "linear"
            else [("nonlinear", cfg["nonlinear"]["weight_decay"], 0.0, a) for a in cfg["alpha"]]
        )
        selected = c.select(effects, grid)
        output[key] = dict(
            candidate=grid[selected],
            selection_mean=float(effects[:, selected].mean()),
            selection_folds=queries,
            epochs={},
        )
        if family == "nonlinear":
            for seed in cfg["seeds"]:
                choices = [
                    inner[tuple(sorted((*excluded, f)))]["epochs"][key][f][seed] for f in queries
                ]
                output[key]["epochs"][seed] = int(round(np.median(choices)))
    return output


def refit(archive, excluded, choices):
    train_block = archive.block(excluded)["fit"]
    residuals = {k: archive.residuals(excluded, k)[0] for k in archive.kinds}
    cfg = archive.cfg
    lsi, _ = lsi_floor(archive)
    states, curves = {}, {}
    for key, settings in choices.items():
        k, family, design, arm = key
        candidate = settings["candidate"]
        r = residuals[k]
        if family == "linear":
            states[key] = c.linear_refit(train_block, r, design, arm, candidate, lsi)
        elif candidate[-1]:
            states[key], curves[key] = {}, {}
            for seed in cfg["seeds"]:
                state, learning = c.nonlinear_fit(
                    train_block,
                    {},
                    r,
                    {},
                    arm,
                    cfg["nonlinear"],
                    seed,
                    lsi,
                    fixed_epochs=settings["epochs"][seed],
                )
                states[key][seed] = state
                curves[key][seed] = learning
        else:
            states[key] = {}
    return states, curves


def predict(choices, states, query, baseline, lsi, seeds):
    forecasts = {f"{kind}/baseline": pred for kind, pred in baseline.items()}
    for key, choice in choices.items():
        k, family, _, _ = key
        name = "/".join(key)
        base = baseline[k]
        strength = choice["candidate"][-1]
        if family == "linear":
            state = states[key]
            forecasts[name] = (
                base + strength * c.linear_predict(state, query, lsi) if strength else base
            )
        elif strength:
            for seed in seeds:
                correction = c.nonlinear_predict(states[key][seed], query, lsi)
                forecasts[f"{name}/seed{seed}"] = base + strength * correction
            forecasts[name] = np.mean([forecasts[f"{name}/seed{s}"] for s in seeds], axis=0)
        else:
            forecasts[name] = base
            forecasts.update({f"{name}/seed{s}": base for s in seeds})
        if not strength:
            np.testing.assert_array_equal(forecasts[name], base)
    return dict(ids=query["ids"], labels=query["labels"], y=query["y"], predictions=forecasts)


def diagnostics(archive, excluded, choices, states, predictions=None):
    fold = block_name(excluded)
    lsi, _ = lsi_floor(archive)
    fit = archive.block(excluded)["fit"]
    reference = archive.forecasts(excluded)["predictions"]
    for key, chosen in choices.items():
        kind, family, design, arm = key
        name = "/".join(key)
        state = states[key]
        method, penalty, ratio, alpha = chosen["candidate"]
        if predictions is None:
            if family == "linear":
                applied = alpha * c.linear_predict(state, fit, lsi)
            elif alpha:
                applied = alpha * np.mean(
                    [c.nonlinear_predict(s, fit, lsi) for s in state.values()], axis=0
                )
            else:
                applied = np.zeros_like(fit["y"])
        else:
            applied = predictions["predictions"][name] - reference[kind][fold]
        for i, gene in enumerate(archive.genes):
            coef = state["models"][i][1] if family == "linear" else np.array([])
            yield dict(
                fold=fold,
                model=name,
                gene=gene,
                method=method,
                penalty=penalty,
                l1_ratio=ratio,
                alpha=alpha,
                n_features=c.features(fit, design, arm, i, lsi).shape[1],
                coefficient_norm=np.linalg.norm(coef) if family == "linear" else np.nan,
                effective_coefficient_norm=alpha * np.linalg.norm(coef)
                if family == "linear"
                else np.nan,
                nonzero_coefficients=int(np.sum(abs(coef) > 1e-8))
                if family == "linear"
                else np.nan,
                rms_correction=float(np.sqrt(np.mean(applied[:, i] ** 2))),
                bias=float(applied[:, i].mean()),
            )


def provenance(archive, excluded):
    lsi, floor = lsi_floor(archive)
    block = archive.block(excluded)
    fit = block["fit"]
    oof, report = {}, []
    for kind in archive.kinds:
        residual, paths = archive.residuals(excluded, kind)
        oof[kind] = paths
        in_pred = archive.forecasts(excluded)["predictions"][kind]["in_sample"]
        _, mse_fit = metric(fit["y"], in_pred, floor)
        _, mse_oof = metric(fit["y"], fit["y"] - residual, floor)
        for i, gene in enumerate(archive.genes):
            report.append(
                dict(
                    fold=block_name(excluded),
                    kind=kind,
                    gene=gene,
                    oof_mean=residual[:, i].mean(),
                    oof_sd=residual[:, i].std(),
                    oof_mse=mse_oof[i],
                    refit_in_sample_mse=mse_fit[i],
                    refit_in_sample_sd=(fit["y"] - in_pred)[:, i].std(),
                )
            )
    shifts, links = {}, []
    for name, side in [("fit", fit), *block["held"].items()]:
        shifts[name] = {}
        for seed, source in side["permutations"].items():
            np.testing.assert_array_equal(np.sort(source), np.arange(len(side["ids"])))
            np.testing.assert_array_equal(side["donors"], side["donors"][source])
            np.testing.assert_array_equal(side["strata"], side["strata"][source])
            shifts[name][str(seed)] = int(np.count_nonzero(np.arange(len(source)) != source))
    for key in designs(archive):
        _, _, design, arm = key
        if arm != "observed":
            continue
        for i, gene in enumerate(archive.genes):
            observed = c.features(fit, design, arm, i, lsi)
            for counterpart in c.arms(archive.cfg)[1:]:
                comparison = c.features(fit, design, counterpart, i, lsi)
                if observed.shape != comparison.shape:
                    raise ValueError("The matched control changes input capacity")
            links.append(dict(gene=gene, design=design, observed_features=observed.shape[1]))
    ledger = dict(
        scope=block_name(excluded),
        training_ids=fit["ids"].tolist(),
        crossfits=oof,
        permuted_rows=shifts,
        matched_dimensions=links,
    )
    return ledger, report


def logs(archive, inner, outer_curves):
    stage_rows, learning = [], []
    for excluded, result in inner.items():
        scope = block_name(excluded)
        for key, folds in result["effects"].items():
            grid = (
                c.linear_grid(archive.cfg)
                if key[1] == "linear"
                else [
                    ("nonlinear", archive.cfg["nonlinear"]["weight_decay"], 0.0, a)
                    for a in archive.cfg["alpha"]
                ]
            )
            for fold, score in folds.items():
                for i, (method, penalty, ratio, alpha) in enumerate(grid):
                    stage_rows.append(
                        dict(
                            scope=scope,
                            query=fold,
                            model="/".join(key),
                            method=method,
                            penalty=penalty,
                            l1_ratio=ratio,
                            alpha=alpha,
                            mean_delta_r2=np.nanmean(score[i]),
                            median_delta_r2=np.nanmedian(score[i]),
                        )
                    )
        for key, trajectories in result["curves"].items():
            for seed, curve in trajectories.items():
                for epoch, loss, val in curve:
                    learning.extend(
                        dict(
                            scope=scope,
                            query=fold,
                            model="/".join(key),
                            seed=seed,
                            epoch=epoch,
                            residual_train_loss=loss,
                            hold_mse_z=mse,
                        )
                        for fold, mse in val.items()
                    )
    for scope, curves in outer_curves.items():
        for key, seed_curves in curves.items():
            for seed, rows in seed_curves.items():
                learning.extend(
                    dict(
                        scope=scope,
                        query="",
                        model="/".join(key),
                        seed=seed,
                        epoch=epoch,
                        residual_train_loss=loss,
                        hold_mse_z=np.nan,
                    )
                    for epoch, loss, _ in rows
                )
    pd.DataFrame(stage_rows).to_parquet(archive.path / "inner_search.parquet", index=False)
    if learning:
        pd.DataFrame(learning).to_parquet(archive.path / "learning_curves.parquet", index=False)


def train(archive):
    done = archive.path / "trained.json"
    if done.exists():
        return
    start = time.perf_counter()
    roster = list(designs(archive))
    inner = {
        s: inner_search(archive, s, roster)
        for n in (1, 2)
        for s in itertools.combinations(archive.folds, n)
    }
    verified, distribution, cv, diags, outer_curves = {}, [], {}, [], {}
    lsi, _ = lsi_floor(archive)
    chosen, fitted = {}, {}
    for excluded in [*((f,) for f in archive.folds), ()]:
        name = block_name(excluded)
        cache = archive.path / f"corrections_{name}.joblib"
        if cache.exists():
            record = joblib.load(cache)
        else:
            choices = selected_candidates(archive, excluded, inner, roster)
            states, curves = refit(archive, excluded, choices)
            prediction = None
            if excluded:
                query = archive.block(excluded)["held"][name]
                baseline = {
                    k: v[name] for k, v in archive.forecasts(excluded)["predictions"].items()
                }
                prediction = predict(choices, states, query, baseline, lsi, archive.cfg["seeds"])
            record = dict(
                choices=choices,
                states=states,
                curves=curves,
                prediction=prediction,
                diagnostics=list(diagnostics(archive, excluded, choices, states, prediction)),
            )
            dump(cache, record)
        chosen[name], fitted[name] = record["choices"], record["states"]
        diags.extend(record["diagnostics"])
        outer_curves[name] = record["curves"]
        if excluded:
            cv[name] = record["prediction"]
        verified[name], row = provenance(archive, excluded)
        distribution.extend(row)
        print(f"{archive.dataset} {name}: outer correction refit complete", flush=True)
    checked_inner = {block_name(scope): record["crossfit"] for scope, record in inner.items()}
    frozen_json(
        archive.path / "crossfit_audit.json",
        {
            "outer_and_final": verified,
            "inner_search": checked_inner,
            "verified": True,
            "fitting_partition": "training only",
            "donor_isolation": archive.dataset == "human",
        },
    )
    pd.DataFrame(distribution).to_csv(archive.path / "residual_distribution.csv", index=False)
    pd.DataFrame(diags).to_parquet(archive.path / "correction_diagnostics.parquet", index=False)
    logs(archive, inner, outer_curves)
    dump(archive.path / "cv_predictions.joblib", cv)
    choices = {
        fold: {
            "/".join(k): v | {"epochs": {str(seed): epoch for seed, epoch in v["epochs"].items()}}
            for k, v in models.items()
        }
        for fold, models in chosen.items()
    }
    # JSON-roundtrip removes tuples so resumed freezes compare with the disk record.
    for models in choices.values():
        for selection in models.values():
            selection["candidate"] = list(selection["candidate"])
    frozen_json(archive.path / "choices.json", choices)
    files = [
        "choices.json",
        "corrections_final.joblib",
        "cv_predictions.joblib",
        "crossfit_audit.json",
        "correction_diagnostics.parquet",
        "rna_baselines.json",
        "rna_predictions_final.joblib",
    ]
    frozen_json(
        done,
        {
            "sha256": {f: sha(archive.path / f) for f in files},
            "seconds": time.perf_counter() - start,
            "inner_scopes": len(inner),
            "procedures": len(roster),
            "inner_pair_score_seconds": sum(d["seconds"] for d in inner.values()),
        },
    )
