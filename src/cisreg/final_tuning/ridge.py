"""Nested ridge and sparse ATAC searches on immutable fold features."""

import itertools
import time

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from cisreg.final_tuning.features import dump, read_json
from cisreg.models.phase13_ridge import RidgePath

HISTORICAL_ALPHA = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]


def designs(dataset, cfg):
    models = {
        "rna": "rna",
        "depth": "depth",
        "global-rna": "rna",
        "global": "depth",
        "promoter": "depth",
        "local": "depth",
        "aggregate": "depth",
    }
    if dataset != "panel":
        models.update({"promoter-rna": "rna", "local-rna": "rna", "aggregate-rna": "rna"})
    for kind, seeds in (("perm", cfg["permutation_seeds"]), ("random", cfg["random_peak_seeds"])):
        models.update(
            {
                f"{family}-{kind}-{s}": "depth"
                for family in ("global", "local", "aggregate")
                for s in seeds
            }
        )
    return models


def modalities(side, model, baseline, gene=None, lsi=30):
    rna = side["rna"]
    if baseline == "depth":
        rna = np.column_stack([rna, side["depth"]])
    name = model.split("-")[0]
    if name in {"rna", "depth", "capacity"}:
        return rna, ()
    if name == "global":
        atac = side["lsi"]
        if "-perm-" in model:
            atac = atac[side["permutations"][int(model.rsplit("-", 1)[1])]]
        if "-random-" in model:
            atac = side["random"][int(model.rsplit("-", 1)[1])]
        return rna, (atac[:, :lsi],)
    spec = side["local"][gene]
    p, d = spec["promoter"], spec["distal"]
    if "-perm-" in model:
        indices = side["permutations"][int(model.rsplit("-", 1)[1])]
        p, d = p[indices], d[indices]
    if "-random-" in model:
        p, d = spec["controls"][int(model.rsplit("-", 1)[1])]
    if name == "promoter":
        return rna, (p,)
    if name == "aggregate" and d.shape[1]:
        w = spec["weights"]
        d = (d @ (w / w.sum()))[:, None]
    return rna, (p, d)


def metric(y, pred, floor=0):
    """Negative R2 is valid. Undefined responses remain NaN."""
    mse = np.mean(np.square(pred - y), axis=-2)
    var = np.var(y, axis=-2)
    r2 = 1 - mse / np.where(var > floor, var, np.nan)
    return r2, mse


def registry(model, cfg):
    settings = cfg["ridge"]
    has_atac = model not in {"rna", "depth"}
    common = [("sse", float(10.0**a), 1.0) for a in settings["shared_exponents"]]
    normal = settings["block_rna_exponents"]
    ratios = settings["block_ratio_exponents"] if has_atac else [0]
    block = [
        ("block", float(10.0**a), float(10.0**b)) for a, b in itertools.product(normal, ratios)
    ]
    if has_atac:
        block.extend(("block", float(10.0**a), np.inf) for a in normal)
        step = settings["refine_log_step"]
        block.extend(
            ("block", float(10.0 ** (a + step)), float(10.0 ** (b + step)))
            for a, b in itertools.product((-4, -3, -2, -1, 0), (-1, 1, 3, 4))
        )
    return common + block


class SparseATAC:
    """Profile out ridge-penalized RNA, then fit an elastic-net ATAC block."""

    def __init__(self, x, y, width, rna_penalty=0.05):
        self.scaler = StandardScaler().fit(x)
        z = self.scaler.transform(x)
        self.mean = y.mean(axis=0)
        self.width = width
        self.rna, self.atac = z[:, :width], z[:, width:]
        u, s, vt = svd(self.rna, full_matrices=False, check_finite=False)
        penalty = rna_penalty * len(x)
        shrink = s / (s * s + penalty)
        self.rna_inverse = (vt.T * shrink) @ u.T
        keep = 1 - np.sqrt(penalty / (s * s + penalty))
        centered = y - self.mean
        self.y_centered = centered
        self.y = centered - (u * keep) @ (u.T @ centered)
        self.x = self.atac - (u * keep) @ (u.T @ self.atac)

    def coefficients(self, alpha, ratio):
        model = ElasticNet(
            alpha=alpha, l1_ratio=ratio, max_iter=3000, tol=1e-5, fit_intercept=False
        )
        model.fit(self.x, self.y.ravel())
        beta_a = model.coef_[:, None]
        beta_r = self.rna_inverse @ (self.y_centered - self.atac @ beta_a)
        return np.vstack([beta_r, beta_a])


def specs(model, cfg, dataset):
    result = registry(model, cfg)
    if model.split("-")[0] == "local" and (model != "local-rna"):
        result += [
            ("elastic", a, b)
            for a, b in itertools.product(
                cfg["ridge"]["elastic_alpha"], cfg["ridge"]["elastic_l1_ratio"]
            )
        ]
    return result


def fitted_paths(model, fit, model_x, width, y, n_targets):
    path = RidgePath(model_x, y, width)
    solutions = {}
    for mode in ("sse", "block"):
        pairs = [(a, b) for m, a, b in fit if m == mode]
        if pairs:
            solutions.update({(mode, *key): value for key, value in path.path(pairs, mode).items()})
    if any(m == "elastic" for m, _, _ in fit):
        if n_targets != 1:
            raise ValueError("Elastic net is fitted independently by target")
        enet = SparseATAC(model_x, y, width)
        for m, a, b in fit:
            if m == "elastic":
                coef = enet.coefficients(a, b)
                solutions[m, a, b] = coef, float(np.count_nonzero(coef))
    return path, solutions


def evaluate_path(path, solutions, x, y, candidates, floor):
    z = path.scaler.transform(x)
    n_genes = y.shape[1]
    table = np.empty((len(candidates), n_genes, 2))
    for start in range(0, len(candidates), 12):
        keys = candidates[start : start + 12]
        coef = np.concatenate([solutions[key][0] for key in keys], axis=1)
        predictions = (z @ coef).reshape(len(y), len(keys), n_genes)
        predictions += path.mean
        r2, mse = metric(y, predictions.transpose(1, 0, 2), floor)
        table[start : start + len(keys)] = np.stack([r2, mse], axis=-1)
    return table


def fold_paths(block, models, model_specs, floor, report_fit):
    result = {}
    fit, held = block["fit"], block["held"]
    n_genes = fit["y"].shape[1]
    for model, baseline in models.items():
        candidates = model_specs[model]
        shape = (len(candidates), n_genes, 2)
        tables = {g: np.empty(shape) for g in held}
        training = np.empty(shape) if report_fit else None
        shared = not model.startswith(("local", "promoter", "aggregate"))
        for gene in [None] if shared else range(n_genes):
            cols = slice(None) if shared else slice(gene, gene + 1)
            r, a = modalities(fit, model, baseline, gene)
            x, y = np.column_stack((r, *a)), fit["y"][:, cols]
            path, solutions = fitted_paths(model, candidates, x, r.shape[1], y, y.shape[1])
            for name, side in held.items():
                q_r, q_a = modalities(side, model, baseline, gene)
                query = np.column_stack((q_r, *q_a))
                tables[name][:, cols] = evaluate_path(
                    path, solutions, query, side["y"][:, cols], candidates, floor
                )
            if report_fit:
                training[:, cols] = evaluate_path(path, solutions, x, y, candidates, floor)
        result[model] = (training, tables)
    return result


def one_se(scores, complexity):
    """Given folds by candidates, use the best candidate's fold-level standard error."""
    means = np.nanmean(scores, axis=0)
    if not np.isfinite(means).any():
        return min(range(len(complexity)), key=complexity.__getitem__)
    best = np.nanargmax(means)
    n = np.isfinite(scores[:, best]).sum()
    se = np.nanstd(scores[:, best], ddof=1) / np.sqrt(n) if n > 1 else 0
    eligible = np.flatnonzero(means >= means[best] - se - 1e-12)
    return min(eligible, key=complexity.__getitem__)


def choose(candidates, curves, strategy):
    scores = np.stack(list(curves.values()))
    if strategy == "historical":
        # Historical settings used MSE. Human macro MSE weights donors equally.
        idx = [i for i, (m, a, _) in enumerate(candidates) if m == "sse" and a in HISTORICAL_ALPHA]
        return [candidates[idx[i]] for i in np.argmin(scores[:, idx, :, 1].mean(0), axis=0)]
    mode = dict(shared="sse", common="block", gene="block", sparse="elastic")[strategy]
    idx = [i for i, row in enumerate(candidates) if row[0] == mode]
    compact = [(-candidates[i][2], -candidates[i][1]) for i in idx]
    if strategy == "sparse":
        compact = [(-candidates[i][1] * candidates[i][2], -candidates[i][1]) for i in idx]
    scores = scores[:, idx, :, 0]
    if strategy in {"common", "shared"}:
        selected = candidates[idx[one_se(np.nanmean(scores, axis=2), compact)]]
        return [selected] * scores.shape[2]
    return [candidates[idx[one_se(scores[:, :, gene], compact)]] for gene in range(scores.shape[2])]


def refit(fit, model, baseline, selected):
    shared = not model.startswith(("local", "promoter", "aggregate"))
    states = []
    for gene in [None] if shared else range(len(selected)):
        cols = slice(None) if shared else slice(gene, gene + 1)
        ys = fit["y"][:, cols]
        r, a = modalities(fit, model, baseline, gene)
        x = np.column_stack((r, *a))
        chosen = selected[cols]
        path, solutions = fitted_paths(model, list(set(chosen)), x, r.shape[1], ys, ys.shape[1])
        coef = np.column_stack([solutions[k][0][:, j] for j, k in enumerate(chosen)])
        states.append(
            dict(
                gene=gene,
                mean=path.scaler.mean_,
                scale=path.scaler.scale_,
                coef=coef,
                intercept=path.mean,
                rna_width=r.shape[1],
                selected=chosen,
                df=[solutions[k][1] for k in chosen],
            )
        )
    return states


def predict(states, side, model, baseline):
    outputs = []
    for state in states:
        r, a = modalities(side, model, baseline, state["gene"])
        z = (np.column_stack((r, *a)) - state["mean"]) / state["scale"]
        outputs.append(z @ state["coef"] + state["intercept"])
    return np.column_stack(outputs)


def diagnosis(fitted, genes):
    offset = 0
    for state in fitted:
        w = state["rna_width"]
        for i, key in enumerate(state["selected"]):
            beta_r, beta_a = state["coef"][:w, i], state["coef"][w:, i]
            yield dict(
                gene=genes[offset],
                objective=key[0],
                penalty=key[1],
                ratio_or_l1=key[2],
                rna_norm=np.linalg.norm(beta_r),
                atac_norm=np.linalg.norm(beta_a),
                atac_nonzero=np.count_nonzero(np.abs(beta_a) > 1e-8),
                n_atac=len(beta_a),
                effective_df=state["df"][i],
            )
            offset += 1


def report_paths(path, models, fold_names, outer, model_specs, genes):
    idx = pd.MultiIndex.from_product(
        [fold_names, range(len(genes))], names=["fold", "gene_index"]
    ).to_frame(index=False)
    tables = []
    for model in models:
        candidates = model_specs[model]
        for i, (mode, a, b) in enumerate(candidates):
            fit = np.concatenate([outer[f][model][0][i] for f in fold_names])
            cv = np.concatenate([outer[f][model][1][f][i] for f in fold_names])
            tables.append(
                idx.assign(
                    model=model,
                    objective=mode,
                    penalty=a,
                    ratio_or_l1=b,
                    train_r2=fit[:, 0],
                    train_mse=fit[:, 1],
                    cv_r2=cv[:, 0],
                    cv_mse=cv[:, 1],
                )
            )
    frame = pd.concat(tables, ignore_index=True)
    frame["gene"] = np.asarray(genes)[frame.pop("gene_index").to_numpy()]
    frame.to_parquet(path / "ridge_search_history.parquet", index=False)


def search(path, dataset, cfg):
    done = path / "ridge_selected.joblib"
    if done.exists():
        return
    start = time.perf_counter()
    roster = read_json(path / "folds.json")
    genes, folds = roster["genes"], list(roster["folds"])
    models = designs(dataset, cfg)
    model_specs = {model: specs(model, cfg, dataset) for model in models}
    floor = cfg["variance_floor_human"] if dataset == "human" else 0
    outer, inner = {}, {}
    for names in itertools.chain(((f,) for f in folds), itertools.combinations(folds, 2)):
        key = "+".join(names)
        cache = path / f"ridge_paths_{key}.joblib"
        if cache.exists():
            curves = joblib.load(cache)
        else:
            scope = joblib.load(path / f"features_{key}.joblib")
            curves = fold_paths(scope, models, model_specs, floor, len(names) == 1)
            dump(cache, curves)
        if len(names) == 1:
            outer[key] = curves
        else:
            inner[key] = curves
        print(f"{dataset} {key}: ridge paths ready", flush=True)
    report_paths(path, models, folds, outer, model_specs, genes)
    final = joblib.load(path / "features_final.joblib")["fit"]
    checkpoints, predictions, diagnostics, selections = {}, {}, [], {}
    for fold in folds:
        scope = joblib.load(path / f"features_{fold}.joblib")
        side = scope["held"][fold]
        predictions[fold] = dict(ids=side["ids"], y=side["y"], predictions={})
        for model, baseline in models.items():
            curves = {
                g: inner["+".join(sorted((fold, g)))][model][1][g] for g in folds if g != fold
            }
            for strategy in strategies(model, model_specs):
                selected = choose(model_specs[model], curves, strategy)
                fitted = refit(scope["fit"], model, baseline, selected)
                key = f"{model}/{strategy}"
                yhat = predict(fitted, side, model, baseline)
                predictions[fold]["predictions"][key] = yhat
                diagnostics.extend(
                    item | {"fold": fold, "model": key} for item in diagnosis(fitted, genes)
                )
    for model, baseline in models.items():
        curves = {f: outer[f][model][1][f] for f in folds}
        for strategy in strategies(model, model_specs):
            selected = choose(model_specs[model], curves, strategy)
            key = f"{model}/{strategy}"
            fitted = refit(final, model, baseline, selected)
            checkpoints[key] = fitted
            selections[key] = selected
            diagnostics.extend(
                item | {"fold": "final", "model": key} for item in diagnosis(fitted, genes)
            )
    pd.DataFrame(diagnostics).to_parquet(path / "ridge_coefficients.parquet", index=False)
    dump(path / "ridge_cv_predictions.joblib", predictions)
    fits = sum(len(m) * len(genes) for m in model_specs.values())
    dump(
        done,
        {
            "models": models,
            "selections": selections,
            "specs": model_specs,
            "checkpoints": checkpoints,
            "path_candidate_gene_fits": fits * (len(outer) + len(inner)),
            "refit_gene_fits": len(genes) * len(selections) * (len(folds) + 1),
            "elapsed_seconds": time.perf_counter() - start,
        },
    )
    print(f"{dataset}: nested ridge selection finished", flush=True)


def strategies(model, model_specs):
    names = ["shared", "common", "gene"]
    if model in {"rna", "depth", "global-rna", "global"}:
        names.append("historical")
    if any(key[0] == "elastic" for key in model_specs[model]):
        names.append("sparse")
    return names
