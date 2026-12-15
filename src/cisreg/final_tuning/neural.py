"""Deterministic, resumable training-CV searches for neural predictors."""

import itertools
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from cisreg.final_tuning.features import dump, read_json
from cisreg.final_tuning.ridge import metric, modalities, one_se

_WORK = None


def init_worker(path):
    global _WORK
    _WORK = path
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


@lru_cache(maxsize=12)
def encoded_scope(path, key):
    return joblib.load(path / f"features_{key}.joblib")


def specs(cfg):
    result = {}
    for design in ("rna", "depth", "global-rna", "global", "capacity"):
        result[f"early/{design}"] = ("standard", "early", design)
    control = [
        *(f"global-perm-{s}" for s in cfg["permutation_seeds"]),
        *(f"global-random-{s}" for s in cfg["random_peak_seeds"]),
    ]
    for mode in ("early", "late", "gate", "shrink"):
        if mode != "early":
            result[f"{mode}/global"] = ("fusion", mode, "global")
        for design in control:
            result[f"{mode}/{design}"] = ("standard" if mode == "early" else "fusion", mode, design)
    result.update(
        {
            "structured-rna/depth": ("structured", "struct-rna", "depth"),
            "structured-promoter/promoter": ("structured", "struct-fixed", "promoter"),
        }
    )
    for mode in ("struct-fixed", "struct-gate"):
        for design in (
            "aggregate",
            *(f"aggregate-perm-{s}" for s in cfg["permutation_seeds"]),
            *(f"aggregate-random-{s}" for s in cfg["random_peak_seeds"]),
        ):
            result[f"{mode}/{design}"] = ("structured", mode, design)
    return result


def candidate_space(family, cfg):
    s = cfg["neural"]
    baseline = dict(
        widths=[64, 32],
        activation="relu",
        dropout=0.1,
        norm="none",
        residual=False,
        lr=0.001,
        wd=0.0001,
        optimizer="adam",
        schedule="none",
        batch=256,
        epochs=70,
        patience=10,
        clip=0.0,
        lsi=30,
        a_width=8,
        d_width=4,
        branch_layers=1,
        a_dropout=0.1,
        a_decay_scale=1.0,
        weight=0.5,
        gate_penalty=0.01,
        correction_penalty=0.1,
    )
    result = [baseline, baseline | {"lr": 0.003}]
    count = s[
        dict(
            standard="standard_random",
            fusion="fusion_random_per_mode",
            structured="structured_random",
        )[family]
    ]
    rng = np.random.default_rng(cfg["seed"] + {"standard": 0, "fusion": 1, "structured": 2}[family])

    def pick(key):
        pool = s[key]
        return pool[int(rng.integers(len(pool)))]

    for _ in range(count):
        layers, width = pick("layers"), pick("widths")
        if family == "structured":
            width = min(width, 128)
        tapered = rng.random() < 0.55
        widths = [max(16, width // (2**i)) if tapered else width for i in range(layers)]
        result.append(
            dict(
                widths=widths,
                activation=pick("activations"),
                dropout=pick("dropout"),
                norm=pick("normalization"),
                residual=bool(rng.integers(2)),
                lr=float(np.exp(rng.uniform(*np.log(s["lr"])))),
                wd=float(10 ** rng.uniform(*s["weight_decay_exponents"])),
                optimizer=pick("optimizers"),
                schedule=pick("schedulers"),
                batch=pick("batches"),
                epochs=pick("epochs"),
                patience=pick("patience"),
                clip=pick("clip"),
                lsi=pick("lsi_components"),
                a_width=pick("branch_widths"),
                d_width=pick("branch_widths"),
                branch_layers=pick("branch_layers"),
                a_dropout=pick("branch_dropout"),
                a_decay_scale=float(10 ** rng.uniform(-1, 1)),
                weight=pick("initial_weight"),
                gate_penalty=pick("gate_penalty"),
                correction_penalty=pick("correction_penalty"),
            )
        )
    return result


class Layer(nn.Module):
    def __init__(self, d_in, d_out, candidate, dropout, allow_batch):
        super().__init__()
        self.linear = nn.Linear(d_in, d_out)
        self.norm = nn.Identity()
        if candidate["norm"] == "layer":
            self.norm = nn.LayerNorm(d_out)
        if candidate["norm"] == "batch" and allow_batch:
            self.norm = nn.BatchNorm1d(d_out)
        self.activation = nn.ReLU() if candidate["activation"] == "relu" else nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.residual = candidate["residual"] and d_in == d_out

    def forward(self, values):
        output = self.dropout(self.activation(self.norm(self.linear(values))))
        return output + values if self.residual else output


def encoder(width, layers, cfg, dropout, *, batch=True):
    return nn.Sequential(
        *(Layer(a, b, cfg, dropout, batch) for a, b in itertools.pairwise([width, *layers]))
    )


class Predictor(nn.Module):
    def __init__(self, shapes, targets, mode, cfg):
        super().__init__()
        r, p, d = shapes
        last = cfg["widths"][-1]
        self.mode = mode
        self.weight = cfg["weight"]
        self.rna = encoder(r + p if mode == "early" else r, cfg["widths"], cfg, cfg["dropout"])
        self.head = nn.Linear(last, targets)
        self.branches = nn.ModuleList()
        self.correction = None
        self.gate = None
        self.scale = None
        if mode in {"late", "gate", "shrink"}:
            a = cfg["a_width"]
            self.branches.append(encoder(p, [a] * cfg["branch_layers"], cfg, cfg["a_dropout"]))
            self.correction = nn.Linear(a, targets, bias=False)
            if mode == "late":
                self.correction = nn.Sequential(
                    nn.Linear(last + a, max(a, 8)),
                    nn.GELU(),
                    nn.Linear(max(a, 8), targets, bias=False),
                )
            if mode == "gate":
                self.gate = nn.Linear(last, targets)
            if mode == "shrink":
                self.scale = nn.Parameter(torch.full((targets,), cfg["weight"]))
        if mode in {"struct-fixed", "struct-gate"}:
            self.branches.extend(
                [
                    encoder(
                        p,
                        [cfg["a_width"]] * cfg["branch_layers"],
                        cfg,
                        cfg["a_dropout"],
                        batch=False,
                    ),
                    encoder(
                        d,
                        [cfg["d_width"]] * cfg["branch_layers"],
                        cfg,
                        cfg["a_dropout"],
                        batch=False,
                    ),
                ]
            )
            # The local branch encoders are shared across targets. Each target has its own head.
            width = cfg["a_width"] + cfg["d_width"]
            self.correction = nn.Parameter(torch.empty(targets, width))
            nn.init.normal_(self.correction, std=0.15 / math.sqrt(width))
            if mode == "struct-gate":
                self.gate = nn.Linear(last, targets)
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(cfg["weight"] / (1 - cfg["weight"])))

    def forward(self, r, a, d):
        z = self.rna(torch.cat((r, a), dim=1) if self.mode == "early" else r)
        y = self.head(z)
        if self.correction is None:
            return y, torch.zeros_like(y), torch.zeros_like(y)
        weight = self.gate(z).sigmoid() if self.gate is not None else self.weight
        if self.mode.startswith("struct-"):
            projected = torch.cat((self.branches[0](a), self.branches[1](d)), dim=-1)
            correction = (projected * self.correction).sum(dim=-1)
            # A gene with no promoter or distal input has no learned additive offset.
            covered = (a.abs().sum(dim=-1) + d.abs().sum(dim=-1)) > 0
            correction = correction * covered
        else:
            projected = self.branches[0](a)
            if self.mode == "late":
                correction = self.correction(torch.cat((z, projected), dim=-1))
            else:
                correction = self.correction(projected)
        if self.scale is not None:
            weight = self.scale
        contribution = correction * weight
        return y + contribution, contribution, torch.ones_like(correction) * weight


def arrays(side, mode, design, cfg):
    baseline = "rna" if design in {"rna", "global-rna"} else "depth"
    rna, additional = modalities(side, design, baseline, 0, cfg["lsi"])
    n, genes = side["y"].shape
    zero = np.zeros((n, 0), dtype=np.float32)
    if design == "capacity":
        # Independent row-index draws, with disjoint streams for disjoint rosters.
        salt = sum(side["ids"][0].encode()) + n * 104729
        additional = (np.random.default_rng(salt).standard_normal((n, cfg["lsi"])),)
    if mode in {"struct-fixed", "struct-gate"}:
        pairs = [modalities(side, design, baseline, i)[1] for i in range(genes)]
        promoter = np.stack([blocks[0] for blocks in pairs], axis=1)
        distal = np.stack(
            [
                blocks[1]
                if len(blocks) > 1 and blocks[1].shape[1]
                else np.zeros((n, 1), dtype=np.float32)
                for blocks in pairs
            ],
            axis=1,
        )
        return rna, promoter, distal
    return rna, additional[0] if additional else zero, zero


def scalers_fit(xs):
    return [StandardScaler().fit(x.reshape(-1, x.shape[-1])) if x.shape[-1] else None for x in xs]


def transformed(xs, scalers):
    return tuple(
        torch.as_tensor(
            scale.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape) if scale else x,
            dtype=torch.float32,
        )
        for x, scale in zip(xs, scalers, strict=True)
    )


def make_batches(n, size, generator):
    count = (n + size - 1) // size
    return torch.tensor_split(torch.randperm(n, generator=generator), count)


def fit(
    fit_side,
    query,
    mode,
    design,
    cfg,
    seed,
    epochs,
    *,
    stop=None,
    keep=False,
    floor=0,
    schedule_epochs=None,
):
    inputs = arrays(fit_side, mode, design, cfg)
    scales = scalers_fit(inputs)
    train_x = transformed(inputs, scales)
    train_y = fit_side["y"]
    center = train_y.mean(0)
    scale = np.maximum(train_y.std(0), 1e-6)
    y = torch.as_tensor((train_y - center) / scale, dtype=torch.float32)
    stop_x = transformed(arrays(stop, mode, design, cfg), scales) if stop else None
    stop_y = torch.as_tensor((stop["y"] - center) / scale, dtype=torch.float32) if stop else None
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1009)
    model = Predictor([x.shape[-1] for x in train_x], y.shape[1], mode, cfg)
    branch = {id(p) for p in model.branches.parameters()}
    regular = [p for p in model.parameters() if id(p) not in branch]
    params = [
        {"params": regular},
        {"params": model.branches.parameters(), "weight_decay": cfg["wd"] * cfg["a_decay_scale"]},
    ]
    optim = torch.optim.Adam if cfg["optimizer"] == "adam" else torch.optim.AdamW
    optimizer = optim(params, lr=cfg["lr"], weight_decay=cfg["wd"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=schedule_epochs or epochs)
        if cfg["schedule"] == "cosine"
        else None
    )
    curves, best_score, best_epoch = [], np.inf, 1
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for batch in make_batches(len(y), cfg["batch"], rng):
            estimate, contribution, gate = model(*(x[batch] for x in train_x))
            error = (estimate - y[batch]).square().mean()
            loss = error
            if mode in {"shrink", "gate", "struct-fixed", "struct-gate"}:
                loss = loss + cfg["correction_penalty"] * contribution.square().mean()
            if model.gate is not None:
                loss = loss + cfg["gate_penalty"] * gate.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg["clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            optimizer.step()
            loss_sum += error.detach().item() * len(batch)
        if scheduler:
            scheduler.step()
        train_loss = loss_sum / len(y)
        if not np.isfinite(train_loss):
            raise FloatingPointError("Nonfinite neural training loss")
        stop_loss = np.nan
        if stop is not None:
            model.eval()
            with torch.inference_mode():
                stop_loss = (model(*stop_x)[0] - stop_y).square().mean().item()
            if stop_loss < best_score - 1e-5:
                best_epoch, best_score = epoch, stop_loss
        curves.append((epoch, train_loss, stop_loss))
        if stop is not None and epoch - best_epoch >= cfg["patience"]:
            break
    if stop is not None:
        return best_epoch, curves
    model.eval()
    with torch.inference_mode():
        fit_p = model(*train_x)[0].numpy() * scale + center
        train_r2, train_mse = metric(train_y, fit_p, floor)
        norm = float(sum(p.square().sum().item() for p in model.parameters()) ** 0.5)
        metrics = dict(
            train_r2=train_r2,
            train_mse=train_mse,
            weight_norm=norm,
            n_parameters=sum(p.numel() for p in model.parameters()),
        )
        if query is not None:
            x = transformed(arrays(query, mode, design, cfg), scales)
            score, contribution, gate = [v.numpy() for v in model(*x)]
            pred = score * scale + center
            val_r2, val_mse = metric(query["y"], pred, floor)
            metrics.update(
                cv_r2=val_r2,
                cv_mse=val_mse,
                contribution=np.sqrt(np.mean((contribution * scale) ** 2, axis=0)),
                gate=np.mean(gate, axis=0),
                prediction=pred if keep else None,
            )
    result = dict(metrics=metrics, curve=curves, epochs=epochs)
    if keep and query is None:
        result["checkpoint"] = dict(
            scales=scales,
            center=center,
            scale=scale,
            mode=mode,
            design=design,
            cfg=cfg,
            weights=model.state_dict(),
            shapes=[x.shape[-1] for x in train_x],
        )
    return result


def predict(checkpoint, query):
    kw = checkpoint
    x = transformed(arrays(query, kw["mode"], kw["design"], kw["cfg"]), kw["scales"])
    model = Predictor(kw["shapes"], len(kw["center"]), kw["mode"], kw["cfg"])
    model.load_state_dict(kw["weights"])
    model.eval()
    with torch.inference_mode():
        return model(*x)[0].numpy() * kw["scale"] + kw["center"]


def trial(job):
    key, stage, i, mode, design, cfg, fold, stop_fold, seed, cap, floor = job
    folder = _WORK / "neural_trials" / key.replace("/", "__") / stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{i:03d}_{fold}_{seed}.joblib"
    if path.exists():
        return joblib.load(path)
    start = time.perf_counter()
    scope = encoded_scope(_WORK, fold)
    fit_side, query = scope["fit"], scope["held"][fold]
    epochs = min(cfg["epochs"], cap) if cap else cfg["epochs"]
    stop_curve = []
    try:
        if stop_fold:
            inner_key = "+".join(sorted((fold, stop_fold)))
            inner = encoded_scope(_WORK, inner_key)
            epochs, stop_curve = fit(
                inner["fit"],
                None,
                mode,
                design,
                cfg,
                seed,
                epochs,
                stop=inner["held"][stop_fold],
                floor=floor,
            )
        answer = fit(
            fit_side,
            query,
            mode,
            design,
            cfg,
            seed,
            epochs,
            keep=stage == "robust",
            floor=floor,
            schedule_epochs=cap or cfg["epochs"],
        )
        answer["stop_curve"] = stop_curve
        answer["failed"] = ""
    except FloatingPointError as exc:
        answer = dict(failed=str(exc))
    answer.update(
        model=key,
        stage=stage,
        candidate=i,
        fold=fold,
        seed=seed,
        seconds=time.perf_counter() - start,
    )
    dump(path, answer)
    return answer


def rank(items, candidates, count, *, ensemble=False, path=None, floor=0):
    ready = [r for r in items if not r["failed"]]
    table = {}
    for (i, fold), rows in itertools.groupby(
        sorted(ready, key=lambda r: (r["candidate"], r["fold"])),
        key=lambda r: (r["candidate"], r["fold"]),
    ):
        rows = list(rows)
        if ensemble:
            truth = encoded_scope(path, fold)["held"][fold]["y"]
            p = np.mean([r["metrics"]["prediction"] for r in rows], axis=0)
            value = np.nanmean(metric(truth, p, floor)[0])
        else:
            value = np.mean([np.nanmean(r["metrics"]["cv_r2"]) for r in rows])
        table[i, fold] = value
    ids = sorted({r["candidate"] for r in items})
    folds = sorted({r["fold"] for r in items})
    # A survivor needs all of the scheduled folds and seeds.
    eligible = [
        i
        for i in ids
        if all((i, f) in table for f in folds)
        and sum(r["candidate"] == i for r in ready) == sum(r["candidate"] == i for r in items)
    ]
    scores = np.array([[table[i, f] for i in eligible] for f in folds])
    order = np.argsort(-scores.mean(0), kind="stable")
    if ensemble:
        complexity = [(sum(candidates[i]["widths"]), -candidates[i]["wd"]) for i in eligible]
        return [eligible[one_se(scores, complexity)]]
    return [eligible[i] for i in order[:count]]


def launch(pool, key, stage, ids, mode, design, candidates, folds, seeds, cap, floor, *, stopping):
    jobs = []
    for i, fold, seed in itertools.product(ids, folds, seeds):
        next_fold = folds[(folds.index(fold) + 1) % len(folds)] if stopping else None
        jobs.append((key, stage, i, mode, design, candidates[i], fold, next_fold, seed, cap, floor))
    return list(pool.map(trial, jobs, chunksize=1))


def summarize(path, items):
    per_trial, per_gene, curve_data = [], [], []
    for row in items:
        keys = "model", "stage", "candidate", "fold", "seed"
        identity = {k: row[k] for k in keys}
        summary = identity | {"seconds": row["seconds"], "failure": row["failed"]}
        if not row["failed"]:
            m = row["metrics"]
            summary.update(
                epochs=row["epochs"], weight_norm=m["weight_norm"], n_parameters=m["n_parameters"]
            )
            for tag in ("train_r2", "train_mse", "cv_r2", "cv_mse", "contribution", "gate"):
                summary[tag] = np.nanmean(m[tag])
            per_gene.extend(
                identity
                | {
                    k: m[k][g]
                    for k in ("cv_r2", "cv_mse", "train_r2", "train_mse", "contribution", "gate")
                }
                | {"gene_index": g}
                for g in range(len(m["cv_r2"]))
            )
            for curve, label in ((row["curve"], "refit"), (row["stop_curve"], "early_stop")):
                curve_data.extend(
                    identity | {"epoch": e, "train_mse_z": tr, "stop_mse_z": q, "curve": label}
                    for e, tr, q in curve
                )
        per_trial.append(summary)
    return pd.DataFrame(per_trial), pd.DataFrame(per_gene), pd.DataFrame(curve_data)


def search(path, dataset, cfg):
    if dataset == "panel":
        raise ValueError("The 250-gene campaign is ridge-first")
    complete = path / "neural_selected.joblib"
    if complete.exists():
        return
    floor = cfg["variance_floor_human"] if dataset == "human" else 0
    folds = list(read_json(path / "folds.json")["folds"])
    seeds = cfg["neural_seeds"]
    s = cfg["neural"]
    roster = specs(cfg)
    spaces = {f: candidate_space(f, cfg) for f in ("standard", "fusion", "structured")}
    tables, checkpoints, selected, oof = [], {}, {}, {}
    worker_count = int(os.getenv("CISREG_TUNING_WORKERS", "4"))
    start = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=worker_count, initializer=init_worker, initargs=(path,)
    ) as pool:
        torch.set_num_threads(1)
        for key, (family, mode, design) in roster.items():
            candidates = spaces[family]
            cache = path / "neural_trials" / key.replace("/", "__") / "summary.joblib"
            if cache.exists():
                chosen, oof[key], checkpoints[key], stats = joblib.load(cache)
            else:
                broad = launch(
                    pool,
                    key,
                    "broad",
                    range(len(candidates)),
                    mode,
                    design,
                    candidates,
                    folds[: s["screening_folds"]],
                    seeds[:1],
                    s["screening_epochs"],
                    floor,
                    stopping=False,
                )
                shortlist = rank(broad, candidates, s["focused"])
                focused = launch(
                    pool,
                    key,
                    "focused",
                    shortlist,
                    mode,
                    design,
                    candidates,
                    folds,
                    seeds[:2],
                    None,
                    floor,
                    stopping=False,
                )
                finalists = rank(focused, candidates, s["robustness"])
                robust = launch(
                    pool,
                    key,
                    "robust",
                    finalists,
                    mode,
                    design,
                    candidates,
                    folds,
                    seeds,
                    None,
                    floor,
                    stopping=True,
                )
                (winner,) = rank(robust, candidates, 1, ensemble=True, path=path, floor=floor)
                chosen = {"candidate": winner, "fit": candidates[winner], "refit_epochs": {}}
                best = [r for r in robust if r["candidate"] == winner]
                oof[key] = {
                    f: {r["seed"]: r["metrics"]["prediction"] for r in best if r["fold"] == f}
                    for f in folds
                }
                checkpoints[key] = {}
                final = encoded_scope(path, "final")["fit"]
                for seed in seeds:
                    epochs = int(round(np.median([r["epochs"] for r in best if r["seed"] == seed])))
                    state = fit(
                        final,
                        None,
                        mode,
                        design,
                        candidates[winner],
                        seed,
                        epochs,
                        keep=True,
                        floor=floor,
                        schedule_epochs=candidates[winner]["epochs"],
                    )
                    checkpoints[key][seed] = state["checkpoint"]
                    chosen["refit_epochs"][seed] = epochs
                stats = summarize(path, broad + focused + robust)
                dump(cache, (chosen, oof[key], checkpoints[key], stats))
            selected[key] = chosen
            tables.append(stats)
            print(
                f"{dataset} {key}: neural selection finished, candidate {chosen['candidate']}",
                flush=True,
            )
    for i, name in enumerate(("neural_search_history", "neural_gene_metrics", "learning_curves")):
        pd.concat([table[i] for table in tables], ignore_index=True).to_parquet(
            path / f"{name}.parquet", index=False
        )
    dump(
        complete,
        {
            "roster": roster,
            "spaces": spaces,
            "selections": selected,
            "checkpoints": checkpoints,
            "elapsed_seconds": time.perf_counter() - start,
        },
    )
    dump(path / "neural_cv_predictions.joblib", oof)
