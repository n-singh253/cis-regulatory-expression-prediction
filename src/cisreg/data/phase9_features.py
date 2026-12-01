"""Aligned Phase 4/7 predictors and support-matched derived controls."""

import numpy as np
import pandas as pd

from cisreg.data.phase6_inputs import GENES
from cisreg.features.phase4_atac import derangement

CORE = {
    "D-R0": "RNA",
    "D-R1": "Global",
    "D-R2": "P",
    "D-R3-original": "PD-original",
    "D-R3-revised": "PD-revised",
    "D-R3-aggregate": "PD-aggregate",
}


def registry(config, horizon):
    models = {name: (source, None, -1) for name, source in CORE.items()}
    models["D-R0-no-current"] = ("RNA", None, -1)
    models["D-depth"] = ("RNA-depth", None, -1)
    primary = horizon == config["primary"]
    if primary:
        models["D-R3-count-matched"] = ("PD-count-matched", None, -1)
    for seed in config["controls"]["permutation_seeds"]:
        models[f"D-R1-permuted-{seed}"] = ("Global", "permuted", seed)
        if primary:
            models[f"D-R2-permuted-{seed}"] = ("P", "permuted", seed)
            for tag in ["revised", "aggregate"]:
                models[f"D-R3-{tag}-permuted-{seed}"] = (
                    CORE[f"D-R3-{tag}"],
                    "distal_permuted",
                    seed,
                )
    if primary:
        for seed in config["controls"]["random_peak_seeds"]:
            models[f"D-R3-revised-random-{seed}"] = (f"PD-random-{seed}", None, seed)
            models[f"D-R3-aggregate-random-{seed}"] = (f"PD-aggregate-random-{seed}", None, seed)
    return models


def states_by_block(path, seed):
    data = pd.read_parquet(path, filters=[("seed", "=", seed)])
    result = {}
    for key, frame in data.groupby(["fold", "block"], sort=False):
        indexed = frame.set_index("cell_id", verify_integrity=True)
        result[key] = indexed.rna_state
    return result


def design(name, spec, matrices, gene_idx, current, state, salt):
    """Attach the same current-gene measurement before any optional ATAC block."""
    pcs = matrices["RNA"]
    if name == "D-R0-no-current":
        return pcs
    source, kind, seed = spec
    extra = matrices[source][:, 30:]
    if kind:
        moved = derangement(state, np.arange(len(state)), seed + salt)
        if not np.array_equal(state[moved], state):
            raise ValueError("A conditional control crossed RNA states")
        extra = (
            np.column_stack([extra[:, :1], extra[moved, 1:]])
            if kind == "distal_permuted"
            else extra[moved]
        )
    return np.column_stack([pcs, current[:, gene_idx], extra])


def training_designs(base, nested, train, folds, ids, config, paths):
    by = states_by_block(
        paths["data"] / "training_permutations.parquet", config["controls"]["permutation_seeds"][0]
    )
    groups = [*(np.flatnonzero(folds != f) for f in range(5)), np.arange(len(ids))]
    held = [*(np.flatnonzero(folds == f) for f in range(5)), np.array([], dtype=int)]
    result = {}
    for h, labels in train.items():
        models = registry(config, h)
        for j, gene in enumerate(GENES):
            for name, spec in models.items():
                blocks = []
                required = list(dict.fromkeys(["RNA", spec[0]]))
                for fold, (fit, query) in enumerate(zip(groups, held, strict=True)):
                    if fold == 5:
                        mask = labels["mask"]
                        x = {k: base[k, gene][fold][0][mask] for k in required}
                        state = by[-1, "fit"].loc[ids[mask]].to_numpy()
                        blocks.append(
                            (
                                design(
                                    name, spec, x, j, labels["current_expression"][mask], state, 0
                                ),
                                None,
                            )
                        )
                        continue
                    scope = nested[h][fold]
                    splits = []
                    for flag, ix, side in [("fit", fit, 0), ("query", query, 1)]:
                        local = scope[flag][ix]
                        use = ix[local]
                        d = {k: base[k, gene][fold][side][local] for k in required}
                        state = by[fold, flag].loc[ids[use]].to_numpy()
                        splits.append(
                            design(
                                name,
                                spec,
                                d,
                                j,
                                labels["current_expression"][use],
                                state,
                                104729 * side,
                            )
                        )
                    blocks.append(tuple(splits))
                if any(
                    not np.isfinite(x).all()
                    or (q is not None and (x.shape[1] != q.shape[1] or not np.isfinite(q).all()))
                    for x, q in blocks
                ):
                    raise ValueError(
                        f"Nonfinite or misaligned downstream design: {h} {name} {gene}"
                    )
                result[h, name, gene] = blocks
    return result


def validation_designs(base, labels, ids, config, paths):
    states = states_by_block(
        paths["data"] / "validation_permutations.parquet",
        config["controls"]["permutation_seeds"][0],
    )[-1, "validation"]
    result = {}
    for h, target in labels.items():
        m = target["mask"]
        state = states.loc[ids[m]].to_numpy()
        for j, gene in enumerate(GENES):
            for name, spec in registry(config, h).items():
                required = set(["RNA", spec[0]])
                x = {k: base[k, gene][m] for k in required}
                result[h, name, gene] = design(
                    name, spec, x, j, target["current_expression"][m], state, 2 * 104729
                )
    return result
