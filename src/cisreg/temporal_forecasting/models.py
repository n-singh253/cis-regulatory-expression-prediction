"""Low-rank, donor-grouped temporal forecasting and matched accessibility controls."""

from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np

from .features import FeatureMap, Transition

REGULATORY = ("global", "promoter", "cis")
PREDICTORS = {
    "rna": ("rna",),
    "rna_depth": ("rna", "depth"),
    "rna_composition": ("rna", "depth", "composition"),
}


@dataclass(frozen=True)
class Design:
    model: str
    representation: str = ""
    control: str = "observed"
    seed: int = 0
    residual: bool = False
    block: bool = False
    composition: bool = False

    @property
    def name(self):
        suffix = "" if self.control == "observed" else f"__{self.control}"
        seed = f"_{self.seed}" if self.seed else ""
        return f"{self.model}{suffix}{seed}"


def designs(cfg):
    models = [
        Design(m)
        for m in (
            "persistence",
            "mean_change",
            "mean_rate",
            "rna_target",
            "rna",
            "rna_depth",
            "rna_composition",
        )
    ]
    for rep in REGULATORY:
        variants = [
            Design(rep, rep),
            Design(f"block_{rep}", rep, block=True),
            Design(f"residual_{rep}", rep, residual=True),
            Design(f"{rep}_composition", rep, composition=True),
        ]
        controls = [("rna_capacity", 0), ("shift", 0)]
        controls += [
            (kind, seed)
            for kind in ("random", "permutation", "substitution")
            for seed in cfg["control_seeds"]
        ]
        for design in variants:
            models.append(design)
            models.extend(replace(design, control=kind, seed=seed) for kind, seed in controls)
    return models


def fold_pairs(rows, train_count=None):
    donors = sorted({r.donor for r in rows})
    n = len(donors) - 1 if train_count is None else train_count
    for identities in combinations(donors, n):
        train = [r for r in rows if r.donor in identities]
        test = [r for r in rows if r.donor not in identities]
        train_horizons = {r.horizon for r in train}
        test = [r for r in test if r.horizon in train_horizons]
        if train and test:
            yield train, test


def candidates(design, cfg):
    if design.residual:
        return [(cfg["residual_mse_penalty"], 1.0, s, 2) for s in cfg["residual_strengths"]]
    if design.model in {"persistence", "mean_change", "mean_rate"}:
        return [(0, 1.0, 0.0, 2)]
    if design.block:
        return [
            (p, ratio, 0.0, 2) for p in (2.0, 8.0, 32.0) for ratio in cfg["atac_penalty_ratios"]
        ]
    dims = (1, 2) if design.representation == "global" else (2,)
    return [(p, 1.0, 0.0, d) for p in cfg["ridge_mse_penalties"] for d in dims]


def default(design, cfg):
    if design.residual:
        return cfg["residual_mse_penalty"], 1.0, 0.5, 2
    if design.block:
        return 8.0, 10.0, 0.0, 2
    return (8.0, 1.0, 0.0, 2) if len(candidates(design, cfg)) > 1 else candidates(design, cfg)[0]


def trajectory_map(rows, train, cohort, kind, control_index):
    """Each donor is remapped as a trajectory, with test substitutions from training."""
    training = sorted({r.donor for r in train})
    ids = sorted({r.donor for r in rows})
    known = {r.donor for r in rows}.issubset(training)
    if kind == "permutation" and known and len(ids) > 1:
        shift = 1 + control_index % (len(ids) - 1)
        return {d: ids[(i + shift) % len(ids)] for i, d in enumerate(ids)}
    if kind == "permutation" and not known:
        return {d: d for d in ids}
    by_donor = {d: sorted((r for r in rows if r.donor == d), key=lambda r: r.day) for d in ids}
    mapping = {}
    for donor, group in by_donor.items():
        options = [
            d for d in training if d != donor and all((d, r.day) in cohort.profiles for r in group)
        ]
        if not options:
            mapping[donor] = donor
            continue
        # Match by the earliest available source day only. Later source days must
        # not influence the substitution used in an earlier forecast.
        source = group[0]
        own = cohort.profiles[donor, source.day]

        def distance(donor, source=source, own=own):
            profile = cohort.profiles[donor, source.day]
            return np.linalg.norm(own.depth - profile.depth) + np.linalg.norm(
                own.composition - profile.composition
            )

        ranked = sorted(options, key=distance)
        mapping[donor] = ranked[control_index % min(len(ranked), 2)]
    return mapping


def remap(rows, train, cohort, kind, allowed_days, control_index=0):
    if kind not in {"shift", "permutation", "substitution"}:
        return rows
    mapping = trajectory_map(
        rows, train, cohort, "substitution" if kind == "shift" else kind, control_index
    )
    result = []
    for row in rows:
        donor, day = mapping[row.donor], row.day
        if kind == "shift":
            past = [d for d in allowed_days if d < day and (row.donor, d) in cohort.profiles]
            if past:
                donor, day = row.donor, max(past)
        if (donor, day) not in cohort.profiles:
            donor = row.donor
        result.append(Transition(donor, day, row.future_day))
    return result


def grouped_fit(x, y, rows, test_x, test, penalties, *, intercept=True):
    """Fit per-gene centered multivariate ridge with one penalty per input column."""
    n, g, width = x.shape
    xcenter, ycenter, xdetrend = x.copy(), y.copy(), test_x.copy()
    test_mean = np.zeros((len(test), g))
    for horizon in sorted({row.horizon for row in rows}):
        ix = np.array([r.horizon == horizon for r in rows])
        test_ix = np.array([r.horizon == horizon for r in test])
        xmean = np.where(np.isfinite(x[ix]), x[ix], 0).mean(axis=0)
        xcenter[ix] -= xmean
        xdetrend[test_ix] -= xmean
        if intercept:
            ymean = y[ix].mean(axis=0)
            ycenter[ix] -= ymean
            test_mean[test_ix] = ymean
    xcenter = np.nan_to_num(xcenter)
    xdetrend = np.nan_to_num(xdetrend)
    weights = np.array([1 / sum(other.donor == r.donor for other in rows) for r in rows])
    weights /= weights.sum()
    scale = np.sqrt(np.sum(weights[:, None, None] * xcenter**2, axis=0))
    scale = np.where(scale > 1e-8, scale, 1.0)
    active = np.isfinite(penalties)
    coefficient = np.zeros((g, width))
    if active.any():
        xscaled = (xcenter / scale)[:, :, active]
        weighted = xscaled * weights[:, None, None]
        gram = np.einsum("ngi,ngj->gij", weighted, xscaled)
        gram += np.diag(np.asarray(penalties)[active])
        rhs = np.einsum("ngi,ng->gi", weighted, ycenter)
        coefficient[:, active] = np.linalg.solve(gram, rhs[..., None])[..., 0]
    predictions = test_mean + np.einsum("ngi,gi->ng", xdetrend / scale, coefficient)
    return predictions, coefficient


def baselines(model, y, train, test):
    if model == "persistence":
        return np.zeros((len(test), y.shape[1]))
    if model == "mean_rate":
        duration = np.array([r.future_day - r.day for r in train])[:, None]
        # Shrink slope toward zero with one prior squared day at the row scale.
        rate = np.sum(duration * y, axis=0) / (np.sum(duration**2) + len(train))
        return np.array([r.future_day - r.day for r in test])[:, None] * rate
    by_horizon = {
        horizon: y[[r.horizon == horizon for r in train]].mean(axis=0)
        for horizon in {r.horizon for r in train}
    }
    return np.stack([by_horizon[r.horizon] for r in test])


class ForecastFit:
    """Fit on labeled training transitions and transform strictly earlier predictor rows."""

    def __init__(self, cohort, genome, train, genes, cfg, *, direct=False):
        self.cohort, self.genes, self.cfg = cohort, genes, cfg
        self.rows = train
        self.features = FeatureMap(cohort, genome, train, genes, cfg)
        cur, future = cohort.outcomes(train, genes)
        self.y = future if direct else future - cur
        self.fitted_inputs = {}
        self.cross = None
        self.direct = direct
        self.allowed_days = sorted({r.day for r in train})
        self.genome = genome

    def control_rows(self, rows, design):
        index = self.cfg["control_seeds"].index(design.seed) if design.seed else 0
        return remap(rows, self.rows, self.cohort, design.control, self.allowed_days, index)

    def input(self, rows, design):
        key = (tuple(rows), design.control, design.seed)
        if key not in self.fitted_inputs:
            mapping = self.control_rows(rows, design)
            self.fitted_inputs[key] = self.features.transform(
                rows, mapping, design.seed if design.control == "random" else None
            )
        return self.fitted_inputs[key]

    def component(self, representation, design, n):
        if design.control == "rna_capacity":
            return representation["rna1" if design.representation == "promoter" else "rna2"][
                :, :, :n
            ]
        return representation[design.representation][:, :, :n]

    def cross_fit(self):
        if self.cross is not None:
            return self.cross
        prediction = np.full_like(self.y, np.nan)
        audit = []
        for subtrain, hold in fold_pairs(self.rows):
            # Training fold target eligibility is already frozen by the outer caller.
            mapper = FeatureMap(
                self.cohort, self.genome, subtrain, self.genes, self.cfg, compute_atac=False
            )
            earlier, later = self.cohort.outcomes(subtrain, self.genes)
            train_parts, test_parts = mapper.transform(subtrain), mapper.transform(hold)
            x = np.concatenate([train_parts[k] for k in PREDICTORS["rna_depth"]], axis=2)
            test_x = np.concatenate([test_parts[k] for k in PREDICTORS["rna_depth"]], axis=2)
            p = np.full(x.shape[2], self.cfg["residual_baseline_penalty"])
            positions = [self.rows.index(r) for r in hold]
            prediction[positions] = grouped_fit(
                x, later if self.direct else later - earlier, subtrain, test_x, hold, p
            )[0]
            for r in hold:
                fitting = sorted({s.donor for s in subtrain})
                if r.donor in fitting:
                    raise ValueError("Cross-fitting included the residual target donor")
                audit.append(
                    {
                        "donor": r.donor,
                        "day": r.day,
                        "future_day": r.future_day,
                        "fit_donors": fitting,
                    }
                )
        self.cross = (self.y - prediction, audit)
        return self.cross

    def predict(self, design, test, parameters):
        if set(r.donor for r in self.rows) & set(r.donor for r in test):
            raise ValueError("Training and evaluation donors must be disjoint")
        if design.model in {"persistence", "mean_change", "mean_rate"}:
            return baselines(design.model, self.y, self.rows, test), {}
        penalty, ratio, strength, n = parameters
        if design.model == "rna_target":
            base = ("current",)
        elif design.representation:
            base = PREDICTORS["rna_composition" if design.composition else "rna_depth"]
        else:
            base = PREDICTORS[design.model]
        native = Design("native")
        train_native = self.input(self.rows, native)
        test_native = self.input(test, native)
        x = np.concatenate([train_native[k] for k in base], axis=2)
        test_x = np.concatenate([test_native[k] for k in base], axis=2)
        br = x.shape[2]
        details = {}
        if design.residual:
            reference = np.full(br, self.cfg["residual_baseline_penalty"])
            baseline, _ = grouped_fit(x, self.y, self.rows, test_x, test, reference)
            if strength == 0:
                details.update(rna_coefficient_norm=None, atac_coefficient_norm=0.0)
                return baseline, details
            residuals, audit = self.cross_fit()
            complete = np.isfinite(residuals).all(axis=1)
            if not complete.any():
                return baseline, {"correction_ineligible": "Missing held-donor horizon"}
            train_a = self.component(self.input(self.rows, design), design, n)[complete]
            test_a = self.component(self.input(test, design), design, n)
            keys = [row for row, keep in zip(self.rows, complete, strict=True) if keep]
            adjustment, coefficient = grouped_fit(
                train_a,
                residuals[complete],
                keys,
                test_a,
                test,
                np.full(train_a.shape[2], penalty),
                intercept=False,
            )
            details.update(
                crossfit=audit,
                atac_coefficient_norm=float(np.linalg.norm(coefficient)) * strength,
                residual_absolute_mean=float(np.mean(np.abs(residuals[complete]))),
            )
            return baseline + strength * adjustment, details
        penalties = np.full(br, penalty, dtype=float)
        if design.representation:
            a = self.component(self.input(self.rows, design), design, n)
            b = self.component(self.input(test, design), design, n)
            x, test_x = np.concatenate((x, a), axis=2), np.concatenate((test_x, b), axis=2)
            penalties = np.r_[penalties, np.full(a.shape[2], penalty * ratio if ratio else np.inf)]
        prediction, coef = grouped_fit(x, self.y, self.rows, test_x, test, penalties)
        return prediction, {
            "rna_coefficient_norm": float(np.linalg.norm(coef[:, :br])),
            "atac_coefficient_norm": float(np.linalg.norm(coef[:, br:])),
        }
