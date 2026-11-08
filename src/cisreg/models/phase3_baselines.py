"""Small per-gene regressions with explicit inputs and fold-local transformations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler

MODELS = ("M0", "M1", "M2", "M3-linear", "M3-spline", "M4")
TASKS = ("delta_expression", "future_expression")


@dataclass
class FeatureBatch:
    """Only permitted predictors; reference estimates and outcomes have no input slot."""

    ids: np.ndarray
    current: np.ndarray
    pseudotime: np.ndarray
    pcs: np.ndarray
    partition: str

    def __post_init__(self):
        self.ids = np.asarray(self.ids, dtype=str)
        self.current = np.asarray(self.current, dtype=float)
        self.pseudotime = np.asarray(self.pseudotime, dtype=float)
        self.pcs = np.asarray(self.pcs, dtype=float)
        n = len(self.ids)
        if len(set(self.ids)) != n or self.current.shape != (n,) or self.pseudotime.shape != (n,):
            raise ValueError("Feature cell identities/dimensions are invalid")
        if self.pcs.ndim != 2 or len(self.pcs) != n:
            raise ValueError("Invalid PC dimensions")
        if not all(np.isfinite(x).all() for x in [self.current, self.pseudotime, self.pcs]):
            raise ValueError("Nonfinite predictors")
        if self.partition not in {"train", "validation"}:
            raise ValueError("Test predictors are prohibited")

    def subset(self, rows):
        return FeatureBatch(
            self.ids[rows],
            self.current[rows],
            self.pseudotime[rows],
            self.pcs[rows],
            self.partition,
        )


class BaselineRegressor:
    """Ridge with a training-fitted basis and scaler; labels stay on their original scale."""

    def __init__(self, model, alpha=1.0, knots=0):
        if model not in MODELS:
            raise ValueError("Unknown learned baseline")
        self.model, self.alpha, self.knots = model, float(alpha), int(knots)

    def design(self, features, *, fit=False):
        current, time = features.current[:, None], features.pseudotime[:, None]
        if self.model == "M1":
            return current
        if self.model == "M2":
            return np.column_stack([current, features.pcs])
        if self.model == "M3-linear":
            return time
        if self.model in {"M3-spline", "M4"}:
            if fit:
                self.spline_ = SplineTransformer(
                    n_knots=self.knots,
                    degree=3,
                    knots="quantile",
                    include_bias=False,
                    extrapolation="linear",
                ).fit(time)
            basis = self.spline_.transform(time)
            return np.column_stack([basis, current]) if self.model == "M4" else basis
        raise ValueError("M0 has no design matrix")

    def fit(self, features, target):
        if features.partition != "train":
            raise ValueError("Regression fitting requires training rows only")
        y = np.asarray(target, dtype=float)
        if y.shape != (len(features.ids),) or not np.isfinite(y).all():
            raise ValueError("Invalid training target")
        self.training_ids_ = features.ids.copy()
        self.mean_ = float(y.mean())
        if self.model != "M0":
            x = self.design(features, fit=True)
            self.scaler_ = StandardScaler().fit(x)
            self.regressor_ = Ridge(alpha=self.alpha, solver="svd").fit(
                self.scaler_.transform(x), y
            )
        return self

    def predict(self, features):
        if self.model == "M0":
            return np.full(len(features.ids), self.mean_)
        return self.regressor_.predict(self.scaler_.transform(self.design(features)))

    def numeric_state(self):
        state = {
            "training_ids": self.training_ids_,
            "model": self.model,
            "alpha": self.alpha,
            "knots": self.knots,
            "training_target_mean": self.mean_,
        }
        if self.model != "M0":
            state.update(
                scaler_mean=self.scaler_.mean_,
                scaler_scale=self.scaler_.scale_,
                coefficient=self.regressor_.coef_,
                intercept=self.regressor_.intercept_,
            )
            if self.model in {"M3-spline", "M4"}:
                spline = self.spline_.bsplines_[0]
                state.update(spline_t=spline.t, spline_c=spline.c, spline_degree=spline.k)
        return state

    def current_coefficient(self):
        if self.model not in {"M1", "M2", "M4"}:
            return None
        position = -1 if self.model == "M4" else 0
        return float(self.regressor_.coef_[position] / self.scaler_.scale_[position])


def choose_parameters(model, features, target, folds, fold_pcs, config):
    """Pooled out-of-fold MSE, with PCA scores already fitted without each query fold."""
    if features.partition != "train":
        raise ValueError("Hyperparameter selection requires training data")
    if model == "M0":
        return {"alpha": 0.0, "knots": 0}, pd.DataFrame()
    knots = config["spline_knots"] if model in {"M3-spline", "M4"} else [0]
    rows = []
    for n_knots in knots:
        for alpha in config["alpha_grid"]:
            total_error, total_n = 0.0, 0
            for fold in sorted(set(folds)):
                train, query = folds != fold, folds == fold
                local = FeatureBatch(
                    features.ids,
                    features.current,
                    features.pseudotime,
                    fold_pcs[int(fold)] if model == "M2" else features.pcs,
                    "train",
                )
                fit = BaselineRegressor(model, alpha, n_knots).fit(
                    local.subset(train), target[train]
                )
                residual = fit.predict(local.subset(query)) - target[query]
                sse = float(residual @ residual)
                total_error += sse
                total_n += int(query.sum())
                rows.append(
                    {
                        "alpha": alpha,
                        "knots": n_knots,
                        "fold": int(fold),
                        "squared_error_sum": sse,
                        "n_query": int(query.sum()),
                    }
                )
            rows.append(
                {
                    "alpha": alpha,
                    "knots": n_knots,
                    "fold": -1,
                    "squared_error_sum": total_error,
                    "n_query": total_n,
                }
            )
    scores = pd.DataFrame(rows)
    scores["mse"] = scores.squared_error_sum / scores.n_query
    pooled = scores[scores.fold.eq(-1)]
    minimum = pooled.mse.min()
    tied = pooled[pooled.mse <= minimum + config["tie_absolute"] + config["tie_relative"] * minimum]
    chosen = tied.sort_values(["knots", "alpha"], ascending=[True, False]).iloc[0]
    return {"alpha": float(chosen.alpha), "knots": int(chosen.knots)}, scores
