"""Cross-fitted, branch-specific population reference estimates, not observed future cells."""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedKFold


class KernelReference:
    """Frozen Epanechnikov local mean with explicit coverage and reference support checks."""

    def __init__(self, bandwidth=0.05, minimum_cells=30, minimum_effective=20, minimum_each_side=5):
        self.bandwidth = bandwidth
        self.minimum_cells = minimum_cells
        self.minimum_effective = minimum_effective
        self.minimum_each_side = minimum_each_side

    def fit(self, cells, expression, gene_ids):
        if not cells.index.is_unique or not cells.partition.eq("train").all():
            raise ValueError("Reference fitting requires unique training cells only")
        if cells.branch.nunique() != 1 or cells.branch.isna().any():
            raise ValueError("Reference fits cannot mix branches")
        t = cells.pseudotime.to_numpy(dtype=float)
        x = expression.toarray() if sparse.issparse(expression) else np.asarray(expression)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape != (len(cells), len(gene_ids)) or not np.isfinite(x).all():
            raise ValueError("Invalid reference expression dimensions or values")
        if not np.isfinite(t).all() or (t < 0).any() or (t > 1).any():
            raise ValueError("Reference pseudotime must be finite on [0,1]")
        order = np.argsort(t, kind="stable")
        self.times_ = t[order]
        self.expression_ = np.asarray(x[order], dtype=float)
        self.cell_ids_ = cells.index.to_numpy(dtype=str)[order]
        self.gene_ids_ = np.asarray(gene_ids, dtype=str)
        self.branch_ = str(cells.branch.iloc[0])
        return self

    def predict(self, times, branches, delta=0.1):
        """Return common spatial support plus per-gene estimates; zeros remain observations."""
        queries = np.asarray(times, dtype=float) + delta
        rows, estimates, expressing, standard_errors = [], [], [], []
        for query, branch in zip(queries, branches, strict=True):
            row = {
                "query_pseudotime": query,
                "reference_count": 0,
                "effective_reference_count": 0.0,
                "left_reference_count": 0,
                "right_reference_count": 0,
                "supported": False,
                "unsupported_reason": "",
            }
            mean = np.full(len(self.gene_ids_), np.nan)
            nonzero = np.zeros(len(self.gene_ids_), dtype=int)
            se = mean.copy()
            if branch != self.branch_:
                row["unsupported_reason"] = "incompatible_branch"
            elif not np.isfinite(query):
                row["unsupported_reason"] = "unassigned_pseudotime"
            elif query < self.times_[0] or query > self.times_[-1]:
                row["unsupported_reason"] = "outside_reference_coverage"
            else:
                start, end = np.searchsorted(
                    self.times_, [query - self.bandwidth, query + self.bandwidth]
                )
                t = self.times_[start:end]
                weights = np.maximum(0.0, 1 - ((t - query) / self.bandwidth) ** 2)
                positive = weights > 0
                t, weights = t[positive], weights[positive]
                x = self.expression_[start:end][positive]
                effective = weights.sum() ** 2 / np.maximum((weights**2).sum(), 1e-30)
                row.update(
                    reference_count=len(t),
                    effective_reference_count=float(effective),
                    left_reference_count=int((t < query).sum()),
                    right_reference_count=int((t > query).sum()),
                )
                nonzero = (x > 0).sum(axis=0)
                if len(t) < self.minimum_cells:
                    row["unsupported_reason"] = "too_few_reference_cells"
                elif (
                    min(row["left_reference_count"], row["right_reference_count"])
                    < self.minimum_each_side
                ):
                    row["unsupported_reason"] = "insufficient_two_sided_support"
                elif effective < self.minimum_effective:
                    row["unsupported_reason"] = "low_effective_reference_count"
                else:
                    weights /= weights.sum()
                    mean = weights @ x
                    variance = weights @ ((x - mean) ** 2)
                    se = np.sqrt(variance / effective)
                    row["supported"] = True
            rows.append(row)
            estimates.append(mean)
            expressing.append(nonzero)
            standard_errors.append(se)
        return (
            pd.DataFrame(rows),
            np.asarray(estimates),
            np.asarray(expressing),
            np.asarray(standard_errors),
        )

    def save(self, path):
        np.savez_compressed(
            path,
            times=self.times_,
            expression=self.expression_,
            cell_ids=self.cell_ids_,
            gene_ids=self.gene_ids_,
            branch=self.branch_,
        )


def reference_folds(cells, *, n_splits=5, seed=42):
    """Assign reference folds within eligible training cells without outcome information."""
    if not cells.partition.eq("train").all():
        raise ValueError("Reference folds accept training cells only")
    if cells.groupby("cell_type", observed=True).size().min() < n_splits:
        raise ValueError("Insufficient population representation for five reference folds")
    values = np.full(len(cells), -1, dtype=int)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, query) in enumerate(splitter.split(np.zeros(len(cells)), cells.cell_type)):
        values[query] = fold
    return pd.Series(values, index=cells.index, name="reference_fold")


def construct_targets(
    cells, expression, gene_ids, *, horizons=(0.05, 0.1, 0.15), reference_config=None
):
    """Cross-fit reference curves only; training trajectory/selection are not cross-fitted."""
    config = reference_config or {}
    x = expression.toarray() if sparse.issparse(expression) else np.asarray(expression)
    if x.shape != (len(cells), len(gene_ids)):
        raise ValueError("Target expression is not aligned to cell and gene IDs")
    if not np.isfinite(x).all():
        raise ValueError("Current target expression must be finite")
    if any(h <= 0 for h in horizons):
        raise ValueError("Downstream horizons must be positive")
    eligible = cells.eligible & np.isfinite(cells.pseudotime)
    training = cells.partition.eq("train") & eligible
    folds = reference_folds(cells.loc[training])
    fold_values = pd.Series(-1, index=cells.index, dtype=int)
    fold_values.loc[folds.index] = folds
    models, ledger = {}, []
    for fold in [-1, *sorted(folds.unique())]:
        reference = training & ((fold_values != fold) if fold != -1 else True)
        model = KernelReference(**config).fit(cells.loc[reference], x[reference], gene_ids)
        models[int(fold)] = model
        ledger.append(
            {
                "reference_fold": int(fold),
                "reference_ids": model.cell_ids_.tolist(),
                "excluded_query_ids": cells.index[training & (fold_values == fold)].tolist()
                if fold != -1
                else [],
            }
        )
    tables = []
    for fold in [-1, *sorted(folds.unique())]:
        query = cells.partition.ne("train") if fold == -1 else training & (fold_values == fold)
        if fold == -1:
            query |= cells.partition.eq("train") & ~eligible
        query_positions = np.flatnonzero(query)
        if not len(query_positions):
            continue
        query_cells = cells.iloc[query_positions]
        for delta in horizons:
            support, future, expressing, se = models[int(fold)].predict(
                query_cells.pseudotime, query_cells.branch, delta=delta
            )
            for j, gene in enumerate(gene_ids):
                table = query_cells[
                    ["partition", "cell_type", "pseudotime", "branch", "eligible"]
                ].copy()
                table.index.name = "cell_id"
                table = table.reset_index()
                table["gene_id"] = str(gene)
                table["gene_symbol"] = str(gene)
                table["reference_fold"] = int(fold)
                table["horizon"] = delta
                table["current_expression"] = x[query_positions, j]
                for column in support:
                    table[column] = support[column].to_numpy()
                table["expressing_reference_count"] = expressing[:, j]
                table["reference_standard_error"] = se[:, j]
                valid = table.eligible & table.supported
                table["supported"] = valid
                table.loc[~table.eligible, "unsupported_reason"] = (
                    query_cells.exclusion_reason.to_numpy()[~query_cells.eligible.to_numpy()]
                )
                table["future_expression"] = np.where(valid, future[:, j], np.nan)
                table["delta_expression"] = table.future_expression - table.current_expression
                tables.append(table)
    return pd.concat(tables, ignore_index=True), models, ledger, folds
