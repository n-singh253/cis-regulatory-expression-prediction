"""Centered linear and small nonlinear corrections with calibrated shrinkage."""

import numpy as np
import torch
from scipy.linalg import svd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler
from torch import nn

from cisreg.final_tuning.neural import make_batches

NULL = ("none", 0.0, 0.0, 0.0)


def arms(cfg):
    return (
        "observed",
        *(f"perm-{s}" for s in cfg["permutation_seeds"]),
        *(f"random-{s}" for s in cfg["random_peak_seeds"]),
        "rna",
    )


def linear_grid(cfg):
    specs = [("ridge", penalty, 0.0) for penalty in cfg["ridge_mse_penalty"]]
    specs.extend(("elastic", penalty, ratio) for penalty, ratio in cfg["elastic_net"])
    return [NULL, *(spec + (alpha,) for spec in specs for alpha in cfg["alpha"] if alpha)]


def features(data, representation, arm, gene, lsi):
    if representation == "global":
        matrix = data["lsi"][:, :lsi]
        if arm.startswith("random-"):
            matrix = data["random"][int(arm[7:])][:, :lsi]
    else:
        block = data["local"][gene]
        p, d = block["promoter"], block["distal"]
        if arm.startswith("random-"):
            p, d = block["controls"][int(arm[7:])]
            if (p.shape[1], d.shape[1]) != (block["promoter"].shape[1], block["distal"].shape[1]):
                raise ValueError("Random control changes the peak design dimension")
        if representation == "promoter":
            matrix = p
        elif representation == "revised":
            matrix = np.column_stack((p, d))
        elif representation == "distal":
            matrix = d
        elif representation == "aggregate":
            weights = block["weights"]
            matrix = (
                np.column_stack((p, (d @ (weights / weights.sum()))[:, None]))
                if len(weights)
                else p
            )
        else:
            raise ValueError(f"Unknown representation: {representation}")
    if arm == "rna":
        return data["rna"][:, : matrix.shape[1]]
    if arm.startswith("perm-"):
        order = data["permutations"][int(arm[5:])]
        return matrix[order]
    return matrix


def linear_path(x, residual, specs):
    if not x.shape[1]:
        return None, {spec: np.empty(0) for spec in specs}
    scaler = StandardScaler()
    z = scaler.fit_transform(x.astype(float))
    # Fitting an intercept here would allow baseline recalibration without accessibility.
    if any(method == "ridge" for method, _, _ in specs):
        u, spectrum, vt = svd(z, full_matrices=False, check_finite=False)
        cross = u.T @ residual
    outputs = {}
    for spec in specs:
        method, penalty, ratio = spec
        if method == "ridge":
            weight = spectrum / (spectrum**2 + penalty * len(z))
            coef = vt.T @ (weight * cross)
        elif method == "elastic":
            model = ElasticNet(
                alpha=penalty, l1_ratio=ratio, fit_intercept=False, tol=1e-4, max_iter=2000
            ).fit(z, residual)
            coef = model.coef_
        else:
            coef = np.zeros(z.shape[1])
        outputs[spec] = coef
    return scaler, outputs


def candidate_delta(truth, base, corrections, alpha, variance_floor):
    error = truth - base
    var = np.var(truth)
    if var <= variance_floor:
        return np.full_like(alpha, np.nan)
    # Per-candidate paired change in R², with identical evaluation targets.
    return (
        2 * alpha * np.mean(error[:, None] * corrections, axis=0)
        - alpha**2 * np.mean(corrections**2, axis=0)
    ) / var


def linear_evaluate(train, queries, residuals, baselines, design, arm, cfg, lsi, floor):
    grid = linear_grid(cfg)
    specs = sorted({item[:3] for item in grid})
    size = residuals.shape[1]
    output = {fold: np.empty((len(grid), size)) for fold in queries}
    strengths = np.asarray([s[-1] for s in grid])
    for gene in range(size):
        x = features(train, design, arm, gene, lsi)
        scaler, path = linear_path(x, residuals[:, gene], specs)
        coefs = np.column_stack([path[s[:3]] for s in grid])
        for fold, query in queries.items():
            q = features(query, design, arm, gene, lsi)
            correction = (
                scaler.transform(q.astype(float)) @ coefs
                if scaler is not None
                else (np.zeros((len(q), len(grid))))
            )
            output[fold][:, gene] = candidate_delta(
                query["y"][:, gene], baselines[fold][:, gene], correction, strengths, floor
            )
    return output


def linear_refit(train, residuals, design, arm, selected, lsi):
    models = []
    for gene in range(residuals.shape[1]):
        x = features(train, design, arm, gene, lsi)
        scaler, path = linear_path(x, residuals[:, gene], [tuple(selected[:3])])
        coef = path[tuple(selected[:3])]
        models.append((scaler, coef))
    return dict(design=design, arm=arm, models=models, alpha=selected[-1])


def linear_predict(state, query, lsi):
    output = []
    for gene, (scale, coef) in enumerate(state["models"]):
        x = features(query, state["design"], state["arm"], gene, lsi)
        output.append(
            scale.transform(x.astype(float)) @ coef if scale is not None else np.zeros(len(x))
        )
    return np.column_stack(output)


def select(scores, grid):
    """Conservative one-SE choice on paired fold-level changes."""
    means = np.nanmean(scores, axis=0)
    best = np.nanargmax(means)
    values = scores[:, best]
    n = np.isfinite(values).sum()
    se = np.nanstd(values, ddof=1) / np.sqrt(n) if n > 1 else 0.0
    eligible = np.flatnonzero(means >= means[best] - se - 1e-12)
    return min(eligible, key=lambda i: (grid[i][-1], -grid[i][1], -grid[i][2], i))


def stacked(data, design, arm, count, width, lsi):
    result = np.zeros((len(data["ids"]), count, width), dtype=np.float32)
    for g in range(count):
        x = features(data, design, arm, g, lsi)
        if x.shape[1] > width:
            raise ValueError("Nonlinear input exceeds registered padded width")
        result[:, g, : x.shape[1]] = x
    return result


class SmallCorrection(nn.Module):
    def __init__(self, genes, features, width, dropout):
        super().__init__()
        self.encoder = nn.Parameter(torch.empty(genes, features, width))
        self.hidden_bias = nn.Parameter(torch.zeros(genes, width))
        self.head = nn.Parameter(torch.zeros(genes, width))
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.encoder, std=1.0 / np.sqrt(features))

    def forward(self, x):
        hidden = torch.einsum("ngp,gph->ngh", x, self.encoder) + self.hidden_bias
        return (self.dropout(torch.nn.functional.gelu(hidden)) * self.head).sum(-1)


def nonlinear_fit(train, queries, r, baselines, arm, cfg, seed, lsi, fixed_epochs=None):
    design = cfg["representation"]
    genes = r.shape[1]
    width = cfg["features"]
    x = stacked(train, design, arm, genes, width, lsi)
    scale_x = np.maximum(x.std(0), 1e-6)
    mean_x = x.mean(0)
    scale_y = np.maximum(r.std(0), 1e-6)
    train_x = torch.tensor((x - mean_x) / scale_x)
    train_y = torch.tensor((r - r.mean(0)) / scale_y, dtype=torch.float32)
    query_x = {
        f: torch.tensor((stacked(q, design, arm, genes, width, lsi) - mean_x) / scale_x)
        for f, q in queries.items()
    }
    errors = {f: (q["y"] - baselines[f]) / scale_y for f, q in queries.items()}
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1009)
    model = SmallCorrection(genes, width, cfg["width"], cfg["dropout"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    best, curves = {}, []
    horizon = fixed_epochs or cfg["max_epochs"]
    for epoch in range(1, horizon + 1):
        model.train()
        total = 0.0
        for batch in make_batches(len(x), cfg["batch"], generator):
            predicted = model(train_x[batch])
            loss = (predicted - train_y[batch]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        if not np.isfinite(total):
            raise FloatingPointError("Nonfinite residual network loss")
        if fixed_epochs is not None:
            curves.append((epoch, total / len(x), {}))
            continue
        model.eval()
        loss_by_fold = {}
        with torch.inference_mode():
            center = model(train_x).mean(0)
            for f, q in query_x.items():
                old_loss, old_epoch, _ = best.get(f, (np.inf, 0, None))
                if epoch - old_epoch > cfg["patience"]:
                    continue
                correction = (model(q) - center).numpy()
                score = float(np.mean((correction - errors[f]) ** 2))
                loss_by_fold[f] = score
                if score < old_loss - 1e-6:
                    best[f] = (score, epoch, correction * scale_y)
        curves.append((epoch, total / len(x), loss_by_fold))
        if all(epoch - row[1] >= cfg["patience"] for row in best.values()):
            break
    if fixed_epochs is None:
        return best, curves
    model.eval()
    with torch.inference_mode():
        center = model(train_x).mean(0).numpy()
    return dict(
        weights=model.state_dict(),
        mean_x=mean_x,
        scale_x=scale_x,
        center=center,
        scale_y=scale_y,
        settings=cfg,
        arm=arm,
        genes=genes,
    ), curves


def nonlinear_predict(state, data, lsi):
    cfg = state["settings"]
    x = stacked(data, cfg["representation"], state["arm"], state["genes"], cfg["features"], lsi)
    model = SmallCorrection(state["genes"], cfg["features"], cfg["width"], cfg["dropout"])
    model.load_state_dict(state["weights"])
    model.eval()
    x = torch.tensor((x - state["mean_x"]) / state["scale_x"])
    with torch.inference_mode():
        return (model(x).numpy() - state["center"]) * state["scale_y"]
