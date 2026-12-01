"""Small RNA-centered MLP with bounded, optional regulatory corrections."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cisreg.models.phase6_mlp import fold_data, network, selection


class Components(NamedTuple):
    rna: torch.Tensor
    promoter: torch.Tensor
    distal: torch.Tensor
    gate_p: torch.Tensor
    gate_d: torch.Tensor

    def predict(self, *, promoter=True, distal=True):
        return (
            self.rna
            + (self.gate_p * self.promoter if promoter else 0)
            + (self.gate_d * self.distal if distal else 0)
        )


class StructuredNetwork(nn.Module):
    """Independent ATAC branches use a single RNA-conditioned projection when gated."""

    def __init__(self, n_promoter, n_distal, gated, config, dropout):
        super().__init__()
        architecture = config["architecture"]
        layers = network(30, architecture["rna_widths"], dropout, config["training"]["activation"])
        self.rna = nn.Sequential(*list(layers.children())[:-1])
        self.head = layers[-1]
        self.shapes = (n_promoter, n_distal)
        self.fixed = architecture["fixed_multiplier"]
        self.promoter = self.branch(n_promoter, architecture["promoter_width"], dropout)
        self.distal = self.branch(n_distal, architecture["distal_width"], dropout)
        self.gate = None
        if gated and (n_promoter or n_distal):
            self.gate = nn.Linear(
                architecture["rna_widths"][-1], int(n_promoter > 0) + int(n_distal > 0)
            )
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log(self.fixed / (1 - self.fixed)))

    @staticmethod
    def branch(n_features, width, dropout):
        if not n_features:
            return None
        last = nn.Linear(width, 1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        return nn.Sequential(nn.Linear(n_features, width), nn.ReLU(), nn.Dropout(dropout), last)

    def forward(self, x):
        p, d = self.shapes
        embedding = self.rna(x[:, :30])
        rna = self.head(embedding).ravel()
        zeros = torch.zeros_like(rna)
        promoter = self.promoter(x[:, 30 : 30 + p]).ravel() if p else zeros
        distal = self.distal(x[:, 30 + p : 30 + p + d]).ravel() if d else zeros
        gate = self.gate(embedding).sigmoid() if self.gate is not None else None
        fixed = torch.full_like(rna, self.fixed) if gate is None else None
        gate_p = (fixed if gate is None else gate[:, 0]) if p else zeros
        gate_d = (fixed if gate is None else gate[:, -1]) if d else zeros
        return Components(rna, promoter, distal, gate_p, gate_d)

    def penalty(self, components, strength, gate_penalty):
        loss = strength * (components.promoter.square() + components.distal.square()).mean()
        if self.gate is not None:
            gates = [g for n, g in zip(self.shapes, components[3:], strict=True) if n]
            loss = loss + gate_penalty * (torch.stack(gates) - self.fixed).square().mean()
        return loss


def parameter_counts(model):
    def trainable(part):
        return sum(p.numel() for p in part.parameters()) if part is not None else 0

    return {
        "n_parameters": trainable(model),
        "rna_parameters": trainable(model.rna) + trainable(model.head),
        "promoter_parameters": trainable(model.promoter),
        "distal_parameters": trainable(model.distal),
        "gate_parameters": trainable(model.gate),
    }


def candidates_for(family, config):
    if family == "S0":
        return [c for c in config["candidates"] if c["id"] != "more_shrinkage"]
    return config["candidates"]


def fit_model(data, shape, gated, candidate, seed, config, *, epochs=None):
    """Same fit/score/stop convention as Phase 6 with a correction-specific training loss."""
    x, y, query, query_y, scaler = data
    if (query is None) != (epochs is not None):
        raise ValueError("Early stopping needs a training fold; final refits use fixed epochs")
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = StructuredNetwork(*shape, gated, config, candidate["dropout"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate["learning_rate"], weight_decay=candidate["weight_decay"]
    )
    train = config["training"]
    best_epoch, best_sse, history = None, np.inf, []
    reason = "fixed_epochs" if epochs is not None else "epoch_limit"
    for epoch in range(1, (epochs or train["max_epochs"]) + 1):
        model.train()
        for batch in torch.randperm(len(y), generator=shuffle).split(train["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            parts = model(x[batch])
            loss = F.mse_loss(parts.predict(), y[batch])
            if any(shape):
                loss = loss + model.penalty(
                    parts, candidate["correction_penalty"], config["architecture"]["gate_penalty"]
                )
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            parts = model(x)
            mse = F.mse_loss(parts.predict(), y).item()
            penalty = model.penalty(
                parts, candidate["correction_penalty"], config["architecture"]["gate_penalty"]
            ).item()
            sse = (
                float(np.sum((model(query).predict().numpy() - query_y) ** 2))
                if query is not None
                else None
            )
        history.append((epoch, mse, mse + penalty, None if sse is None else sse / len(query_y)))
        if not np.isfinite([mse, penalty]).all() or (sse is not None and not np.isfinite(sse)):
            return (
                {"status": "failed", "reason": "nonfinite_loss", "epochs_run": epoch},
                history,
                None,
            )
        if sse is None:
            continue
        if sse < best_sse:
            best_epoch, best_sse = epoch, sse
        if epoch - best_epoch >= train["patience"]:
            reason = "patience"
            break
    state = None
    if epochs is not None:
        state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
        state.update(mean=scaler.mean_, scale=scaler.scale_)
    result = {
        "status": "completed",
        "reason": reason,
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "query_sse": best_sse if query is not None else None,
    }
    return result, history, state


def train_job(job):
    name, spec, gene, blocks, final, y, config = job
    candidates = candidates_for(spec["family"], config)
    core = {"model": name, "gene_id": gene}
    cv, refits, histories, states = [], [], [], {}
    for fold, (x, y_fit, q, y_query) in enumerate(blocks):
        data = fold_data(x, y_fit, q, y_query)
        shape = (int(spec["promoter"]), x.shape[1] - 30 - int(spec["promoter"]))
        for candidate in candidates:
            for seed in config["seeds"]:
                meta = core | {"candidate": candidate["id"], "seed": seed, "fold": fold}
                info, losses, _ = fit_model(data, shape, spec["gated"], candidate, seed, config)
                cv.append(meta | info | {"n_fit": len(y_fit), "n_query": len(y_query)})
                histories.extend((*meta.values(), *row) for row in losses)
    tuned = selection(cv, candidates)
    shape = (int(spec["promoter"]), final.shape[1] - 30 - int(spec["promoter"]))
    metadata = core | {"n_features": final.shape[1], "n_promoter": shape[0], "n_distal": shape[1]}
    if tuned is None:
        return (
            cv,
            [
                metadata
                | {
                    "seed": seed,
                    "candidate": None,
                    "refit_epochs": None,
                    "cv_mse": None,
                    "status": "failed",
                    "reason": "no complete CV candidate",
                }
                for seed in config["seeds"]
            ],
            histories,
            states,
        )
    name_candidate, cv_mse, epochs = tuned
    chosen = next(c for c in candidates if c["id"] == name_candidate)
    data = fold_data(final, y)
    for seed in config["seeds"]:
        meta = core | {"candidate": name_candidate, "seed": seed, "fold": -1}
        info, losses, state = fit_model(
            data, shape, spec["gated"], chosen, seed, config, epochs=epochs
        )
        info.pop("best_epoch", None)
        info.pop("query_sse", None)
        histories.extend((*meta.values(), *row) for row in losses)
        refits.append(metadata | meta | info | {"cv_mse": cv_mse, "refit_epochs": epochs})
        if state is not None:
            states[seed] = state
    return cv, refits, histories, states


def replay(state, design, spec, candidate, config):
    p = int(spec["promoter"])
    model = StructuredNetwork(
        p, design.shape[1] - 30 - p, spec["gated"], config, candidate["dropout"]
    )
    model.load_state_dict({name: torch.from_numpy(state[name]) for name in model.state_dict()})
    model.eval()
    x = torch.from_numpy(((design - state["mean"]) / state["scale"]).astype(np.float32))
    with torch.inference_mode():
        value = model(x)
        return {
            name: result.numpy().astype(float)
            for name, result in zip(
                ["prediction", "rna", "promoter", "distal", "gate_p", "gate_d"],
                [value.predict(), *value],
                strict=True,
            )
        }
