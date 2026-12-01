"""Independent CPU MLP fits with training-fold checkpoint selection."""

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn


def init_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def network(n_features, widths, dropout, activation):
    first, second = widths
    nonlinearity = {"relu": nn.ReLU, "gelu": nn.GELU}[activation]
    return nn.Sequential(
        nn.Linear(n_features, first),
        nonlinearity(),
        nn.Dropout(dropout),
        nn.Linear(first, second),
        nonlinearity(),
        nn.Dropout(dropout),
        nn.Linear(second, 1),
    )


def fold_data(x, y, query=None, query_y=None):
    scaler = StandardScaler().fit(x)
    fit = torch.from_numpy(scaler.transform(x).astype(np.float32))
    query = None if query is None else torch.from_numpy(scaler.transform(query).astype(np.float32))
    return fit, torch.from_numpy(y.astype(np.float32)), query, query_y, scaler


def fit_mlp(data, candidate, seed, training, *, epochs=None):
    x, y, query, query_y, scaler = data
    if (query is None) != (epochs is not None):
        raise ValueError("Early stopping requires a training-fold query, final fitting uses epochs")
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = network(x.shape[1], candidate["widths"], candidate["dropout"], training["activation"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=candidate["learning_rate"], weight_decay=candidate["weight_decay"]
    )
    best_epoch, best_mse, sse, history = None, float("inf"), None, []
    reason = "fixed_epochs" if epochs is not None else "epoch_limit"
    for epoch in range(1, (epochs or training["max_epochs"]) + 1):
        model.train()
        for batch in torch.randperm(len(y), generator=shuffle).split(training["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[batch]).ravel(), y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            train_mse = nn.functional.mse_loss(model(x).ravel(), y).item()
            query_sse = (
                float(np.sum((model(query).ravel().numpy() - query_y) ** 2))
                if query is not None
                else None
            )
        query_mse = query_sse / len(query_y) if query_sse is not None else None
        history.append((epoch, train_mse, query_mse))
        if not np.isfinite(train_mse) or (query_mse is not None and not np.isfinite(query_mse)):
            return {"status": "failed", "reason": "nonfinite_loss"}, history, None
        if query_mse is None:
            continue
        if query_mse < best_mse:
            best_epoch, best_mse, sse = epoch, query_mse, query_sse
        if epoch - best_epoch >= training["patience"]:
            reason = "patience"
            break
    state = None
    if query is None:
        state = {name: value.detach().numpy().copy() for name, value in model.state_dict().items()}
        state.update(mean=scaler.mean_, scale=scaler.scale_)
    return (
        {
            "status": "completed",
            "reason": reason,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "query_sse": sse,
        },
        history,
        state,
    )


def selection(cv_rows, candidates):
    """Pooled query MSE across folds and seeds, ties resolved by candidate order."""
    scores = {}
    for candidate in candidates:
        key = candidate["id"]
        rows = [row for row in cv_rows if row["candidate"] == key]
        if rows and all(row["status"] == "completed" for row in rows):
            scores[key] = sum(row["query_sse"] for row in rows) / sum(
                row["n_query"] for row in rows
            )
    if not scores:
        return None
    best = min(scores, key=scores.get)
    epochs = [row["best_epoch"] for row in cv_rows if row["candidate"] == best]
    return best, scores[best], int(np.floor(np.median(epochs) + 0.5))


def train_gene_model(job):
    """Train a complete gene/family across folds, then all final initializations."""
    model, gene, folds, design, y, config = job
    key = {"model": model, "gene_id": gene}
    cv_rows, final_rows, histories, states = [], [], [], {}
    for fold, (x, fit_y, query, query_y) in enumerate(folds):
        data = fold_data(x, fit_y, query, query_y)
        for candidate in config["candidates"]:
            for seed in config["seeds"]:
                meta = key | {"candidate": candidate["id"], "seed": seed, "fold": fold}
                result, history, _ = fit_mlp(data, candidate, seed, config["training"])
                cv_rows.append(meta | result | {"n_fit": len(fit_y), "n_query": len(query_y)})
                histories.extend((*meta.values(), *point) for point in history)

    tuning = selection(cv_rows, config["candidates"])
    if tuning is None:
        final_rows = [
            key
            | {
                "candidate": None,
                "seed": seed,
                "fold": -1,
                "status": "failed",
                "reason": "no complete CV candidate",
                "cv_mse": None,
                "refit_epochs": None,
                "n_features": design.shape[1],
            }
            for seed in config["seeds"]
        ]
        return cv_rows, final_rows, histories, states
    candidate_id, cv_mse, epochs = tuning
    candidate = next(c for c in config["candidates"] if c["id"] == candidate_id)
    data = fold_data(design, y)
    for seed in config["seeds"]:
        meta = key | {"candidate": candidate_id, "seed": seed, "fold": -1}
        result, history, state = fit_mlp(data, candidate, seed, config["training"], epochs=epochs)
        result.pop("best_epoch", None)
        result.pop("query_sse", None)
        final_rows.append(
            meta
            | result
            | {"cv_mse": cv_mse, "refit_epochs": epochs, "n_features": design.shape[1]}
        )
        histories.extend((*meta.values(), *point) for point in history)
        if state is not None:
            states[seed] = state
    return cv_rows, final_rows, histories, states


def predict_checkpoint(state, design, candidate, training):
    """Reopen portable numeric weights and scaling in the original CPU network."""
    model = network(
        design.shape[1], candidate["widths"], candidate["dropout"], training["activation"]
    )
    model.load_state_dict({key: torch.from_numpy(state[key]) for key in model.state_dict()})
    # Match sklearn's float64 scaling before casting to the network dtype.
    x = torch.from_numpy(((design - state["mean"]) / state["scale"]).astype(np.float32))
    model.eval()
    with torch.inference_mode():
        return model(x).ravel().numpy().astype(float)
