"""Conditional ridge and Phase 6 MLP prediction from qualified RNA-only kinetics."""

import json
import pickle

import numpy as np
import pandas as pd
import yaml

from cisreg.analysis.phase5a_learning import Family, families
from cisreg.analysis.phase11_kinetics import RecountInputs
from cisreg.data.phase11_bam import file_digest, frozen_barcodes, run_counter, scan_bam
from cisreg.evaluation.phase3_metrics import regression_metrics
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import RidgeFit, best_alphas, context_log, ridge_grid
from cisreg.features.phase7_links import permuted_blocks
from cisreg.models.phase6_mlp import init_worker, predict_checkpoint, train_gene_model
from cisreg.phase1 import artifacts, write_json
from cisreg.phase5a import evaluate_models, fit_prediction_models

PERMUTATION_SEEDS = (503, 521)


def permutation_designs(learn, windows, final, output):
    designs, ledger = {}, []
    for block, (fit, query) in enumerate([*windows, (final, np.empty(0, dtype=int))]):
        pcs = learn.rna.context(fit)[1]
        n_states = min(10, max(1, len(fit) // 30))
        states, labels, sources = permuted_blocks(
            pcs[fit], [pcs[query]], n_states=n_states, state_seed=42, seeds=PERMUTATION_SEEDS
        )
        lsi = learn.atac.context(fit)[1]
        for seed, (a, b) in sources.items():
            designs[block, seed] = (lsi[fit[a]], lsi[query[b]])
            for rows, donor_rows, state in ((fit, a, labels[0]), (query, b, labels[1])):
                if len(rows):
                    ledger.append(
                        {
                            "fold": block,
                            "seed": seed,
                            "block": "fit" if rows is fit else "query",
                            "ids": learn.rna.ids[rows].tolist(),
                            "source_ids": learn.rna.ids[rows[donor_rows]].tolist(),
                            "rna_state": state.tolist(),
                        }
                    )
        if block == len(windows):
            with (output / "permutation_states.pkl").open("wb") as handle:
                pickle.dump(states, handle, protocol=5)
    write_json(output / "permutation_ledger.json", ledger)
    return designs


def fit_permuted_ridge(blocks, x, y, config):
    grid = config["alpha_grid"]
    sse = [
        np.sum((ridge_grid(fit_x, fit_y, query_x, grid)[:, 0, :] - query_y[:, None]) ** 2, axis=0)
        for fit_x, fit_y, query_x, query_y in blocks
    ]
    alpha = best_alphas(np.sum(sse, axis=0), sum(len(b[3]) for b in blocks), config)[0]
    return RidgeFit(alpha).fit(x, y), alpha


def train_neural(learn, config, paths):
    names = {"V0", "V1", "V2", "V3", "V-RNA-depth", "V-ATAC-depth", "V3-random"}
    variants = [
        *(f for f in families(learn.config) if f.name in names and f.replicate <= 0),
        *(
            Family(f"V1-permuted-{seed}", "LSI_PERMUTED", replicate=seed)
            for seed in PERMUTATION_SEEDS
        ),
    ]
    output = paths["data"] / "primary/mlp"
    output.mkdir(exist_ok=True)
    indices = np.arange(len(learn.rna.ids))
    folds = learn.rna.splits(indices, 5)
    permuted = permutation_designs(learn, folds, indices, output)
    registry, cv, histories = [], [], []
    for j, gene in enumerate(learn.genes):
        for variant in variants:
            blocks = []
            is_permuted = variant.role == "LSI_PERMUTED"
            for fold, (fit, query) in enumerate(folds):
                base = learn.base_features(fit, j)
                if is_permuted:
                    fit_a, query_a = permuted[fold, variant.replicate]
                else:
                    extra, _ = learn.extra(variant, fit, j, learn.oof(fit, 3)[0])
                    fit_a, query_a = extra[fit], extra[query]
                fit_y, query_y = learn.labels(fit, fit), learn.labels(fit, query)
                blocks.append(
                    (
                        np.column_stack([base[fit], fit_a]),
                        fit_y[:, j],
                        np.column_stack([base[query], query_a]),
                        query_y[:, j],
                    )
                )
            if is_permuted:
                extra, _ = permuted[len(folds), variant.replicate]
                spec = None
            else:
                extra, spec = learn.extra(variant, indices, j, learn.oof(indices, 5)[0])
            final_x = np.column_stack([learn.base_features(indices, j), extra])
            y = learn.labels(indices, indices)[:, j]
            if is_permuted:
                ridge, alpha = fit_permuted_ridge(blocks, final_x, y, learn.config)
                name = output / f"{variant.name}-{gene}-ridge.pkl"
                with name.open("wb") as handle:
                    pickle.dump(ridge, handle, protocol=5)
                registry.append(
                    {
                        "algorithm": "ridge",
                        "model": variant.name,
                        "gene_id": gene,
                        "seed": -1,
                        "role": variant.role,
                        "permutation_seed": variant.replicate,
                        "alpha": alpha,
                        "checkpoint": name.name,
                        "sha256": file_digest(name),
                    }
                )
            scores, selections, history, states = train_gene_model(
                (variant.name, gene, blocks, final_x, y, config)
            )
            cv.extend(scores)
            histories.extend(history)
            if set(states) != set(config["seeds"]):
                raise ValueError(f"Incomplete MLP refits for {variant.name} {gene}")
            for item in selections:
                seed = item["seed"]
                checkpoint = output / f"{variant.name}-{gene}-{seed}.npz"
                np.savez_compressed(checkpoint, **states[seed])
                registry.append(
                    item
                    | {
                        "checkpoint": checkpoint.name,
                        "sha256": file_digest(checkpoint),
                        "role": variant.role,
                        "spec": spec,
                        "algorithm": "MLP",
                        "permutation_seed": variant.replicate,
                    }
                )
    write_json(output / "registry.json", registry)
    pd.DataFrame(cv).to_csv(paths["tables"] / "velocity_mlp_cv.csv", index=False)
    cols = ["model", "gene", "candidate", "seed", "fold", "epoch", "train_mse", "query_mse"]
    pd.DataFrame(histories, columns=cols).to_csv(
        paths["tables"] / "velocity_mlp_history.csv.gz", index=False
    )
    return registry, output


def evaluate_neural(learn, registry, output, reader, config, paths):
    ids = reader.selected_ids("validation")
    s, u = reader.read(ids, purpose="frozen_validation")
    rna, atac = reader.paired.read(ids, purpose="frozen_validation")
    log, keep, valid = context_log(rna, reader.paired.genes, reader.paired.targets)
    eligible = (
        (np.asarray(s.sum(axis=1)).ravel() > 0) & (np.asarray(u.sum(axis=1)).ravel() > 0) & valid
    )
    s, u, rna, atac = s[eligible], u[eligible], rna[eligible], atac[eligible]
    with (paths["data"] / "primary/frozen_state.pkl").open("rb") as handle:
        state = pickle.load(handle)
    model = state["kinetics"]
    pcs = state["rna"].transform(log[eligible], reader.paired.genes[keep], state="log_normalized")
    lsi = state["atac"].transform(atac, reader.paired.peaks, state="count_like")
    current = model.spliced_features(s, reader.genes)
    observed = model.transform(s, u, reader.genes)
    with (output / "permutation_states.pkl").open("rb") as handle:
        labels = pickle.load(handle).predict(pcs)
    permuted = {
        seed: derangement(labels, np.arange(len(labels)), seed + 104729)
        for seed in PERMUTATION_SEEDS
    }
    write_json(
        output / "validation_permutations.json",
        [
            {
                "seed": seed,
                "ids": ids[eligible].tolist(),
                "source_ids": ids[eligible][source].tolist(),
                "rna_state": labels.tolist(),
            }
            for seed, source in permuted.items()
        ],
    )
    shared = {
        "LSI": lsi,
        "ATAC_DEPTH": technical_depth(atac),
        "RNA_DEPTH": technical_depth(rna[:, keep]),
        "RNA": pcs[:, :0],
    }
    scores, predictions = [], []
    for row in registry:
        j = state["genes"].index(row["gene_id"])
        role = row["role"]
        if role in {"P", "PD"}:
            extra = learn.cis.build(row["spec"], role, counts=atac)
        elif role == "LSI_PERMUTED":
            extra = lsi[permuted[row["permutation_seed"]]]
        else:
            extra = shared[role]
        x = np.column_stack([pcs, current[:, j, :], extra])
        checkpoint = output / row["checkpoint"]
        if file_digest(checkpoint) != row["sha256"]:
            raise ValueError("Frozen MLP checkpoint changed")
        if row["algorithm"] == "ridge":
            with checkpoint.open("rb") as handle:
                yhat = pickle.load(handle).predict(x)
        else:
            candidate = next(c for c in config["candidates"] if c["id"] == row["candidate"])
            with np.load(checkpoint) as weights:
                yhat = predict_checkpoint(weights, x, candidate, config["training"])
        scores.append(
            {k: row[k] for k in ("algorithm", "model", "gene_id", "seed")}
            | regression_metrics(observed[:, j], yhat)
        )
        predictions.append(yhat)
    frame = pd.DataFrame(scores)
    frame[frame.algorithm.eq("MLP")].to_csv(
        paths["tables"] / "velocity_mlp_metrics.csv", index=False
    )
    frame[frame.model.str.contains("permuted")].to_csv(
        paths["tables"] / "velocity_atac_permutation_metrics.csv", index=False
    )
    np.savez_compressed(
        output / "validation_predictions.npz",
        ids=ids[eligible].to_numpy(dtype=str),
        estimates=np.column_stack(predictions),
        outcomes=observed,
    )


def fit_and_evaluate(root, paths):
    work, data = paths["work"], paths["data"]
    config = {
        key: yaml.safe_load((root / f"configs/phase{phase}.yaml").read_text())
        for key, phase in (("run", 11), ("ridge", "5a"), ("mlp", 6))
    }
    neural = config["mlp"]
    neural["candidates"] = [c for c in neural["candidates"] if c["id"] in {"baseline", "faster_lr"}]
    gate = json.loads((paths["metrics"] / "kinetic_status.json").read_text())
    if gate["status"] != "passed" or len(gate["qualified_genes"]) < 5:
        raise PermissionError("Velocity prediction requires the unchanged primary gate")
    init_worker()
    record = json.loads((work / "recount_complete.json").read_text())
    path = work / record["path"]
    if file_digest(path) != record["sha256"]:
        raise ValueError("Frozen training recount changed")
    train = RecountInputs(root, path)
    with np.load(data / "primary_training_velocity.npz") as state:
        ids = pd.Index(state["ids"])
    cv = pd.read_csv(data / "CV_membership.csv").set_index("cell_id")
    s, u = train.read(ids, purpose="fit")
    rna = train.original_rna(ids, purpose="fit")
    kinetic = {}
    for name in ("primary", "p98"):
        with (data / f"{name}_kinetics.pkl").open("rb") as handle:
            kinetic[name] = pickle.load(handle)
    training = (ids, s, u, rna, cv.loc[ids, "fold"].to_numpy(), kinetic, None, gate)
    ridge = fit_prediction_models(train, training, config["ridge"], paths)
    learn = ridge["primary"][0]
    registry, output = train_neural(learn, neural, paths)
    freeze_path = data / "training_choices_freeze.json"
    frozen = [
        p
        for p in data.rglob("*")
        if p.is_file() and p != freeze_path and "validation" not in p.name
    ]
    write_json(
        freeze_path,
        {
            "status": "frozen_before_validation_recount",
            "training_ids": ids.tolist(),
            "artifacts": artifacts(root, frozen),
        },
    )
    bam = work / "recount_validation.bam"
    threads = config["run"]["recount_threads"]
    ledger = scan_bam(
        work / "skin.late.anagen.rna.norg.bam",
        frozen_barcodes(root),
        bam,
        threads=threads,
        partition="validation",
    )
    write_json(work / "validation_alignment_ledger.json", ledger)
    val_path = run_counter(
        work / "tools/bin/velocyto-rs",
        bam,
        work / "gencode_m25_bam_contigs.gtf",
        work,
        "recount_validation",
        threads,
    )
    val = RecountInputs(root, val_path, partition="validation")
    if not val.genes.equals(train.genes):
        raise ValueError("Recount feature universes differ across partitions")
    evaluate_models(val, ridge, config["ridge"], paths)
    evaluate_neural(learn, registry, output, val, neural, paths)
    write_json(
        paths["metrics"] / "velocity_prediction.json",
        {
            "status": "completed",
            "qualified_genes": gate["qualified_genes"],
            "evaluation_measurements_opened": True,
            "mlp_refits": sum(row["algorithm"] == "MLP" for row in registry),
            "permuted_ridge_refits": sum(row["algorithm"] == "ridge" for row in registry),
            "no_test_measurement_reads": True,
        },
    )
