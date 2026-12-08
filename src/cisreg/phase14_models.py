"""Freeze training-side Phase 4, 10 and 13 transforms and final comparisons."""

from collections import Counter

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from cisreg.analysis.phase10_outputs import load_predictions
from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import Phase4Archive, ReadGuard, measurements
from cisreg.data.phase7_inputs import depth_features
from cisreg.features.phase4_atac import derangement, technical_depth
from cisreg.features.phase4_rna import RNAEngine, context_log, measured_outcomes
from cisreg.features.phase10_human import block_permutations, matrices
from cisreg.models.phase10_training import checked_manifest
from cisreg.models.phase13_ridge import RidgePath, choose, grids
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase13_mouse import load_scope, read_json_file
from cisreg.phase14_access import PHASE10, PHASE13, WORK, FinalHuman

HUMAN = {
    "H-depth": "H-M0",
    "H-global-depth": "H-M1",
    "H-R0": "H-R0",
    "H-depth-global-perm-503": "H-MP503",
    "H-depth-global-perm-521": "H-MP521",
}
HUMAN_GENES = ["ALAS2", "AHSP", "HBB", "GYPA", "KLF1", "GATA1", "SLC4A1", "EPB42", "CA1", "FECH"]


def mouse_features(pcs, lsi, depth, groups, config, salt):
    primary = {"M-R0": pcs, "M-RD": np.column_stack([pcs, depth])}
    primary["M-RDA"] = np.column_stack([primary["M-RD"], lsi])
    ledger = {}
    for seed in config["permutation_seeds"]:
        moved = derangement(groups, np.arange(len(groups)), seed + salt)
        np.testing.assert_array_equal(groups, groups[moved])
        primary[f"M-RDA-P{seed}"] = np.column_stack([primary["M-RD"], lsi[moved]])
        ledger[seed] = moved
    return primary, ledger


def fit_primary(root, reader, config):
    archive = Phase4Archive(root)
    protocol = yaml.safe_load((root / "configs/phase13.yaml").read_text())
    ids, rna, atac, y, hashes = measurements(reader, archive, "train")
    log, keep, eligible = context_log(rna, reader.genes, reader.targets)
    assert eligible.all()
    depth = depth_features(np.asarray(rna[:, keep].sum(axis=1)).ravel(), log, technical_depth(atac))
    folds = (
        pd.read_csv(archive.data / "CV_membership.csv", index_col="cell_id")
        .loc[ids]
        .fold.to_numpy()
    )
    families = config["mouse_primary_models"]
    settings = {}
    for model in families:
        mode = "original" if model == "M-R0" else "block"
        has_atac = model not in {"M-R0", "M-RD"}
        settings[model] = (
            mode,
            grids(protocol, archive.config["alpha_grid"], has_atac, original_grid=True)[mode],
            30 if model == "M-R0" else 34,
        )
    errors = {name: np.zeros((len(info[1]), y.shape[1])) for name, info in settings.items()}
    rows, selections, block_ledger = [], [], []
    work = root / WORK / "mouse_primary"
    work.mkdir(exist_ok=True)
    for fold in [*range(5), -1]:
        fit, q = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        pc, ls = load_scope(archive, ids, fit, atac)
        cluster = KMeans(n_clusters=10, n_init=10, random_state=42).fit(pc[fit])
        x, perms = mouse_features(pc[fit], ls[fit], depth[fit], cluster.labels_, config, 0)
        if fold >= 0:
            queries, query_perms = mouse_features(
                pc[q], ls[q], depth[q], cluster.predict(pc[q]), config, 104729
            )
            assert set(ids[fit]).isdisjoint(ids[q])
        else:
            query_perms = {}
        block_ledger.append(
            dict(
                fold=fold,
                fit_ids=ids[fit].tolist(),
                query_ids=ids[q].tolist(),
                permuted_fit={s: ids[fit][p].tolist() for s, p in perms.items()},
                permuted_query={s: ids[q][p].tolist() for s, p in query_perms.items()},
            )
        )
        for model, (mode, pairs, width) in settings.items():
            trainer = RidgePath(x[model], y[fit], width)
            if fold >= 0:
                loss = trainer.cross_validate(queries[model], y[q], pairs, mode)
                errors[model] += loss / len(ids)
                for (penalty, ratio), scores in zip(pairs, loss, strict=True):
                    rows.extend(
                        dict(
                            model=model,
                            fold=fold,
                            lambda_or_alpha=penalty,
                            ratio=ratio,
                            gene=gene,
                            mse=float(error) / len(q),
                        )
                        for gene, error in zip(reader.targets, scores, strict=True)
                    )
                continue
            best = choose(pairs, errors[model], archive.config)
            coefficients, df = trainer.fit_selected(pairs, mode, best)
            np.savez_compressed(
                work / f"{model}.npz",
                mean=trainer.scaler.mean_,
                scale=trainer.scaler.scale_,
                coef=coefficients,
                intercept=trainer.mean,
                genes=np.asarray(reader.targets),
            )
            for j, (p, ratio) in enumerate(best):
                alpha = p * len(fit) if mode == "block" else p
                selections.append(
                    dict(
                        model=model,
                        gene=reader.targets[j],
                        strategy=mode,
                        alpha_rna_depth=alpha,
                        alpha_atac=alpha * ratio if width < coefficients.shape[0] else None,
                        effective_df=df[j],
                        cv_mse=errors[model][pairs.index((p, ratio)), j],
                    )
                )
    key = RNAEngine.key(np.arange(len(ids)))
    with archive.load(f"preprocessing/rna_context_{key}.npz") as f:
        np.savez_compressed(
            work / "rna.npz",
            **{
                name: f[name]
                for name in ("fit_ids", "feature_ids", "keep", "hvg_mask", "components", "mean")
            },
        )
    with archive.load(f"preprocessing/atac_lsi_{key}.npz") as f:
        np.savez_compressed(
            work / "atac.npz", **{name: f[name] for name in ("fit_ids", "idf", "components")}
        )
    joblib.dump(cluster, work / "states.joblib")
    pd.DataFrame(selections).to_csv(work / "selections.csv", index=False)
    pd.DataFrame(rows).to_csv(work / "training_cv.csv", index=False)
    write_json(
        work / "training_membership.json",
        dict(
            blocks=block_ledger,
            sources=archive.verified,
            permitted_input_hashes=hashes,
            measurement_log=reader.log,
        ),
    )
    return archive


def predict_primary(root, rna, atac, reader, ids, config):
    work = root / WORK / "mouse_primary"
    log, keep, valid = context_log(rna, reader.genes, reader.targets)
    depth = depth_features(np.asarray(rna[:, keep].sum(axis=1)).ravel(), log, technical_depth(atac))
    with np.load(work / "rna.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(f["feature_ids"], reader.genes)
        np.testing.assert_array_equal(f["keep"], keep)
        pcs = log[:, f["hvg_mask"]] @ f["components"].T - f["mean"] @ f["components"].T
        pcs = pcs.astype(float)
    with np.load(work / "atac.npz", allow_pickle=False) as f:
        tfidf = normalize(atac.astype(np.float32), norm="l1").multiply(f["idf"]).tocsr()
        lsi = tfidf @ f["components"].T
    valid &= atac.getnnz(axis=1) > 0
    included = np.flatnonzero(valid)
    groups = joblib.load(work / "states.joblib").predict(pcs[included])
    features, perm = mouse_features(
        pcs[included], lsi[included], depth[included], groups, config, 209458
    )
    y = measured_outcomes(rna[included], reader.genes, reader.targets)
    predicted = {}
    for model, x in features.items():
        with np.load(work / f"{model}.npz", allow_pickle=False) as state:
            np.testing.assert_array_equal(state["genes"], reader.targets)
            predicted[model] = ridge_predict(state, x)
    ledger = [
        dict(
            seed=seed,
            ids=np.asarray(ids)[included].tolist(),
            sources=np.asarray(ids)[included][idx].tolist(),
            labels=groups.tolist(),
        )
        for seed, idx in perm.items()
    ]
    return included, y, predicted, ledger


def ridge_predict(state, x):
    return ((x - state["mean"]) / state["scale"]) @ state["coef"] + state["intercept"]


def panel_registry(root, config, train_ids):
    work = root / PHASE13 / "panel"
    freeze = read_json_file(work / "training_freeze.json")
    if freeze["fit_ids"] != train_ids or not artifacts_valid(root, freeze["checkpoints"]):
        raise ValueError("Phase 13 panel freeze or inputs differ")
    panel = pd.read_csv(root / "results/phase13/panel/frozen_panel.csv").gene.tolist()
    assert len(panel) == 250 and panel == freeze["allowed_gene_panel"]
    checkpoints = {}
    for path in (work / "checkpoints").glob("*.npz"):
        with np.load(path, allow_pickle=False) as f:
            key = f"{f['model']}/{f['strategy']}"
            if key in config["mouse_panel_models"] and str(f["model_gene"]) == "":
                np.testing.assert_array_equal(f["genes"], panel)
                if key in checkpoints:
                    raise ValueError("Duplicate panel checkpoint")
                checkpoints[key] = str(path.relative_to(root))
    if checkpoints.keys() != set(config["mouse_panel_models"]):
        raise ValueError("Incomplete frozen panel model roster")
    return dict(genes=panel, checkpoints=checkpoints)


def predict_panel(root, rna, atac, reader, ids, panel, config):
    from cisreg.phase13_aggregation import build

    state = joblib.load(root / PHASE13 / "panel/preprocessing.pkl")
    log, _, valid = context_log(rna, reader.genes, panel["genes"])
    valid &= atac.getnnz(axis=1) > 0
    ix = np.flatnonzero(valid)
    design, permutations = build(
        state,
        rna[ix],
        atac[ix],
        np.asarray(ids)[ix],
        reader,
        panel["genes"],
        config,
        209458,
        eligible=set(),
    )
    del log
    results = {}
    for name, path in panel["checkpoints"].items():
        with np.load(root / path, allow_pickle=False) as checkpoint:
            results[name] = ridge_predict(checkpoint, design[name.split("/")[0], None])
    return ix, measured_outcomes(rna[ix], reader.genes, panel["genes"]), results, permutations


def human_registry(root, config):
    old, new = root / PHASE10, root / PHASE13 / "human"
    frozen = read_json_file(old / "protocol.json")["config"]
    checked_manifest(old, "training_complete.json")
    checked_manifest(new, "training_complete.json")
    assert frozen["mlp"]["seeds"] == config["human_neural_seeds"]
    assert frozen["human"]["permutation_seeds"] == config["permutation_seeds"]
    assert read_json_file(old / "panel.json")["targets"] == HUMAN_GENES
    registry = []
    for source in (old, new):
        data = pd.read_csv(source / "model_registry.csv", dtype={"candidate": str})
        if source == old:
            data = data[
                (data.algorithm.eq("mlp") & data.model.isin(["H-depth", "H-global-depth"]))
                | (data.algorithm.eq("ridge") & data.model.isin(["H-R0", "H-depth"]))
            ]
        data = data.copy()
        data["checkpoint"] = [str((source / p).relative_to(root)) for p in data.checkpoint]
        registry.append(data)
    rows = pd.concat(registry, ignore_index=True)
    assert set(rows.gene) == set(HUMAN_GENES)
    counts = Counter((r.algorithm, r.model) for r in rows.itertuples())
    assert counts == {
        ("mlp", key): 30
        for key in (
            "H-depth",
            "H-global-depth",
            "H-depth-global-perm-503",
            "H-depth-global-perm-521",
        )
    } | {("ridge", "H-R0"): 10, ("ridge", "H-depth"): 10}
    assert not rows.duplicated(["algorithm", "model", "gene", "seed"]).any()
    for (model, gene), group in rows[rows.algorithm.eq("mlp")].groupby(["model", "gene"]):
        assert set(group.seed) == set(config["human_neural_seeds"]), (model, gene)
    return rows


def predict_human(root, reader, ids, rna, atac, registry, config):
    old = root / PHASE10
    protocol = read_json_file(old / "protocol.json")["config"]
    scope = joblib.load(old / "transforms.joblib")["final"]
    data = matrices(
        rna, atac, reader.meta.loc[ids], reader.var["rna"].index.to_numpy(str), HUMAN_GENES
    )
    p = scope["rna"].transform(data["log"], data["genes"], state="log_normalized")
    a = scope["atac"].transform(
        data["atac"], reader.var["atac"].index.to_numpy(str), state="counts"
    )
    depth = np.column_stack([p, data["depth"]])
    perms, ledger = block_permutations(p, data["meta"], scope["states"], config)
    features = {"H-R0": p, "H-depth": depth, "H-global-depth": np.column_stack([depth, a])}
    for seed, source in perms.items():
        features[f"H-depth-global-perm-{seed}"] = np.column_stack([depth, a[source]])
    result = load_predictions(registry, {g: features for g in HUMAN_GENES}, root, protocol)
    names = registry[["algorithm", "model", "gene", "seed"]].copy()
    names["model"] = [
        HUMAN.get(row.model, row.model) if row.algorithm == "mlp" else f"{row.model}-ridge"
        for row in names.itertuples()
    ]
    return data, names, result, ledger


def preflight_dry_run(root, config, mouse_roster, human_roster):
    guard = ReadGuard(root)
    reader = PairedMeasurements(root)
    archive = fit_primary(root, reader, config)
    panel = panel_registry(root, config, mouse_roster["train"])
    reader.frozen = guard.training_frozen = True
    ids, rna, atac, expected, _ = measurements(reader, archive, "validation")
    ix, y, predictions, _ = predict_primary(root, rna, atac, reader, ids, config)
    np.testing.assert_allclose(expected, y, atol=1e-12)
    assert len(ix) == 660
    base = np.mean((y - predictions["M-R0"]) ** 2, axis=0)
    old = pd.read_csv(archive.tables / "per_gene_metrics.csv")
    old = old[old.model.eq("R0")].set_index("gene_id").loc[reader.targets]
    np.testing.assert_allclose(old.mse, base, atol=1e-7)
    settings = yaml.safe_load((root / "configs/phase13.yaml").read_text())
    px, panel_y, panel_pred, _ = predict_panel(root, rna, atac, reader, ids, panel, settings)
    assert len(px) == 660 and panel_y.shape == (660, 250)
    assert all(np.isfinite(p).all() for p in [*predictions.values(), *panel_pred.values()])
    with np.load(root / PHASE13 / "panel/validation_predictions.npz") as archive_panel:
        np.testing.assert_array_equal(archive_panel["ids"], ids)
        np.testing.assert_array_equal(archive_panel["y"], panel_y)
        keys = archive_panel["keys"]
        for model, pred in panel_pred.items():
            name, strategy = model.split("/")
            columns = [
                np.flatnonzero((keys[:, 0] == name) & (keys[:, 1] == strategy) & (keys[:, 2] == g))[
                    0
                ]
                for g in panel["genes"]
            ]
            np.testing.assert_allclose(archive_panel["predictions"][:, columns], pred, atol=5e-6)
    human = FinalHuman(root)
    registry = human_registry(root, config)
    hid = human_roster["validation"]
    hrna, hatac = human.counts("validation", hid)
    h, _, hp, _ = predict_human(root, human, hid, hrna, hatac, registry, config)
    assert len(h["meta"]) == len(hid) and np.isfinite(hp).all()
    # The archived validation metrics are a development fixture for the test harness.
    control = pd.read_csv(root / "results/phase13/human/macro.csv").set_index("model")
    from cisreg.analysis.phase10_outputs import summarize

    compiled = summarize(registry, HUMAN_GENES, h, hp, config["human_r2_variance_floor"])[-1]
    mlps = compiled[compiled.algorithm.eq("mlp")].set_index("model")
    np.testing.assert_allclose(
        mlps.donor_macro_r2, control.loc[mlps.index].donor_macro_r2, atol=1e-7
    )
    registry.to_csv(root / WORK / "human_registry.csv", index=False)
    assert not guard.blocked
    return {
        "mouse_primary": reader.targets,
        "mouse_panel": panel,
        "human": HUMAN_GENES,
        "mouse_finite_predictions": 660,
        "human_finite_predictions": len(hid),
        "human_development_access": human.development,
        "mouse_development_access": reader.log,
    }
