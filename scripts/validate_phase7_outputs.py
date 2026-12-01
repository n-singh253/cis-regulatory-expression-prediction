"""Audit Phase 7 split boundaries and reconstruct links, fits, and performance."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from cisreg.data.phase4_inputs import PairedMeasurements
from cisreg.data.phase6_inputs import GENES, Phase4Archive, measurements
from cisreg.data.phase7_inputs import LinkReadGuard, fit_links
from cisreg.features.phase4_atac import technical_depth
from cisreg.features.phase4_rna import RNAEngine, best_alphas
from cisreg.features.phase7_links import Coaccessibility
from cisreg.models.phase6_mlp import init_worker, predict_checkpoint, selection
from cisreg.phase1 import artifacts_valid, write_json
from cisreg.phase7 import locations


def read_json(path):
    return json.loads(path.read_text())


def same(actual, expected, *, atol=2e-8):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=2e-8, equal_nan=True)


def validate_memberships(paths, reader, ids, validation_ids, config):
    fold_data = pd.read_csv(paths["data"] / "CV_membership.csv")
    np.testing.assert_array_equal(fold_data.cell_id, ids)
    np.testing.assert_array_equal(validation_ids, reader.selected_ids("validation"))
    assert not pd.Index(ids).isin(validation_ids).any()
    folds = fold_data.fold.to_numpy()
    members = pd.read_csv(paths["data"] / "fitting_membership.csv")
    blocks = {-1: np.arange(len(ids))} | {f: np.flatnonzero(folds != f) for f in set(folds)}
    fit_groups = {}
    for fold, fit in blocks.items():
        local = members[members.fold.eq(fold)]
        assert local.fit_scope.eq(RNAEngine.key(fit)).all()
        np.testing.assert_array_equal(local.cell_id, ids[fit])
        assert local.atac_neighborhood.min() == 0
        fit_groups[fold] = local.set_index("cell_id").rna_state

    prep = paths["preprocessing"]
    for item in read_json(prep / "rna_fitting_ledger.json"):
        assert len(item["fit_ids"]) == len(set(item["fit_ids"]))
        assert set(item["fit_ids"]).issubset(ids)
        if item["kind"] == "RNA_context":
            with np.load(prep / f"rna_context_{item['scope']}.npz", allow_pickle=False) as state:
                np.testing.assert_array_equal(state["fit_ids"], item["fit_ids"])
                protected = np.isin(state["feature_ids"], GENES)
                assert protected.sum() == len(GENES)
                np.testing.assert_array_equal(state["keep"], ~protected)
    lsi = read_json(prep / "atac_fitting_ledger.json")
    assert {item["scope"]: item["fit_ids"] for item in lsi} == {
        RNAEngine.key(fit): ids[fit].tolist() for fit in blocks.values()
    }

    permutations = pd.concat(
        [
            pd.read_parquet(paths["data"] / f"{partition}_permutations.parquet")
            for partition in ["training", "validation"]
        ]
    )
    seeds = config["controls"]["permutation_seeds"]
    expected = {
        (fold, label, seed)
        for fold in blocks
        for label in (["fit", "validation"] if fold == -1 else ["fit", "query"])
        for seed in seeds
    }
    groups = permutations.groupby(["fold", "block", "seed"])
    assert set(groups.groups) == expected
    for (fold, label, _), group in groups:
        before = (
            ids[blocks[fold]]
            if label == "fit"
            else validation_ids
            if label == "validation"
            else ids[folds == fold]
        )
        np.testing.assert_array_equal(group.cell_id, before)
        assert set(group.source_cell_id) == set(before)
        states = group.set_index("cell_id", verify_integrity=True).rna_state
        np.testing.assert_array_equal(states.loc[group.source_cell_id], states)
        if label == "fit":
            np.testing.assert_array_equal(states, fit_groups[fold].loc[before])
        moved = group.source_cell_id.ne(group.cell_id)
        np.testing.assert_array_equal(moved, group.rna_state.map(states.value_counts()).gt(1))
    return blocks, members, int(permutations.shape[0])


def validate_links(reader, archive, paths, config, fit_scopes, members, freeze):
    ids, _, counts, _, sha = measurements(reader, archive, "train")
    assert freeze["train_sha256"] == sha
    cis = archive.mapping(reader, counts)
    depths = technical_depth(counts)
    peaks = cis.frame
    centers = (peaks.start.to_numpy() + peaks.end.to_numpy()) / 2
    links = read_json(paths["data"] / "selected_links.json")
    indexed = {(x["fold"], x["gene_id"]): x for x in links}
    assert len(indexed) == len(links) == len(fit_scopes) * len(GENES)
    all_candidates = pd.read_csv(paths["tables"] / "candidate_links.csv")
    coordinates = pd.read_csv(archive.tables / "peak_gene_mapping.csv").rename(
        columns={"nearest_TSS_midpoint_distance": "tss_distance_bp"}
    )
    assert all_candidates.genome.eq("GRCm38/mm10").all()
    archived = archive.selections("R3-promoter_distal")
    all_matches = []
    for fold, fit in fit_scopes.items():
        scope = RNAEngine.key(fit)
        with np.load(paths["preprocessing"] / f"atac_lsi_{scope}.npz", allow_pickle=False) as state:
            np.testing.assert_array_equal(state["fit_ids"], ids[fit])
            fit_counts = counts[fit]
            tf = normalize(fit_counts.astype(np.float32), norm="l1", axis=1)
            scores = tf.multiply(state["idf"]).tocsr() @ state["components"].T
        linker = Coaccessibility(fit_counts, scores.astype(float), depths[fit], config["linking"])
        np.testing.assert_array_equal(
            linker.groups, members[members.fold.eq(fold)].atac_neighborhood
        )
        for gene in GENES:
            selected = indexed[fold, gene]
            history = archived[gene]
            spec = history["final_spec"] if fold == -1 else history["folds"][fold]["spec"]
            annotated = coordinates[coordinates.gene_id.eq(gene)]
            distal = annotated[annotated.role.eq("distal_candidate")].drop(
                columns=["gene_id", "annotation_gene_id", "role"]
            )
            assert distal.tss_distance_bp.le(250000).all()
            assert len(annotated.chrom.unique()) == 1
            replay, candidates, matches = fit_links(
                linker, cis, gene, spec, distal, centers, config, (fold, scope)
            )
            expected = selected | {"random": {int(k): v for k, v in selected["random"].items()}}
            same(replay.pop("weights"), expected.pop("weights"))
            assert replay == expected
            all_matches.extend(matches)
            rows = all_candidates[all_candidates.fold.eq(fold) & all_candidates.gene_id.eq(gene)]
            rows = rows.set_index("peak_position", verify_integrity=True)
            candidates = candidates.set_index("peak_position", verify_integrity=True)
            np.testing.assert_array_equal(rows.index, candidates.index)
            for key in [
                "coaccess_score",
                "coaccess_correlation",
                "tss_distance_bp",
                "revised_rank",
                "original_rank",
                "detected_cells",
                "anchor_position",
            ]:
                same(rows[key], candidates[key])
            for seed, peaks_matched in replay["random"].items():
                assert int(seed) in config["controls"]["random_peak_seeds"]
                assert len(set(peaks_matched)) == len(replay["revised"])
                assert not set(peaks_matched) & set(replay["revised"])
    saved = pd.read_csv(paths["tables"] / "random_peak_matches.csv")
    keys = ["fold", "gene_id", "seed", "source_peak"]
    pd.testing.assert_frame_equal(
        saved.sort_values(keys, ignore_index=True),
        pd.DataFrame(all_matches).sort_values(keys, ignore_index=True),
        check_dtype=False,
    )
    return len(links), len(all_candidates), len(all_matches)


def validate_choices(paths, protocol):
    choices = pd.read_csv(paths["tables"] / "ridge_training_choices.csv")
    cv = pd.read_csv(paths["tables"] / "ridge_cv_fits.csv")
    phase4 = protocol["phase4_config"]
    for row in choices.itertuples():
        folds = cv[cv.model.eq(row.model) & cv.gene_id.eq(row.gene_id)]
        assert not folds.duplicated(["fold", "alpha"]).any()
        assert set(folds.fold) == set(range(phase4["main_folds"]))
        errors = (folds.mse * folds.n_query).groupby(folds.alpha).sum().loc[phase4["alpha_grid"]]
        assert row.alpha == best_alphas(errors, 3083, phase4)[0]
        same(row.cv_mse, errors.loc[row.alpha] / 3083)
    mlp = protocol["mlp_config"]
    choices = pd.read_csv(paths["tables"] / "final_training_choices.csv")
    cv = pd.read_csv(paths["tables"] / "training_cv_fits.csv")
    for (model, gene), group in cv.groupby(["model", "gene_id"]):
        chosen = choices[choices.model.eq(model) & choices.gene_id.eq(gene)]
        assert set(chosen.seed) == set(mlp["seeds"])
        assert not group.duplicated(["candidate", "seed", "fold"]).any()
        assert len(group) == phase4["main_folds"] * len(mlp["candidates"]) * len(mlp["seeds"])
        assert group.loc[group.status.eq("completed"), "query_sse"].ge(0).all()
        planned = selection(group.to_dict("records"), mlp["candidates"])
        if planned is None:
            assert chosen.status.eq("failed").all()
            continue
        candidate, error, epoch = planned
        assert chosen.candidate.eq(candidate).all() and chosen.refit_epochs.eq(epoch).all()
        same(chosen.cv_mse, error)
    return len(cv)


def validate_metrics(paths, val, mlp):
    seeds = {c["id"]: c for c in mlp["candidates"]}
    table = pd.read_csv(paths["tables"] / "per_gene_seed_metrics.csv")
    predictions = 0
    maximum_error = 0.0
    for estimator, filename in [
        ("Ridge", "ridge_validation_predictions.parquet"),
        ("MLP", "validation_predictions.parquet"),
    ]:
        scores = table[table.estimator.eq(estimator)].set_index(
            ["model", "gene_id", "seed"], verify_integrity=True
        )
        expected = scores[scores.status.eq("completed")]
        pred = pd.read_parquet(paths["data"] / filename)
        assert pred.partition.eq("validation").all()
        if estimator == "Ridge":
            pred["seed"] = -1
        groups = pred.groupby(["model", "gene_id", "seed"])
        assert set(groups.groups) == set(expected.index)
        for (model, gene, seed), block in groups:
            np.testing.assert_array_equal(block.cell_id, val["ids"])
            y = val["y"][:, GENES.index(gene)]
            np.testing.assert_array_equal(block.measured_log_expression, y)
            values = block.prediction.to_numpy()
            row = scores.loc[model, gene, seed]
            assert row.n_validation == len(y) and np.isfinite(values).all()
            same(row.r2, r2_score(y, values, force_finite=False))
            same(row.mse, mean_squared_error(y, values))
            x = val[f"{model}__{gene}"]
            assert x.shape == (len(y), row.n_features)
            path = (
                paths["ridge"] / f"{model}__{gene}.npz"
                if estimator == "Ridge"
                else paths["checkpoints"] / f"{model}__{gene}__{seed}.npz"
            )
            with np.load(path, allow_pickle=False) as state:
                assert (state["scale"] > 0).all()
                if estimator == "Ridge":
                    rebuilt = ((x - state["mean"]) / state["scale"]) @ state["coef"] + state[
                        "intercept"
                    ]
                else:
                    rebuilt = predict_checkpoint(state, x, seeds[row.candidate], mlp["training"])
                same(values, rebuilt, atol=2e-7)
            maximum_error = max(maximum_error, float(np.max(np.abs(rebuilt - values))))
        predictions += len(pred)
    summary = pd.read_csv(paths["tables"] / "aggregate_comparison.csv").set_index(
        ["estimator", "family"], verify_integrity=True
    )
    rna = table[table.model.eq("RNA")].set_index(["estimator", "gene_id", "seed"]).r2
    paired = table.set_index(["estimator", "gene_id", "seed"]).index.map(rna)
    same(table.delta_r2_vs_rna, table.r2 - paired)
    for key, group in table.groupby(["estimator", "family"]):
        scores = group.pivot(index=["model", "seed"], columns="gene_id", values="r2").dropna()
        means = scores.mean(axis=1)
        entry = summary.loc[key]
        assert entry.n_full_runs == len(means)
        same(entry.mean_r2, means.mean())
        same(entry.sd_r2, means.std())
        same(entry.median_r2, scores.median(axis=1).mean())
        mse = group.pivot(index=["model", "seed"], columns="gene_id", values="mse")
        same(entry.mean_mse, mse.loc[scores.index].mean(axis=1).mean())
        gains = group.pivot(index=["model", "seed"], columns="gene_id", values="delta_r2_vs_rna")
        same(entry.delta_vs_rna, gains.loc[scores.index].mean(axis=1).mean())
    return predictions, maximum_error


def validate(root, paths):
    manifest = read_json(paths["results"] / "experiment_manifest.json")
    protocol = read_json(paths["results"] / "experiment_config.json")
    freeze = read_json(paths["data"] / "training_choices_freeze.json")
    for state in [
        protocol["code"],
        manifest["artifacts"],
        manifest["phase4_artifacts"],
        freeze["artifacts"],
    ]:
        assert artifacts_valid(root, state)
    assert manifest["status"].startswith("actual_data_executed")
    assert manifest["historical_outputs_preserved"] and not manifest["validation_model_selection"]
    assert manifest["test_measurement_reads"] == manifest["future_target_reads"] == 0
    reports = [x for x in manifest["access_log"] if x["operation"] == "paired_counts"]
    assert len(reports) == 2 and manifest["access_log"][:-1] == freeze["training_access_log"]
    assert reports[0]["partitions"] == {"train": 3083} and not reports[0]["training_frozen"]
    assert reports[1]["partitions"] == {"validation": 660} and reports[1]["training_frozen"]

    init_worker()
    guard = LinkReadGuard(root)
    try:
        reader = PairedMeasurements(root)
        archive = Phase4Archive(root)
        with (paths["preprocessing"] / "final_transformers.pkl").open("rb") as handle:
            saved = pickle.load(handle)
        assert not pd.Index(saved["rna"].feature_ids_).isin(GENES).any()
        ids = reader.selected_ids("train").to_numpy(dtype=str)
        config = protocol["config"]
        with np.load(paths["data"] / "validation_designs.npz", allow_pickle=False) as val:
            np.testing.assert_array_equal(val["genes"], GENES)
            assert len(ids) == manifest["n_training"] == 3083
            assert len(val["ids"]) == manifest["n_validation"] == 660
            scopes, members, n_shuffles = validate_memberships(
                paths, reader, ids, val["ids"], config
            )
            heldout = pd.read_parquet(paths["data"] / "validation_permutations.parquet")
            expected = saved["rna_states"].predict(val[f"RNA__{GENES[0]}"])
            for _, block in heldout.groupby("seed"):
                np.testing.assert_array_equal(block.rna_state, expected)
            with threadpool_limits(limits=config["execution"]["preprocessing_threads"]):
                linked, candidates, matched = validate_links(
                    reader, archive, paths, config, scopes, members, freeze
                )
            n_cv = validate_choices(paths, protocol)
            n_predictions, max_error = validate_metrics(paths, val, protocol["mlp_config"])
        assert not guard.blocked
    finally:
        guard.close()
    result = {
        "status": "passed",
        "link_scopes_recomputed": linked,
        "candidate_scores_recomputed": candidates,
        "random_matches_recomputed": matched,
        "within_partition_state_permutation_rows_checked": n_shuffles,
        "mlp_cv_entries_verified": n_cv,
        "held_out_predictions_replayed": n_predictions,
        "maximum_prediction_replay_absolute_error": max_error,
        "frozen_test_measurement_reads": 0,
    }
    write_json(paths["results"] / "validation_checks.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--run-name", default="regulatory_links")
    args = parser.parse_args()
    root = args.root.resolve()
    validate(root, locations(root, args.run_name))
