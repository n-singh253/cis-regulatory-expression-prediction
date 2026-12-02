"""Independently audit split, replay every checkpoint, and recompute Phase 10 metrics."""

import argparse
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

from cisreg.analysis.phase10_outputs import load_predictions
from cisreg.data.phase10_inputs import HumanMeasurements, history, locations, sha
from cisreg.features.phase10_human import STRUCTURED, design_names, matrices, project
from cisreg.models.phase6_mlp import fit_mlp, fold_data, init_worker
from cisreg.models.phase8_structured import fit_model
from cisreg.models.phase10_training import checked_manifest
from cisreg.phase1 import write_json


def require(test, message):
    if not test:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def audit_partitions(reader, split, panel, work, tables):
    human = read_json(work / "protocol.json")["config"]["human"]
    rosters = {p: set(ids) for p, ids in split["cells"].items()}
    require(
        set.union(*rosters.values())
        == set(reader.meta.index[reader.meta.cell_type.isin(human["cohort"])]),
        "The frozen roster does not equal the annotated erythroid stages",
    )
    for partition, roster in rosters.items():
        expected = set(split["donors"][partition])
        require(
            set(reader.meta.loc[list(roster), "DonorNumber"]) == expected,
            f"Incorrect frozen donors in {partition}",
        )
        require(
            all(not roster & other for name, other in rosters.items() if name != partition),
            "Overlapping frozen partitions",
        )
    try:
        reader.authorize("test", [split["cells"]["test"][0]])
    except PermissionError:
        pass
    else:
        raise ValueError("Protected measurements are available in the Phase 10 reader")
    seen_validation = False
    for line in (work / "measurement_access.jsonl").read_text().splitlines():
        row = json.loads(line)
        partition, ids = row["partition"], set(row["ids"])
        require(partition in {"train", "validation"}, "Protected measurement was accessed")
        require(not ids & rosters["test"], "Protected cohort measurement appears in the ledger")
        require(
            reader.meta.loc[list(ids), "DonorNumber"].isin(split["donors"][partition]).all(),
            "Cross-donor measurement read in ledger",
        )
        if row["kind"] == "cohort_CSR":
            require(ids == rosters[partition], "Unexpected CSR cohort members")
        if partition == "validation":
            seen_validation = True
    require(seen_validation, "Missing validation measurement access")
    targets = panel["targets"]
    selection = pd.read_csv(tables / "target_panel_selection.csv")
    picked = selection[selection.selected]
    require(picked.gene.unique().tolist() == targets, "Frozen genes differ from selection ledger")
    require(
        picked.passes_measurement.all() and picked.promoter_mapped.all(),
        "Selected panel fails a frozen training-only threshold",
    )
    require(set(picked.donor) == set(split["donors"]["train"]), "Panel used incorrect donor inputs")
    return rosters


def audit_features(rosters, split, work, targets, reader):
    provenance = read_json(work / "feature_provenance.json")
    train = split["donors"]["train"]
    trained = joblib.load(work / "training_designs.joblib", mmap_mode="r")
    for fold in [*train, "final"]:
        record = provenance[fold]
        query = [] if fold == "final" else [fold]
        fitting = [donor for donor in train if donor not in query]
        require(
            record["fit_donors"] == fitting and record["query_donors"] == query,
            f"Incorrect fold donor provenance for {fold}",
        )
        fit_ids, query_ids = set(record["fit_cells"]), set(record["query_cells"])
        require(
            fit_ids | query_ids <= rosters["train"] and not fit_ids & query_ids,
            f"Incorrect fold cell provenance for {fold}",
        )
        require(
            set(reader.meta.loc[list(fit_ids), "DonorNumber"]) == set(fitting),
            "Fold fitting rows have incorrect donors",
        )
        require(
            set(reader.meta.loc[list(query_ids), "DonorNumber"]) == set(query),
            "Fold query rows have incorrect donors",
        )
        require(
            len(record["selected_hvgs"]) == 2000
            and not set(targets) & set(record["selected_hvgs"]),
            "Protected target appeared in RNA context",
        )
        require(
            record["nuisance_folds"]
            == {don: [other for other in fitting if other != don] for don in fitting},
            "Residualization folds overlap or extend outside the fitting donors",
        )
        block = trained["blocks"][fold]
        require(
            len(block["fit_y"]) == len(fit_ids) and len(block["query_y"]) == len(query_ids),
            "Fitting archive violates cell provenance",
        )
    permutations = pd.concat(
        [
            pd.read_csv(work / "train_permutations.csv.gz"),
            pd.read_csv(work / "validation_permutations.csv.gz").assign(
                scope="final", block="validation"
            ),
        ]
    )
    for (scope, block, _), frame in permutations.groupby(["scope", "block", "seed"]):
        ids = set(frame.cell_id)
        if block == "validation":
            require(ids <= rosters["validation"], "Wrong validation permutation rows")
        else:
            require(
                ids == set(provenance[scope][f"{block}_cells"]),
                "Incorrect fitting or held-donor permutation membership",
            )
        require(
            len(ids) == len(frame) and ids == set(frame.source_cell),
            "ATAC shuffle is not bijective",
        )
        require(
            np.array_equal(
                reader.meta.loc[frame.cell_id, "DonorNumber"],
                reader.meta.loc[frame.source_cell, "DonorNumber"],
            ),
            "Permutation crossed donor identities",
        )
        actual_states = frame.set_index("cell_id")["state"].loc[frame.source_cell].to_numpy()
        require(np.array_equal(actual_states, frame["state"]), "Permutation crossed RNA states")
    return trained


def audit_links(root, work, paths, targets):
    resource = read_json(paths["metrics"] / "annotation.json")
    for info in resource["resources"].values():
        name = info["url"].rsplit("/", 1)[-1]
        require(sha(work / name) == info["sha256"], f"Changed annotation resource {name}")
    for kind, phase in (("human", 10), ("ridge", 4), ("mlp", 6), ("links", 7), ("structured", 8)):
        require(
            sha(root / f"configs/phase{phase}.yaml")
            == read_json(work / "protocol.json")["config_sha256"][kind],
            "Changed configuration",
        )
    cis = pd.read_csv(paths["tables"] / "human_cis_candidates.csv")
    cis = cis[cis.gene_id.isin(targets)]
    require(cis.genome.eq("GRCh38/hg38").all(), "Unverified reference genome in links")
    require((cis.start0 < cis.end0_exclusive).all(), "Invalid regulatory interval")
    for (_, gene), frame in cis.groupby(["chrom", "gene_id"]):
        require(frame.peak_id.is_unique, "Duplicate peak encountered")
        distal = frame[frame.role.eq("distal_candidate")]
        require(
            distal.nearest_TSS_midpoint_distance.le(250000).all(),
            f"Out of window distal peak in {gene}",
        )
    manifest = read_json(work / "links.json")
    for genes in manifest.values():
        for gene, specs in genes.items():
            original, revised = specs["original"], specs["revised"]
            table = cis[cis.gene_id.eq(gene)]
            for role, pos in (
                ("promoter", original["promoter"]),
                ("distal_candidate", original["distal"] + revised["revised"]),
            ):
                eligible = set(table[table.role.eq(role)].peak_position)
                require(set(pos) <= eligible, f"Invalid {role} peak for {gene}")
            for match in specs["matched"].values():
                require(
                    len(match["promoter"]) == len(original["promoter"])
                    and len(match["distal"]) == len(original["distal"]),
                    "Original random mask has mismatched feature counts",
                )
                require(
                    not set(match["promoter"] + match["distal"]) & set(cis.peak_position),
                    "Original random mask contains a target-local peak",
                )
                for row in match["matches"]:
                    count, control = row["source_detected"], row["random_detected"]
                    require(count / 2 <= control <= 2 * count, "Random peak frequency mismatch")
            for match in revised["random"].values():
                require(
                    len(match) == len(revised["revised"])
                    and not set(match) & set(revised["revised"]),
                    "Revised random control contains a selected peak",
                )


def audit_jobs(work, tables, config, targets):
    registry = pd.read_csv(work / "model_registry.csv", dtype={"candidate": str})
    global_models = [m for m in design_names(config["human"]) if m not in STRUCTURED]
    expected = {
        (a, m, g, s)
        for a, models, seeds in (
            ("ridge", global_models, [-1]),
            ("mlp", global_models, [17, 42, 73]),
            ("structured", STRUCTURED, [17, 42, 73]),
        )
        for m, g, s in product(models, targets, seeds)
    }
    ids = ["algorithm", "model", "gene", "seed"]
    require(
        set(registry[ids].itertuples(index=False, name=None)) == expected
        and not registry[ids].duplicated().any(),
        "Unexpected final model roster",
    )
    cv = pd.read_csv(tables / "training_donor_cv.csv.gz", dtype={"candidate": str})
    for key, selected in registry.groupby(ids[:-1]):
        algorithm, model, gene = key
        folder = (work / selected.checkpoint.iloc[0]).parent
        rows = pd.read_csv(folder / "cv.csv", dtype={"candidate": str})
        match = cv[(cv.algorithm == algorithm) & (cv.model == model) & (cv.gene == gene)]
        pd.testing.assert_frame_equal(
            rows, match[rows.columns].reset_index(drop=True), check_dtype=False
        )
        n_candidates = (
            len(config["ridge"]["alpha_grid"])
            if algorithm == "ridge"
            else len(config[algorithm]["candidates"])
        )
        seeds = [-1] if algorithm == "ridge" else [17, 42, 73]
        donor_index = set(config["human"]["donors"]["train"])
        require(
            set(rows.fold) == donor_index
            and set(rows.seed) == set(seeds)
            and len(rows) == len(donor_index) * len(seeds) * n_candidates
            and not rows.duplicated(["fold", "candidate", "seed"]).any(),
            "Incomplete training donor CV",
        )
        np.testing.assert_allclose(rows.mse, rows.sse / rows.n_query)
        objective = rows.groupby("candidate").mse.mean()
        candidate = selected.candidate.iloc[0]
        require(
            selected.candidate.nunique() == 1
            and np.isclose(objective[candidate], objective.min(), rtol=1e-9, atol=1e-12),
            "Selection did not minimize donor-macro CV",
        )
        if algorithm != "ridge":
            refit_epochs = int(
                np.floor(np.median(rows[rows.candidate.eq(candidate)].best_epoch) + 0.5)
            )
            points = pd.read_csv(folder / "history.csv.gz")
            final = points[points.fold.eq("final")]
            require(
                selected.epochs.eq(refit_epochs).all()
                and final.query_mse.isna().all()
                and final.groupby("seed").epoch.max().eq(refit_epochs).all(),
                "Final refit histories contradict frozen epochs or used query outcomes",
            )
    return registry, len(cv)


def audit_metrics(registry, targets, meta, y, predictions, floor, tables):
    truth_col = pd.Index(targets).get_indexer(registry.gene)
    by_model = registry.reset_index().set_index(["algorithm", "model", "gene", "seed"])["index"]
    strata = {("pooled", "all"): np.arange(len(meta))}
    for axis, columns in (
        ("donor", ["DonorNumber"]),
        ("site", ["Site"]),
        ("batch", ["batch"]),
        ("cell_type", ["cell_type"]),
        ("donor_cell_type", ["DonorNumber", "cell_type"]),
    ):
        for group, pos in meta.groupby(columns).indices.items():
            strata[axis, "/".join(group) if isinstance(group, tuple) else group] = pos
    table = pd.read_csv(tables / "validation_gene_metrics.csv")
    require(len(table) == len(strata) * len(registry), "Missing reported validation metrics")
    for key, group in table.groupby(["axis", "group"]):
        pos = strata[key]
        by = list(zip(group.algorithm, group.model, group.gene, group.seed, strict=True))
        j = by_model.loc[by].to_numpy()
        truth = y[pos][:, truth_col[j]]
        estimate = predictions[pos][:, j]
        mse = mean_squared_error(truth, estimate, multioutput="raw_values")
        score = r2_score(truth, estimate, multioutput="raw_values", force_finite=False)
        score[np.var(truth, axis=0) <= floor] = np.nan
        np.testing.assert_allclose(mse, group.mse, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(score, group.r2, rtol=1e-10, atol=1e-10)
        require(
            group.loc[group.r2.isna(), "undefined_r2_reason"].notna().all(),
            "Missing reason for undefined R2",
        )
    expected = (
        table[table.axis.eq("donor")]
        .groupby(["algorithm", "model", "group", "seed"])
        .r2.mean()
        .groupby(["algorithm", "model", "seed"])
        .mean()
        .groupby(["algorithm", "model"])
        .mean()
        .sort_index()
    )
    reported = (
        pd.read_csv(tables / "validation_models.csv").set_index(["algorithm", "model"]).sort_index()
    )
    np.testing.assert_allclose(expected, reported.donor_macro_r2, rtol=1e-10, atol=1e-10)
    return len(table)


def check_refits(training, registry, work, config):
    init_worker()
    final = training["blocks"]["final"]
    for algorithm, model in (("mlp", "H-R1"), ("structured", "S4")):
        row = registry[
            (registry.algorithm == algorithm)
            & (registry.model == model)
            & (registry.gene == "GATA1")
            & (registry.seed == 42)
        ].iloc[0]
        j = training["targets"].index(row.gene)
        data = fold_data(final["fit"][row.gene][model], final["fit_y"][:, j])
        protocol = config[algorithm]
        candidate = next(c for c in protocol["candidates"] if c["id"] == row.candidate)
        if algorithm == "mlp":
            _, _, state = fit_mlp(data, candidate, 42, protocol["training"], epochs=int(row.epochs))
        else:
            p = row.promoter_width
            _, _, state = fit_model(
                data,
                (p, row.n_features - 30 - p),
                True,
                candidate,
                42,
                protocol,
                epochs=int(row.epochs),
            )
        with np.load(work / row.checkpoint) as fitted:
            for key, value in state.items():
                np.testing.assert_allclose(value, fitted[key], rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.root.resolve()
    paths = locations(root)
    work, tables = paths["work"], paths["tables"]
    checked_manifest(work, "training_complete.json")
    reader = HumanMeasurements(root, work)
    split, panel, protocol = [
        read_json(work / f"{key}.json")
        for key in (
            "split",
            "panel",
            "protocol",
        )
    ]
    targets, config = panel["targets"], protocol["config"]
    rosters = audit_partitions(reader, split, panel, work, tables)
    training = audit_features(rosters, split, work, targets, reader)
    audit_links(root, work, paths, targets)
    registry, n_cv = audit_jobs(work, tables, config, targets)
    with threadpool_limits(limits=config["human"]["preprocessing_threads"]):
        ids = split["cells"]["validation"]
        genes = reader.var["rna"].index.to_numpy(dtype=str)
        peaks = reader.var["atac"].index.to_numpy(dtype=str)
        rna, atac = reader.counts("validation", ids)
        data = matrices(rna, atac, reader.meta.loc[ids], genes, targets)
        scope = joblib.load(work / "transforms.joblib")["final"]
        features, _ = project(data, scope, peaks, targets, config["human"])
        observed = load_predictions(registry, features, work, config)
        with np.load(work / "validation_predictions.npz") as saved:
            np.testing.assert_array_equal(saved["cell_ids"], data["meta"].index)
            np.testing.assert_array_equal(saved["genes"], targets)
            np.testing.assert_allclose(saved["outcomes"], data["y"], rtol=0, atol=0)
            np.testing.assert_allclose(saved["predictions"], observed, rtol=1e-6, atol=1e-6)
        n_metrics = audit_metrics(
            registry,
            targets,
            data["meta"],
            data["y"],
            observed,
            config["human"]["validation_r2_variance_floor"],
            tables,
        )
        check_refits(training, registry, work, config)
    require(read_json(work / "preservation.json") == history(root), "Earlier phase files changed")
    write_json(
        paths["metrics"] / "independent_validation.json",
        {
            "status": "passed",
            "checkpoint_replays": len(registry),
            "cv_scores_checked": n_cv,
            "validation_metric_rows_checked": n_metrics,
            "neural_exact_refit_checks": 2,
            "protected_measurement_reads": 0,
            "earlier_artifact_preservation": "passed",
        },
    )
    print(f"Validated {len(registry)} checkpoints, {n_cv} CV scores, and {n_metrics} metric rows.")


if __name__ == "__main__":
    main()
