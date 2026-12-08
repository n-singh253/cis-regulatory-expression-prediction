"""Phase 10 donor-grouped MLP replay with depth-matched ATAC permutations."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import joblib
import numpy as np
import pandas as pd

from cisreg.analysis.phase10_outputs import load_predictions, summarize
from cisreg.data.phase9_targets import read_json
from cisreg.data.phase10_inputs import HumanMeasurements, sha
from cisreg.features.phase10_human import matrices, project
from cisreg.models.phase10_training import checked_manifest, train_one, worker_init
from cisreg.phase1 import write_json


def run(root, work, out, settings):
    old = root / "data/interim/bone_marrow/phase10"
    features = checked_manifest(old, "features_complete.json")
    historical = checked_manifest(old, "training_complete.json")
    freeze = read_json(old / "split.json")["cells"]
    protocol = read_json(old / "protocol.json")["config"]
    donors = protocol["human"]["donors"]
    if donors != {
        "train": ["donor1", "donor2", "donor3", "donor5", "donor6", "donor7"],
        "validation": ["donor4", "donor8"],
        "test": ["donor9", "donor10"],
    }:
        raise ValueError("Historical human donor split differs")
    assert protocol["mlp"]["seeds"] == [17, 42, 73]
    seeds = settings["permutation_seeds"]
    registry = pd.read_csv(old / "model_registry.csv", dtype={"candidate": str})
    controls = [f"H-depth-global-perm-{seed}" for seed in seeds]
    baseline, observed = "H-depth", "H-global-depth"
    archived = registry[registry.algorithm.eq("mlp") & registry.model.isin([baseline, observed])]
    assert len(archived) == 60
    provenance = read_json(old / "feature_provenance.json")
    ledger = pd.read_csv(old / "train_permutations.csv.gz")
    assert ledger.state.eq(ledger.source_state).all()
    assert set(ledger.donor) == set(donors["train"])
    training = joblib.load(old / "training_designs.joblib", mmap_mode="r")
    genes = training["targets"]
    assert genes == [
        "ALAS2",
        "AHSP",
        "HBB",
        "GYPA",
        "KLF1",
        "GATA1",
        "SLC4A1",
        "EPB42",
        "CA1",
        "FECH",
    ]
    blocks = {}
    for scope, block in training["blocks"].items():
        info = provenance[scope]
        assert set(info["fit_donors"]) == set(donors["train"]) - {scope}
        assert info["query_donors"] == ([scope] if scope != "final" else [])
        assert set(info["fit_cells"] + info["query_cells"]) <= set(freeze["train"])
        new = {}
        for side in ("fit", "query"):
            designs = block.get(side, {})
            if not designs:
                new[side] = {}
                continue
            x = designs[genes[0]]
            permutations = {
                model: np.column_stack([x[baseline], x[f"H-global-perm-{seed}"][:, 30:]])
                for model, seed in zip(controls, seeds, strict=True)
            }
            assert all(arr.shape == x[observed].shape for arr in permutations.values())
            new[side] = {gene: permutations for gene in genes}
        blocks[scope] = new | {f"{side}_y": block[f"{side}_y"] for side in ("fit", "query")}
    design_path = work / "training_designs.joblib"
    joblib.dump({"targets": genes, "blocks": blocks, "config": protocol}, design_path)
    del training, blocks
    jobs = [("mlp", model, gene, work) for model, gene in product(controls, genes)]
    rows, cv = [], []
    with ProcessPoolExecutor(
        max_workers=settings["human_workers"], initializer=worker_init, initargs=(design_path,)
    ) as pool:
        for i, (directory, models) in enumerate(pool.map(train_one, jobs), 1):
            rows.extend(models)
            cv.append(pd.read_csv(directory / "cv.csv"))
            print(f"Human matched permutation CV/refit {i}/{len(jobs)}", flush=True)
    fitted = pd.DataFrame(rows)
    pd.concat(cv, ignore_index=True).to_csv(out / "donor_cv.csv", index=False)
    fitted.to_csv(work / "model_registry.csv", index=False)
    write_json(
        work / "freeze.json",
        {
            "source_feature_hashes": features,
            "source_training_hashes": historical,
            "new_registry_sha256": sha(work / "model_registry.csv"),
            "new_design_sha256": sha(design_path),
            "held_in_training_cv": donors["train"],
            "validation_donors": donors["validation"],
            "permutation_seeds": seeds,
        },
    )
    write_json(work / "split.json", read_json(old / "split.json"))
    write_json(
        work / "training_complete.json",
        {name: sha(work / name) for name in ("split.json", "model_registry.csv", "freeze.json")},
    )
    reader = HumanMeasurements(root, work)
    ids = freeze["validation"]
    assert set(reader.meta.loc[ids].DonorNumber) == set(donors["validation"])
    rna, atac = reader.counts("validation", ids)
    data = matrices(rna, atac, reader.meta.loc[ids], reader.var["rna"].index.to_numpy(str), genes)
    scope = joblib.load(old / "transforms.joblib")["final"]
    matrices_val, permutation = project(
        data, scope, reader.var["atac"].index.to_numpy(str), genes, protocol["human"]
    )
    pd.concat(permutation).to_csv(out / "validation_permutation.csv.gz", index=False)
    for design in matrices_val.values():
        design.update(
            {
                model: np.column_stack([design[baseline], design[f"H-global-perm-{seed}"][:, 30:]])
                for model, seed in zip(controls, seeds, strict=True)
            }
        )
    baseline_pred = load_predictions(archived, matrices_val, old, protocol)
    control_pred = load_predictions(fitted, matrices_val, work, protocol)
    with np.load(old / "validation_predictions.npz", allow_pickle=False) as previous:
        np.testing.assert_array_equal(previous["cell_ids"], data["meta"].index)
        np.testing.assert_allclose(
            previous["predictions"][:, archived.index], baseline_pred, atol=1e-5
        )
        np.testing.assert_allclose(previous["outcomes"], data["y"], atol=1e-7)
    models = pd.concat([archived, fitted], ignore_index=True)
    predicted = np.column_stack([baseline_pred, control_pred])
    np.savez_compressed(
        work / "predictions.npz",
        cell_ids=data["meta"].index.to_numpy(str),
        genes=np.asarray(genes),
        predictions=predicted,
        outcomes=data["y"],
    )
    per_gene, _, seed_summary, macro = summarize(
        models, genes, data, predicted, protocol["human"]["validation_r2_variance_floor"]
    )
    per_gene.to_csv(out / "per_gene.csv", index=False)
    seed_summary.to_csv(out / "seed_summary.csv", index=False)
    macro.to_csv(out / "macro.csv", index=False)
    primary = per_gene[per_gene.axis.isin(["donor", "pooled"])]
    keys = ["axis", "group", "gene", "seed"]
    rna = primary[primary.model.eq(baseline)].set_index(keys)[["r2", "mse"]]
    delta = primary.join(rna.rename(columns={"r2": "rna_r2", "mse": "rna_mse"}), on=keys)
    delta["delta_r2"], delta["delta_mse"] = delta.r2 - delta.rna_r2, delta.mse - delta.rna_mse
    delta.to_csv(out / "paired_deltas.csv", index=False)
    for label, select in (("all_genes", delta), ("without_HBB", delta[delta.gene.ne("HBB")])):
        per_seed = select.groupby(["model", "axis", "group", "seed"])[
            ["delta_r2", "delta_mse"]
        ].mean()
        donor_macro = per_seed.xs("donor", level="axis").groupby(["model", "seed"]).mean()
        donor_macro = donor_macro.assign(axis="donor_macro", group="donors4+8").reset_index()
        pd.concat([per_seed.reset_index(), donor_macro], ignore_index=True).to_csv(
            out / f"contrasts_{label}.csv", index=False
        )
    write_json(
        out / "verification.json",
        {
            "historical_checkpoints_reproduced": True,
            "validation_cells": len(ids),
            "validation_donors": donors["validation"],
            "test_measurements_read": 0,
            "training_cv_unit": "donor",
            "network_seeds": protocol["mlp"]["seeds"],
        },
    )
