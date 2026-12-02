"""Phase 10 human erythroid donor-held-out measured-expression experiment."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from cisreg.data.phase10_inputs import (
    HumanMeasurements,
    annotation_map,
    freeze,
    history,
    locations,
    preflight,
    qc_summary,
    sha,
)
from cisreg.features.phase10_human import DonorFeatures, donors_on, matrices, select_targets
from cisreg.phase1 import write_json


def protocol(root):
    files = {
        key: root / f"configs/phase{phase}.yaml"
        for key, phase in (("human", 10), ("ridge", 4), ("mlp", 6), ("links", 7), ("structured", 8))
    }
    config = {key: yaml.safe_load(path.read_text()) for key, path in files.items()}
    human = config["human"]
    for key in ("mlp", "structured"):
        network = config[key]
        if network["seeds"] != [17, 42, 73]:
            raise ValueError("Phase 10 requires the three established neural seeds")
        network["candidates"] = [
            item for item in network["candidates"] if item["id"] in human[f"{key}_candidates"]
        ]
    config["links"]["controls"]["random_peak_seeds"] = human["random_peak_seeds"]
    return {
        "config": config,
        "config_sha256": {key: sha(path) for key, path in files.items()},
        "selection": "equal held-donor and neural-seed weight on CV MSE; cell-weighted fitting",
        "neural_refit": "rounded median best epoch across held training donors and seeds",
        "versions": {
            name: version(name)
            for name in ("anndata", "h5py", "numpy", "scipy", "pandas", "scikit-learn", "torch")
        },
    }


def prepare(reader, split, protocol_record, paths):
    cfg, work, tables = protocol_record["config"], paths["work"], paths["tables"]
    config = cfg["human"]
    ids = split["cells"]["train"]
    genes = reader.var["rna"].index.to_numpy(dtype=str)
    peaks = reader.var["atac"].index.to_numpy(dtype=str)
    frame, tss, mapping, summary, pairs, resources = annotation_map(
        reader.var["rna"], peaks, config, cfg["ridge"]["cis"], work
    )
    freeze(work / "protocol.json", protocol_record)
    write_json(
        paths["metrics"] / "annotation.json",
        {
            "assembly": config["annotation"]["assembly"],
            "coordinate_bounds_checked_peaks": len(peaks),
            "reference_evidence": config["annotation"]["assembly_evidence"],
            "resources": resources,
            "peak_coordinates": "zero-based half-open; original GSE194122 coordinate IDs preserved",
            "tss": "union of strand-aware GENCODE v44 transcript TSS by Ensembl gene ID",
            "promoter": "peak overlaps TSS +/- 2 kb",
            "distal": "midpoint at most 250 kb from nearest TSS and outside promoter peaks",
        },
    )
    tss.to_csv(tables / "human_tss.csv", index=False)
    summary.to_csv(tables / "human_candidate_annotations.csv", index=False)
    pairs.to_csv(tables / "human_cis_candidates.csv", index=False)
    all_train = reader.meta.index[reader.meta.DonorNumber.isin(config["donors"]["train"])]
    qc_summary(reader.qc("train", all_train), "train").to_csv(
        tables / "train_dataset_qc.csv", index=False
    )
    rna, atac = reader.counts("train", ids)
    targets, statistics = select_targets(rna, reader.meta.loc[ids], genes, mapping, config)
    panel = {
        "targets": targets,
        "Ensembl": reader.var["rna"].gene_id.loc[targets].to_dict(),
        "minimum_detection_every_donor": config["target_min_detection"],
        "minimum_variance_every_donor": config["target_min_variance"],
        "source_partition": "train",
    }
    freeze(work / "panel.json", panel)
    write_json(paths["metrics"] / "panel.json", panel)
    statistics.to_csv(tables / "target_panel_selection.csv", index=False)
    print("Frozen targets", ", ".join(targets), flush=True)
    data = matrices(rna, atac, reader.meta.loc[ids], genes, targets)
    data["exclusions"].to_csv(tables / "train_exclusions.csv")
    del rna, atac
    engine = DonorFeatures(data, peaks, frame, mapping, pairs, targets, cfg)
    donors = config["donors"]["train"]
    blocks, provenance, scopes = {}, {}, {}
    candidate_tables, match_rows, coverage_rows, permutations = [], [], [], []
    for name, query in [(d, [d]) for d in donors] + [("final", [])]:
        fit = [d for d in donors if d not in query]
        print(f"Fitting donor-scoped features for {name}", flush=True)
        scope, block, reports = engine.scope(name, fit, query)
        candidate_tables.extend(reports[0])
        match_rows.extend(reports[1])
        coverage_rows.extend(reports[2])
        permutations.extend(reports[3])
        provenance[name] = {
            "fit_donors": fit,
            "query_donors": query,
            "fit_cells": data["meta"].index[donors_on(data["meta"], fit)].tolist(),
            "query_cells": data["meta"].index[donors_on(data["meta"], query)].tolist(),
            "selected_hvgs": scope["rna"].feature_ids_[scope["rna"].hvg_mask_].tolist(),
            "nuisance_folds": {d: [f for f in fit if f != d] for d in fit},
        }
        scopes[name] = scope
        blocks[name] = block | {
            "fit_y": data["y"][donors_on(data["meta"], fit)],
            "query_y": data["y"][donors_on(data["meta"], query)],
            "promoter": {
                g: int(scope["links"][g]["revised"]["n_promoter_eligible"] > 0) for g in targets
            },
        }
    write_json(work / "feature_provenance.json", provenance)
    write_json(work / "links.json", {name: scope["links"] for name, scope in scopes.items()})
    pd.concat(candidate_tables, ignore_index=True).to_csv(tables / "link_scores.csv", index=False)
    pd.DataFrame(match_rows).to_csv(tables / "random_peak_matches.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(tables / "link_coverage.csv", index=False)
    pd.concat(permutations, ignore_index=True).to_csv(
        work / "train_permutations.csv.gz", index=False
    )
    joblib.dump(scopes, work / "transforms.joblib")
    joblib.dump(
        {"blocks": blocks, "targets": targets, "config": cfg}, work / "training_designs.joblib"
    )
    names = (
        "split.json",
        "panel.json",
        "protocol.json",
        "feature_provenance.json",
        "links.json",
        "transforms.joblib",
        "training_designs.joblib",
    )
    write_json(work / "features_complete.json", {name: sha(work / name) for name in names})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "prepare", "train", "evaluate", "all"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    root = args.root.resolve()
    paths = locations(root)
    archive = paths["work"] / "preservation.json"
    freeze(archive, history(root))
    record = protocol(root)
    reader = HumanMeasurements(root, paths["work"])
    split = preflight(reader, record["config"]["human"], paths)
    print("Frozen erythroid roster", {p: len(v) for p, v in split["cells"].items()}, flush=True)
    with threadpool_limits(limits=record["config"]["human"]["preprocessing_threads"]):
        if args.stage in {"prepare", "all"}:
            if (paths["work"] / "features_complete.json").exists():
                from cisreg.models.phase10_training import checked_manifest

                checked_manifest(paths["work"], "features_complete.json")
                freeze(paths["work"] / "protocol.json", record)
                print("Frozen Phase 10 features already complete", flush=True)
            else:
                prepare(reader, split, record, paths)
        if args.stage in {"train", "all"}:
            from cisreg.models.phase10_training import train

            train(paths)
        if args.stage in {"evaluate", "all"}:
            from cisreg.analysis.phase10_outputs import evaluate

            evaluate(reader, split, paths)
    if json.loads(archive.read_text()) != history(root):
        raise RuntimeError("An earlier phase artifact changed")


if __name__ == "__main__":
    main()
