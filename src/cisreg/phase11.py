"""Phase 5B (implementation phase 11) dynamic-target resource recovery and feasibility."""

import argparse
import json
from pathlib import Path

import yaml

from cisreg.analysis.phase11_chronology import screen, summarize_sctie
from cisreg.data.phase11_bam import audit_bam, file_digest, recount
from cisreg.phase1 import write_json

STAGES = (
    "velocity-audit",
    "recount",
    "kinetics",
    "velocity-predict",
    "chronology-screen",
    "chronology-prepare",
    "chronology-predict",
    "all",
)


def paths_for(root):
    output = root / "results/phase11"
    paths = {
        "work": root / "data/interim/phase11",
        "tables": output / "tables",
        "metrics": output / "metrics",
        "data": root / "data/interim/phase11/velocity_kinetics",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def previous(root):
    files = {}
    for top in ("data", "results", "reports"):
        for path in (root / top).rglob("*"):
            relative = path.relative_to(root)
            if "phase11" in relative.parts or "phase5c" in relative.parts or not path.is_file():
                continue
            stat = path.stat()
            files[str(relative)] = [stat.st_size, stat.st_mtime_ns, stat.st_ino]
    return files


def prior_diagnostics(root, paths):
    import pandas as pd

    source = root / "results/phase5a/tables/primary_velocity_QC.csv"
    qc = pd.read_csv(source)
    if len(qc) != 10 or qc.qualified.any():
        raise ValueError("Historical Phase 5A status changed")
    qc.to_csv(paths["tables"] / "phase5a_historical_kinetic_quality.csv", index=False)
    settings_path = root / "configs/phase5a.yaml"
    config = yaml.safe_load(settings_path.read_text())
    evidence = {
        "historical_quality_sha256": file_digest(source),
        "settings_sha256": file_digest(settings_path),
        "settings": config["velocity"],
        "qualified_genes": [],
        "historical_matched_training_cells": int(qc.n_training.max()),
    }
    write_json(paths["metrics"] / "historical_kinetics.json", evidence)


def chronology_predict(work, metrics):
    design = json.loads((work / "chronological_design.json").read_text())
    if design["prediction_split"] is not None or design["cross_day_pairings"]:
        raise ValueError("The screened cohorts require a new verified prediction protocol")
    write_json(
        metrics / "chronological_prediction.json",
        {
            "status": design["status"],
            "prediction_models_fit": 0,
            "reason": (
                "No candidate establishes a sufficiently replicated early-to-later "
                "population unit correspondence."
            ),
            "metrics": [],
            "later_expression_evaluation_units": 0,
            "pseudotime_used": False,
        },
    )
    print("Chronological modeling gate closed", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Use prepositioned full BAM bytes for recount instead of downloading",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    paths = paths_for(root)
    work = paths["work"]
    preservation = work / "preservation.json"
    baseline = previous(root)
    if preservation.exists():
        if json.loads(preservation.read_text()) != baseline:
            raise ValueError("Historical artifacts changed since Phase 5B began")
    else:
        write_json(preservation, baseline)
    config_path = root / "configs/phase11.yaml"
    config = yaml.safe_load(config_path.read_text())
    write_json(
        paths["metrics"] / "configuration.json",
        {
            "config": config,
            "sha256": file_digest(config_path),
            "historical_measurements": "guarded training rows only",
        },
    )
    ordered = (*STAGES[4:7], *STAGES[:4])
    for stage in ordered if args.stage == "all" else (args.stage,):
        if stage == "velocity-audit":
            prior_diagnostics(root, paths)
            audit_bam(root, work, config)
        elif stage == "recount":
            recount(root, work, config, local_only=args.local_only)
        elif stage in {"kinetics", "velocity-predict"}:
            from cisreg.analysis.phase11_kinetics import kinetics, velocity_predict

            action = kinetics if stage == "kinetics" else velocity_predict
            action(root, paths)
        elif stage == "chronology-screen":
            screen(work, paths["tables"], config)
        elif stage == "chronology-prepare":
            summarize_sctie(work, paths["tables"], config)
        elif stage == "chronology-predict":
            chronology_predict(work, paths["metrics"])
    if baseline != previous(root):
        raise ValueError("An earlier phase artifact changed during Phase 5B")


if __name__ == "__main__":
    main()
