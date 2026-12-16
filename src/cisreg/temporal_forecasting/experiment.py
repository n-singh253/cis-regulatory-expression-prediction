"""Nested donor-held-out execution and reusable per-fold evidence."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import digest, write_json
from .features import Cohort, Genome, annotation, select_targets
from .models import ForecastFit, candidates, default, designs, fold_pairs

GTF = "data/interim/bone_marrow/phase10/gencode.v44.primary_assembly.annotation.gtf.gz"


def choose(design, cfg, scores):
    if not scores:
        return default(design, cfg), None
    best = min(score for _, score in scores)
    eligible = [(params, score) for params, score in scores if score <= best * 1.01 + 1e-12]

    def complexity(pair):
        p, ratio, strength, dimension = pair[0]
        return (strength, -(ratio if ratio is not None else np.inf), -p, dimension, pair[1])

    return min(eligible, key=complexity)


def tuning_evidence(model, cfg, evaluations):
    evidence = []
    for parameters in candidates(model, cfg):
        scores = []
        for fit, held, observed in evaluations:
            predicted, _ = fit.predict(model, held, parameters)
            mask = np.isfinite(observed)
            if mask.any():
                scores.append(float(np.mean(np.abs((observed - predicted)[mask]))))
        if len(scores) == len(evaluations) and scores:
            evidence.append((parameters, float(np.mean(scores))))
    return evidence


def regulatory_records(fit, fold, analysis, panel):
    ids = fit.cohort.ids["atac"]
    for gene, tss, promoter, distal, corr in fit.features.links:
        transcript = fit.genome.transcripts.get(gene)
        for kind, indices in (("promoter", promoter), ("putative_distal", distal)):
            for i in indices:
                yield {
                    "analysis": analysis,
                    "panel": panel,
                    "fold": fold,
                    "gene": gene,
                    "region": ids[i],
                    "kind": kind,
                    "tss0": tss,
                    "correlation": corr.get(i),
                    "chromosome": transcript[0],
                    "strand": transcript[1],
                    "ensembl_gene": transcript[3],
                    "transcript": transcript[4],
                    "assembly": "GRCh38",
                    "evidence_tier": 3,
                }


def run_fold(
    cohort,
    genome,
    cfg,
    analysis,
    panel,
    train,
    held,
    fold_dir,
    fingerprint,
    *,
    direct=False,
    tune=False,
    full_controls=False,
):
    train_donors = sorted({r.donor for r in train})
    held_donors = sorted({r.donor for r in held})
    if set(train_donors) & set(held_donors):
        raise ValueError("Invalid split")
    fold = f"train-{'-'.join(train_donors)}_test-{'-'.join(held_donors)}"
    location = fold_dir / f"{analysis}__{panel}__{fold}"
    location.mkdir(parents=True, exist_ok=True)
    marker = location / "done.json"
    if marker.exists() and json.loads(marker.read_text())["fingerprint"] == fingerprint:
        return
    genes, roster = select_targets(cohort, train, genome, panel, cfg)
    if not len(genes):
        write_json(marker, {"fingerprint": fingerprint, "status": "No qualified training genes"})
        return
    fit = ForecastFit(cohort, genome, train, genes, cfg, direct=direct)
    inner = []
    inner_folds = []
    if tune:
        for itrain, validation in fold_pairs(train):
            selected, _ = select_targets(cohort, itrain, genome, panel, cfg)
            if not len(selected):
                continue
            current, future = cohort.outcomes(validation, selected)
            inner.append(
                (
                    ForecastFit(cohort, genome, itrain, selected, cfg, direct=direct),
                    validation,
                    future if direct else future - current,
                )
            )
            inner_folds.append(
                {
                    "training_donors": sorted({r.donor for r in itrain}),
                    "validation_donors": sorted({r.donor for r in validation}),
                    "training_genes": cohort.ids["rna"][selected].tolist(),
                }
            )
    results = []
    selections = []
    model_specs = designs(cfg)
    if not full_controls:
        model_specs = [
            m
            for m in model_specs
            if (
                m.control in {"observed", "rna_capacity"}
                or m.control == "random"
                and m.seed == cfg["control_seeds"][0]
            )
        ]
    if direct:
        model_specs = [
            m for m in model_specs if m.model not in {"persistence", "mean_change", "mean_rate"}
        ]
    fitted = []
    for design in model_specs:
        search = tuning_evidence(design, cfg, inner) if len(inner) == len(train_donors) else []
        parameters, error = choose(design, cfg, search)
        predicted, details = fit.predict(design, held, parameters)
        fitting_details = {
            "model": design.name,
            "definition": asdict(design),
            "selection": "grouped_inner_cv" if search else "fixed",
            "setting": parameters,
            "inner_mae": error,
            "candidates": [{"setting": p, "inner_mae": q} for p, q in search],
        } | details
        if design.control in {"shift", "permutation", "substitution"}:
            fitting_details["control_sources"] = {
                tag: [
                    {"recipient": asdict(r), "atac_source": asdict(s)}
                    for r, s in zip(
                        rows,
                        fit.control_rows(rows, design),
                        strict=True,
                    )
                ]
                for tag, rows in (("training", train), ("evaluation", held))
            }
        selections.append(fitting_details)
        fitted.append((design, predicted))
    current, future = cohort.outcomes(held, genes)
    # Use the error of the fixed RNA/depth reference under training-donor cross-fitting.
    training_residual, crossfit_audit = fit.cross_fit()
    magnitude = (
        float(np.nanmean(np.abs(training_residual))) * cfg["practical_fraction_of_reference_mae"]
    )
    if not np.isfinite(magnitude):
        raise ValueError("Training-only practical effect reference is undefined")
    for design, predicted in fitted:
        for i, row in enumerate(held):
            for j, gene in enumerate(cohort.ids["rna"][genes]):
                if not np.isfinite(current[i, j]) or not np.isfinite(future[i, j]):
                    continue
                yhat = predicted[i, j] if direct else current[i, j] + predicted[i, j]
                if not np.isfinite(yhat):
                    raise ValueError(f"Nonfinite output for {design.name}: {row}, {gene}")
                results.append(
                    {
                        "analysis": analysis,
                        "panel": panel,
                        "fold": fold,
                        "donor": row.donor,
                        "source_day": row.day,
                        "target_day": row.future_day,
                        "gene": gene,
                        "target_form": "direct_future" if direct else "change",
                        "model": design.name,
                        "base_model": design.model,
                        "control": design.control,
                        "seed": design.seed,
                        "observed_current": current[i, j],
                        "observed_future": future[i, j],
                        "observed_change": future[i, j] - current[i, j],
                        "predicted_future": yhat,
                        "predicted_change": yhat - current[i, j],
                        "training_practical_mae": magnitude,
                    }
                )
    pd.DataFrame(results).to_csv(location / "predictions.csv", index=False)
    pd.DataFrame(regulatory_records(fit, fold, analysis, panel)).to_csv(
        location / "regulatory_features.csv", index=False
    )
    write_json(
        location / "fold.json",
        {
            "analysis": analysis,
            "train": [asdict(r) for r in train],
            "evaluation": [asdict(r) for r in held],
            "roster": roster,
            "inner": inner_folds,
            "models": selections,
            "crossfit_reference": crossfit_audit,
            "rna_context": cohort.ids["rna"][fit.features.rna_fit[0]].tolist(),
            "rna_context_by_target": {
                cohort.ids["rna"][i]: cohort.ids["rna"][variant[0]].tolist()
                for i, variant in fit.features.rna_target_fits.items()
            },
            "global_peaks": cohort.ids["atac"][fit.features.atac_fit[0]].tolist(),
            "random_global_peaks": {
                str(s): cohort.ids["atac"][ix].tolist()
                for s, (_, ix) in fit.features.global_random.items()
            },
        },
    )
    write_json(marker, {"fingerprint": fingerprint, "status": "complete"})
    print(f"{analysis} {panel} {fold}: {len(genes)} genes, {len(results)} predictions", flush=True)


def execute(root, cfg, protocol, *, primary_only=False):
    cache = root / "data/interim/temporal_forecasting/pseudobulk"
    output = root / "results/temporal_forecasting"
    files = sorted(cache.glob("*.npz"))
    qc = json.loads((output / "download_qc.json").read_text())
    if qc["missing_primary"] or not files:
        raise ValueError("Complete the primary data eligibility audit first")
    selector = hashlib.sha256()
    for file in [
        protocol,
        root / GTF,
        output / "download_qc.json",
        *files,
        *sorted(Path(__file__).parent.glob("*.py")),
    ]:
        if file.name not in {"__main__.py", "report.py", "audit.py"}:
            selector.update(digest(file).encode())
    fingerprint = selector.hexdigest()
    fold_dir = output / "folds"
    donors = cfg["donors"]
    main = Cohort(files, "all", cfg)
    tx = annotation(root / GTF, set(main.ids["rna"]))
    genome = Genome(main.ids["atac"], tx)
    primary = main.transitions(donors, cfg["primary"], cfg["minimum_paired_cells"], len(donors))
    if len(primary) != len(donors) * len(cfg["primary"]):
        raise ValueError("Incomplete primary design under frozen eligibility thresholds")
    plans = [("primary", main, primary, ("original", "expanded"), None, False, True, True)]
    eligibility = {}
    if not primary_only:
        day4 = main.transitions(
            donors, cfg["secondary"], cfg["minimum_paired_cells"], cfg["minimum_population_donors"]
        )
        plans += [
            ("two_donor", main, primary, ("original", "expanded"), 2, False, False, False),
            ("day4", main, day4, ("original",), None, False, False, False),
            ("direct_future", main, primary, ("original",), None, True, False, False),
        ]
        for group in [*main.labels, *(f"equal:{s}" for s in cfg["equal_cell_seeds"]), "per_cell"]:
            cohort = Cohort(
                files,
                "all" if group == "per_cell" else group,
                cfg,
                scale_by_cells=group == "per_cell",
            )
            minimum = (
                cfg["population_minimum_cells"]
                if group.startswith("state:")
                else cfg["minimum_paired_cells"]
            )
            rows = cohort.transitions(
                donors, cfg["primary"], minimum, cfg["minimum_population_donors"]
            )
            eligibility[group] = [asdict(r) for r in rows]
            if rows:
                name = group.replace(":", "_")
                plans.append((name, cohort, rows, ("original",), None, False, False, False))
    write_json(
        output / "execution_design.json",
        {
            "fingerprint": fingerprint,
            "config_sha256": digest(protocol),
            "gtf_sha256": digest(root / GTF),
            "population_eligibility": eligibility,
            "matrix_sha256": {p.name: digest(p) for p in files},
            "plans": [
                {
                    "name": name,
                    "rows": [asdict(r) for r in rows],
                    "panels": panels,
                    "train_donors": n,
                    "nested_cv": tune,
                    "full_controls": controls,
                }
                for name, _, rows, panels, n, _, tune, controls in plans
            ],
        },
    )
    with threadpool_limits(limits=1):
        for analysis, cohort, rows, panels, n, direct, tune, controls in plans:
            for train, held in fold_pairs(rows, n):
                for panel in panels:
                    run_fold(
                        cohort,
                        genome,
                        cfg,
                        analysis,
                        panel,
                        train,
                        held,
                        fold_dir,
                        fingerprint,
                        direct=direct,
                        tune=tune,
                        full_controls=controls,
                    )
    return fingerprint
