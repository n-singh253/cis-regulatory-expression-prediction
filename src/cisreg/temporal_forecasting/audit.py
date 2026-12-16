"""Independently check saved targets, metrics, source hashes and deterministic replay."""

import importlib.util
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import digest, write_json
from .experiment import GTF, run_fold
from .features import Cohort, Genome, Transition, annotation


def historical_audit(root):
    script = root / "results/final_closure/verify_evidence.py"
    spec = importlib.util.spec_from_file_location("temporal_historical_check", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.preserve()


def check_sources(root, output, execution, protocol):
    qc = json.loads((output / "download_qc.json").read_text())
    cache = root / "data/interim/temporal_forecasting"
    count = 0
    for record in qc["files"]:
        for source in (record, record["source_native"]):
            path = cache / source["file"]
            assert path.stat().st_size == source["bytes"], path
            assert digest(path) == source["sha256"], path
            count += 1
    for record in qc["unqualified"]:
        path = cache / record["file"]
        assert path.stat().st_size == record["bytes"] and digest(path) == record["sha256"]
        count += 1
    assert digest(protocol) == execution["config_sha256"]
    assert digest(root / GTF) == execution["gtf_sha256"]
    for name, sha in execution["matrix_sha256"].items():
        assert digest(cache / "pseudobulk" / name) == sha, name
    manifest = []
    for filename in [
        "GSE305370.soft",
        "GSE274113.soft",
        "GSM8443597.soft",
        "source_README.md",
        "geo_sample_metadata.json",
        "atac_range_headers.txt",
        "atac_schema.txt",
        "rs875741.json",
        "rs875742.json",
    ]:
        local = output / filename
        if local.exists():
            manifest.append(
                {"filename": filename, "bytes": local.stat().st_size, "sha256": digest(local)}
            )
    write_json(output / "metadata_checksums.json", manifest)
    return qc, count


def verify_predictions(output, cache, registry, cfg):
    records, fold_paths = [], []
    for marker in sorted((output / "folds").glob("*/done.json")):
        state = json.loads(marker.read_text())
        if state["fingerprint"] != registry["fingerprint"] or state["status"] != "complete":
            continue
        folder = marker.parent
        fold_paths.append(folder)
        fold = json.loads((folder / "fold.json").read_text())
        train = {r["donor"] for r in fold["train"]}
        held = {r["donor"] for r in fold["evaluation"]}
        assert not (train & held)
        assert all(r["day"] < r["future_day"] for tag in ("train", "evaluation") for r in fold[tag])
        assert {i["donor"] for i in fold["crossfit_reference"]} == train
        for item in fold["crossfit_reference"]:
            assert item["donor"] not in item["fit_donors"]
            assert set(item["fit_donors"]).issubset(train)
        for item in fold["inner"]:
            local_train = set(item["training_donors"])
            local_test = set(item["validation_donors"])
            assert not (local_train & local_test) and (local_train | local_test) <= train
        model_map = {m["model"]: m for m in fold["models"]}
        for model in model_map.values():
            for routes in model.get("control_sources", {}).values():
                for mapping in routes:
                    assert mapping["atac_source"]["day"] <= mapping["recipient"]["day"]
            if model["definition"]["control"] != "observed":
                observed = model_map[model["definition"]["model"]]
                assert model["selection"] == observed["selection"]
                observed_grid = [c["setting"] for c in observed["candidates"]]
                assert [c["setting"] for c in model["candidates"]] == observed_grid
        saved = pd.read_csv(folder / "predictions.csv", dtype={"donor": str})
        assert set(saved.donor) == held
        assert set(saved.gene) <= {row["gene"] for row in fold["roster"] if row["selected"]}
        assert set(saved.model) == set(model_map)
        assert not saved.duplicated(["donor", "source_day", "target_day", "gene", "model"]).any()
        analysis = fold["analysis"]
        state_name = (
            analysis.replace("_", ":", 1) if analysis.startswith(("state_", "equal_")) else "all"
        )
        obs_keys = ["donor", "source_day", "target_day", "gene"]
        unique_yp = saved.drop_duplicates(obs_keys)
        for donor, donor_rows in unique_yp.groupby("donor"):
            for date, col in [
                ("source_day", "observed_current"),
                ("target_day", "observed_future"),
            ]:
                for day, subset in donor_rows.groupby(date):
                    with np.load(cache / f"{donor}_{day}.npz", allow_pickle=False) as b:
                        group = list(b["groups"]).index(state_name)
                        counts = b["rna"][group]
                        ix = pd.Index(b["rna_ids"]).get_indexer(subset.gene)
                        assert (ix >= 0).all()
                        expected = (
                            np.log1p(counts[ix] / b["group_n"][group])
                            if analysis == "per_cell"
                            else np.log1p(cfg["rna_scale"] * counts[ix] / counts.sum())
                        )
                        np.testing.assert_allclose(subset[col], expected, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            saved.observed_future - saved.observed_current, saved.observed_change, atol=1e-13
        )
        np.testing.assert_allclose(
            saved.predicted_future - saved.observed_current, saved.predicted_change, atol=1e-13
        )
        records.append(saved)
    return pd.concat(records, ignore_index=True), fold_paths


def verify_metrics(output, predictions):
    table = pd.read_csv(output / "tables/B_forecasting_comparison.csv")
    pooled = predictions[predictions.control.eq("observed")]
    for (analysis, panel, model), group in pooled.groupby(["analysis", "panel", "model"]):
        donor_errors = {}
        gene_r2 = [[], []]
        for donor, donor_rows in group.groupby("donor"):
            assignments = []
            for _, split_rows in donor_rows.groupby("fold"):
                horizons = []
                for _, rows in split_rows.groupby(["source_day", "target_day"]):
                    residuals = rows.predicted_future.to_numpy() - rows.observed_future.to_numpy()
                    horizons.append((np.mean(np.abs(residuals)), np.mean(residuals**2)))
                assignments.append(np.mean(horizons, axis=0))
            donor_errors[donor] = np.mean(assignments, axis=0)
        expected = np.mean(list(donor_errors.values()), axis=0)
        reported = table[
            table.analysis.eq(analysis) & table.panel.eq(panel) & table.model.eq(model)
        ]
        assert len(reported) == 1
        np.testing.assert_allclose(reported[["mae", "mse"]].iloc[0], expected, atol=1e-13)
        if analysis == "two_donor":
            assert np.isnan(reported.r2_future.iloc[0])
            continue
        for _, subset in group.groupby("gene"):
            for j, endpoint in enumerate(("future", "change")):
                y = subset[f"observed_{endpoint}"].to_numpy()
                yhat = subset[f"predicted_{endpoint}"].to_numpy()
                sst = np.var(y) * len(y)
                if len(y) >= 2 and sst > 1e-14:
                    gene_r2[j].append(1 - np.dot(y - yhat, y - yhat) / sst)
        expected_r2 = [np.mean(r) if r else np.nan for r in gene_r2]
        np.testing.assert_allclose(
            reported[["r2_future", "r2_change"]].iloc[0], expected_r2, atol=1e-11, equal_nan=True
        )
    return len(table)


def replay(root, cache, cfg, registry, fold_paths):
    candidate = next(p for p in fold_paths if p.name.startswith("primary__original__"))
    stored = json.loads((candidate / "fold.json").read_text())
    cohort = Cohort(sorted(cache.glob("*.npz")), "all", cfg)
    genes = annotation(root / GTF, set(cohort.ids["rna"]))
    genome = Genome(cohort.ids["atac"], genes)
    with TemporaryDirectory(prefix="temporal-fold-replay-") as scratch, threadpool_limits(limits=1):
        run_fold(
            cohort,
            genome,
            cfg,
            "primary",
            "original",
            [Transition(**r) for r in stored["train"]],
            [Transition(**r) for r in stored["evaluation"]],
            Path(scratch),
            registry["fingerprint"],
            tune=True,
            full_controls=True,
        )
        for name in ["predictions.csv", "fold.json", "regulatory_features.csv"]:
            assert digest(Path(scratch) / candidate.name / name) == digest(candidate / name)
    return candidate.name


def audit(root, cfg, protocol):
    output = root / "results/temporal_forecasting"
    cache = root / "data/interim/temporal_forecasting/pseudobulk"
    pattern = json.loads((output / "execution_design.json").read_text())
    historical = historical_audit(root)
    qc, checked = check_sources(root, output, pattern, protocol)
    print(f"Verified {checked} GSE305370 source matrix hashes", flush=True)
    records, completed = verify_predictions(output, cache, pattern, cfg)
    metrics = verify_metrics(output, records)
    genomic = pd.read_csv(output / "tables/F_regulatory_features.csv")
    with np.load(next(cache.glob("*.npz")), allow_pickle=False) as bundle:
        native_gene = dict(zip(bundle["rna_ids"], bundle["rna_source_ids"], strict=True))
    mapped = genomic[["gene", "ensembl_gene"]].drop_duplicates()
    assert (
        mapped.gene.map(native_gene)
        .str.split(".")
        .str[0]
        .eq(mapped.ensembl_gene.str.split(".").str[0])
        .all()
    )
    assert genomic.assembly.eq("GRCh38").all()
    repeats = replay(root, cache, cfg, pattern, completed)
    assert len(list((output / "figures").glob("*.pdf"))) == 7
    fingerprints = {
        p.relative_to(output).as_posix(): digest(p)
        for folder in ["tables", "figures"]
        for p in sorted((output / folder).glob("*"))
        if p.is_file()
    }
    code = {
        p.relative_to(root).as_posix(): digest(p)
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }
    write_json(
        output / "reproducibility_audit.json",
        {
            "source_matrix_hashes_checked": checked,
            "primary_donor_days": 16,
            "author_paired_donor_days": len(qc["files"]),
            "prediction_rows_checked": len(records),
            "folds_checked": len(completed),
            "ensembl_gene_mappings_verified": len(mapped),
            "independently_recomputed_model_metric_rows": metrics,
            "byte_identical_replay": repeats,
            "historical": historical,
            "artifact_sha256": fingerprints,
            "code_sha256": code,
            "prediction_archive_sha256": digest(output / "predictions.csv.gz"),
            "execution_design_sha256": digest(output / "execution_design.json"),
            "protocol_sha256": pattern["config_sha256"],
            "python": platform.python_version(),
            "dependencies": {
                p: version(p)
                for p in (
                    "numpy",
                    "pandas",
                    "scipy",
                    "anndata",
                    "h5py",
                    "scikit-learn",
                    "matplotlib",
                    "PyYAML",
                )
            },
        },
    )
    print(
        f"Verified {len(records)} predicted rows and {len(completed)} folds. "
        f"Recomputed {metrics} model summaries."
    )
