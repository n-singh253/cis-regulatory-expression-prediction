"""Independently check Phase 5B provenance, holdout scope, and reported gates."""

import argparse
import gzip
import json
from itertools import groupby
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from anndata.io import read_elem, sparse_dataset
from validate_phase5a_outputs import independent_slope

from cisreg.data.phase11_bam import POPULATIONS, SUFFIX, file_digest
from cisreg.phase1 import write_json
from cisreg.phase11 import paths_for, previous


def require(condition, message):
    if not condition:
        raise ValueError(message)


def record(path):
    return json.loads(path.read_text())


def check_count_archive(path, partition, roster):
    with h5py.File(path) as f:
        obs = f["obs"]
        ids = read_elem(obs[obs.attrs["_index"]]).astype(str)
        cell_ids = [key.split(":", 1)[-1].removesuffix("x") + SUFFIX for key in ids]
        scope = roster.loc[cell_ids]
        require(len(set(cell_ids)) == len(cell_ids), "Duplicate recount IDs")
        require(
            scope.partition.eq(partition).all() and scope.cell_type.isin(POPULATIONS).all(),
            "Recount attempted to export a protected or out-of-lineage cell",
        )
        accessions = read_elem(f["var"][f["var"].attrs["_index"]])
        require(len(set(accessions)) == len(accessions), "Duplicate recount gene accessions")
        counts = {}
        cell_molecules = np.zeros(len(cell_ids), dtype=np.uint64)
        for key in ("spliced", "unspliced", "ambiguous"):
            dataset = f[f"layers/{key}"]
            values = dataset["data"][:]
            require(np.issubdtype(values.dtype, np.unsignedinteger), "Counts are not raw integers")
            require(
                tuple(dataset.attrs["shape"]) == (len(ids), len(accessions)),
                "Recount layer does not align to cell and gene identities",
            )
            matrix = sparse_dataset(dataset)[:]
            require(
                matrix.has_canonical_format and np.all(values > 0),
                "Sparse recount contains duplicate coordinates, unsorted indices or zeros",
            )
            counts[key] = int(values.sum(dtype=np.uint64))
            cell_molecules += np.asarray(matrix.sum(axis=1, dtype=np.uint64)).ravel()
    return (
        {"cells": len(cell_ids), "genes": len(accessions), "molecules": counts},
        dict(zip(cell_ids, cell_molecules.tolist(), strict=True)),
    )


def verify_molecule_accounting(work, roster, counted, alignment):
    """Audit the counter's exact CB/UB keys on the training-only, barcode-sorted BAM."""
    import pysam

    whitelist = (work / "recount_train.barcodes.txt").read_text().splitlines()
    authorized = {barcode + SUFFIX for barcode in whitelist}
    scope = roster.loc[list(authorized)]
    require(
        len(authorized) == len(whitelist) == alignment["written_cell_count"]
        and scope.partition.eq("train").all()
        and scope.cell_type.isin(POPULATIONS).all(),
        "Unexpected cell in the training barcode whitelist",
    )
    candidates = {}
    records = 0
    bam = work / "cellsorted_recount_train.bam"
    pysam.quickcheck(str(bam))
    with pysam.AlignmentFile(bam, "rb", threads=4) as source:
        for barcode, reads in groupby(
            source.fetch(until_eof=True), key=lambda read: read.get_tag("CB")
        ):
            cell = barcode + SUFFIX
            require(cell in authorized and cell not in candidates, "Invalid sorted BAM barcode")
            umis = set()
            for read in reads:
                umis.add(read.get_tag("UB"))
                records += 1
            candidates[cell] = len(umis)
    require(candidates.keys() == authorized, "Sorted BAM barcodes do not match the whitelist")
    require(records == alignment["statistics"]["written"], "Sorted BAM alignment count differs")
    require(
        all(cell in candidates and count <= candidates[cell] for cell, count in counted.items()),
        "Molecule counts exceed the exact distinct barcode/UMI keys in a training cell",
    )
    distinct = sum(candidates.values())
    assigned = sum(counted.values())
    return {
        "authorized_input_alignments": records,
        "distinct_cell_umi_keys": distinct,
        "extra_alignments_with_repeated_cell_umi_keys": records - distinct,
        "assigned_including_ambiguous": assigned,
        "unassigned_cell_umi_keys": distinct - assigned,
    }


def verify_kinetics(root, paths, source, config, gate):
    from cisreg.analysis.phase11_kinetics import RecountInputs

    reader = RecountInputs(root, source)
    eligibility = pd.read_csv(paths["data"] / "training_eligibility.csv").set_index("cell_id")
    pd.testing.assert_index_equal(
        eligibility.index, reader.selected_ids("train"), check_names=False
    )
    ids = eligibility.index[eligibility.eligible]
    layers = reader.read(ids, purpose="fit")
    run = yaml.safe_load((root / "configs/phase5a.yaml").read_text())
    for estimator, key in (("primary", "primary_percentiles"), ("p98", "sensitivity_percentiles")):
        qc = pd.read_csv(paths["tables"] / f"{estimator}_velocity_QC.csv").set_index("gene_id")
        require(list(qc.index) == reader.paired.targets, "Frozen gene roster changed")
        with np.load(paths["data"] / f"{estimator}_training_velocity.npz") as values:
            require(list(values["ids"]) == list(ids), "Kinetic fitting scope changed")
            genes = list(values["genes"])
            require(
                genes == [g for g in reader.paired.targets if g in reader.genes],
                "Kinetic gene roster disagrees with the count archive",
            )
            positions = reader.genes.get_indexer(genes)
            linear_counts = [
                layer[:, positions].toarray().astype(float)
                * (config["target_sum"] / np.asarray(layer.sum(axis=1)))
                for layer in layers
            ]
            spliced, unspliced = linear_counts
            np.testing.assert_allclose(spliced, values["S"], rtol=1e-12, atol=1e-10)
            np.testing.assert_allclose(unspliced, values["U"], rtol=1e-12, atol=1e-10)
            upper = config[key][-1]
            gamma = independent_slope(spliced, unspliced, upper)
            np.testing.assert_allclose(gamma, values["gamma"], rtol=1e-10, atol=1e-12)
            velocity = unspliced - gamma * spliced
            np.testing.assert_allclose(velocity, values["velocity"], rtol=1e-10, atol=1e-9)
            total = np.sum((unspliced - unspliced.mean(axis=0)) ** 2, axis=0)
            r2 = 1 - np.divide(
                np.sum(velocity**2, axis=0), total, out=np.full_like(total, np.nan), where=total > 0
            )
            rng = np.random.default_rng(run["seed"])
            rows = (rng.integers(0, len(ids), size=len(ids)) for _ in range(config["bootstraps"]))
            samples = np.array(
                [independent_slope(spliced[take], unspliced[take], upper) for take in rows]
            )
            np.testing.assert_allclose(samples, values["bootstrap_gamma"], rtol=1e-10, atol=1e-11)
        mean = np.abs(samples.mean(axis=0))
        cv = np.divide(
            samples.std(axis=0, ddof=1), mean, out=np.full_like(mean, np.inf), where=mean > 0
        )
        detected_s, detected_u = spliced > 0, unspliced > 0
        ds, du = detected_s.sum(axis=0), detected_u.sum(axis=0)
        joint = (detected_s & detected_u).sum(axis=0)
        eligible = (
            (ds / len(ids) >= config["minimum_detection_fraction"])
            & (du / len(ids) >= config["minimum_detection_fraction"])
            & (ds >= config["minimum_detected"])
            & (du >= config["minimum_detected"])
            & (joint >= config["minimum_joint_detection"])
            & np.isfinite(gamma)
            & (gamma > 0)
            & np.isfinite(r2)
            & (r2 >= config["minimum_phase_r2"])
            & np.isfinite(cv)
            & (cv <= config["maximum_gamma_bootstrap_cv"])
            & np.isfinite(velocity).all(axis=0)
            & (np.ptp(velocity, axis=0) > 0)
        )
        observed = qc.loc[genes]
        for col, expected in (
            ("gamma", gamma),
            ("phase_portrait_r2", r2),
            ("gamma_bootstrap_cv", cv),
            ("spliced_detection_fraction", ds / len(ids)),
            ("unspliced_detection_fraction", du / len(ids)),
            ("n_joint_detected", joint),
        ):
            np.testing.assert_allclose(observed[col], expected, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(observed.qualified, eligible)
        require(
            not qc.loc[~qc.index.isin(genes), "qualified"].any(),
            "Unmeasured gene passed kinetic quality",
        )
        if estimator == "primary":
            passing = np.asarray(genes)[eligible].tolist()
            require(passing == gate["qualified_genes"], "Primary gate gene set differs")
            require(
                (gate["status"] == "passed") == (len(passing) >= config["minimum_genes"]),
                "Primary prediction gate does not match the original minimum gene count",
            )


def verify_velocity(root, paths):
    work, tables, metrics = paths["work"], paths["tables"], paths["metrics"]
    status = record(work / "recount_status.json")
    audit = record(work / "velocity_resource.json")
    require(
        audit["metadata"]["study_accession"] == "PRJNA588784"
        and audit["metadata"]["sample_alias"] == "GSM4156608"
        and audit["metadata"]["run_accession"] == "SRR10428407",
        "Wrong BAM source accession",
    )
    require(audit["files"]["BAM"]["bytes"] == 20996217777, "BAM size differs from registry")
    if audit.get("complete_index_md5_verified"):
        index = work / audit["files"]["BAI"]["url"].rsplit("/", 1)[-1]
        require(file_digest(index, "md5") == audit["files"]["BAI"]["md5"], "BAI checksum changed")
    require(audit["alignment_audit"]["protected_counted_cells"] == 0, "Pilot read protected rows")
    roster = pd.read_csv(
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
        usecols=["cell_id", "partition", "cell_type"],
    ).set_index("cell_id")
    pilot, _ = check_count_archive(work / "pilot/pilot.h5ad", "train", roster)
    require(
        pilot["molecules"]["spliced"] and pilot["molecules"]["unspliced"],
        "The pilot must verify both count layers",
    )
    require(
        pilot["cells"] == audit["alignment_audit"]["written_cell_count"],
        "Counted pilot barcodes differ from the guard ledger",
    )
    config = yaml.safe_load((root / "configs/phase5a.yaml").read_text())["velocity"]
    require(
        record(metrics / "historical_kinetics.json")["settings"] == config,
        "Phase 5A kinetic quality settings changed",
    )
    archive = pd.read_csv(root / "results/phase5a/tables/primary_velocity_QC.csv")
    copied = pd.read_csv(tables / "phase5a_historical_kinetic_quality.csv")
    pd.testing.assert_frame_equal(archive, copied)
    require(not copied.qualified.any(), "Historical Phase 5A decision changed")
    kinetic, prediction = (
        record(metrics / name)
        for name in (
            "kinetic_status.json",
            "velocity_prediction.json",
        )
    )
    molecule_accounting = {}
    if status["training_recount_executed"]:
        full = record(work / "recount_complete.json")
        path = work / full["path"]
        require(file_digest(path) == full["sha256"], "Completed recount archive checksum changed")
        data, counted = check_count_archive(path, "train", roster)
        alignment_path = work / "recount_alignment_ledger.json"
        require(
            file_digest(alignment_path) == full["alignment_ledger_sha256"],
            "Full recount ledger checksum changed",
        )
        require(
            file_digest(work / "recount_input_verification.json")
            == full["input_verification_sha256"],
            "Input verification record changed",
        )
        summary = record(metrics / "recount_summary.json")
        require(
            summary["cells"] == data["cells"] and summary["genes"] == data["genes"],
            "Recount summary disagrees with saved matrices",
        )
        require(
            summary["counted_molecules_all_layers"] == sum(data["molecules"].values()),
            "Reported molecule count disagrees with the sparse layers",
        )
        ledger = record(work / "kinetic_measurement_ledger.json")
        require(
            all(set(row["partitions"]) == {"train"} for row in ledger),
            "Kinetic fits accessed nontraining observations",
        )
        qc = pd.read_csv(tables / "primary_velocity_QC.csv")
        require(set(qc.gene_id) == set(copied.gene_id), "Not all frozen genes were audited")
        verify_kinetics(root, paths, path, config, kinetic)
        molecule_accounting = {
            "training_molecule_accounting": verify_molecule_accounting(
                work, roster, counted, record(alignment_path)
            )
        }
        if prediction["status"] == "completed":
            check_count_archive(work / "recount_validation.h5ad", "validation", roster)
            require(kinetic["status"] == "passed", "Prediction bypassed the primary quality gate")
    else:
        require(status["staged_bytes"] < status["archive_bytes"], "Transfer block is inconsistent")
        require(
            kinetic["status"] == "blocked_by_missing_full_recount"
            and prediction["models_fit"] == 0
            and not prediction["evaluation_measurements_opened"],
            "A partial pilot was used for scientific inference",
        )
    return {
        "pilot": pilot,
        "full_recount": status["training_recount_executed"],
        "velocity_status": prediction["status"],
        "protected_measurements_counted": 0,
        **molecule_accounting,
    }


def verify_chronology(paths):
    work, tables, metrics = paths["work"], paths["tables"], paths["metrics"]
    source = record(work / "chronological_screen.json")
    protocol = record(work / "chronological_design.json")
    inference = record(metrics / "chronological_prediction.json")
    for row in [*source["sctie_files"], *source["sources"]]:
        path = work / row["name"]
        require(
            path.stat().st_size == row["bytes"] and file_digest(path) == row["sha256"],
            f"Reproducibility checksum failed for {path.name}",
        )
    require(
        protocol["prediction_split"] is None
        and not protocol["cross_day_pairings"]
        and inference["prediction_models_fit"] == 0
        and not inference["pseudotime_used"],
        "Unverified chronological pairing was used",
    )
    libraries = pd.read_csv(tables / "sctie_libraries.csv")
    qc = pd.read_csv(tables / "sctie_modality_depth.csv")
    expected = (1454, 1831, 2087, 1797, 1546, 2810, 3989)
    require(tuple(libraries.filtered_cellranger_cells) == expected, "Wrong scTIE library sizes")
    require(
        libraries.same_nucleus_matrix.all() and qc.positive_both_modalities.eq(qc.cells).all(),
        "Missing paired measurement in the scTIE set",
    )
    for row in libraries.itertuples(index=False):
        filename = next(work.glob(f"{row.rna_GSM}_*.h5"))
        with h5py.File(filename) as h:
            exact = set(h["matrix/barcodes"].asstr()[:])
        with h5py.File(work / source["matrix"]) as h:
            raw = h["matrix/barcodes"].asstr()[:]
            observed = {
                b.rsplit("-", 1)[0] + "-1" for b in raw if b.rsplit("-", 1)[1] == str(row.gem_group)
            }
        require(exact == observed, "Native and aggregated barcode sets differ")
    marker = pd.read_csv(tables / "sctie_descriptive_expression.csv")
    require(len(marker) == len(libraries) * len(protocol["panel"]), "Missing descriptive values")
    np.testing.assert_allclose(marker.CPM, marker.RNA_UMIs * 1e6 / marker.total_library_RNA_UMIs)
    day = marker.groupby(["gene", "day"]).CPM.mean()
    archived = pd.read_csv(tables / "sctie_descriptive_days.csv").set_index(["gene", "day"])
    np.testing.assert_allclose(day, archived.loc[day.index, "mean"])
    primary = source["sctie_files"][0]["name"]
    with gzip.open(work / primary, "rt") as handle:
        require(
            sum(line.startswith("^SAMPLE") for line in handle) == 2 * len(libraries),
            "GEO split-modality library census differs",
        )
    return {
        "sources_checked": len(source["sctie_files"]) + len(source["sources"]),
        "paired_cells": sum(expected),
        "libraries": len(libraries),
        "chronological_prediction_status": inference["status"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    paths = paths_for(root)
    snapshot = record(paths["work"] / "preservation.json")
    require(snapshot == previous(root), "Historical Phase 1–10 artifacts changed")
    velocity = verify_velocity(root, paths)
    chronology = verify_chronology(paths)
    write_json(
        paths["metrics"] / "independent_validation.json",
        {
            "status": "passed",
            "historical_preservation": "passed",
            **velocity,
            **chronology,
        },
    )
    print("Phase 5B provenance, holdouts, counts, and feasibility decisions validated.")


if __name__ == "__main__":
    main()
