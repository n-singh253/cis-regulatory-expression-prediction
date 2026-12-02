"""Check library pairing and experimental units before defining temporal outcomes."""

import gzip
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from cisreg.data.phase11_bam import fetch, file_digest
from cisreg.phase1 import write_json

GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series"
ORGANOID = "https://www.ebi.ac.uk/biostudies/files/E-MTAB-15659/E-MTAB-15659.sdrf.txt"
ASSAY_TITLE = re.compile(r"Day (\d+), replicate (\d+), Multiome sc(RNA|ATAC)seq")


def geo_resource(series, folder, filename):
    return f"{GEO}/{series[:-3]}nnn/{series}/{folder}/{filename}"


def manifest_entry(path, url):
    return {
        "name": path.name,
        "url": url,
        "bytes": path.stat().st_size,
        "sha256": file_digest(path),
    }


def soft_samples(path):
    series, samples = defaultdict(list), []
    active = series
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("^SAMPLE = "):
                active = defaultdict(list)
                active["accession"] = line.strip().split(" = ", 1)[1]
                samples.append(active)
            elif line.startswith("!") and " = " in line:
                key, value = line.strip().split(" = ", 1)
                active[key].append(value)
    return series, samples


def sctie_libraries(work, series):
    metadata_url = geo_resource(series, "soft", f"{series}_family.soft.gz")
    metadata = fetch(metadata_url, work / f"{series}_family.soft.gz")
    header, samples = soft_samples(metadata)
    manifest = [manifest_entry(metadata, metadata_url)]
    libraries = defaultdict(dict)
    for sample in samples:
        match = ASSAY_TITLE.fullmatch(sample["!Sample_title"][0])
        if not match:
            raise ValueError("Unexpected scTIE sample metadata")
        day, replica, assay = match.groups()
        record = {
            "accession": sample["accession"],
            "characteristics": sample["!Sample_characteristics_ch1"],
            "relations": sample["!Sample_relation"],
            "supplement": [
                val.replace("ftp://", "https://")
                for key, values in sample.items()
                if key.startswith("!Sample_supplementary_file")
                for val in values
            ],
        }
        libraries[int(day), int(replica)][assay] = record
    candidate = [
        u
        for u in header["!Series_supplementary_file"]
        if u.endswith("_Aggregated_filtered_feature_bc_matrix.h5")
    ]
    if len(candidate) != 1:
        raise ValueError("Missing scTIE aggregate matrix")
    aggregate = candidate[0].replace("ftp://", "https://")
    local = [
        (key, next(u for u in library["RNA"]["supplement"] if u.endswith(".h5")))
        for key, library in sorted(libraries.items())
    ]
    urls = [aggregate, *(url for _, url in local)]
    with ThreadPoolExecutor(max_workers=4) as tasks:
        files = list(
            tasks.map(lambda url: fetch(url, work / urlsplit(url).path.rsplit("/", 1)[1]), urls)
        )
    manifest.extend(manifest_entry(path, url) for path, url in zip(files, urls, strict=True))
    with h5py.File(files[0]) as handle:
        group = handle["matrix"]
        features = group["features/feature_type"][:].astype(str)
        genome = np.unique(group["features/genome"][:].astype(str)).tolist()
        barcodes = group["barcodes"][:].astype(str)
        dimensions = group["shape"][:].tolist()
    if genome != ["mm10"] or len(set(barcodes)) != len(barcodes):
        raise ValueError("Unexpected genome or duplicate aggregate scTIE barcodes")
    suffix = np.array([value.rsplit("-", 1)[1] for value in barcodes])
    stripped = np.array([value.rsplit("-", 1)[0] for value in barcodes])
    available = {gem: set(stripped[suffix == gem]) for gem in np.unique(suffix)}
    rows = []
    for (key, _), file in zip(local, files[1:], strict=True):
        with h5py.File(file) as handle:
            matrix = handle["matrix"]
            raw_barcodes = matrix["barcodes"][:].astype(str)
            native = {b.rsplit("-", 1)[0] for b in raw_barcodes}
            modalities = matrix["features/feature_type"][:].astype(str)
        groups = [gem for gem, seq in available.items() if native == seq]
        if len(groups) != 1 or len(native) != len(raw_barcodes):
            raise ValueError(f"Sample metadata cannot uniquely map scTIE barcodes: {key}")
        if set(modalities) != {"Gene Expression", "Peaks"}:
            raise ValueError("Sample requires same-column paired RNA/ATAC")
        record = libraries[key]
        if set(record) != {"RNA", "ATAC"}:
            raise ValueError(f"Missing split-modality GEO sample record: {key}")
        rows.append(
            {
                "day": key[0],
                "replicate_within_day": key[1],
                "gem_group": groups[0],
                "rna_GSM": record["RNA"]["accession"],
                "atac_GSM": record["ATAC"]["accession"],
                "filtered_cellranger_cells": len(native),
                "n_genes": int(np.sum(modalities == "Gene Expression")),
                "n_atac_peaks": int(np.sum(modalities == "Peaks")),
                "same_nucleus_matrix": True,
                "pairing_verified_by": "exact barcode set equality with one composite GEM group",
                "recorded_cross_time_unit_id": "",
            }
        )
    frame = pd.DataFrame(rows)
    if frame.gem_group.nunique() != len(available) or frame.filtered_cellranger_cells.sum() != len(
        barcodes
    ):
        raise ValueError("Aggregate library census was not exhaustive")
    return (
        frame,
        manifest,
        {
            "matrix": files[0].name,
            "dimensions_features_by_cells": dimensions,
            "genome": genome[0],
            "feature_counts": dict(zip(*np.unique(features, return_counts=True), strict=True)),
            "source_files": header["!Series_supplementary_file"],
            "library_metadata": {f"day{d}_rep{r}": row for (d, r), row in libraries.items()},
            "published_after_study_QC": {"2": 2896, "4": 2796, "6": 5748},
            "published_qc_counts_scope": "by day only; matrices precede study-specific QC",
        },
    )


def comparison(work, sctie, meta):
    gse = "GSE205117"
    filename = f"{gse}_cell_metadata.txt.gz"
    url = geo_resource(gse, "suppl", filename)
    embryos = fetch(url, work / filename)
    soft_url = geo_resource(gse, "soft", f"{gse}_family.soft.gz")
    gse_soft = fetch(soft_url, work / f"{gse}_family.soft.gz")
    header, _ = soft_samples(gse_soft)
    em = pd.read_csv(embryos, sep="\t", usecols=["sample", "stage", "genotype", "cell"])
    counts = em.groupby(["stage", "sample", "genotype"]).cell.size().rename("rows").reset_index()
    org = fetch(ORGANOID, work / ORGANOID.rsplit("/", 1)[1])
    samples = pd.read_csv(
        org,
        sep="\t",
        usecols=[
            "Source Name",
            "Characteristics[cell line]",
            "Characteristics[protocol]",
            "Factor Value[time]",
            "Derived Array Data File",
        ],
    ).drop_duplicates()
    groups = samples.assign(pool=samples["Source Name"].str.rsplit("_", n=1).str[0])
    source = [
        {
            "dataset": "GSE223041 scTIE",
            "pairing": "verified by paired 10x ARC matrices",
            "times": "days 2, 4, 6",
            "genome": meta["genome"],
            "units": "7 libraries (3, 2, 2 by day); one R1 cell line",
            "cells": int(sctie.filtered_cellranger_cells.sum()),
            "cells_scope": "Cell Ranger QC",
            "processed": "8 verified paired H5 files",
            "limitations": "no recurring independent differentiation-run ID; 2 units maximum per "
            "adjacent transition even under unsupported pairing",
            "decision": "descriptive only",
            "source": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE223041",
        },
        {
            "dataset": "GSE205117 mouse early organogenesis",
            "pairing": "same-nucleus 10x Multiome as deposited",
            "times": "E7.5, E7.75, E8.0, E8.5, E8.75",
            "genome": "mm10",
            "units": f"{em['sample'].nunique()} libraries including separate CRISPR groups",
            "cells": len(em),
            "cells_scope": "deposited metadata before joint QC",
            "processed": "GEO RNA counts, peak counts and cell metadata",
            "limitations": "distinct harvested embryo pools; no linked earlier and later samples",
            "decision": "no forecast",
            "source": "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205117",
        },
        {
            "dataset": "E-MTAB-15659 posterior brain organoids",
            "pairing": "same-nucleus paired ARC reported by authors",
            "times": ", ".join(map(str, sorted(groups["Factor Value[time]"].unique()))),
            "genome": "GRCh38",
            "units": f"{groups.pool.nunique()} acquisition pools; 2 protocols; 3 demuxed lines",
            "cells": 104452,
            "cells_scope": "reported filtered atlas",
            "processed": "ArrayExpress and Zenodo RNA counts/ATAC matrices and metadata",
            "limitations": "one pooled acquisition per protocol/time; 3 recurring stem-cell lines "
            "per protocol and no extra independent matched differentiation IDs",
            "decision": "no reliable held-out model comparison",
            "source": "https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15659",
        },
        {
            "dataset": "SUM-seq macrophage polarization",
            "pairing": "same-nucleus RNA and ATAC with sample indexing",
            "times": "0, 1, 6, 10, 24 hours",
            "genome": "GRCh38",
            "units": "18 samples, 2 per condition/time, naive time shared",
            "cells": 51750,
            "cells_scope": "reported QC pass",
            "processed": "public author analysis repository and GEO data links",
            "limitations": "two replicates per condition/time; common assay channel; treatments "
            "cannot substitute for independent biological replicates",
            "decision": "no reliable held-out model comparison",
            "source": "https://doi.org/10.1038/s41592-025-02700-8",
        },
    ]
    return (
        pd.DataFrame(source),
        counts,
        samples,
        {
            "sources": [
                manifest_entry(embryos, url),
                manifest_entry(gse_soft, soft_url),
                manifest_entry(org, ORGANOID),
            ],
            "organogenesis_supplements": header["!Series_supplementary_file"],
        },
    )


def screen(work, tables, config):
    lib, sources, meta = sctie_libraries(work, config["sctie_series"])
    alternatives, embryos, organoids, other_sources = comparison(work, lib, meta)
    for frame, name in (
        (lib, "sctie_libraries"),
        (embryos, "organogenesis_libraries"),
        (organoids, "posterior_organoid_libraries"),
        (alternatives, "chronological_dataset_comparison"),
    ):
        frame.to_csv(tables / f"{name}.csv", index=False)
    write_json(
        work / "chronological_screen.json",
        meta
        | other_sources
        | {
            "sctie_files": sources,
            "status": "scientifically_infeasible_for_held_out_prediction",
            "reason": (
                "scTIE and embryo pools lack verified cross-time correspondence. The recurring "
                "organoid cell lines and the SUM-seq replicate design have too few independent "
                "units within a protocol for matched training, testing, and negative controls."
            ),
            "selected_descriptive_dataset": config["sctie_series"],
            "sample_identifiers_linked_across_time": False,
            "forecasting_dataset_selected": False,
        },
    )
    print("Chronological feasibility screen and library-level metadata complete", flush=True)


def summarize_sctie(work, tables, config):
    study = json.loads((work / "chronological_screen.json").read_text())
    protocol = {
        "status": study["status"],
        "series": config["sctie_series"],
        "design": "descriptive",
        "population": "whole Activin A/LiCl-treated R1 embryoid body suspension",
        "independent_unit": "deposited GEM library; independent culture not verified",
        "days": [2, 4, 6],
        "possible_horizons_days": [2, 4],
        "paired_measurements": "within nucleus at one observed day",
        "cross_day_pairings": [],
        "prediction_split": None,
        "protected_new_units": [],
        "panel": config["chronological_genes"],
        "panel_basis": "prespecified pluripotency, primitive-streak and endoderm markers",
        "measurement_policy": "descriptive library pseudobulks for all seven libraries",
    }
    write_json(work / "chronological_design.json", protocol)
    libraries = pd.read_csv(tables / "sctie_libraries.csv", dtype={"gem_group": str})
    abundance, qc = [], []
    with h5py.File(work / study["matrix"]) as handle:
        node = handle["matrix"]
        barcodes = node["barcodes"][:].astype(str)
        suffixes = np.array([b.rsplit("-", 1)[1] for b in barcodes])
        positions = np.arange(len(barcodes))
        feature = node["features/feature_type"][:].astype(str)
        names = node["features/name"][:].astype(str)
        ptr = node["indptr"][:]
        genes = feature == "Gene Expression"
        markers = {gene: np.flatnonzero(genes & (names == gene)) for gene in protocol["panel"]}
        if any(len(index) != 1 for index in markers.values()):
            raise ValueError("Descriptive scTIE panel has missing or ambiguous gene IDs")
        for row in libraries.itertuples(index=False):
            cols = positions[suffixes == row.gem_group]
            if len(cols) != row.filtered_cellranger_cells:
                raise ValueError("GEM cell count changed")
            start, stop = cols[0], cols[-1] + 1
            offset, end = int(ptr[start]), int(ptr[stop])
            block = sparse.csc_matrix(
                (
                    node["data"][offset:end],
                    node["indices"][offset:end],
                    ptr[start : stop + 1] - offset,
                ),
                shape=(len(names), stop - start),
            )[:, cols - start]
            if (block.data < 0).any():
                raise ValueError("Expected nonnegative raw Cell Ranger count entries")
            rna_total = np.asarray(block[genes].sum(axis=0)).ravel()
            atac_total = np.asarray(block[~genes].sum(axis=0)).ravel()
            key = {"day": row.day, "replicate": row.replicate_within_day}
            qc.append(
                key
                | {
                    "cells": len(cols),
                    "positive_both_modalities": int(np.sum((rna_total > 0) & (atac_total > 0))),
                    "median_RNA_UMIs": float(np.median(rna_total)),
                    "median_ATAC_peak_counts": float(np.median(atac_total)),
                }
            )
            for gene, feature_idx in markers.items():
                values = block[feature_idx].toarray().ravel()
                total = int(values.sum())
                abundance.append(
                    key
                    | {
                        "gene": gene,
                        "RNA_UMIs": total,
                        "total_library_RNA_UMIs": int(rna_total.sum()),
                        "CPM": total / rna_total.sum() * 1e6,
                        "detected_fraction": np.mean(values > 0),
                    }
                )
    frame = pd.DataFrame(abundance)
    frame.to_csv(tables / "sctie_descriptive_expression.csv", index=False)
    pd.DataFrame(qc).to_csv(tables / "sctie_modality_depth.csv", index=False)
    summaries = frame.groupby(["gene", "day"]).CPM.agg(["mean", "min", "max", "count"])
    summaries.reset_index().to_csv(tables / "sctie_descriptive_days.csv", index=False)
    print("Descriptive scTIE expression summarized without cross-time cell matches", flush=True)
