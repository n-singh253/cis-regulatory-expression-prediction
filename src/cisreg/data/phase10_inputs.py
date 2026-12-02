"""Metadata-only donor partitioning and row-restricted human Multiome access."""

import gzip
import hashlib
import json
import re
from urllib.request import urlretrieve

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem
from scipy import sparse

from cisreg.analysis.phase4_genomics import cis_mapping, parse_peaks, tss_coordinate
from cisreg.data.qc import validate_matrix
from cisreg.phase1 import write_json

OBS = ("DonorNumber", "DonorID", "Site", "batch", "cell_type")
MATRICES = {"rna": "layers/counts", "atac": "X"}
EXPECTED = {"rna": (69249, 13431), "atac": (69249, 116490)}


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def freeze(path, record):
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Frozen state differs at {path}")
    else:
        write_json(path, record)


def locations(root):
    work = root / "data/interim/bone_marrow/phase10"
    results = root / "results/phase10"
    paths = {
        "work": work,
        "tables": results / "tables",
        "figures": results / "figures",
        "metrics": results / "metrics",
        "report": root / "reports/interim/phase10/summary.md",
    }
    for key, path in paths.items():
        (path.parent if key == "report" else path).mkdir(parents=True, exist_ok=True)
    return paths


def history(root):
    return {
        str(p.relative_to(root)): [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
        for name in ("data", "results", "reports")
        for p in (root / name).rglob("*")
        if "phase10" not in p.relative_to(root).parts and p.is_file()
    }


def read_table(file, group, columns):
    node = file[group]
    index = pd.Index(read_elem(node[node.attrs["_index"]]).astype(str), name="cell_id")
    return pd.DataFrame({key: read_elem(node[key]) for key in columns}, index=index)


class HumanMeasurements:
    def __init__(self, root, work):
        self.work = work
        self.files = {
            mod: root / f"data/processed/bone_marrow/{mod}_exploratory.h5ad" for mod in MATRICES
        }
        self.obs, self.var = {}, {}
        for mod, path in self.files.items():
            with h5py.File(path, "r") as file:
                if tuple(file[MATRICES[mod]].attrs["shape"]) != EXPECTED[mod]:
                    raise ValueError(f"Unexpected {mod} dimensions")
                self.obs[mod] = read_table(file, "obs", OBS).astype("string")
                self.var[mod] = read_table(file, "var", ["gene_id"] if mod == "rna" else [])
        self.meta = self.obs["rna"]
        if (
            self.meta.isna().any().any()
            or any(not frame.index.is_unique for frame in (*self.obs.values(), *self.var.values()))
            or not self.meta.sort_index().equals(self.obs["atac"].sort_index())
            or self.meta.groupby("DonorID").DonorNumber.nunique().max() != 1
            or self.meta.groupby("DonorNumber").DonorID.nunique().max() != 1
        ):
            raise ValueError("Incomplete, duplicated or discordant paired metadata")
        ensembl = self.var["rna"].gene_id
        if ensembl.isna().any() or ensembl.duplicated().any():
            raise ValueError("RNA features lack unique Ensembl IDs")

    def authorize(self, partition, ids, *, cohort=True):
        split = json.loads((self.work / "split.json").read_text())
        if partition not in {"train", "validation"} or not len(ids):
            raise PermissionError("Only training and external validation rows can be read")
        if partition == "validation":
            ready = json.loads((self.work / "training_complete.json").read_text())
            for name, digest in ready.items():
                if sha(self.work / name) != digest:
                    raise PermissionError("The frozen training artifact changed")
        roster = pd.Index(ids)
        donor = self.meta.loc[roster, "DonorNumber"]
        if not roster.is_unique or not donor.isin(split["donors"][partition]).all():
            raise PermissionError("Requested rows cross donor partitions")
        if cohort and not self.meta.loc[roster, "cell_type"].isin(split["cohort"]).all():
            raise PermissionError("Requested rows are outside the frozen cohort")

    def record(self, partition, mod, kind, ids):
        with (self.work / "measurement_access.jsonl").open("a") as handle:
            print(
                json.dumps(
                    {"partition": partition, "modality": mod, "kind": kind, "ids": list(ids)}
                ),
                file=handle,
            )

    def counts(self, partition, ids):
        self.authorize(partition, ids)
        result = {}
        for mod, path in self.files.items():
            rows = self.obs[mod].index.get_indexer(ids)
            order = np.argsort(rows)
            self.record(partition, mod, "cohort_CSR", ids)
            with h5py.File(path, "r") as file:
                matrix = file[MATRICES[mod]]
                # Materialize only explicitly authorized row spans. Large gaps are never joined.
                parts = []
                for span in np.split(rows[order], np.flatnonzero(np.diff(rows[order]) != 1) + 1):
                    ptr = matrix["indptr"][span[0] : span[-1] + 2]
                    start, stop = int(ptr[0]), int(ptr[-1])
                    parts.append(
                        sparse.csr_matrix(
                            (
                                matrix["data"][start:stop],
                                matrix["indices"][start:stop],
                                ptr - start,
                            ),
                            shape=(len(span), EXPECTED[mod][1]),
                        )
                    )
                x = sparse.vstack(parts, format="csr")[np.argsort(order)]
            x.eliminate_zeros()
            validate_matrix(x, shape=(len(ids), EXPECTED[mod][1]), counts=True)
            result[mod] = x
        return result["rna"], result["atac"]

    def qc(self, partition, ids):
        self.authorize(partition, ids, cohort=False)
        frame = self.meta.loc[ids].copy()
        for mod, path in self.files.items():
            rows = self.obs[mod].index.get_indexer(ids)
            order = np.argsort(rows)
            self.record(partition, mod, "Phase_1_QC", ids)
            with h5py.File(path, "r") as file:
                for col in ("total_counts", "detected_features"):
                    dataset = file[f"obs/phase1_{col}"]
                    values = np.empty(len(ids), dtype=dataset.dtype)
                    for block in np.array_split(order, (len(order) + 999) // 1000):
                        values[block] = dataset[rows[block]]
                    frame[f"{mod}_{col}"] = values
        frame["rna_detection_fraction"] = frame.rna_detected_features / EXPECTED["rna"][1]
        frame["atac_sparsity"] = 1 - frame.atac_detected_features / EXPECTED["atac"][1]
        return frame


def preflight(reader, config, paths):
    obs = reader.meta
    donor = config["donors"]
    ordered = sum(donor.values(), [])
    if (
        set(donor) != {"train", "validation", "test"}
        or len(set(ordered)) != len(ordered)
        or set(ordered) != set(obs.DonorNumber)
        or tuple(obs[col].nunique() for col in ["DonorNumber", "Site", "batch", "cell_type"])
        != (10, 4, 13, 22)
    ):
        raise ValueError("Unexpected donor/site/batch/annotation cardinalities")
    cohort = obs[obs.cell_type.isin(config["cohort"])].copy()
    counts = pd.crosstab(cohort.DonorNumber, cohort.cell_type)
    for partition, donors in donor.items():
        selected = counts.loc[donors]
        minimum = config[
            "minimum_train_stage_cells" if partition == "train" else "minimum_external_stage_cells"
        ]
        if (selected < minimum).any().any() or (
            partition != "train" and (selected.sum(axis=1) < config["minimum_external_cells"]).any()
        ):
            raise ValueError("Frozen donors fail erythroid representation rules")
    site = pd.crosstab(obs.DonorNumber, obs.Site)
    cohort_site = pd.crosstab(cohort.DonorNumber, cohort.Site)
    if (cohort_site.loc[donor["train"]].sum() <= 0).any():
        raise ValueError("Training must represent all four cohort sites")
    if obs.groupby("batch")[["DonorNumber", "Site"]].nunique().max().max() != 1:
        raise ValueError("A sequencing batch maps to multiple donor-site pairs")
    partitions = {value: key for key, values in donor.items() for value in values}
    cohort["partition"] = cohort.DonorNumber.map(partitions)
    paths["tables"].joinpath("cohort_donors.csv").write_text(counts.join(cohort_site).to_csv())
    paths["tables"].joinpath("dataset_donor_site.csv").write_text(site.to_csv())
    paths["tables"].joinpath("dataset_donors.csv").write_text(site.sum(axis=1).to_csv())
    paths["tables"].joinpath("dataset_sites.csv").write_text(site.sum().to_csv())
    obs.groupby(["DonorNumber", "Site", "batch", "cell_type"]).size().rename("n_cells").to_csv(
        paths["tables"] / "dataset_composition.csv"
    )
    audit = {
        "dataset": config["dataset"],
        "cells": len(obs),
        "rna_genes": EXPECTED["rna"][1],
        "atac_peaks": EXPECTED["atac"][1],
        "donors": 10,
        "sites": 4,
        "batches": 13,
        "annotated_cell_types": 22,
        "missing_or_discordant_metadata_rows": 0,
        "donors_with_multiple_sites": site.index[(site > 0).sum(axis=1) > 1].tolist(),
        "batches_each_map_to_one_donor_and_one_site": True,
        "confounding": "partial",
    }
    write_json(paths["metrics"] / "dataset.json", audit)
    split = {
        "dataset": config["dataset"],
        "donors": donor,
        "cohort": config["cohort"],
        "selection": "metadata only; all three committed erythroid stages in every donor",
        "coverage_rules": {k: v for k, v in config.items() if k.startswith("minimum_")},
        "cells": {p: cohort.index[cohort.partition.eq(p)].tolist() for p in donor},
        "source_stats": {
            m: [p.stat().st_size, p.stat().st_mtime_ns] for m, p in reader.files.items()
        },
    }
    freeze(paths["work"] / "split.json", split)
    write_json(
        paths["metrics"] / "split_summary.json",
        {k: v for k, v in split.items() if k != "cells"}
        | {"n_cells": {p: len(ids) for p, ids in split["cells"].items()}},
    )
    return split


def resources(work, annotation):
    paths, records = {}, {}
    for name in ("gtf", "chrom_sizes", "chrom_aliases"):
        url = annotation[name]
        path = work / url.rsplit("/", 1)[-1]
        if not path.exists():
            partial = path.with_suffix(path.suffix + ".tmp")
            urlretrieve(url, partial)
            partial.replace(path)
        paths[name] = path
        records[name] = {"url": url, "sha256": sha(path)}
    return paths, records


def annotation_map(rna_var, peaks, config, cis_config, work):
    annotation = config["annotation"]
    paths, records = resources(work, annotation)
    names = rna_var.gene_id.reindex(config["target_priority"]).dropna()
    symbols = {str(value).split(".")[0]: key for key, value in names.items()}
    transcripts = []
    with gzip.open(paths["gtf"], "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            chrom, _, feature, start, end, _, strand, _, attributes = line.rstrip().split("\t")
            if feature != "transcript":
                continue
            fields = dict(re.findall(r'(\w+) "([^"]+)"', attributes))
            identifier = fields["gene_id"].split(".")[0]
            if identifier in symbols:
                transcripts.append(
                    {
                        "gene_id": symbols[identifier],
                        "annotation_gene_id": fields["gene_id"],
                        "annotation_symbol": fields["gene_name"],
                        "transcript_id": fields["transcript_id"],
                        "chrom": chrom,
                        "strand": strand,
                        "tss0": tss_coordinate(int(start), int(end), strand),
                    }
                )
    tss = pd.DataFrame(transcripts)
    sizes = {
        k: int(v)
        for k, v in (line.split() for line in paths["chrom_sizes"].read_text().splitlines())
    }
    aliases = {}
    for line in paths["chrom_aliases"].read_text().splitlines():
        if not line.startswith("#"):
            chrom, *alternate = line.split("\t")
            aliases.update({alias: chrom for alias in alternate})
    coordinates = []
    for peak in peaks:
        chrom, start, end = peak.rsplit("-", 2)
        canonical = chrom if chrom in sizes else aliases[chrom]
        coordinates.append(f"{canonical}:{start}-{end}")
    frame = parse_peaks(coordinates)
    frame["peak_id"] = peaks
    bounds = frame.chrom.map(sizes)
    if bounds.isna().any() or (frame.end > bounds).any():
        raise ValueError("Human peak coordinates fall outside GRCh38 bounds")
    mapping, summary, pairs = cis_mapping(
        frame, tss, list(config["target_priority"]), sizes, cis_config
    )
    pairs["genome"] = annotation["assembly"]
    return frame, tss, mapping, summary, pairs, records


def qc_summary(frame, partition):
    columns = [c for c in frame if c.startswith(("rna_", "atac_"))]
    values = frame.groupby(["DonorNumber"])[columns].quantile([0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    values.index.names = ["donor", "quantile"]
    return values.reset_index().assign(partition=partition)
