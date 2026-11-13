"""Versioned splicing sources, explicit barcode translation, and guarded row access."""

import gzip
import hashlib
import json
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import h5py
import pandas as pd
from anndata.io import read_elem, sparse_dataset

from cisreg.data.inventory import sha256
from cisreg.data.phase4_inputs import POPULATIONS, PairedMeasurements, Phase4Guard
from cisreg.data.qc import validate_matrix
from cisreg.phase1 import artifacts, artifacts_valid, write_json

SOURCES = {
    "multivelo_rna": (22575307, 40064275, "adata_postpro.h5ad"),
    "multivelo_atac": (22575313, 40064278, "adata_atac_postpro.h5ad"),
    "ocelli_rna": (28303598, 52006952, "hf_shareseq_rna.h5ad"),
}
CROSSWALK_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/"
    "suppl/GSM4156597_skin_celltype.txt.gz"
)


def get_json(url):
    with urllib.request.urlopen(url, timeout=45) as response:
        return json.load(response)


def alignment_metadata(path):
    """Read identities/annotations, excluding published QC, kinetics, moments and embeddings."""
    frames = []
    with h5py.File(path, "r") as f:
        for name, allowed in [
            ("obs", ["celltype", "cell_type", "stage", "atac.bc"]),
            ("var", ["Accession", "Chromosome", "Start", "End", "Strand"]),
        ]:
            group = f[name]
            index_name = group.attrs.get("_index", "_index")
            frame = pd.DataFrame(index=pd.Index(read_elem(group[index_name]).astype(str)))
            for key in allowed:
                if key in group:
                    frame[key] = read_elem(group[key])
            frames.append(frame)
    return tuple(frames)


def download(url, dest, expected_md5=None):
    """Atomic download; never reinterpret a challenge page or partial body as a dataset."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if expected_md5 and hashlib.md5(dest.read_bytes()).hexdigest() != expected_md5:
            raise ValueError("Cached source MD5 differs")
        return
    temporary = dest.with_suffix(dest.suffix + ".partial")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as handle:
            if response.status != 200:
                raise OSError("Source download was not a complete HTTP 200")
            digest = hashlib.md5()
            while block := response.read(1024**2):
                handle.write(block)
                digest.update(block)
        if expected_md5 and digest.hexdigest() != expected_md5:
            raise ValueError("Downloaded source MD5 differs")
        temporary.replace(dest)
    finally:
        temporary.unlink(missing_ok=True)


def retrieve_sources(raw, path):
    records = []
    for name, (article, file_id, filename) in SOURCES.items():
        metadata_url = f"https://api.figshare.com/v2/articles/{article}/versions/1"
        cached = path / f"{name}_article_metadata.json"
        meta = json.loads(cached.read_text()) if cached.exists() else get_json(metadata_url)
        write_json(path / f"{name}_article_metadata.json", meta)
        file = next(item for item in meta["files"] if item["id"] == file_id)
        url = f"https://api.figshare.com/v2/file/download/{file_id}"
        dest = raw / filename
        # A nonce requests a fresh public signed redirect rather than an expired cached one.
        download(url + f"?phase5a_retrieval={time.time_ns()}", dest, file["computed_md5"])
        records.append(
            {
                "source": name,
                "article_id": article,
                "article_version": 1,
                "file_id": file_id,
                "filename": filename,
                "url": url,
                "metadata_url": metadata_url,
                "bytes": dest.stat().st_size,
                "sha256": sha256(dest),
                "md5": file["computed_md5"],
                "retrieved_or_verified_utc": datetime.now(UTC).isoformat(),
            }
        )
    crosswalk = raw / "GSM4156597_skin_celltype.txt.gz"
    download(CROSSWALK_URL, crosswalk)
    records.append(
        {
            "source": "author_barcode_crosswalk",
            "filename": crosswalk.name,
            "url": CROSSWALK_URL,
            "bytes": crosswalk.stat().st_size,
            "sha256": sha256(crosswalk),
        }
    )
    write_json(path / "source_manifest.json", records)
    return records


def recovery_audit(path):
    """Audit public full-count recovery routes without starting read-processing jobs."""
    existing = path / "recovery_audit.json"
    if existing.exists():
        record = json.loads(existing.read_text())
        if "public_alignment_recovery" in record and "ocelli_preprocessing" in record:
            return record
    checks = []
    for repository in ["welch-lab/MultiVelo", "welch-lab/MultiVeloVAE", "TabakaLab/ocelli"]:
        try:
            info = get_json(f"https://api.github.com/repos/{repository}")
            branch = info["default_branch"]
            commit = get_json(f"https://api.github.com/repos/{repository}/commits/{branch}")["sha"]
            tree = get_json(
                f"https://api.github.com/repos/{repository}/git/trees/{commit}?recursive=1"
            )
            candidates = [
                v["path"]
                for v in tree.get("tree", [])
                if any(token in v["path"].lower() for token in ["loom", "skin", "hair", "shareseq"])
            ]
            releases = get_json(f"https://api.github.com/repos/{repository}/releases")
            checks.append(
                {
                    "repository": repository,
                    "commit": commit,
                    "candidate_paths": candidates,
                    "release_assets": [
                        a["browser_download_url"] for r in releases for a in r["assets"]
                    ],
                }
            )
        except (OSError, ValueError, KeyError) as exc:
            checks.append(
                {"repository": repository, "status": "metadata_access_blocked", "reason": str(exc)}
            )
    ena_url = (
        "https://www.ebi.ac.uk/ena/portal/api/filereport?accession=SRX7124458&"
        "result=read_run&fields=run_accession,fastq_ftp,submitted_ftp,submitted_bytes,"
        "submitted_md5,submitted_format,read_count,library_layout&format=json"
    )
    try:
        ena = get_json(ena_url)
    except (OSError, ValueError) as exc:
        ena = {"status": "metadata_access_blocked", "reason": str(exc)}
    record = {
        "public_repository_checks": checks,
        "ENA_metadata_url": ena_url,
        "ENA_runs": ena,
        "full_ten_gene_raw_source_located": False,
        "decision": "Ocelli raw-count fallback; no verified public unfiltered skin loom located",
        "paper_url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC10246490/",
        ("paper_evidence"): (
            "RNA alignment BAM and lineage coordinates were obtained directly "
            "from SHARE-seq authors"
        ),
        "author_loom_discussion": "https://github.com/welch-lab/MultiVelo/issues/33",
        "recount_requirements": [
            "original aligned mouse-skin RNA BAM and index",
            "verified cell-barcode and UMI tags, or documented read-name parsing",
            "matching genome assembly/GTF and repeat annotation",
            (
                "Velocyto spliced/unspliced/ambiguous counts retaining the original "
                "barcode identifiers"
            ),
            "author RNA/ATAC barcode crosswalk and exact overlap validation",
        ],
        ("unsent_data_request"): (
            "Request an unfiltered skin Velocyto loom retaining all genes, "
            "especially Dlx3, or the original tagged RNA BAM plus quantification "
            "provenance."
        ),
        "FASTQ_alignment_started": False,
        "BAM_processing_started": False,
        "author_contacted": False,
    }
    record["public_alignment_recovery"] = {
        "status": "public_BAM_and_BAI_located_substantial_recount_deferred",
        "barcode_and_UMI_tags": "not verified; BAM was not opened",
        "scope_boundary": "No BAM download/recount or FASTQ realignment in this Phase 5A run",
    }
    script_url = (
        "https://raw.githubusercontent.com/TabakaLab/ocelli/"
        "a19a3417823c6b9568fe148108dc6201bd30f762/"
        "data_preprocessing_scripts/preprocessing_hair_follicle.py"
    )
    with urllib.request.urlopen(script_url, timeout=45) as response:
        script = response.read()
    record["ocelli_preprocessing"] = {
        "url": script_url,
        "sha256": hashlib.sha256(script).hexdigest(),
        "input": "skin_XCISH.loom",
        "filters": [
            "five annotated hair-follicle populations",
            "Malat1/Gm42418/AY036118 removed",
            "Scrublet collision-based doublet exclusion",
            "min_genes=50 cells; min_counts=50 genes",
            "proliferation correlation >0.18 genes removed",
        ],
        "filtering_scope": "published full cohort before this project's frozen partitions",
        ("Dlx3_removal_step"): (
            "not established from the filtered output; do not assume which filter removed it"
        ),
    }
    # Never silently overlook a newly published skin loom in a repository or release.
    unexpected = []
    for item in checks:
        for candidate in item.get("candidate_paths", []) + item.get("release_assets", []):
            low = candidate.lower()
            if any(s in low for s in ["skin", "hair", "shareseq"]) and low.endswith(
                (".loom", ".bam")
            ):
                unexpected.append(candidate)
    record["additional_full_count_candidates"] = unexpected
    write_json(path / "recovery_audit.json", record)
    if unexpected:
        raise ValueError("A new full-count recovery candidate requires provenance inspection")
    return record


def canonical_ids(source_ids, namespace, crosswalk):
    """Translate only through documented source namespaces, never barcode arithmetic."""
    bare = pd.Index([str(v).replace(",", ".") for v in source_ids])
    if not bare.is_unique:
        raise ValueError("Duplicated source barcodes")
    for key in ["atac.bc", "rna.bc"]:
        if not crosswalk[key].is_unique or crosswalk[key].isna().any():
            raise ValueError("Ambiguous author barcode crosswalk")
    if namespace == "ATAC":
        mapping = crosswalk.set_index("atac.bc")["rna.bc"]
        if not bare.isin(mapping.index).all():
            raise ValueError("Unmatched ATAC namespace barcode")
        translated = mapping.reindex(bare).to_numpy(dtype=str)
    elif namespace == "RNA":
        if not bare.isin(crosswalk["rna.bc"]).all():
            raise ValueError("Unmatched RNA namespace barcode")
        translated = bare.to_numpy(dtype=str)
    else:
        raise ValueError("Unknown barcode namespace")
    return pd.Index([v + "__skin.late.anagen" for v in translated], name="cell_id")


class SplicingInputs:
    def __init__(self, root, raw):
        self.root = Path(root)
        self.raw = Path(raw)
        self.paired = PairedMeasurements(root)
        with gzip.open(self.raw / "GSM4156597_skin_celltype.txt.gz", "rt") as f:
            self.crosswalk = pd.read_csv(f, sep="\t")
        self.path = self.raw / "hf_shareseq_rna.h5ad"
        self.obs, self.var = alignment_metadata(self.path)
        self.ids = canonical_ids(self.obs.index, "RNA", self.crosswalk)
        self.genes = pd.Index(self.var.index.astype(str))
        if not self.genes.is_unique:
            raise ValueError("Duplicate splicing features")
        self.frozen = False
        self.log = [
            {"operation": "splicing_metadata", "expression_read": False},
            {"operation": "author_barcode_crosswalk", "expression_read": False},
        ]

    def selected_ids(self, partition):
        return self.paired.selected_ids(partition).intersection(self.ids, sort=False)

    def read(self, ids, *, purpose):
        ids = pd.Index(ids)
        if not ids.is_unique or not ids.isin(self.ids).all():
            raise ValueError("Invalid splicing IDs")
        frame = self.paired.partitions.loc[ids]
        if not frame.partition.isin(["train", "validation"]).all():
            raise PermissionError("Test/outside splicing measurements are prohibited")
        if not frame.cell_type.isin(POPULATIONS).all():
            raise ValueError("Outside frozen lineage")
        if frame.partition.eq("validation").any() and not self.frozen:
            raise PermissionError("Freeze training choices before validation splicing outcomes")
        if purpose == "fit" and not frame.partition.eq("train").all():
            raise PermissionError("Training-only splicing fitting violated")
        rows = self.ids.get_indexer(ids)
        with h5py.File(self.path, "r") as f:
            s = sparse_dataset(f["layers/spliced"])[rows]
            u = sparse_dataset(f["layers/unspliced"])[rows]
        validate_matrix(s, counts=True)
        validate_matrix(u, counts=True)
        self.log.append(
            {
                "operation": "raw_splicing_counts",
                "purpose": purpose,
                "n_cells": len(ids),
                "partitions": frame.partition.value_counts().to_dict(),
                "training_frozen": self.frozen,
            }
        )
        return s, u

    def original_rna(self, ids, *, purpose):
        ids = pd.Index(ids)
        if not ids.is_unique or not ids.isin(self.ids).all():
            raise ValueError("Invalid RNA IDs")
        frame = self.paired.partitions.loc[ids]
        if not frame.partition.isin(["train", "validation"]).all():
            raise PermissionError("Test/outside RNA measurements are prohibited")
        if not frame.cell_type.isin(POPULATIONS).all():
            raise ValueError("Outside frozen lineage")
        if frame.partition.eq("validation").any() and not self.frozen:
            raise PermissionError("Freeze training choices before validation RNA")
        if purpose == "fit" and not frame.partition.eq("train").all():
            raise PermissionError("Training-only RNA fitting violated")
        with h5py.File(self.paired.rna, "r") as f:
            matrix = sparse_dataset(f["layers/counts"])[self.paired.ids.get_indexer(ids)]
        validate_matrix(matrix, counts=True)
        self.log.append(
            {
                "operation": "original_RNA_counts",
                "n_cells": len(ids),
                "purpose": purpose,
                "partitions": frame.partition.value_counts().to_dict(),
            }
        )
        return matrix


def previous_snapshot(root):
    root = Path(root)
    checks = {}
    stats = {}
    for phase in ["phase3", "phase4"]:
        manifest = json.loads(
            (root / f"data/interim/mouse_skin/{phase}/experiment_manifest.json").read_text()
        )
        if not artifacts_valid(root, manifest["code"]):
            raise ValueError("Historical source hashes differ")
        checks |= manifest["code"]
    parent = root / "data/interim/mouse_skin/phase4/completion.json"
    if parent.exists():
        prior = json.loads(parent.read_text())["artifacts"]
        if not artifacts_valid(root, prior):
            raise ValueError("Phase 4 fitted/results artifacts changed")
        checks |= prior
    for top in ["data", "results", "reports/interim", "configs", "src", "scripts", "tests"]:
        for p in (root / top).rglob("*"):
            if (
                not p.is_file()
                or "__pycache__" in p.parts
                or any("phase5a" in part for part in p.parts)
            ):
                continue
            rel = str(p.relative_to(root))
            s = p.stat()
            stats[rel] = {
                "bytes": s.st_size,
                "mtime_ns": s.st_mtime_ns,
                "ctime_ns": s.st_ctime_ns,
                "inode": s.st_ino,
                "device": s.st_dev,
            }
            if top != "data":
                checks |= artifacts(root, [p])
    return {"checksums": checks, "file_stats": stats}


def verify_previous(root, record):
    if not artifacts_valid(root, record["checksums"]):
        raise ValueError("Prior artifact/source changed")
    for rel, expected in record["file_stats"].items():
        s = (Path(root) / rel).stat()
        actual = {
            "bytes": s.st_size,
            "mtime_ns": s.st_mtime_ns,
            "ctime_ns": s.st_ctime_ns,
            "inode": s.st_ino,
            "device": s.st_dev,
        }
        if actual != expected:
            raise ValueError(f"Prior artifact metadata changed: {rel}")


__all__ = ["Phase4Guard", "SplicingInputs", "canonical_ids", "previous_snapshot", "verify_previous"]
