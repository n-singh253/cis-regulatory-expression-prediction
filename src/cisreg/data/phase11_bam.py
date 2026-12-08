"""Audit SHARE-seq tags and keep only authorized barcodes before splicing assignment."""

import csv
import gzip
import hashlib
import json
import re
import shutil
import struct
import subprocess
from collections import Counter
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import h5py
import pandas as pd
from anndata.io import read_elem

from cisreg.analysis.phase4_genomics import tss_coordinate
from cisreg.phase1 import write_json

SUFFIX = "__skin.late.anagen"
POPULATIONS = ("TAC-1", "Hair Shaft-cuticle.cortex")
QNAME = re.compile(r"_(R1\.\d+,R2\.\d+,R3\.\d+,P1\.\d+)_([ACGTN]{10})$")
ENA = "https://www.ebi.ac.uk/ena/portal/api/filereport"


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def fetch(url, path):
    if not path.exists():
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "300", "-o", str(partial), url],
            check=True,
        )
        partial.replace(path)
    return path


def ena_report(config, work):
    fields = (
        "run_accession,experiment_accession,sample_accession,study_accession,"
        "secondary_study_accession,secondary_sample_accession,sample_alias,experiment_title,"
        "library_layout,library_strategy,read_count,submitted_ftp,submitted_bytes,submitted_md5,"
        "submitted_format,submitted_aspera,fastq_ftp"
    )
    args = {"accession": config["velocity_run"], "result": "read_run", "fields": fields}
    url = f"{ENA}?{urlencode(args)}"
    path = fetch(url, work / "ena_full_report.tsv")
    records = list(csv.DictReader(path.read_text().splitlines(), delimiter="\t"))
    if len(records) != 1:
        raise ValueError("ENA run lookup must return one record")
    row = records[0]
    if (
        row["run_accession"] != config["velocity_run"]
        or row["study_accession"] != config["archive_study"]
        or row["sample_alias"] != config["archive_sample"]
        or (row["library_strategy"], row["library_layout"]) != ("RNA-Seq", "PAIRED")
    ):
        raise ValueError("The ENA run does not match the frozen mouse RNA sample")
    files = {
        kind: {"url": f"https://{url}", "bytes": int(size), "md5": checksum}
        for kind, url, size, checksum in zip(
            *(
                row[k].split(";")
                for k in (
                    "submitted_format",
                    "submitted_ftp",
                    "submitted_bytes",
                    "submitted_md5",
                )
            ),
            strict=True,
        )
    }
    return {"source": url, "metadata": row, "files": files}


def bounded_prefix(resource, size):
    attempts = []
    for url in (resource["url"], resource["url"].replace("ftp.sra.ebi", "ftp.ebi")):
        try:
            with urlopen(Request(url, headers={"Range": f"bytes=0-{size - 1}"}), timeout=25) as r:
                expected = f"bytes 0-{size - 1}/{resource['bytes']}"
                content_range = r.headers.get("Content-Range")
                if r.status == 206 and content_range == expected:
                    content = r.read(size + 1)
                    if len(content) == size:
                        return content, attempts + [
                            {"url": url, "status": r.status, "content_range": content_range}
                        ]
                attempts.append({"url": url, "status": r.status, "content_range": content_range})
        except (HTTPError, OSError) as error:
            attempts.append({"url": url, "error": str(error)})
    return None, attempts


def complete_bgzf(data):
    """Keep complete BGZF blocks for the bounded pilot."""
    end = 0
    while end + 18 <= len(data):
        if data[end : end + 4] != b"\x1f\x8b\x08\x04" or data[end + 12 : end + 14] != b"BC":
            raise ValueError("Expected the BAM BGZF format")
        length = struct.unpack_from("<H", data, end + 16)[0] + 1
        if end + length > len(data):
            break
        end += length
    # The last record can span blocks. A bounded pilot reader tolerates that one truncated record.
    return data[:end]


def frozen_barcodes(root):
    part = pd.read_csv(
        root / "data/interim/mouse_skin/phase2/cell_partitions.csv",
        usecols=["cell_id", "partition", "cell_type"],
    )
    paired_rna = root / "data/processed/mouse_skin/rna_exploratory.h5ad"
    with h5py.File(paired_rna) as h5:
        obs = h5["obs"]
        names = read_elem(obs[obs.attrs["_index"]]).astype(str)
    if set(names) != set(part.cell_id) or part.cell_id.duplicated().any():
        raise ValueError("Frozen partition IDs differ from the Phase 1 RNA index")
    author = pd.read_csv(
        root / "data/raw/mouse_skin/phase5a/GSM4156597_skin_celltype.txt.gz", sep="\t"
    )
    part["barcode"] = part.cell_id.str.removesuffix(SUFFIX)
    roster = part[part.cell_id.str.endswith(SUFFIX)].set_index("barcode", verify_integrity=True)
    labels = author.set_index("rna.bc", verify_integrity=True).celltype.reindex(roster.index)
    if labels.isna().any() or not labels.eq(roster.cell_type).all():
        raise ValueError("Source author annotation conflicts with the protected split roster")
    return roster


def read_identity(qname):
    match = QNAME.search(qname or "")
    return (match[1].replace(",", "."), match[2]) if match else (None, None)


def genome_compatibility(root, references, output):
    inputs = root / "data/interim/mouse_skin/phase4/annotations"
    gtf = inputs / "gencode.vM25.annotation.gtf.gz"
    sizes = dict(line.split() for line in (inputs / "mm10.chrom.sizes").read_text().splitlines())
    primary = {f"chr{n}" for n in (*range(1, 20), "X", "Y", "M")}
    aliases = {"chrM": "chrMT"} if "chrMT" in references and "chrM" not in references else {}
    for chrom in primary:
        if int(sizes[chrom]) != references.get(aliases.get(chrom, chrom)):
            raise ValueError(f"Reference length mismatch on {chrom}")
    used, exon_count = set(), 0
    tmp = output.with_suffix(".tmp")
    with gzip.open(gtf, "rt") as src, tmp.open("w") as dst:
        for line in src:
            if line.startswith("#"):
                continue
            chrom, source, feature, start, end, score, strand, frame, attrs = line.split("\t")
            if feature != "exon":
                continue
            tss_coordinate(int(start), int(end), strand)
            name = aliases.get(chrom, chrom)
            if name in references:
                if int(end) > references[name]:
                    raise ValueError(f"Out-of-bounds annotation exon on {name}")
                dst.write(
                    "\t".join((name, source, feature, start, end, score, strand, frame, attrs))
                )
                exon_count += 1
                used.add(name)
    tmp.replace(output)
    return {
        "source_sha256": file_digest(gtf),
        "recount_gtf_sha256": file_digest(output),
        "assembly": "GRCm38/mm10",
        "aliases": aliases,
        "exons": exon_count,
        "annotation_contigs": sorted(used),
        "primary_chromosomes_matched": len(primary),
    }


def scan_bam(
    bam_path, roster, output, *, pilot=False, threads=4, partition="train", populations=POPULATIONS
):
    if partition not in {"train", "validation"}:
        raise PermissionError("Only the training and frozen validation cohorts may be counted")
    import pysam

    # Row eligibility is decided from the name and frozen metadata before accessing CIGAR or tags.
    allowed = set(roster.index[roster.partition.eq(partition) & roster.cell_type.isin(populations)])
    identity = roster.partition.to_dict()
    stats, tags = Counter(), Counter()
    observed, kept = set(), set()
    source = pysam.AlignmentFile(
        bam_path, "rb", ignore_truncation=pilot, threads=1 if pilot else threads
    )
    temporary = output.with_suffix(".part.bam")
    try:
        metadata = source.header.to_dict()
        references = dict(zip(source.references, source.lengths, strict=True))
        if metadata.get("HD", {}).get("SO") != "coordinate":
            raise ValueError("Coordinate-sorted input is required by the counter")
        with pysam.AlignmentFile(temporary, "wb", template=source, threads=threads) as target:
            for read in source.fetch(until_eof=True):
                stats["records"] += 1
                barcode, umi = read_identity(read.query_name)
                stats["identifiable"] += barcode is not None
                if barcode is None:
                    stats["missing_identity"] += 1
                    continue
                observed.add(barcode)
                if barcode not in allowed:
                    stats["not_authorized_for_counting"] += 1
                    continue
                if pilot:
                    tags.update(tag for tag, _ in read.get_tags())
                    stats["sample_cigar_spliced"] += any(o == 3 for o, _ in read.cigartuples or [])
                if read.is_unmapped or read.is_secondary or read.is_supplementary or read.is_qcfail:
                    stats["discarded_alignment_flags"] += 1
                    continue
                if not read.has_tag("NH") or read.get_tag("NH") != 1:
                    stats["discarded_nonunique_or_no_NH"] += 1
                    continue
                if "N" in umi:
                    stats["discarded_ambiguous_umi"] += 1
                    continue
                read.set_tag("CB", barcode, value_type="Z", replace=True)
                read.set_tag("UB", umi, value_type="Z", replace=True)
                target.write(read)
                kept.add(barcode)
                stats["written"] += 1
    except OSError as error:
        if not pilot or "truncated" not in str(error):
            raise
    finally:
        try:
            source.close()
        except OSError:
            if not pilot:
                raise
    if not kept or not kept <= allowed:
        raise ValueError("The filtered BAM does not satisfy the frozen authorization")
    temporary.replace(output)
    output.with_suffix(".barcodes.txt").write_text("\n".join(sorted(kept)) + "\n")
    # Identifier-only overlap, including protected IDs. Never summarize their alignments.
    overlap = Counter(identity.get(bc, "outside_repository") for bc in observed)
    lineage = set(roster.index[roster.cell_type.isin(populations)])
    lineage_overlap = Counter(identity.get(bc, "outside_repository") for bc in observed & lineage)
    return {
        "statistics": dict(stats),
        "barcode_overlap_metadata_only": dict(overlap),
        "lineage_overlap_metadata_only": dict(lineage_overlap),
        "written_cell_count": len(kept),
        "observed_distinct_barcodes": len(observed),
        "observed_repository_barcodes": len(observed & identity.keys()),
        "observed_allowed_barcodes": len(observed & allowed),
        "repository_barcode_match_fraction": len(observed & identity.keys()) / len(observed),
        "partition": partition,
        "authorized_cells": len(allowed),
        "read_groups": metadata.get("RG", []),
        "alignment_programs": metadata.get("PG", []),
        "headers": metadata.get("HD", {}),
        "reference_lengths": references,
        "authorized_sample_tag_names": dict(tags),
        "protected_counted_cells": 0,
    }


def run_counter(tool, bam, gtf, output, name, threads):
    output.mkdir(parents=True, exist_ok=True)
    prefix = output / name
    args = [
        str(tool),
        "run",
        str(bam),
        str(gtf),
        "--sampleid",
        name,
        "--outputfolder",
        str(output),
        "--cb-tag",
        "CB",
        "--ub-tag",
        "UB",
        "--bcfile",
        str(bam.with_suffix(".barcodes.txt")),
        "--dtype",
        "uint32",
        "--output-format",
        "h5ad",
        "--samtools-threads",
        str(threads),
        "--samtools-memory",
        "512",
    ]
    with prefix.with_suffix(".log").open("w") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    return prefix.with_suffix(".h5ad")


def audit_bam(root, work, config):
    result = ena_report(config, work)
    bam, bai = result["files"]["BAM"], result["files"]["BAI"]
    content, bam_attempts = bounded_prefix(bam, config["bam_probe_bytes"])
    index, bai_attempts = bounded_prefix(bai, 4096)
    record = result | {
        "bam_range_requests": bam_attempts,
        "bai_range_requests": bai_attempts,
        "index_magic_verified": bool(index and index.startswith(b"BAI\x01")),
        "free_bytes": shutil.disk_usage(work).free,
    }
    local_index = work / bai["url"].rsplit("/", 1)[-1]
    if local_index.exists():
        record["complete_index_md5_verified"] = (
            local_index.stat().st_size == bai["bytes"]
            and file_digest(local_index, "md5") == bai["md5"]
        )
    if content is None:
        status = "blocked_by_bam_range_access"
    else:
        prefix = work / "audit_prefix.bam"
        prefix.write_bytes(complete_bgzf(content))
        filtered = work / "pilot_train.bam"
        pilot = scan_bam(
            prefix, frozen_barcodes(root), filtered, pilot=True, threads=config["recount_threads"]
        )
        gtf = work / "gencode_m25_bam_contigs.gtf"
        record["alignment_audit"] = pilot
        record["annotation"] = genome_compatibility(root, pilot["reference_lengths"], gtf)
        tool = work / "tools/bin/velocyto-rs"
        version = f"velocyto-rs {config['count_tool_version']}"
        installed = json.loads((work / "tools/.crates2.json").read_text())["installs"]
        if not any(key.startswith(f"{version} (") for key in installed):
            raise ValueError(f"Missing verified Cargo installation of {version}")
        output = run_counter(
            tool, filtered, gtf, work / "pilot", "pilot", config["recount_threads"]
        )
        with h5py.File(output) as handle:
            info = {
                key: list(handle[f"layers/{key}"].attrs["shape"])
                for key in ("spliced", "unspliced", "ambiguous")
            }
            record["counter_pilot"] = {
                "tool": version,
                "binary_sha256": file_digest(tool),
                "layer_shapes": info,
                "layer_nonzero": {key: len(handle[f"layers/{key}/data"]) for key in info},
            }
        if not all(
            record["counter_pilot"]["layer_nonzero"][layer]
            for layer in (
                "spliced",
                "unspliced",
            )
        ):
            status = "blocked_by_pilot_compatibility"
        elif record["free_bytes"] < config["minimum_free_gib"] * 1024**3:
            status = "blocked_by_disk_space"
        else:
            status = "feasible"
    record["status"] = status
    write_json(work / "velocity_resource.json", record)
    print(f"BAM audit {status}", flush=True)
    return record


def download_bam(resource, target):
    if target.exists():
        if (
            target.stat().st_size != resource["bytes"]
            or file_digest(target, "md5") != resource["md5"]
        ):
            raise ValueError("Cached BAM differs from ENA size or checksum")
        return
    partial = target.with_suffix(".part.bam")
    if partial.exists() and partial.stat().st_size == resource["bytes"]:
        if file_digest(partial, "md5") == resource["md5"]:
            partial.replace(target)
            return
        raise ValueError("Completed BAM transfer has an incorrect checksum")
    for host in ("ftp.sra.ebi.ac.uk", "ftp.ebi.ac.uk"):
        url = resource["url"].replace("ftp.sra.ebi.ac.uk", host)
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--continue-at",
                "-",
                "--connect-timeout",
                "30",
                "--speed-limit",
                "1024",
                "--speed-time",
                "90",
                "-o",
                str(partial),
                url,
            ],
            check=False,
        )
        if result.returncode == 0 and partial.stat().st_size == resource["bytes"]:
            break
    if not partial.exists() or partial.stat().st_size != resource["bytes"]:
        raise RuntimeError("ENA transfer interrupted before the registered BAM byte count")
    if file_digest(partial, "md5") != resource["md5"]:
        raise ValueError("BAM download failed the ENA checksum")
    partial.replace(target)


def verify_recount_inputs(source, work, audit):
    """Verify the archive pair and the exact annotation before any alignment records are read."""
    import pysam

    asset = audit["files"]["BAI"]
    index = work / asset["url"].rsplit("/", 1)[-1]
    if index.stat().st_size != asset["bytes"] or file_digest(index, "md5") != asset["md5"]:
        raise ValueError("The local BAI differs from the ENA file report")
    gtf = work / "gencode_m25_bam_contigs.gtf"
    if file_digest(gtf) != audit["annotation"]["recount_gtf_sha256"]:
        raise ValueError("The recount annotation differs from the audited GENCODE M25 file")
    tool = work / "tools/bin/velocyto-rs"
    if file_digest(tool) != audit["counter_pilot"]["binary_sha256"]:
        raise ValueError("The recount tool differs from the audited binary")
    pysam.quickcheck(str(source))
    with pysam.AlignmentFile(source, "rb", index_filename=str(index)) as bam:
        references = dict(zip(bam.references, bam.lengths, strict=True))
        if references != audit["alignment_audit"]["reference_lengths"]:
            raise ValueError("The full BAM reference does not match the audited mm10 header")
        if bam.header.to_dict().get("HD", {}).get("SO") != "coordinate" or not bam.check_index():
            raise ValueError("The full BAM and BAI are not ready for coordinate-aligned counting")
    write_json(
        work / "recount_input_verification.json",
        {
            "archive_bytes": source.stat().st_size,
            "archive_md5": audit["files"]["BAM"]["md5"],
            "index_md5": asset["md5"],
            "index_opened": True,
            "bgzf_quickcheck": "passed",
            "assembly": "GRCm38/mm10",
            "reference_contigs": len(references),
            "annotation_sha256": audit["annotation"]["recount_gtf_sha256"],
            "counter_sha256": audit["counter_pilot"]["binary_sha256"],
        },
    )


def recount(root, work, config, *, local_only=False):
    audit = json.loads((work / "velocity_resource.json").read_text())
    if audit["status"] != "feasible":
        print(f"Recount gated by {audit['status']}", flush=True)
        return
    print("Retrieving the verified BAM with resume and MD5 checking", flush=True)
    source = work / "skin.late.anagen.rna.norg.bam"
    registered = audit["files"]["BAM"]
    staged = work / "transfer" / source.name
    sidecar = staged.with_suffix(staged.suffix + ".aspx")
    marker = work / "recount_complete.json"
    if marker.exists():
        cached = json.loads(marker.read_text())
        if (
            cached["partition"] != "train"
            or file_digest(work / cached["path"]) != cached["sha256"]
            or file_digest(work / "recount_alignment_ledger.json")
            != cached["alignment_ledger_sha256"]
        ):
            raise ValueError("Completed recount artifact differs from its manifest")
        print("Reusing the verified full training recount", flush=True)
        return
    promoted = False
    if (
        not source.exists()
        and staged.exists()
        and not sidecar.exists()
        and staged.stat().st_size == registered["bytes"]
    ):
        if file_digest(staged, "md5") != registered["md5"]:
            raise ValueError("Staged BAM does not match ENA's submitted-file checksum")
        staged.replace(source)
        promoted = True
    if local_only and not source.exists():
        observed = staged.stat().st_size if staged.exists() else 0
        write_json(
            work / "recount_status.json",
            {
                "status": "blocked_by_incomplete_archive_transfer",
                "archive_bytes": registered["bytes"],
                "staged_bytes": observed,
                "training_recount_executed": False,
                "protected_measurements_counted": 0,
            },
        )
        print(f"Full BAM unavailable. Staged {observed:,} of {registered['bytes']:,} bytes.")
        return
    if not source.exists() and sidecar.exists():
        raise RuntimeError("An Aspera transfer is staged. Continue it before starting a download.")
    if not promoted:
        download_bam(registered, source)
    verify_recount_inputs(source, work, audit)
    filtered = work / "recount_train.bam"
    ledger = scan_bam(source, frozen_barcodes(root), filtered, threads=config["recount_threads"])
    write_json(work / "recount_alignment_ledger.json", ledger)
    print(f"Counting {ledger['statistics']['written']} authorized alignments", flush=True)
    count_file = run_counter(
        work / "tools/bin/velocyto-rs",
        filtered,
        work / "gencode_m25_bam_contigs.gtf",
        work,
        "recount_train",
        config["recount_threads"],
    )
    write_json(
        work / "recount_status.json",
        {
            "status": "completed",
            "archive_bytes": registered["bytes"],
            "training_recount_executed": True,
            "protected_measurements_counted": 0,
        },
    )
    write_json(
        marker,
        {
            "path": count_file.name,
            "sha256": file_digest(count_file),
            "partition": "train",
            "alignment_ledger_sha256": file_digest(work / "recount_alignment_ledger.json"),
            "input_verification_sha256": file_digest(work / "recount_input_verification.json"),
        },
    )
