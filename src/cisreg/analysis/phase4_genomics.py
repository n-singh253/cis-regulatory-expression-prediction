"""Verified mm10/GRCm38 coordinates and annotation-only candidate cis windows."""

import gzip
import re
import urllib.request
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from cisreg.data.inventory import sha256
from cisreg.phase1 import write_json

URLS = {
    "author_peaks.bed.gz": "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4156nnn/GSM4156597/suppl/GSM4156597_skin.late.anagen.peaks.bed.gz",
    "mm10.chrom.sizes": "https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.chrom.sizes",
    "gencode.vM25.annotation.gtf.gz": "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_mouse/release_M25/gencode.vM25.annotation.gtf.gz",
}


def fetch_resources(path):
    path.mkdir(parents=True, exist_ok=True)
    records = []
    for name, url in URLS.items():
        dest = path / name
        if not dest.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "COMS4762-research/1.0"})
            temporary = dest.with_suffix(dest.suffix + ".partial")
            try:
                with (
                    urllib.request.urlopen(request, timeout=45) as response,
                    temporary.open("wb") as handle,
                ):
                    while block := response.read(1024 * 1024):
                        handle.write(block)
                temporary.replace(dest)
            finally:
                temporary.unlink(missing_ok=True)
        records.append(
            {
                "filename": name,
                "url": url,
                "bytes": dest.stat().st_size,
                "sha256": sha256(dest),
                "checked_at_utc": datetime.now(UTC).isoformat(),
            }
        )
    write_json(path / "resource_manifest.json", records)
    return records


def parse_peaks(ids):
    rows = []
    for position, name in enumerate(ids):
        match = re.fullmatch(r"(chr[\w]+):(\d+)-(\d+)", str(name))
        if match is None:
            raise ValueError(f"Invalid peak identifier: {name}")
        chrom, start, end = match.group(1), int(match.group(2)), int(match.group(3))
        if start < 0 or end <= start:
            raise ValueError("Invalid half-open peak interval")
        rows.append((position, str(name), chrom, start, end))
    table = pd.DataFrame(rows, columns=["position", "peak_id", "chrom", "start", "end"])
    if table.peak_id.duplicated().any():
        raise ValueError("Duplicated peak identifiers")
    return table


def tss_coordinate(start, end, strand):
    if start < 1 or end < start or strand not in {"+", "-"}:
        raise ValueError("Invalid one-based GTF transcript")
    return start - 1 if strand == "+" else end - 1


def gene_tss(path, genes):
    records = []
    headers = []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("#"):
                headers.append(line.strip())
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 9 or fields[2] != "transcript":
                continue
            attributes = dict(re.findall(r'(\w+) "([^"]*)";', fields[8]))
            symbol = attributes.get("gene_name")
            if symbol not in genes:
                continue
            records.append(
                {
                    "gene_id": symbol,
                    "annotation_gene_id": attributes["gene_id"],
                    "annotation_transcript_id": attributes["transcript_id"],
                    "chrom": fields[0],
                    "strand": fields[6],
                    "tss0": tss_coordinate(int(fields[3]), int(fields[4]), fields[6]),
                }
            )
    if not any("GRCm38" in h for h in headers) or not any("M25" in h for h in headers):
        raise ValueError("The annotation header does not establish M25/GRCm38")
    return pd.DataFrame(records), headers


def cis_mapping(peaks, tss, genes, sizes, config):
    mappings = {}
    summary = []
    rows = []
    for gene in genes:
        frame = tss[tss.gene_id.eq(gene)].copy()
        if (
            frame.empty
            or frame.annotation_gene_id.nunique() != 1
            or frame.chrom.nunique() != 1
            or frame.strand.nunique() != 1
        ):
            summary.append(
                {"gene_id": gene, "status": "blocked", "reason": "missing_or_ambiguous_annotation"}
            )
            continue
        chrom = frame.chrom.iloc[0]
        if chrom not in sizes or (frame.tss0 >= sizes[chrom]).any():
            summary.append(
                {"gene_id": gene, "status": "blocked", "reason": "invalid_TSS_chromosome_or_bounds"}
            )
            continue
        selected = peaks[peaks.chrom.eq(chrom)]
        starts = selected.start.to_numpy()
        ends = selected.end.to_numpy()
        centers = (starts + ends) / 2
        promoter = np.zeros(len(selected), dtype=bool)
        distance = np.full(len(selected), np.inf)
        for coordinate in sorted(frame.tss0.unique()):
            lower = max(0, int(coordinate) - config["promoter_flank"])
            upper = min(sizes[chrom], int(coordinate) + config["promoter_flank"] + 1)
            promoter |= (starts < upper) & (ends > lower)
            distance = np.minimum(distance, np.abs(centers - coordinate))
        distal = (distance <= config["distal_distance"]) & ~promoter
        pi = selected.position.to_numpy()[promoter]
        di = selected.position.to_numpy()[distal]
        mappings[gene] = {"promoter": pi, "distal": di, "chrom": chrom}
        summary.append(
            {
                "gene_id": gene,
                "status": "completed",
                "reason": "",
                "annotation_gene_id": frame.annotation_gene_id.iloc[0],
                "chrom": chrom,
                "strand": frame.strand.iloc[0],
                "n_TSS": frame.tss0.nunique(),
                "n_promoter_peaks": len(pi),
                "n_distal_candidates": len(di),
            }
        )
        for role, mask in [("promoter", promoter), ("distal_candidate", distal)]:
            for (_, row), d in zip(selected[mask].iterrows(), distance[mask], strict=True):
                rows.append(
                    {
                        "gene_id": gene,
                        "annotation_gene_id": frame.annotation_gene_id.iloc[0],
                        "peak_id": row.peak_id,
                        "peak_position": int(row.position),
                        "chrom": chrom,
                        "start0": int(row.start),
                        "end0_exclusive": int(row.end),
                        "role": role,
                        "nearest_TSS_midpoint_distance": float(d),
                        "genome": "GRCm38/mm10",
                    }
                )
    return mappings, pd.DataFrame(summary), pd.DataFrame(rows)


def audit_genomics(ids, genes, config, path, tables):
    records = fetch_resources(path)
    peaks = parse_peaks(ids)
    sizes = {}
    for line in (path / "mm10.chrom.sizes").read_text().splitlines():
        chrom, length = line.split()
        sizes[chrom] = int(length)
    for chrom, group in peaks.groupby("chrom"):
        if chrom not in sizes or group.end.max() > sizes[chrom]:
            raise ValueError("Peaks violate mm10 chromosome bounds")
    author = set()
    with gzip.open(path / "author_peaks.bed.gz", "rt") as f:
        for line in f:
            c, a, b, *_ = line.split()
            author.add(f"{c}:{a}-{b}")
    matches = sum(str(name) in author for name in ids)
    shifted = sum(f"{r.chrom}:{r.start + 1}-{r.end}" in author for r in peaks.itertuples())
    if matches != len(ids):
        raise ValueError(f"Only {matches}/{len(ids)} peaks match the author BED unchanged")
    tss, headers = gene_tss(path / "gencode.vM25.annotation.gtf.gz", genes)
    mapping, summary, pairs = cis_mapping(peaks, tss, genes, sizes, config)
    tss.to_csv(tables / "gene_TSS_annotation.csv", index=False)
    summary.to_csv(tables / "gene_annotation_summary.csv", index=False)
    pairs.to_csv(tables / "peak_gene_mapping.csv", index=False)
    audit = {
        "status": "completed",
        "assembly": "GRCm38.p6 / UCSC mm10 reference chromosomes",
        "coordinate_convention": "author BED zero-based half-open, unchanged by curator",
        "all_local_peaks": len(ids),
        "unchanged_BED_matches": matches,
        "start_plus_one_matches": shifted,
        "annotation": "GENCODE M25 chromosome comprehensive GTF; all annotated transcript TSSs",
        "annotation_headers": headers,
        "resources": records,
        "curator_source": "https://github.com/Ashford-A/UniVI/blob/main/notebooks/GR_manuscript_reproducibility/UniVI_manuscript_GR-Supple_____mouse_skin_SHARE-seq_integration.ipynb",
        "curator_import": "load_shareseq_mtx formats BED columns as chr:start-end without shifting",
        "assembly_evidence": (
            "GEO GSE140203 mouse mm10 alignment; curator uses ENCODE mm10 blacklist; "
            "complete BED identity and reference chromosome bounds"
        ),
        "annotation_release_url": "https://www.gencodegenes.org/mouse/release_M25.html",
        "genome_sequence_downloaded": False,
        "n_genes_mapped": len(mapping),
    }
    write_json(path / "annotation_audit.json", audit)
    return peaks, mapping, audit
