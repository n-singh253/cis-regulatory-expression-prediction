"""Count only newly eligible training lineages with the verified Phase 11 counter."""

import json
from pathlib import Path

from cisreg.data.phase11_bam import file_digest, frozen_barcodes, run_counter, scan_bam
from cisreg.phase1 import write_json


def main():
    root = Path.cwd()
    original = root / "data/interim/phase11"
    output = root / "data/interim/phase5c"
    output.mkdir(exist_ok=True)
    verified = json.loads((original / "recount_input_verification.json").read_text())
    bam = original / "skin.late.anagen.rna.norg.bam"
    tool = original / "tools/bin/velocyto-rs"
    annotation = original / "gencode_m25_bam_contigs.gtf"
    if (
        file_digest(bam, "md5") != verified["archive_md5"]
        or file_digest(tool) != verified["counter_sha256"]
        or file_digest(annotation) != verified["annotation_sha256"]
    ):
        raise ValueError("Original recount input changed")
    marker = output / "additional_counts.json"
    if marker.exists():
        if file_digest(output / "additional.h5ad") != json.loads(marker.read_text())["sha256"]:
            raise ValueError("Previously completed expanded-cohort counts changed")
        return
    filtered = output / "additional.bam"
    ledger = scan_bam(bam, frozen_barcodes(root), filtered, populations=("TAC-2", "IRS", "Medulla"))
    write_json(output / "additional_alignment.json", ledger)
    # A fresh sort is required whenever the filtered BAM is regenerated.
    (output / "cellsorted_additional.bam").unlink(missing_ok=True)
    counts = run_counter(tool, filtered, annotation, output, "additional", 4)
    write_json(output / "additional_counts.json", {"sha256": file_digest(counts)})


if __name__ == "__main__":
    main()
