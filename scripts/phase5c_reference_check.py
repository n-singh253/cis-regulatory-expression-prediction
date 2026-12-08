"""Run Python velocyto on the existing 182-read training compatibility sample."""

from functools import partialmethod
from pathlib import Path

import velocyto
from velocyto.commands.velocyto import cli

if __name__ == "__main__":
    work = Path("data/interim/phase11")
    # The default tag-discovery minimum (1,001 reads) exceeds this entire sample.
    velocyto.ExInCounter.peek = partialmethod(velocyto.ExInCounter.peek, lines=30)
    cli(
        args=[
            "run",
            "-b",
            str(work / "pilot_train.barcodes.txt"),
            "-o",
            "data/interim/phase5c/reference",
            "-e",
            "audit",
            str(work / "pilot_train.bam"),
            str(work / "gencode_m25_bam_contigs.gtf"),
        ]
    )
