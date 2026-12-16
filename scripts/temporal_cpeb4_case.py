"""Verify the published CPEB4 variant anchors against the temporal ATAC peak set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/temporal_forecasting"
CACHE = ROOT / "data/interim/temporal_forecasting/pseudobulk"
ARTICLE = "https://doi.org/10.1126/science.ads7951"


def coordinates(path):
    data = json.loads(path.read_text())
    relevant = {"NC_000005.9": "hg19", "NC_000005.10": "GRCh38"}
    result = {}
    for placement in data["primary_snapshot_data"]["placements_with_allele"]:
        if placement["seq_id"] not in relevant:
            continue
        chrom = relevant[placement["seq_id"]]
        positions = {allele["allele"]["spdi"]["position"] for allele in placement["alleles"]}
        if len(positions) == 1:
            result[chrom] = positions.pop()
    if set(result) != set(relevant.values()):
        raise ValueError(f"Cannot map both assemblies from {path.name}")
    return result


def main():
    anchors = {rs: coordinates(OUT / f"{rs}.json") for rs in ("rs875741", "rs875742")}
    files = sorted(CACHE.glob("*.npz"))
    with np.load(files[0], allow_pickle=False) as f:
        all_peaks = f["atac_ids"]
        peaks = all_peaks[np.char.startswith(all_peaks, "chr5:")]
    matched = {}
    for rs, assembly in anchors.items():
        region = assembly["GRCh38"]
        matched[rs] = [
            name
            for name in peaks
            if (bounds := name.split(":")[1].split("-"))
            and int(bounds[0]) <= region < int(bounds[1])
        ]
    (region,) = set(matched["rs875741"]) & set(matched["rs875742"])
    inventory = [
        {
            "gene": "CPEB4",
            "evidence_tier": 1,
            "perturbation": "direct regional deletion",
            "published_feature": "CPEB4 upstream ACR, Figure 3F–H",
            "published_coordinate_system": "hg19",
            "outcome": "CPEB4 RNA fell; terminal erythroid differentiation was impaired",
            "native_peak": region,
            "temporal_overlap": "variant-anchor overlap; deletion bounds unresolved",
        },
        {
            "gene": "CPEB4",
            "evidence_tier": 1,
            "perturbation": "direct single-variant perturbation",
            "published_feature": "rs875742, Figure 3I",
            "published_coordinate_system": "hg19",
            "outcome": "CPEB4 RNA fell in primary erythroblasts",
            "native_peak": region,
            "temporal_overlap": "verified exact variant position",
        },
        {
            "gene": "CPEB4",
            "evidence_tier": 2,
            "perturbation": "GATA1 perturbation",
            "published_feature": "CPEB4 upstream ACR, Figure 3E–F",
            "published_coordinate_system": "hg19",
            "outcome": "GATA1-sensitive region and CPEB4 response; reported Spearman rho 0.24",
            "native_peak": region,
            "temporal_overlap": "variant-anchor overlap",
        },
        {
            "gene": "HBG1",
            "evidence_tier": 2,
            "perturbation": "BCL11A perturbation",
            "published_feature": "globin locus, Figure 1D",
            "published_coordinate_system": "figure locus",
            "outcome": "RNA and local accessibility response; TF perturbation",
            "native_peak": "",
            "temporal_overlap": "no directly perturbed interval",
        },
        {
            "gene": "GATA2",
            "evidence_tier": 2,
            "perturbation": "GATA1 perturbation",
            "published_feature": "GATA2 locus, Figure 1E",
            "published_coordinate_system": "figure locus",
            "outcome": "RNA and local accessibility response; TF perturbation",
            "native_peak": "",
            "temporal_overlap": "no directly perturbed interval",
        },
    ]
    temporal = []
    for archive in files:
        donor, day = archive.stem.split("_")
        with np.load(archive, allow_pickle=False) as f:
            (gene,) = np.flatnonzero(f["rna_ids"] == "CPEB4")
            (peak,) = np.flatnonzero(f["atac_ids"] == region)
            for group in ("all", "state:EryP"):
                i = list(f["groups"]).index(group)
                rna, atac = f["rna"][i], f["atac"][i]
                temporal.append(
                    {
                        "donor": donor,
                        "day": int(day),
                        "population": group,
                        "gene": "CPEB4",
                        "peak_grch38_bed": region,
                        "paired_cells": f["group_n"][i],
                        "rna_raw_counts": rna[gene],
                        "atac_raw_counts": atac[peak],
                        "rna_log_cpm": np.log1p(1e6 * rna[gene] / rna.sum()),
                        "atac_log_cpm": np.log1p(1e6 * atac[peak] / atac.sum()),
                    }
                )
    for item in inventory:
        item["source"] = ARTICLE
        item["temporal_coordinate_system"] = "GRCh38 BED (0-based half-open)"
        item["used_in_predictive_model"] = False
    pd.DataFrame(inventory).to_csv(OUT / "tables/F_perturbation_inventory.csv", index=False)
    pd.DataFrame(temporal).to_csv(OUT / "tables/F_CPEB4_temporal_case.csv", index=False)
    pd.DataFrame(
        [
            {
                "variant": rs,
                "hg19_pos0": d["hg19"],
                "GRCh38_pos0": d["GRCh38"],
                "GRCh38_1based": d["GRCh38"] + 1,
                "native_peak": region,
                "source": f"https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/{rs[2:]}",
            }
            for rs, d in anchors.items()
        ]
    ).to_csv(OUT / "tables/F_CPEB4_coordinate_verification.csv", index=False)
    print(f"Verified both published variant anchors in {region}; {len(temporal)} measurements")


if __name__ == "__main__":
    main()
