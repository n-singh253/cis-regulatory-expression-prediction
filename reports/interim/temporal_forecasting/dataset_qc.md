# GSE305370 eligibility and quality control

The source is a culture time course of mobilized peripheral blood CD34+ hematopoietic stem and progenitor cells from four healthy donors. The study separately released 10x Multiome and CITE-seq. This analysis uses only paired Multiome. Each native RNA–ATAC cell pair represents one destructive measurement. Donor IDs 13176, 27678, 31800, and 32606 are the repeated biological units across sampling days. The GEO records and processed files identify one native library per donor-day in this analysis. They did not establish independent culture replicates within a donor-day. With a single library per donor-day, library effects cannot be estimated separately from the associated biological sample. Earlier counts, fragment depth and cell number were available to control measured technical variability. [NCBI GEO series and supplements](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE305370)

| Donor | Day 2 | Day 3 | Day 4 | Day 7 | Day 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 13176 | 9,546 | 8,965 | 9,407 | 7,466 | 8,421 |
| 27678 | 8,921 | 7,950 | Ineligible | 7,291 | 8,790 |
| 31800 | 7,089 | 11,306 | 10,794 | 7,656 | 7,144 |
| 32606 | 7,267 | 8,544 | 10,933 | 6,960 | 7,418 |

All 16 primary donor-days qualified, with 130,734 paired cells overall. There were 161,868 paired cells across all 19 eligible donor-days. The native Day 4 sample for donor 27678 contained 8,804 paired cell barcodes. GEO lists a native GEX file and a companion ATAC library for this sample. The matching author-filtered donor-day file and its fragment-depth and state annotations were unavailable. Applying the same QC cohort rule left three donors in the day-4 sensitivity. The other days for donor 27678 remained in the primary analysis. [Day 4 native GEX library](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9170352) · [Day 4 ATAC library](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9170372)

## Count and feature provenance

Library IDs were obtained from GEO titles and supplemental files and matched to the library column in author-processed RNA metadata. RNA and ATAC in each processed file shared the paired observation roster. Native barcodes were checked for exact equality where possible. Where library suffixes differed, the 16-base barcode matched uniquely and completely within the independently verified library. The resulting native RNA and ATAC barcode labels matched exactly. No mapping was attempted between different sampling days.

The 19 author-processed H5MU files provide paired QC barcodes, raw RNA, fragment depth and population labels. Their ATAC X is TF-IDF and the alternate layer is binary detection. A range inspection of the series-wide ATAC file found the same transformed and binary choices. The native per-sample filtered supplements are named .h5 and encode MuData. Both /mod/rna/X and /mod/atac/X contained finite, nonnegative, integer-valued counts, with maxima above one in all eligible samples. Raw count sums came from these native matrices after barcode filtering. The cohort uses 36,601 native RNA features with Ensembl IDs and 187,212 shared native ATAC peaks on GRCh38. Duplicate RNA symbols were keyed by unique Ensembl IDs. GRCh38 native peaks were treated as half-open intervals and matched to GENCODE v44 GRCh38. [Author file descriptions](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE305nnn/GSE305370/suppl/GSE305370_README.md.txt) · [Representative native library](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM9170343)

Across the 16 primary donor-days, median native RNA depth ranged from 4,629.5 to 9,877 UMIs per cell. Median processed ATAC fragment depth ranged from 8,810 to 13,248 per paired cell. RNA sparsity ranged from 88.81% to 93.32% and native ATAC peak sparsity from 99.59% to 99.78%. The released paired roster contained 564 flagged RNA doublets across the primary donor-days. Table A records these flags by library. The analysis preserved the author roster so the paired cell selection and annotation were applied consistently. Population labels were supplied by the authors using RNA marker scoring. All original targets qualified in all primary folds. Coverage and change variance were tested within training folds only. [Author processing notes](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE305nnn/GSE305370/suppl/GSE305370_README.md.txt)

The prior scTIE audit could not establish linked donor trajectories or observed future targets. GSE305370 supplies donor-linked culture days and independently observed later RNA. The original competition paired modalities at a common measurement. The new endpoint uses two distinct sampled populations with the same donor identity. [Historical time-course feasibility](../phase11/summary.md) · [Open Problems Multiome challenge](https://openproblems.bio/events/2022-08_neurips/)

## Source records and reproduction

- [Table A, sample characteristics](../../../results/temporal_forecasting/tables/A_dataset_characteristics.csv)
- [39 native and processed matrix URLs, file sizes, SHA-256 hashes, library metadata and QC](../../../results/temporal_forecasting/download_qc.json)
- [Series SOFT](../../../results/temporal_forecasting/GSE305370.soft) · [GEO sample records](../../../results/temporal_forecasting/geo_sample_metadata.json) · [Metadata hashes](../../../results/temporal_forecasting/metadata_checksums.json)
- [Frozen scientific protocol](protocol.md) · [Machine-readable configuration](../../../configs/temporal_forecasting.yaml) · [Fold and pseudobulk fingerprints](../../../results/temporal_forecasting/execution_design.json)

The matrix manifest includes a copy of each required HTTPS URL. Restore the listed matrices to `data/interim/temporal_forecasting` using their recorded filenames, keep the GEO metadata record in the results directory, and use the annotation path in the execution registry. A new checkout can acquire a listed matrix with `curl --fail --location --continue-at - --retry-all-errors --retry 4 URL --output FILE`. The combined series ATAC file was inspected by HTTP range and excluded as a count input. CITE-seq and raw sequencing reads were unnecessary. The raw data and generated predictions reside in ignored local paths.

```sh
.venv/bin/python -m cisreg.temporal_forecasting prepare
.venv/bin/python -m cisreg.temporal_forecasting run
.venv/bin/python scripts/temporal_cpeb4_case.py
.venv/bin/python -m cisreg.temporal_forecasting report
.venv/bin/python -m cisreg.temporal_forecasting audit
```

Preprocessing caches each donor-day separately. Model and control predictions are checkpointed by fold and reused when the configuration, source and implementation fingerprints match.
