# Phase 5B — Dynamic transcriptional target recovery

The velocity route verified that the original SHARE-seq BAM can produce guarded raw splicing counts. The 21 GB archive transfer remains the prerequisite for the full training recount and the original kinetic-quality gate. The chronological route verified same-nucleus measurements in scTIE. The screened datasets did not provide enough linked, independent experimental units for a held-out forecasting comparison.

## Route A — SHARE-seq velocity

ENA and GEO identify SRR10428407 as GSM4156608, late-anagen mouse skin RNA from GSE140203, PRJNA588784 and SRP229493. ENA lists a 20,996,217,777-byte aligned BAM and a 16,006,144-byte BAI. The index was transferred and verified against the registered MD5. The BAM header reported coordinate-sorted STAR alignments and mm10 primary chromosome lengths. It had no read-group entries. The complete four-part cell identifier and 10-base UMI were recoverable from the read name. The author crosswalk agreed with the frozen metadata. The GENCODE M25 exon annotation matched the alignment reference after mapping mitochondrial chrM to chrMT. [Original sample](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4156608) · [ENA run](https://www.ebi.ac.uk/ena/browser/view/SRR10428407) · [SHARE-seq methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7669735/)

A 1 MiB range probe contained 22,560 records with valid barcode/UMI names. Filtering to the frozen training lineage admitted 182 primary uniquely mapped alignments from 143 barcodes. Velocyto-rs produced 10 spliced and 54 unspliced molecules in raw integer layers over 55,401 annotated genes, including all ten original target names. The probe covered a short genomic interval and supports compatibility only. It supplies no expression coverage or kinetic estimate for the ten targets. Protected identifiers were used solely to check partition membership. No protected alignment contributed to the count layers. [Velocyto-rs implementation and equivalence checks](https://github.com/zqfang/velocyto-rs)

The run requires the full checksum-verified BAM for coordinate-streamed whitelisting. The existing index permits interval access, but the complete recount streams the BAM once and uses a barcode sort for the authorized alignments. The workspace had over 600 GiB free. The execution reserves 70 GiB for input and temporary files, uses four sort threads with a 512 MiB per-thread setting, and budgets about 8 GiB RAM for the local workflow. Full-runtime and peak-resource measurements are pending. The 8 MiB HTTPS probe averaged approximately 0.18 MB/s. Aspera fetched the index and sustained intermittent progress on the full file. The faster 3.0 GB normalized SRA archive exposed standard run names for all 232 alignments in an inspected interval and supplied none of the original barcode/UMI read names. It cannot replace the submitted BAM for an identity-safe recount. [Transfer measurements](../../../results/phase11/metrics/archive_transfer_evidence.json)

The historical Ocelli matrix had 7,160 cells, 6,731 genes, and nine frozen genes. Dlx3 was missing after published filtering, with the specific removal step unresolved. Eight of the nine measured genes had phase-portrait R² below 0.01. Hoxc13 and Krt35 failed unspliced detection, and Hoxc13 also lacked 20 jointly detected cells. Pawr, Slc7a8, and Kcnh1 failed spliced detection. The measured primary gamma estimates met the bootstrap CV threshold. Zero of ten genes qualified. Phase 5B retains the exact phase-portrait, detection, stability, nested fitting, and five-gene requirements. No new gene has been assessed against them using full recount data. [Historical gene diagnostics](../../../results/phase11/tables/phase5a_historical_kinetic_quality.csv)

**Status. Feasibility established. Prediction blocked by the incomplete transfer of the submitted BAM.** Once transferred, the pipeline verifies the file checksum, counts the frozen training lineage, compares the RNA layers with Ocelli by cell and Ensembl ID, and applies the unchanged kinetic gate. A qualifying gate is required before the validation recount and prediction stages.

## Route B — Observed chronological change

| Dataset | Times and sampling | Feasibility decision |
| --- | --- | --- |
| GSE223041 scTIE | Days 2, 4, and 6. Seven paired GEM libraries, three, two, and two per day, from one R1 mESC line. | Selected for descriptive pseudobulk summaries. Cross-day differentiation-run identities were undocumented. |
| GSE205117 mouse organogenesis | E7.5 to E8.75. Eleven deposited libraries include separate CRISPR groups. | Destructive sampling of distinct embryo pools provides no early-to-later unit correspondence. |
| E-MTAB-15659 posterior brain organoids | Deposited days 7, 15, 30, 60, 90, and 120. Twelve acquisition pools, two protocols, and three demultiplexed stem-cell lines. | Three recurring lines per protocol and one acquisition pool per protocol and day provide insufficient independent units for a matched held-out comparison. |
| SUM-seq macrophage polarization | 0, 1, 6, 10, and 24 hours. Eighteen samples with two replicates per condition and time and a shared naive baseline. | Two units per condition and time provide insufficient independent replication. |

[scTIE](https://pmc.ncbi.nlm.nih.gov/articles/PMC10903952/) · [Mouse organogenesis](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205117) · [Posterior organoid sample metadata](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-15659) · [SUM-seq](https://doi.org/10.1038/s41592-025-02700-8)

All 15,514 scTIE cells in the GEO Cell Ranger-filtered matrices had nonzero measurements in both modalities. Native library barcode sets matched their corresponding GEM groups in the aggregate matrix exactly. Cell counts by library were 1,454, 1,831, and 2,087 at day 2, 1,797 and 1,546 at day 4, and 2,810 and 3,989 at day 6. The publication reports a later study-QC subset of 11,440 cells, including 2,896, 2,796, and 5,748 by day. The descriptive summaries use the directly verified deposited cohort. They describe the whole treated embryoid-body suspension, one pseudobulk per library and no links between individual cells or libraries across days. Batch effects, population composition, and within-state expression may all contribute to its observed differences. [Library barcode audit](../../../results/phase11/tables/sctie_libraries.csv) · [Library RNA summaries](../../../results/phase11/tables/sctie_descriptive_expression.csv)

**Status. Scientifically infeasible for held-out prediction under the available dataset designs.** Observed chronological expression can define a population-level target in a study with verified recurring units and sufficient replication. The screened datasets support descriptive measurements at observed times. They provide no models or controls from which to estimate the contribution of earlier ATAC.

## Claims and reproducibility

Pseudotime-inferred change is constructed from RNA and its inferred order. RNA velocity estimates a local derivative from splicing kinetics, with validity conditional on training quality. Chronological population change compares RNA at observed sampling times and can support prospective population forecasting under a valid experimental design. None of the work in this phase establishes single-cell longitudinal forecasting or an ATAC advantage for transcriptional dynamics.

The entry point is `cisreg.phase11` with separate audit, recount, kinetics, prediction, chronological screening, preparation, and prediction stages. I ran the following feasibility snapshot after starting the full archive transfer.

```sh
PYTHONPATH=src:data/interim/phase11/python-tools:data/interim/phase11/neural-tools \
  .venv-phase5a/bin/python -m cisreg.phase11 all --local-only
.venv/bin/python scripts/validate_phase11_outputs.py
.venv/bin/ruff check .
.venv/bin/pytest -q
.venv/bin/python -m pip check
PYTHONPATH=src .venv-phase5a/bin/python -m pytest -q tests/test_phase5a.py
.venv-phase5a/bin/python -m pip check
```

Independent validation verified the exact paired-library memberships, source checksums, published gate settings, guarded pilot counts, and historical artifact preservation. The main environment passed 93 tests and the isolated Phase 5A environment passed 13 tests. [Independent validation](../../../results/phase11/metrics/independent_validation.json)
