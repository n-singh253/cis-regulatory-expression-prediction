# Perturb-Multiome evidence and CPEB4

GSE274113 profiled primary human hematopoietic cells during in vitro erythroid differentiation on days 7, 9, 11 and 14. The screen perturbed 19 transcription factors and measured joint RNA and accessibility across progenitor and erythroid stages. The published BCL11A and GATA1 examples document coordinated local RNA and accessibility responses. These TF-level measurements support network associations. A factor can alter cell state and multiple regulatory loci simultaneously. The deposited count files reference GRCh38. The published CPEB4 browser plot shows hg19 coordinates. [GSE274113](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE274113) · [Representative GEO sample and assembly](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8443597) · [Martin-Rufino et al., Science 2025](https://doi.org/10.1126/science.ads7951)

At CPEB4, the published GATA1 screen reported coordinated changes in accessibility and expression, a Spearman correlation of 0.24, and about 73% of control CPEB4 expression in Figure 3F. This is indirect evidence. The authors separately showed that deletion of the candidate accessible region reduced CPEB4 expression and impaired terminal erythroid differentiation. The exact deletion boundaries were not verified in the accessible records. A separate experiment directly perturbed rs875742 and observed lower CPEB4 RNA in primary erythroblasts. Figure 3I reports this comparison for cells from two distinct donors. This is direct evidence for the assayed base at that locus in the assay context. [Published Figure 3F–I and description](https://www.broadinstitute.org/files/publications/2025/05/science.ads7951_0.pdf#page=5)

| Variant | GRCh37 position, 1-based | GRCh38 position, 1-based | Role in the paper |
| --- | ---: | ---: | --- |
| rs875741 | chr5:173287851 | chr5:173860848 | Associated locus marker |
| rs875742 | chr5:173287763 | chr5:173860760 | Directly perturbed variant |

Both placements were verified from dbSNP’s reference placements on NC_000005.9 and NC_000005.10. Both overlap the same native GSE305370 ATAC peak, chr5:173860312–173861201 in GRCh38 BED coordinates. The exact rs875742 overlap verifies that the temporal peak contains the directly assayed base. The variant positions establish anchor overlap for the region deletion. They do not define the deletion endpoints. [dbSNP rs875741](https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/875741) · [dbSNP rs875742](https://api.ncbi.nlm.nih.gov/variation/v0/refsnp/875742)

The temporal case contains 19 whole-population and 19 EryP measurements. Whole-population CPEB4 RNA ranged from 3.00 to 4.88 log(1 + CPM), and accessibility at the matched peak ranged from 0.31 to 1.93 log(1 + CPM). In EryP, the ranges were 2.68 to 4.56 and 0.85 to 3.11, respectively. These are observed measures on separately sampled populations. The direct evidence qualifies one overlapping locus and supports a focused case study. The perturbation evidence inventory provides no independently verified coverage across enough target loci to fit a perturbation-informed forecasting family. The temporal fold-derived promoter and distal associations retain their proximity/coaccessibility evidence status.

- [Provenance-aware regulatory inventory](../../../results/temporal_forecasting/tables/F_perturbation_inventory.csv)
- [Assembly and overlap verification](../../../results/temporal_forecasting/tables/F_CPEB4_coordinate_verification.csv)
- [Observed CPEB4 RNA and peak accessibility](../../../results/temporal_forecasting/tables/F_CPEB4_temporal_case.csv)
- [Fold-specific putative links](../../../results/temporal_forecasting/tables/F_regulatory_features.csv)
