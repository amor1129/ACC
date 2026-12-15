# Input data (not distributed)

Participant-level clinical, proteomic, steroid and ELISA data are not included in this repository. They are available from the corresponding author on reasonable request, subject to approval by the institutional review boards of the participating centres (see the Data availability statement of the article).

Point the code to the folder that holds the files with the environment variable `TAE_DATA_DIR` (notebook and scripts) or as the first argument of each script. The expected layout and contents are listed below. In all files, `rn`/`Sample`/`RN` is a study number that links the tables; it carries no personal identifiers.

## Primary inputs

| File | Content |
|---|---|
| `HB00014631.csv` | Olink Explore HT normalised protein expression (NPX, log2 scale): `Sample`, `Group` (ACC/NFA), `Pair.ID` (matched pair), `Center` (AMC/SNUH), `Sex` (1 male, 2 female), `Age`, then one column per protein from `ESYT2` onwards |
| `ACC_plasma_log2.csv` | LC-MS/MS plasma steroids, log2-transformed: `rn`, `ACC`, `sex`, `age`, `BMI`, then the 47 variables of Supplemental Table S1 (21 steroids and 26 ratios of mass concentrations; values below the LLOQ imputed with half the minimum observed value before the ratios were calculated) |
| `HB00014631_MAD_filtered.csv` | NPX of the 4860 proteins retained after the MAD filter, with `Sample`, `Group`, `Pair.ID`, `Center`, `Sex`, `Age` in the first six columns (input of `limma_proteins.R`) |
| `ACC_S_F_clean.csv` | Clinical characteristics (Table 1): `rn`, `ACC`, `age`, `sex`, `bmi`, `HTN`, `DM`, `DL`, `size`, `hormone`, stage, histology. Ages from this file are used in all revision analyses |
| `ACC_S_F_clean_rev.xlsx` | As above plus antihypertensive drugs as defined daily doses by class (`NDHPCCB DDD` … `K sparing Diu DDD`) |
| `NF_subset_inputs/ELISA_deid.csv` | ELISA (ng/mL), de-identified: `RN`, `Label`, `<marker>_r1`, `_r2`, `_avg`, `_sd` for FAP, SNCA, S100A12, PSG1 |
| `NF_subset_inputs/subset_key.csv` | `rn`, `ACC`, `center`, `match`, `hormone` (NFAI = no overt hormone excess), `stage` |
| `20proteins.csv` | Input of `diablo_01_tune.R`: `Sample`, `ACC` (ACC/NFA), NPX of the 20 stable proteins (Supplemental Table S7) |
| `6steroids.csv` | Input of `diablo_01_tune.R`: `Sample`, `ACC`, the six panel steroid markers (log2, adjusted for age and sex) |
| `Blood_immunoassay.csv`, `blood_ms_concentration.tsv` | Human Protein Atlas blood protein lists (immunoassay; mass-spectrometry concentration), used to define plasma-detectable proteins |
| `data_corrections.csv` *(optional)* | Record-level corrections applied by the scripts: `rn`, `column`, `value` |

## Derived inputs used by the original notebook sections

These were produced by earlier steps (R/limma, GSEA preranking, the notebook itself) and are read if present:
`FC15_80DEP_NPx.csv` (79 plasma-detectable differentially abundant proteins), `HB00014631_NPX_adjP_lt_0.05_logFC_gt_0.58.csv`, `NPX_VIP_ge_1_2.csv`, `GSEA_preranked_fixed.rnk`, `h.all.v2026.1.Hs.symbols.gmt` (MSigDB Hallmark), `ACC_plasma_log10.csv`, `ACC_plasma_log2_residual_adjusted.csv`, `ACC_plasma_log10_residual_adjusted.csv`, `ACC_plasma_group_20260301.csv`, `merged_steroids_proteins.csv`, `20proteins.csv`, `6steroids.csv`, `ACC_NFA_merged_final.csv`, `TCGA_GTEx_panel_genes.xlsx` (public TCGA-ACC/GTEx data, UCSC Xena TOIL).
