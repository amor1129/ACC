# Plasma proteomic and steroid metabolomic signature of adrenocortical carcinoma — analysis code

Code for the article *[title]* ([authors], *Therapeutic Advances in Endocrinology and Metabolism*, [year]; DOI: [to be added]).

Adrenocortical carcinoma (ACC, n = 53) and age- and sex-matched nonfunctioning adrenal adenoma (NFA, n = 53) from two centres were compared using Olink Explore HT plasma proteomics, LC-MS/MS plasma steroid profiling and ELISA confirmation of FAP, SNCA and S100A12. This repository holds the analysis notebook and the scripts that produce the tables and figures of the revised manuscript (R1).

**No participant-level data are included.** See [`data/README.md`](data/README.md) for the expected input files and the data availability statement.

## Contents

```
notebooks/ACC_TAE_R1_analysis.ipynb      original analysis notebook, cleaned and corrected for R1; calls the scripts
scripts/tae_common.py                    shared conventions: paths, ELISA log2(x + 1), in-fold covariate adjustment,
                                         pair-grouped CV, .632+ bootstrap, matched-pair bootstrap
scripts/limma_proteins.R                 limma (R): ~ group + age + sex + centre, matched pair as random-effect block
scripts/fig1a_fig2a_s8_volcano.py        protein and steroid volcano plots + PLS-DA, steroid signed-rank table
scripts/final_model_table3_s13_s14_s21.py  diagnostic models (both cohorts), net benefit, calibration, final model
scripts/panel_cv.py                      the same models with sensitivity adjustment schemes and SNCA-excluded models
scripts/snca_exclusion_s22.py            AUC differences with and without SNCA
scripts/nested_cv.py                     fully nested cross-validation
scripts/nf_subset_analysis.py            restricted cohort: proteome, plasma-detectable candidates, PLS-DA, steroids
scripts/functional_vs_nonfunctional_limma.py   proteome by hormonal status of ACC
scripts/marker_level_tests.py            three-group, stage and tumour-size tests of the nine markers
scripts/figure4.py, figureS6.py, figures_3_5_S5.py, figS4_elisa.py, figS7_pca.py   figures
scripts/antihypertensive_sensitivity.py  antihypertensive medication
scripts/centre_sensitivity.py            leave-one-centre-out and within-centre validation
scripts/centre_prediction_s28a.py        prediction of recruiting centre within diagnostic groups
scripts/diablo_01_tune.R, diablo_02_figures.R   DIABLO (mixOmics block.splsda): tuning, final model, CV performance; figure
scripts/tcga_combination_survival.py     TCGA-ACC/GTEx expression and survival (public data)
scripts/protein_stability_methods_settings.py  comparison only: CFS / Boruta 500 settings (not used for the panel)
data/README.md                           description of the (non-public) input files
```

## Manuscript items and code

| Manuscript item | Code |
|---|---|
| Table 1 | notebook §1 |
| Table 2 (restricted cohort: ACC without overt hormone excess vs matched NFA) | `final_model_table3_s13_s14_s21.py` (cohort `restricted`) |
| Table 3 | `final_model_table3_s13_s14_s21.py` (cohort `full`) |
| Figure 1(a), Supplemental Figure S8, Supplemental Tables S6, S29 | `limma_proteins.R` → `fig1a_fig2a_s8_volcano.py` |
| Figure 1(b)–(h); Supplemental Tables S2, S7–S9, S11 | notebook §2 |
| Figure 2(a)–(b), Supplemental Table S13 | `fig1a_fig2a_s8_volcano.py` |
| Figure 2(c)–(j); Supplemental Tables S14–S16 | notebook §3 |
| Figure 3 | `limma_proteins.R --restricted`, `final_model_table3_s13_s14_s21.py` → `figures_3_5_S5.py` (`nf_subset_analysis.py`: earlier Python re-implementation, sensitivity only) |
| Figure 4 | `marker_level_tests.py`, `figure4.py` |
| Figure 5, Supplemental Figure S5; Supplemental Tables S22–S24 | `final_model_table3_s13_s14_s21.py` → `figures_3_5_S5.py` |
| Supplemental Table S1 (steroid variables) | data dictionary (`data/README.md`) |
| Supplemental Tables S3–S5, S18 (design, centre characteristics, Olink QC, ELISA kits) | descriptive; notebook §1 for S4 |
| Supplemental Table S10, Supplemental Figure S1 | `nested_cv.py` (fully nested) and `panel_cv.py` (panel-conditional) |
| Supplemental Table S12, Supplemental Figure S2 | `tcga_combination_survival.py` |
| Supplemental Table S17, Supplemental Figure S3 | `diablo_01_tune.R` → `diablo_02_figures.R` |
| Supplemental Tables S19–S20, Supplemental Figure S4 | notebook §6, `figS4_elisa.py` |
| Supplemental Table S21 | `functional_vs_nonfunctional_limma.py` |
| Supplemental Table S25, Supplemental Figure S6 | `marker_level_tests.py`, `figureS6.py` |
| Supplemental Table S26 | `antihypertensive_sensitivity.py` |
| Supplemental Table S27 | `panel_cv.py` → `snca_exclusion_s22.py` |
| Supplemental Table S28(a) | `centre_prediction_s28a.py` |
| Supplemental Table S28(b)–(c), Supplemental Figure S7 | `centre_sensitivity.py`, `figS7_pca.py` |

Some script names keep the supplemental table numbers of an earlier draft (for example `snca_exclusion_s22.py` produces Supplemental Table S27); the table above gives the current numbering.

## Methods conventions

* **Proteins.** Olink NPX (log2). 4860 proteins after excluding the lowest 10% by median absolute deviation. limma with age, sex and centre as covariates and the matched pair as a random-effect block (`duplicateCorrelation`), Benjamini–Hochberg FDR; differentially abundant at FDR < 0.05 and |fold change| > 1.5.
* **Steroids.** 47 variables (21 steroids, 26 ratios of mass concentrations), log2. For panel derivation and the differential analysis: residuals of age and sex in the whole cohort; paired Wilcoxon signed-rank test in the 53 matched pairs with BH correction over the 47 variables. For the diagnostic models: residuals of age, sex and centre with coefficients estimated in each training fold or bootstrap sample (leave-one-centre-out: age and sex, estimated in the training centre).
* **ELISA.** log2(ng/mL + 1); readings below the limit of detection are 0.
* **Models.** L2 logistic regression (C = 1, scikit-learn default lbfgs solver) on inputs standardised with training-data mean and SD.
* **Validation.** Pair-grouped 5-fold CV (matched pairs in the same fold), 20 repetitions (seeds 42–61); out-of-fold predictions pooled within each repetition; mean and SD of the AUC across repetitions. 95% CIs and model comparisons: bootstrap of matched pairs on the out-of-fold probabilities averaged across repetitions (4000 resamples). .632+ bootstrap with 1000 resamples. Fully nested CV repeats the outcome-dependent steps inside each outer training fold, with four simplifications (Supplemental Figure S1 legend): steroid values below the limit of quantification are imputed once beforehand, the protein limma model is re-implemented in Python without the within-pair correlation, steroid candidates are prefiltered by the Mann–Whitney U test, and each selection algorithm is applied once per training fold. Its P values (Supplemental Table S10), Supplemental Table S11 and Supplemental Table S27 use a patient-level bootstrap.
* **DIABLO.** mixOmics `block.splsda` with the 20 stable proteins and the six steroid markers; design value (0–1), number of components and keepX tuned by 50 repeats of five-fold CV (balanced error rate, centroid distance), final model assessed by 100 repeats; parallel seed 42.
* **Random seeds.** 42 for single analyses and bootstrap resampling, 42–61 for the 20 repetitions of cross-validation, 2024 for the bootstrap of Supplemental Table S27.

## Running

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# R >= 4.3 with Bioconductor limma:  BiocManager::install("limma")
Rscript scripts/limma_proteins.R  /path/to/data outputs
Rscript scripts/limma_proteins.R  /path/to/data outputs --restricted
Rscript scripts/diablo_01_tune.R   /path/to/data outputs              # Bioconductor mixOmics
Rscript scripts/diablo_02_figures.R outputs
python scripts/fig1a_fig2a_s8_volcano.py /path/to/data outputs     # any script: python scripts/<name>.py DATA_DIR OUT_DIR
python scripts/final_model_table3_s13_s14_s21.py /path/to/data outputs
python scripts/nf_subset_analysis.py /path/to/data outputs
python scripts/figures_3_5_S5.py /path/to/data outputs
jupyter lab notebooks/ACC_TAE_R1_analysis.ipynb
```

Run times on a laptop: `panel_cv.py` and `final_model_table3_s13_s14_s21.py` about 10 min each, `nested_cv.py` about 16 min (cached per repeat), `nf_subset_analysis.py` about 5 min, the others under 1 min. Tested with Python 3.11 (pandas 2.3, scikit-learn 1.9) and R 4.3.3 (limma 3.58.1, mixOmics 6.26.0). `diablo_01_tune.R` takes about 20 min with 12 workers. Notebook sections 1–9 were first developed in Google Colab (Python 3.12).

## Reproducibility check

On the study data the code gives the values of the revised manuscript, for example:

| Analysis | Value |
|---|---|
| Differentially abundant proteins (full cohort) | 805: 42 higher, 763 lower in ACC |
| Steroid variables at FDR < 0.05 (paired signed-rank, 47 variables) | 19 |
| Differentially abundant proteins, restricted cohort (Figure 3(a)) | 706: 18 higher, 688 lower; 62 plasma-measurable |
| ELISA panel, in-sample / .632+ AUC (full cohort) | 0.922 / 0.914 |
| Full cohort, CV AUC (ELISA / steroid / combined) | 0.903 / 0.872 / 0.956 |
| Restricted cohort, CV AUC (ELISA / steroid / combined) | 0.899 / 0.761 / 0.917 |
| Fully nested CV (combined / protein / steroid) | 0.933 / 0.926 / 0.868 |
| Leave-one-centre-out, combined (train SNUH → AMC / AMC → SNUH); within-centre AMC / SNUH | 1.000 / 0.905; 0.975 / 0.893 |
| PCA of the nine markers, PC1 |r| with diagnosis / centre | 0.73 / 0.38 |
| Centre prediction with diagnosis held constant, nine markers (within NFA / ACC) | 0.820 / 0.900 |

## Licence and citation

Code: MIT licence (see `LICENSE`). Please cite the article and the archived release (Zenodo DOI: [to be added]); see `CITATION.cff`.
