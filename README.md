# Plasma proteomic and steroid metabolomic signature of adrenocortical carcinoma — analysis code

Code for the article *[title]* ([authors], *Therapeutic Advances in Endocrinology and Metabolism*, [year]; DOI of the article: [to be added]).

Adrenocortical carcinoma (ACC, n = 53) and age- and sex-matched non-functioning adrenal adenoma (NFA, n = 53) from two centres were compared using Olink Explore HT plasma proteomics, LC-MS/MS plasma steroid profiling and ELISA confirmation of FAP, SNCA and S100A12. The repository contains the analysis notebook of the submitted and revised manuscript and the scripts for the analyses added in the revision.

**No participant-level data are included.** See [`data/README.md`](data/README.md) for the expected input files and the data availability statement.

## Contents

```
notebooks/ACC_TAE_R1_analysis.ipynb   main notebook (Sections 1-9: original analyses; Section 10: revision analyses)
scripts/tae_common.py                 shared conventions: paths, ELISA log2(x+1), in-fold covariate adjustment,
                                      pair-grouped CV, .632+ bootstrap, matched-pair bootstrap
scripts/panel_cv.py                   ELISA / steroid / combined models, full and restricted cohorts, SNCA-excluded models
scripts/nested_cv.py                  fully nested cross-validation (Supplemental Table S5)
scripts/nf_subset_analysis.py         restricted cohort: limma, plasma-detectable candidates, stability selection, steroids
scripts/functional_vs_nonfunctional_limma.py   proteome by hormonal status of ACC
scripts/antihypertensive_sensitivity.py        antihypertensive medication (Supplemental Table S28)
scripts/centre_sensitivity.py         leave-one-centre-out and within-centre validation (Supplemental Table S17)
scripts/block_plsda.py                multi-block PLS-DA without averaging, within-group correlations (S10, Figure S2)
scripts/tcga_combination_survival.py  TCGA-ACC survival of the panel genes (public data)
scripts/fig1_volcano.py, fig4_three_group.py, figS3_elisa.py   revised figures
data/README.md                        description of the (non-public) input files
```

| Manuscript item | Code |
|---|---|
| Table 1 | notebook §1 |
| Figure 1; Supplemental Tables S2–S4, S18 | notebook §2, §9; `fig1_volcano.py` |
| Figure 2; Supplemental Tables S6–S9 | notebook §3, §9 |
| Combined-model table and ROC figure; Supplemental Tables S13–S14, Figure S4 | `panel_cv.py` (full cohort); notebook §7 |
| Restricted cohort (ACC without overt hormone excess vs matched NFA); Supplemental Table S15 | `panel_cv.py` (restricted), `nf_subset_analysis.py` |
| Supplemental Table S5, Figure S1 (fully nested CV) | `nested_cv.py` |
| Supplemental Table S10, Figure S2 (multi-block) | `block_plsda.py` |
| Supplemental Figure S3; Tables S11–S12 (ELISA) | notebook §6; `figS3_elisa.py` |
| Figure 4; Supplemental Table S16 | notebook §8; `fig4_three_group.py` |
| Supplemental Table S17 (centre) | `centre_sensitivity.py` |
| Supplemental Table S24 (SNCA excluded) | `panel_cv.py` |
| Supplemental Table S28 (antihypertensives) | `antihypertensive_sensitivity.py` |
| TCGA survival | `tcga_combination_survival.py` |

## Methods conventions (revision)

* ELISA concentrations: log2(ng/mL + 1); zero readings are kept. Models standardise their inputs, so results equal those with log10(x + 1).
* Steroids: log2 values residualised for covariates by least squares. In cross-validation and bootstrap the coefficients are estimated in the training data only and applied to the held-out participants. Full cohort: age and sex. Restricted cohort: age, sex and centre. Leave-one-centre-out: age and sex estimated in the training centre.
* Models: L2 logistic regression (C = 1) on standardised inputs.
* Validation: pair-grouped 5-fold CV (matched pairs in the same fold), 20 repetitions with seeds 42–61; out-of-fold predictions pooled within each repetition; mean and SD of the AUC across repetitions. 95% CIs and model comparisons: bootstrap of matched pairs on mean out-of-fold probabilities (4000 resamples). Bootstrap .632+ with 1000 resamples.
* Fully nested CV repeats every outcome-dependent step (filtering, five-algorithm selection, two-up/two-down rule, steroid adjustment and selection) inside each outer training fold.

## Running

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export TAE_DATA_DIR=/path/to/data                       # Windows PowerShell: $env:TAE_DATA_DIR="D:\path\to\data"
export TAE_OUT_DIR=outputs
python scripts/panel_cv.py "$TAE_DATA_DIR" outputs      # any script: python scripts/<name>.py DATA_DIR OUT_DIR
jupyter lab notebooks/ACC_TAE_R1_analysis.ipynb
```

Approximate run times on a laptop: `panel_cv.py` 10 min, `nested_cv.py` 16 min (cached per repeat), `nf_subset_analysis.py` 5 min, the others under 1 min. Sections 1–9 of the notebook were developed in Google Colab (Python 3.12) and require the derived input files listed in `data/README.md`.

## Reproducibility check

Running the scripts on the study data gives the values reported in the revised manuscript, for example:

| Analysis | Value |
|---|---|
| Full cohort, CV AUC (ELISA / steroid / combined) | 0.903 / 0.909 / 0.960 |
| Restricted cohort, CV AUC with in-fold age, sex and centre adjustment (ELISA / steroid / combined) | 0.899 / 0.761 / 0.917 |
| Fully nested CV, combined / protein / steroid (panel-conditional) | 0.940 / 0.926 / 0.889 (0.956 / 0.964 / 0.901) |
| Multi-block components, r pooled / within group | 0.60 / 0.13 |
| Leave-one-centre-out, combined (train SNUH→AMC / AMC→SNUH); within-centre AMC / SNUH | 1.000 / 0.905; 0.982 / 0.868 |

## Licence and citation

Code: MIT licence (see `LICENSE`). Please cite the article and the archived release (Zenodo DOI: [to be added]); see `CITATION.cff`.
