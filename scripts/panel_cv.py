"""Panel-conditional performance of the ELISA, steroid and combined models (panels fixed).

Manuscript items: combined-model table and ROC figure (full cohort), restricted-cohort table
(ACC without overt hormone excess vs matched NFA, primary comparison), Supplemental Tables S13/S14
(net benefit / calibration use the mean out-of-fold probabilities saved here), S24 (SNCA-excluded models).

Covariate adjustment of the steroid inputs (proteins are never adjusted):
  as reported (both cohorts)       age + sex + centre, estimated in each training fold / bootstrap sample
  sensitivity                      full cohort: age + sex once in the analysed cohort (original submission),
                                   age + sex in-fold; restricted cohort: age + sex in the analysed cohort
2026-12-11 revision: the full-cohort results reported in the revised manuscript (Tables 2 and 3,
Figure 5, S13, S14, S22) use in-fold age + sex + centre, as in the restricted cohort.
Validation: apparent AUC, .632+ bootstrap (1000), pair-grouped 5-fold CV x 20, pair bootstrap
(4000) for the CI of the CV AUC and for model comparisons.

Usage:  python panel_cv.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/panel_cv.xlsx (sheets performance, comparisons, mean_OOF_probabilities)
Run time: about 10 minutes.
"""
import sys
import numpy as np
import pandas as pd
from tae_common import (data_dir, out_dir, load_core, restricted, PANEL_STER, ELISA3, COVARIATES,
                        pair_grouped_cv, apparent_and_632plus, pair_bootstrap)

DATA, OUT = data_dir(), out_dir()
MODELS = {'ELISA 3 proteins': (ELISA3, []),
          'Steroid 6': ([], PANEL_STER),
          'Combined ELISA3 + steroid6': (ELISA3, PANEL_STER),
          'ELISA 2 (FAP + S100A12)': (['E_FAP', 'E_S100A12'], []),          # S24
          'Combined without SNCA': (['E_FAP', 'E_S100A12'], PANEL_STER),     # S24
          'ELISA SNCA alone': (['E_SNCA'], [])}
COMPARISONS = [('Combined ELISA3 + steroid6', 'ELISA 3 proteins'),
               ('Combined ELISA3 + steroid6', 'Steroid 6'),
               ('ELISA 3 proteins', 'Steroid 6'),
               ('Combined without SNCA', 'Combined ELISA3 + steroid6'),
               ('ELISA 2 (FAP + S100A12)', 'ELISA 3 proteins')]
# (cohort, covariates, adjustment, reported in the manuscript?)
SCHEMES = [('full', 'agesex', 'cohort', False),
           ('full', 'agesex', 'infold', False),
           ('full', 'agesexcentre', 'infold', True),
           ('restricted', 'agesexcentre', 'infold', True),
           ('restricted', 'agesex', 'cohort', False)]

D = load_core(DATA)
cohorts = {'full': D, 'restricted': restricted(D)}
perf, cmp_rows, oof_rows = [], [], []
for cname, covname, adj, reported in SCHEMES:
    M = cohorts[cname]
    covs = COVARIATES[covname]
    print(f'\n== {cname} (n = {len(M)}, ACC {M.y.sum()}, NFA {(M.y == 0).sum()}); steroid adjustment '
          f'{covname} [{adj}]{" <- reported" if reported else ""}')
    oof = {}
    for name, (pc, sc) in MODELS.items():
        m, s, P = pair_grouped_cv(M, pc, sc, covs, adj)
        oof[name] = P
        app, b632, blo, bhi = apparent_and_632plus(M, pc, sc, covs, adj)
        _, clo, chi, _ = pair_bootstrap(M, P)
        perf.append(dict(cohort=cname, covariates=covname, adjustment=adj, reported=reported, model=name,
                         n=len(M), apparent_AUC=app, boot632_AUC=b632, boot632_lo=blo, boot632_hi=bhi,
                         CV_AUC=m, CV_SD=s, CV_CI_lo=clo, CV_CI_hi=chi,
                         Brier_OOF=float(np.mean((P - M.y.values) ** 2))))
        print(f'  {name:28s} apparent {app:.3f} | .632+ {b632:.3f} | CV {m:.3f} (SD {s:.3f}), 95% CI {clo:.3f}-{chi:.3f}')
        oof_rows.append(pd.DataFrame(dict(cohort=cname, covariates=covname, adjustment=adj, model=name,
                                          Sample=M.Sample, y=M.y, mean_OOF_probability=P)))
    for a, b in COMPARISONS:
        d, lo, hi, p = pair_bootstrap(M, oof[a], oof[b])
        cmp_rows.append(dict(cohort=cname, covariates=covname, adjustment=adj, comparison=f'{a} vs {b}',
                             AUC_difference=d, CI_lo=lo, CI_hi=hi, P=p))
        print(f'  {a} vs {b}: {d:+.3f} ({lo:.3f} to {hi:.3f}), P = {p:.3f}')

with pd.ExcelWriter(OUT / 'panel_cv.xlsx') as w:
    pd.DataFrame(perf).to_excel(w, sheet_name='performance', index=False)
    pd.DataFrame(cmp_rows).to_excel(w, sheet_name='comparisons', index=False)
    pd.concat(oof_rows).to_excel(w, sheet_name='mean_OOF_probabilities', index=False)
print(f"\nsaved {OUT / 'panel_cv.xlsx'}")
