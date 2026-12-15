"""Robustness of the nine-marker model to recruiting centre (Supplemental Table S17 b, c).

(b) Leave-one-centre-out validation: train on one centre, test on the other. A centre coefficient cannot
    be estimated from a single centre, so the steroid inputs are residualised for age and sex with
    coefficients estimated in the training centre only and applied to the held-out centre.
    Reported for comparison: no covariate adjustment.
(c) Within-centre discrimination: pair-grouped 5-fold CV x 20 inside each centre; pooled out-of-fold AUC,
    mean +/- SD over repetitions. Steroids adjusted for age and sex within each training fold (reported; centre is constant
    within a centre, so this equals in-fold age + sex + centre). For comparison: age, sex and centre
    estimated once in the whole cohort (values reported before the 2026-12-11 revision: 0.982 and 0.868).
Participants: the 104 with complete ELISA data. ELISA log2(x + 1); logistic regression C = 1 on
standardised inputs (scaler fitted on the training data).

Usage:  python centre_sensitivity.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/centre_sensitivity.xlsx
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tae_common import (data_dir, out_dir, load_core, PANEL_STER, ELISA3, COVARIATES,
                        build_X, fit_predict, pair_grouped_cv, residualise)

DATA, OUT = data_dir(), out_dir()
MODELS = {'Combined (9 markers)': (ELISA3, PANEL_STER), 'Protein (3 markers)': (ELISA3, []),
          'Steroid (6 markers)': ([], PANEL_STER)}
D = load_core(DATA)
print(pd.crosstab(D.Center, D.Group))

loco = []
for covname in ['agesex', 'none']:
    for name, (pc, sc) in MODELS.items():
        row = dict(model=name, steroid_adjustment=('age + sex, training centre' if covname == 'agesex' else 'none'))
        for train in ['SNUH', 'AMC']:
            tr = np.where(D.Center == train)[0]
            te = np.where(D.Center != train)[0]
            X = build_X(D, tr, pc, sc, COVARIATES[covname], 'infold')
            p = fit_predict(X[tr], D.y.values[tr], X[te])
            row[f'train {train} -> test {"AMC" if train == "SNUH" else "SNUH"}'] = roc_auc_score(D.y.values[te], p)
        loco.append(row)
loco = pd.DataFrame(loco)
print('\n(b) leave-one-centre-out\n', loco.round(3).to_string(index=False))

within = []
# reported: in-fold age + sex; comparison: age, sex and centre once in the whole cohort
Dc = D.copy()
Dc[PANEL_STER] = residualise(D[PANEL_STER].values, D[COVARIATES['agesexcentre']].values, np.arange(len(D)))
for scheme, DD, covs in [('age + sex, in-fold (reported)', D, COVARIATES['agesex']),
                         ('age + sex + centre, whole cohort', Dc, [])]:
    for centre in ['AMC', 'SNUH']:
        M = DD[DD.Center == centre].reset_index(drop=True)
        m, s, _ = pair_grouped_cv(M, ELISA3, PANEL_STER, covs, 'infold')
        within.append(dict(steroid_adjustment=scheme, centre=centre, n=len(M), n_ACC=int(M.y.sum()), CV_AUC=m, CV_SD=s))
within = pd.DataFrame(within)
print('\n(c) within-centre CV, combined model\n', within.round(3).to_string(index=False))

with pd.ExcelWriter(OUT / 'centre_sensitivity.xlsx') as w:
    loco.to_excel(w, sheet_name='leave_one_centre_out', index=False)
    within.to_excel(w, sheet_name='within_centre_CV', index=False)
print(f"\nsaved {OUT / 'centre_sensitivity.xlsx'}")
