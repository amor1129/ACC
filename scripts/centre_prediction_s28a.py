"""Supplemental Table S28(a): residual recruiting-centre signal with diagnosis held constant.

Within NFA and within ACC separately, recruiting centre (SNUH vs AMC) is predicted from the three ELISA
proteins (log2(ng/mL + 1), not centre-adjusted), the six steroid markers (log2, residualised for age, sex and
recruiting centre in the whole cohort) and all nine markers. L2 logistic regression (C = 1) on inputs
standardised within training folds; stratified 5-fold cross-validation repeated 20 times (seeds 42-61);
AUC of the pooled out-of-fold predictions per repetition, mean and SD across repetitions.
104 participants with complete ELISA data.
Reported: ELISA 0.811 (0.018) / 0.909 (0.013); steroids 0.732 (0.023) / 0.566 (0.036);
all nine 0.820 (0.020) / 0.900 (0.014) (within NFA / within ACC).
Usage: python centre_prediction_s28a.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/S28a_centre_prediction.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import tae_common as tc

D = tc.load_core(tc.data_dir()); OUT = tc.out_dir()
covs = tc.COVARIATES['agesexcentre']
D[tc.PANEL_STER] = tc.residualise(D[tc.PANEL_STER].values.astype(float), D[covs].values.astype(float), np.arange(len(D)))
rows = []
for fs_name, cols in [('3 ELISA proteins', tc.ELISA3), ('6 steroids', tc.PANEL_STER), ('All 9 markers', tc.ELISA3 + tc.PANEL_STER)]:
    r_ = {'feature_set': fs_name}
    for grp, lab in [(0, 'NFA'), (1, 'ACC')]:
        M = D[D.y == grp].reset_index(drop=True); yc = M.snuh.values.astype(int); X = M[cols].values
        aucs = []
        for r in range(20):
            oof = np.zeros(len(yc))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + r).split(X, yc):
                oof[te] = tc.fit_predict(X[tr], yc[tr], X[te])
            aucs.append(roc_auc_score(yc, oof))
        r_[f'AUC_within_{lab}'] = np.mean(aucs); r_[f'SD_within_{lab}'] = np.std(aucs)
    rows.append(r_); print(r_)
pd.DataFrame(rows).to_csv(OUT / 'S28a_centre_prediction.csv', index=False)
