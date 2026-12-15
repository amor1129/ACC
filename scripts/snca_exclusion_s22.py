"""SNCA-excluded models (Supplemental Table S22): AUC differences with and without SNCA.

Input : OUT_DIR/panel_cv.xlsx from panel_cv.py (sheet mean_OOF_probabilities; steroid inputs adjusted for
        age, sex and centre within training folds).
Method: for each cohort, the AUC of each participant's out-of-fold probability averaged across the 20
        repetitions is compared between the model without SNCA and the model with SNCA; 95% CI and
        two-sided P from 10 000 patient-level bootstrap resamples (seed 2024).
Reported (2026-12-11): full cohort, combined -0.036 (-0.082 to -0.001), P = 0.04;
        restricted cohort, combined -0.052 (-0.134 to 0.005), P = 0.08.
Usage:  python snca_exclusion_s22.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/snca_exclusion_s22.xlsx
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from tae_common import out_dir

OUT = out_dir()
m = pd.read_excel(OUT / 'panel_cv.xlsx', sheet_name='mean_OOF_probabilities')
m = m[(m.covariates == 'agesexcentre') & (m.adjustment == 'infold')]
PAIRS = [('Combined without SNCA', 'Combined ELISA3 + steroid6'), ('ELISA 2 (FAP + S100A12)', 'ELISA 3 proteins')]
rows = []
for coh in ['full', 'restricted']:
    d = m[m.cohort == coh].pivot_table(index=['Sample', 'y'], columns='model',
                                       values='mean_OOF_probability').reset_index()
    y = d.y.values
    rng = np.random.default_rng(2024)
    for a, b in PAIRS:
        obs = roc_auc_score(y, d[a]) - roc_auc_score(y, d[b])
        diffs = []
        for _ in range(10000):
            i = rng.integers(0, len(y), len(y))
            if len(set(y[i])) < 2:
                continue
            diffs.append(roc_auc_score(y[i], d[a].values[i]) - roc_auc_score(y[i], d[b].values[i]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
        rows.append(dict(cohort=coh, comparison=f'{a} minus {b}', n=len(y), AUC_difference=obs,
                         CI_lo=lo, CI_hi=hi, P=p))
        print(f'{coh:10s} {a} minus {b}: {obs:+.3f} ({lo:.3f} to {hi:.3f}), P = {p:.3f}')
pd.DataFrame(rows).to_excel(OUT / 'snca_exclusion_s22.xlsx', index=False)
print(f"saved {OUT / 'snca_exclusion_s22.xlsx'}")
