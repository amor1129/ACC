"""Combined analysis of the four panel genes and survival in TCGA adrenocortical carcinoma (Reviewer 2, comment 6).

Uses public data only (TCGA-ACC, UCSC Xena TOIL). Manuscript item: TCGA survival analysis (Reviewer 2, comment 6).
Usage:  python tcga_combination_survival.py [DATA_DIR] [OUT_DIR]   (DATA_DIR/TCGA_GTEx_panel_genes.xlsx)
Input:  sheet 'TCGA_ACC_samples' of TCGA_GTEx_panel_genes.xlsx (one row per tumour; log2 TPM of FAP, SNCA,
        S100A12 and PSG1 from the UCSC Xena TOIL recompute; OS, OS.time, PFI, PFI.time in days; adv = stage III-IV).
Output: TCGA_combination_survival.xlsx

Two prespecified combinations are examined for overall survival (OS) and progression-free interval (PFI):
  1. Plasma-direction score: mean of the standardised expression of the four genes, signed by the direction
     of the plasma change in ACC (+S100A12, +PSG1, -FAP, -SNCA). A higher score means a more "ACC-like" profile
     in the plasma sense. Cox regression per SD and Kaplan-Meier comparison at the median.
  2. Multivariable Cox model containing the four genes together (per SD each), compared with a null model by a
     likelihood-ratio test, with Harrell's C-index and its optimism-corrected value (200 bootstrap resamples).
Both are repeated with adjustment for stage (III-IV versus I-II).
"""
import sys
import numpy as np, pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
SRC = next((p for p in [data_dir() / 'TCGA_GTEx_panel_genes.xlsx', data_dir() / 'NF_subset_results' / 'TCGA_GTEx_panel_genes.xlsx'] if p.exists()), data_dir() / 'TCGA_GTEx_panel_genes.xlsx')
OUT = out_dir()
G = ['FAP', 'SNCA', 'S100A12', 'PSG1']
SIGN = {'FAP': -1, 'SNCA': -1, 'S100A12': 1, 'PSG1': 1}
d = pd.read_excel(SRC, sheet_name='TCGA_ACC_samples', index_col=0)
Z = (d[G] - d[G].mean()) / d[G].std()
d['score'] = sum(SIGN[g] * Z[g] for g in G) / 4
d['score_z'] = (d['score'] - d['score'].mean()) / d['score'].std()
for g in G:
    d['z_' + g] = Z[g]
print('n =', len(d), '| genes pairwise Spearman rho:'); print(d[G].corr(method='spearman').round(2).to_string())


def cox(df, cols, t, e):
    x = df[cols + [t, e]].dropna()
    c = CoxPHFitter().fit(x, duration_col=t, event_col=e)
    return c, x


rows, multi, cidx = [], [], []
for ep, t, e in [('Overall survival', 'OS.time', 'OS'), ('Progression-free interval', 'PFI.time', 'PFI')]:
    # 1. plasma-direction score
    c, x = cox(d, ['score_z'], t, e); s = c.summary.loc['score_z']
    ca, xa = cox(d, ['score_z', 'adv'], t, e); sa = ca.summary.loc['score_z']
    hi = d['score'] > d['score'].median(); ok = d[[t, e]].notna().all(axis=1)
    lr = logrank_test(d.loc[ok & hi, t], d.loc[ok & ~hi, t], d.loc[ok & hi, e], d.loc[ok & ~hi, e])
    rows.append(dict(endpoint=ep, n=len(x), events=int(x[e].sum()),
                     HR_perSD=s['exp(coef)'], lo=s['exp(coef) lower 95%'], hi=s['exp(coef) upper 95%'], P=s['p'],
                     n_adj=len(xa), events_adj=int(xa[e].sum()), HR_adj_stage=sa['exp(coef)'], lo_adj=sa['exp(coef) lower 95%'],
                     hi_adj=sa['exp(coef) upper 95%'], P_adj=sa['p'], logrank_P_median_split=lr.p_value,
                     events_high=int(d.loc[ok & hi, e].sum()), n_high=int((ok & hi).sum()),
                     events_low=int(d.loc[ok & ~hi, e].sum()), n_low=int((ok & ~hi).sum())))
    # 2. four genes together
    zc = ['z_' + g for g in G]
    for label, extra in [('unadjusted', []), ('stage-adjusted', ['adv'])]:
        c4, x4 = cox(d, zc + extra, t, e)
        if extra:
            c0, _ = cox(x4, extra, t, e); ll0 = c0.log_likelihood_
        else:
            ll0 = c4._ll_null_ if hasattr(c4, '_ll_null_') else c4.log_likelihood_ratio_test().null_ll_ if False else None
        if ll0 is None:
            lrt = c4.log_likelihood_ratio_test(); stat, p = lrt.test_statistic, lrt.p_value
        else:
            stat = 2 * (c4.log_likelihood_ - ll0); p = stats.chi2.sf(stat, 4)
        for g in G:
            r = c4.summary.loc['z_' + g]
            multi.append(dict(endpoint=ep, model=label, gene=g, n=len(x4), events=int(x4[e].sum()), HR_perSD=r['exp(coef)'],
                              lo=r['exp(coef) lower 95%'], hi=r['exp(coef) upper 95%'], P=r['p'], LR_chi2_4df=stat, LR_P=p))
        if not extra:   # C-index with bootstrap optimism correction; FAP alone for comparison
            app = c4.concordance_index_
            rng = np.random.RandomState(42); opt = []
            for _ in range(200):
                b = x4.iloc[rng.randint(0, len(x4), len(x4))]
                try:
                    cb = CoxPHFitter().fit(b, duration_col=t, event_col=e)
                except Exception:
                    continue
                c_boot = concordance_index(b[t].values, -cb.predict_partial_hazard(b).values, b[e].values)
                c_orig = concordance_index(x4[t].values, -cb.predict_partial_hazard(x4).values, x4[e].values)
                opt.append(c_boot - c_orig)
            cf, xf = cox(d, ['z_FAP'], t, e)
            cidx.append(dict(endpoint=ep, C_four_genes_apparent=app, C_four_genes_optimism_corrected=app - np.mean(opt),
                             C_FAP_alone=cf.concordance_index_, C_plasma_direction_score=c.concordance_index_))

score = pd.DataFrame(rows); multi = pd.DataFrame(multi); cidx = pd.DataFrame(cidx)
pd.set_option('display.width', 250, 'display.max_columns', 30)
print(score.round(3).to_string(index=False)); print(multi.round(3).to_string(index=False)); print(cidx.round(3).to_string(index=False))
with pd.ExcelWriter(OUT / 'TCGA_combination_survival.xlsx') as w:
    score.to_excel(w, sheet_name='plasma_direction_score', index=False)
    multi.to_excel(w, sheet_name='four_gene_Cox', index=False)
    cidx.to_excel(w, sheet_name='C_index', index=False)
