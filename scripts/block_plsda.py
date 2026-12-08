"""Exploratory multi-block analysis (replaces the former 'DIABLO' description; Supplemental Table S10,
Supplemental Figure S2).

A one-component PLS-DA is fitted separately to the standardised protein block (20 stably selected
proteins, Olink NPX) and to the steroid block (six markers). This in-house analysis is NOT DIABLO:
components are not estimated jointly and no variable selection is applied. The block components are
reported without averaging (the earlier design-weighted average induced correlation and depended on
the arbitrary sign of the PLS scores).

Correlations are computed in the pooled data and after centring each variable within diagnostic group:
  * first block components (Pearson; the sign of a PLS component is arbitrary)
  * all 20 x 6 = 120 protein-steroid pairs (Spearman), Benjamini-Hochberg across the 120 pairs
  * agreement of the pooled coefficients with the product of the standardised group differences,
    which shows how much of the pooled correlation is explained by both layers differing between groups.

Inputs (DATA_DIR): 20proteins.csv and 6steroids.csv (Sample, ACC label, features; rows in the same order).
Usage:  python block_plsda.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/block_plsda.xlsx
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cross_decomposition import PLSRegression
from statsmodels.stats.multitest import multipletests
from tae_common import data_dir, out_dir

DATA, OUT = data_dir(), out_dir()
prot = pd.read_csv(DATA / '20proteins.csv')
ster = pd.read_csv(DATA / '6steroids.csv')
assert (prot.Sample.values == ster.Sample.values).all() and (prot.ACC.values == ster.ACC.values).all()
y = (prot.ACC == 'ACC').astype(int).values
P = prot.drop(columns=['Sample', 'ACC'])
S = ster.drop(columns=['Sample', 'ACC'])
print(f'n = {len(y)} (ACC {y.sum()}), proteins {P.shape[1]}, steroids {S.shape[1]}')


def zscore(X):
    return (X - X.mean()) / X.std(ddof=0)


def first_component(X):
    pls = PLSRegression(n_components=1, scale=False).fit(zscore(X).values, y)
    t = pls.x_scores_[:, 0]
    return t if np.corrcoef(t, y)[0, 1] >= 0 else -t      # orient: higher score = ACC


def within(v):
    v = pd.Series(np.asarray(v, dtype=float))
    return (v - v.groupby(y).transform('mean')).values


tp, ts = first_component(P), first_component(S)
comp = pd.DataFrame([dict(level='pooled', r=pearsonr(tp, ts)[0]),
                     dict(level='within diagnostic group', r=pearsonr(within(tp), within(ts))[0])])
print('\nblock components\n', comp.round(3).to_string(index=False))

rows = []
for a in P:
    for b in S:
        rho, p = spearmanr(P[a], S[b])
        rho_w, p_w = spearmanr(within(P[a]), within(S[b]))
        d_a = (P[a][y == 1].mean() - P[a][y == 0].mean()) / P[a].std()
        d_b = (S[b][y == 1].mean() - S[b][y == 0].mean()) / S[b].std()
        rows.append(dict(protein=a, steroid=b, rho_pooled=rho, P_pooled=p, rho_within=rho_w, P_within=p_w,
                         product_of_group_differences=d_a * d_b))
pairs = pd.DataFrame(rows)
pairs['FDR_pooled'] = multipletests(pairs.P_pooled, method='fdr_bh')[1]
pairs['FDR_within'] = multipletests(pairs.P_within, method='fdr_bh')[1]
summary = pd.DataFrame([
    dict(measure='pairs with |rho| >= 0.30, pooled', value=int((pairs.rho_pooled.abs() >= 0.3).sum())),
    dict(measure='pairs with |rho| >= 0.30, within group', value=int((pairs.rho_within.abs() >= 0.3).sum())),
    dict(measure='pairs with FDR < 0.05, within group', value=int((pairs.FDR_within < 0.05).sum())),
    dict(measure='r(pooled rho, product of group differences)',
         value=pearsonr(pairs.rho_pooled, pairs.product_of_group_differences)[0])])
print('\n', summary.round(3).to_string(index=False))
print('\nwithin-group FDR < 0.05\n',
      pairs[pairs.FDR_within < 0.05][['protein', 'steroid', 'rho_pooled', 'rho_within', 'FDR_within']].round(3).to_string(index=False))

with pd.ExcelWriter(OUT / 'block_plsda.xlsx') as w:
    comp.to_excel(w, sheet_name='block_components', index=False)
    summary.to_excel(w, sheet_name='summary', index=False)
    pairs.to_excel(w, sheet_name='protein_steroid_pairs', index=False)
print(f"\nsaved {OUT / 'block_plsda.xlsx'}")
