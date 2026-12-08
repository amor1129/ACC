"""Differential protein abundance according to the hormonal status of ACC.

Three limma contrasts (adjusted for age, sex and recruiting centre):
  1. hormonally active ACC vs ACC without overt hormone excess
  2. hormonally active ACC vs their matched NFA controls
  3. ACC without overt hormone excess vs their matched NFA controls

Manuscript item: hormonal-status comparison of the proteome (Reviewer comment on functional ACC).
Usage:  python functional_vs_nonfunctional_limma.py [DATA_DIR] [OUT_DIR]
DATA_DIR (default: the parent folder of this script, i.e. the TAE folder) must contain
  HB00014631.csv                    Olink NPX with Sample, Group, Pair.ID, Center, Sex, Age
  NF_subset_inputs/subset_key.csv   rn, ACC, center, match, hormone, stage
Output (OUT_DIR): functional_vs_nonfunctional_limma.csv
Packages: numpy, pandas, scipy, statsmodels

limma is re-implemented here in Python (per-protein linear model, empirical Bayes
moderation of the variances, Benjamini-Hochberg FDR). It is not the R package.
"""
import os
import sys
import pathlib

import numpy as np
import pandas as pd
from scipy import stats, special
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
DATA, HERE = data_dir(), out_dir()
PANEL = ['FAP', 'SNCA', 'S100A12', 'PSG1']

# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
npx = pd.read_csv(DATA / 'HB00014631.csv')
key = pd.read_csv(DATA / 'NF_subset_inputs' / 'subset_key.csv')
meta = npx[['Sample', 'Group', 'Pair.ID', 'Center', 'Sex', 'Age']].merge(
    key[['rn', 'hormone']], left_on='Sample', right_on='rn', how='left')
assert meta['rn'].notna().all(), 'some samples have no clinical key'

start = npx.columns.get_loc('ESYT2')
proteins = [c for c in npx.columns[start:] if not c.startswith('Unnamed') and c != 'hormone']

# MAD filter on the full cohort: drop the 10% of proteins with the lowest variability
mad = npx[proteins].apply(lambda c: np.median(np.abs(c - c.median())))
kept = mad[mad > mad.quantile(0.10)].index.tolist()
print(f'proteins: {len(proteins)} measured, {len(kept)} after the MAD filter')


# ----------------------------------------------------------------------------
# 2. limma (linear model + empirical Bayes moderated t)
# ----------------------------------------------------------------------------
def trigamma_inverse(x):
    y = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y += dif
        if abs(-dif / y) < 1e-8:
            break
    return y


def limma(Y, X, coef=1):
    """Y: samples x proteins (NaN allowed); X: design matrix; coef: column tested."""
    G = Y.shape[1]
    beta, s2, df, su = (np.full(G, np.nan) for _ in range(4))
    nan = np.isnan(Y)
    full = ~nan.any(axis=0)
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y[:, full]
    R = Y[:, full] - X @ B
    d = X.shape[0] - X.shape[1]
    beta[full], s2[full], df[full], su[full] = B[coef], (R ** 2).sum(0) / d, d, np.sqrt(XtXi[coef, coef])
    for j in np.where(~full)[0]:                      # proteins with missing values
        ok = ~nan[:, j]
        Xj = X[ok]
        if np.linalg.matrix_rank(Xj) < Xj.shape[1] or ok.sum() - Xj.shape[1] < 1:
            continue
        inv = np.linalg.inv(Xj.T @ Xj)
        b = inv @ Xj.T @ Y[ok, j]
        r = Y[ok, j] - Xj @ b
        dj = ok.sum() - Xj.shape[1]
        beta[j], s2[j], df[j], su[j] = b[coef], (r ** 2).sum() / dj, dj, np.sqrt(inv[coef, coef])
    # empirical Bayes: prior degrees of freedom d0 and prior variance s0^2
    v = ~np.isnan(s2) & (s2 > 0)
    e = np.log(s2[v]) - special.digamma(df[v] / 2) + np.log(df[v] / 2)
    em = e.mean()
    evar = ((e - em) ** 2).sum() / (v.sum() - 1) - special.polygamma(1, df[v] / 2).mean()
    if evar > 0:
        d0 = 2 * trigamma_inverse(evar)
        s02 = np.exp(em + special.digamma(d0 / 2) - np.log(d0 / 2))
        s2_post = (d0 * s02 + df * s2) / (d0 + df)
    else:
        d0 = np.inf
        s2_post = np.full(G, np.exp(em))
    t = beta / (su * np.sqrt(s2_post))
    p = 2 * stats.t.sf(np.abs(t), d0 + df)
    fdr = np.full(G, np.nan)
    ok = ~np.isnan(p)
    fdr[ok] = multipletests(p[ok], method='fdr_bh')[1]
    return pd.DataFrame({'logFC': beta, 't': t, 'P.Value': p, 'adj.P.Val': fdr})


def contrast(m, group):
    """group: 0/1 vector (1 = group named first); covariates age, sex, centre."""
    X = np.column_stack([np.ones(len(m)), np.asarray(group, float), m.Age.values.astype(float),
                         (m.Sex == 2).astype(float).values, (m.Center == 'SNUH').astype(float).values])
    res = limma(npx.loc[m.index, kept].values.astype(float), X)
    res.index = kept
    return res


# ----------------------------------------------------------------------------
# 3. Contrasts
# ----------------------------------------------------------------------------
acc = meta[meta.Group == 'ACC']
active = acc.hormone.isin(['cortisol', 'aldosterone'])
pairs_active = acc.loc[active, 'Pair.ID'].tolist()
pairs_nonovert = acc.loc[~active, 'Pair.ID'].tolist()
print(f'ACC: hormonally active {int(active.sum())}, without overt hormone excess {int((~active).sum())}')

m_active = meta[meta['Pair.ID'].isin(pairs_active)]
m_nonovert = meta[meta['Pair.ID'].isin(pairs_nonovert)]
C = {
    'F_vs_NF_ACC': contrast(acc, active.values),
    'F_ACC_vs_matchedNFA': contrast(m_active, (m_active.Group == 'ACC').values),
    'NF_ACC_vs_matchedNFA': contrast(m_nonovert, (m_nonovert.Group == 'ACC').values),
}
n = {'F_vs_NF_ACC': len(acc), 'F_ACC_vs_matchedNFA': len(m_active), 'NF_ACC_vs_matchedNFA': len(m_nonovert)}
for k, r in C.items():
    dap = r[(r['adj.P.Val'] < 0.05) & (r.logFC.abs() > np.log2(1.5))]
    print(f"{k}: n = {n[k]}, DAP = {len(dap)} (up {int((dap.logFC > 0).sum())}, down {int((dap.logFC < 0).sum())}), "
          f"FDR < 0.05 = {int((r['adj.P.Val'] < 0.05).sum())}, minimum FDR = {r['adj.P.Val'].min():.3f}")
print(pd.concat({k: r.loc[PANEL, ['logFC', 'P.Value', 'adj.P.Val']] for k, r in C.items()}, axis=1).round(4).to_string())

# ----------------------------------------------------------------------------
# 4. Output table
# ----------------------------------------------------------------------------
group3 = pd.Series(np.where(meta.Group == 'NFA', 'NFA', np.where(meta.hormone == 'NFAI', 'ACC-NF', 'ACC-F')), index=meta.index)
out = pd.concat({k: r[['logFC', 'P.Value', 'adj.P.Val']] for k, r in C.items()}, axis=1)
out.columns = [f'{a}__{b}' for a, b in out.columns]
out.index.name = 'Protein'
for g in ['NFA', 'ACC-NF', 'ACC-F']:
    out['meanNPX_' + g] = npx.loc[meta.index[group3 == g], kept].mean().values
out = out.sort_values('F_vs_NF_ACC__P.Value')
out.to_csv(HERE / 'functional_vs_nonfunctional_limma.csv')
print(f"saved {HERE / 'functional_vs_nonfunctional_limma.csv'} ({len(out)} proteins)")
