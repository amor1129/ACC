"""Marker-level tests for Figure 4, Supplemental Figure S6 and Supplemental Table S25.
Steroid residuals (log2) for age + sex and for age + sex + centre (whole cohort); ELISA log2(ng/mL + 1).
Figure 4: Kruskal-Wallis + pairwise Mann-Whitney (Bonferroni x3). S6: Mann-Whitney within ACC by ENSAT stage.
S25: Spearman and partial Spearman (conditioning on diagnosis) between tumour size and each marker.
Reported: age + sex + centre. Rank-based tests, so the log2/log10 scale of the residuals does not matter.
Usage: python marker_level_tests.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
import numpy as np, pandas as pd, statsmodels.api as sm, pathlib, sys
from scipy import stats
from statsmodels.stats.multitest import multipletests
T = data_dir()
OUT = out_dir()
st = pd.read_csv(T / 'ACC_plasma_log2.csv')
key = pd.read_csv(T / 'NF_subset_inputs/subset_key.csv')
cl = pd.read_csv(T / 'ACC_S_F_clean.csv', encoding='utf-8-sig')
el = pd.read_csv(T / 'NF_subset_inputs/ELISA_deid.csv')
npx = pd.read_csv(T / 'HB00014631.csv', usecols=['Sample', 'Pair.ID'], encoding='utf-8-sig')
FEAT = st.columns[8:].tolist()
P6 = ['11-deoxyF', 'P5-S', '20a-DHF/20a-DHE', 'DHEA-S/ P5-S', 'F/11-deoxyF', 'F/E']
st = st.merge(key[['rn', 'center', 'hormone']], on='rn').merge(npx, left_on='rn', right_on='Sample')
st['snuh'] = (st.center == 'SNUH').astype(float)
st = st.merge(cl[['rn', 'stage', 'size']], on='rn', how='left')
el['rn'] = el.RN
for c in ['FAP', 'SNCA', 'S100A12']:
    el[c + '_log'] = np.log2(pd.to_numeric(el[c + '_avg'], errors='coerce') + 1)
st = st.merge(el[['rn', 'FAP_log', 'SNCA_log', 'S100A12_log']], on='rn', how='left')
ELISA = ['FAP_log', 'SNCA_log', 'S100A12_log']
assert len(st) == 106


def resid(df, feats, covs):
    out = df.copy()
    for c in feats:
        d = df[[c] + covs].dropna()
        out.loc[d.index, c] = sm.OLS(d[c], sm.add_constant(d[covs].astype(float))).fit().resid
    return out


COV = {'agesex': ['age', 'sex'], 'agesexcentre': ['age', 'sex', 'snuh']}
R = {k: resid(st, FEAT, v) for k, v in COV.items()}
# check against the existing age+sex file
old = pd.read_csv(T / 'ACC_plasma_log2_residual_adjusted.csv').set_index('rn')
chk = R['agesex'].set_index('rn')
print('agesex residuals reproduce ACC_plasma_log2_residual_adjusted.csv (6 markers):',
      all(np.allclose(chk.loc[old.index, c], old[c]) for c in P6))
rows = []
# ---------- three-group (Figure 4) ----------
for k, d in R.items():
    d = d.copy()
    d['g3'] = np.where(d.ACC == 0, 'NFA', np.where(d.hormone.isin(['cortisol', 'aldosterone']), 'ACC_Func', 'ACC_NF'))
    for v in ELISA + P6:
        g = {x: d.loc[d.g3 == x, v].dropna().values for x in ['NFA', 'ACC_NF', 'ACC_Func']}
        kw = stats.kruskal(*g.values()).pvalue
        pw = {f'{a}-{b}': min(3 * stats.mannwhitneyu(g[a], g[b]).pvalue, 1) for a, b in
              [('NFA', 'ACC_NF'), ('NFA', 'ACC_Func'), ('ACC_NF', 'ACC_Func')]}
        rows.append(dict(analysis='three_group', adjustment=k, marker=v, n=f"{len(g['NFA'])}/{len(g['ACC_NF'])}/{len(g['ACC_Func'])}", KW_p=kw, **pw))
tg = pd.DataFrame(rows)
# ---------- paired primary comparison ----------
nf_pairs = st.loc[(st.ACC == 1) & (st.hormone == 'NFAI'), 'Pair.ID']
sub = st[st['Pair.ID'].isin(nf_pairs)].reset_index(drop=True)
pc = []
for k, covs in COV.items():
    s = resid(sub, FEAT, covs)
    a = s[s.ACC == 1].sort_values('Pair.ID'); n = s[s.ACC == 0].sort_values('Pair.ID')
    assert (a['Pair.ID'].values == n['Pair.ID'].values).all()
    p = pd.Series({f: stats.wilcoxon(a[f].values, n[f].values).pvalue for f in FEAT})
    q = pd.Series(multipletests(p, method='fdr_bh')[1], index=FEAT)
    for f in P6:
        pc.append(dict(adjustment=k, marker=f, n_pairs=len(a), diff=(a[f].values - n[f].values).mean(), p_paired=p[f], FDR_47=q[f]))
pc = pd.DataFrame(pc)
# ---------- stage ----------
sg = []
for k, d in R.items():
    acc = d[d.ACC == 1].copy(); acc['st2'] = np.where(acc.stage.isin([1, 2]), 'I-II', np.where(acc.stage.isin([3, 4]), 'III-IV', None))
    for v in ELISA + P6:
        e = acc.loc[acc.st2 == 'I-II', v].dropna(); l = acc.loc[acc.st2 == 'III-IV', v].dropna()
        sg.append(dict(adjustment=k, marker=v, n_early=len(e), n_adv=len(l), median_early=e.median(), median_adv=l.median(),
                       p_MW=stats.mannwhitneyu(e, l).pvalue))
sg = pd.DataFrame(sg)
# ---------- size ----------
def partial_sp(d, x, y, c):
    m = d[[x, y, c]].dropna(); rx, ry = m[x].rank().values, m[y].rank().values
    G = np.column_stack([np.ones(len(m)), pd.get_dummies(m[c], drop_first=True).astype(float).values])
    ex = rx - G @ np.linalg.lstsq(G, rx, rcond=None)[0]; ey = ry - G @ np.linalg.lstsq(G, ry, rcond=None)[0]
    return stats.pearsonr(ex, ey)
def sp(a, b):
    m = a.notna() & b.notna(); return stats.spearmanr(a[m], b[m])
sz = []
for k, d in R.items():
    acc, nfa = d[d.ACC == 1], d[d.ACC == 0]
    for v in ELISA + P6:
        rA, pA = sp(d['size'], d[v]); rC, pC = sp(acc['size'], acc[v]); rN, pN = sp(nfa['size'], nfa[v]); rP, pP = partial_sp(d, 'size', v, 'ACC')
        sz.append(dict(adjustment=k, marker=v, rho_all=rA, p_all=pA, rho_ACC=rC, p_ACC=pC, rho_NFA=rN, p_NFA=pN, rho_partial=rP, p_partial=pP))
sz = pd.DataFrame(sz)
pd.set_option('display.width', 250)
print('\n=== three-group (Bonferroni-corrected pairwise P) ==='); print(tg.round(4).to_string(index=False))
print('\n=== paired primary comparison, 29 pairs ==='); print(pc.round(4).to_string(index=False))
print('\n=== stage ==='); print(sg.round(4).to_string(index=False))
print('\n=== size ==='); print(sz.round(3).to_string(index=False))
with pd.ExcelWriter(OUT / 'marker_checks.xlsx') as w:
    tg.to_excel(w, sheet_name='three_group_Fig4', index=False); pc.to_excel(w, sheet_name='paired_primary', index=False)
    sg.to_excel(w, sheet_name='stage_FigS6', index=False); sz.to_excel(w, sheet_name='size_S25', index=False)
# data for figures

