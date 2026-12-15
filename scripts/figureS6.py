"""Supplemental Figure S6: markers by ENSAT stage (I-II vs III-IV) within ACC, Mann-Whitney U.
ELISA log2(ng/mL + 1); steroids as log2 values adjusted for age, sex and centre (whole cohort).
Usage: python figureS6.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
import numpy as np, pandas as pd, pathlib, statsmodels.api as sm, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec, matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
from scipy import stats
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

T = data_dir()
OUT = out_dir()
TIF = dict(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
BASE = {'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False}

key = pd.read_csv(T / 'NF_subset_inputs/subset_key.csv')
# ============================== Figure 4 and Supplemental Figure S6 ==============================
st = pd.read_csv(T / 'ACC_plasma_log2.csv').merge(key[['rn', 'center', 'hormone']], on='rn')
cl = pd.read_csv(T / 'ACC_S_F_clean.csv', encoding='utf-8-sig'); st = st.merge(cl[['rn', 'stage']], on='rn', how='left')
st['snuh'] = (st.center == 'SNUH').astype(float)
P6 = ['11-deoxyF', 'P5-S', '20a-DHF/20a-DHE', 'DHEA-S/ P5-S', 'F/11-deoxyF', 'F/E']
for c_ in P6:   # age + sex + centre residuals of the log2 values, shown on the log2 scale
    st[c_] = sm.OLS(st[c_], sm.add_constant(st[['age', 'sex', 'snuh']])).fit().resid
# sanity check: the same transformation with age + sex reproduces ACC_plasma_log10_residual_adjusted.csv
raw = pd.read_csv(T / 'ACC_plasma_log2.csv'); old10 = pd.read_csv(T / 'ACC_plasma_log10_residual_adjusted.csv').set_index('rn')
chk = {c_: np.allclose(sm.OLS(raw[c_], sm.add_constant(raw[['age', 'sex']])).fit().resid.values / np.log2(10), old10.loc[raw.rn, c_].values) for c_ in P6}
print('age+sex log10 residual check:', chk)
el = pd.read_csv(T / 'NF_subset_inputs/ELISA_deid.csv'); el['rn'] = el.RN
for c_ in ['FAP', 'SNCA', 'S100A12']: el[c_ + '_log'] = np.log2(pd.to_numeric(el[c_ + '_avg'], errors='coerce') + 1)
st = st.merge(el[['rn', 'FAP_log', 'SNCA_log', 'S100A12_log']], on='rn', how='left')
st['g3'] = np.where(st.ACC == 0, 'NFA', np.where(st.hormone.isin(['cortisol', 'aldosterone']), 'ACC_Func', 'ACC_NF'))
VARS = ['FAP_log', 'SNCA_log', 'S100A12_log'] + P6
TITLES = ['FAP', 'SNCA', 'S100A12', '11-deoxyF', 'P5-S', '20α-DHF/20α-DHE', 'DHEA-S/P5-S', 'F/11-deoxyF', 'F/E']
YL_E = ['log$_2$(FAP + 1), ng/mL', 'log$_2$(SNCA + 1), ng/mL', 'log$_2$(S100A12 + 1), ng/mL']
YL_S = 'Adjusted log$_2$ value'
sl = lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
# greyscale-separable: light / medium / dark, with circle / square / triangle points
G3 = ['NFA', 'ACC_NF', 'ACC_Func']
G3C = ['#8DB8E8', '#9B59B6', '#7A2A12']; G3E = ['#1A5FA8', '#5B2C6F', '#3D1208']; G3M = ['o', 's', '^']
G3L = ['NFA\n(n = 53)', 'ACC-NF\n(n = 29)', 'ACC-Func\n(n = 24)']
res3 = {}
for v in VARS:
    gd = [st.loc[st.g3 == g_, v].dropna().values for g_ in G3]
    pw = {(0, 1): min(3 * stats.mannwhitneyu(gd[0], gd[1]).pvalue, 1), (0, 2): min(3 * stats.mannwhitneyu(gd[0], gd[2]).pvalue, 1),
          (1, 2): min(3 * stats.mannwhitneyu(gd[1], gd[2]).pvalue, 1)}
    res3[v] = dict(kw=stats.kruskal(*gd).pvalue, pw=pw, n=[len(x_) for x_ in gd])


def boxpanel(ax, data, cols, edges, marks, labels, seed):
    bp = ax.boxplot(data, positions=range(len(data)), widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color='black', linewidth=1.6), whiskerprops=dict(linewidth=0.8, color='#444444'),
                    capprops=dict(linewidth=0.8, color='#444444'), boxprops=dict(linewidth=0.8))
    for patch, fc, ec in zip(bp['boxes'], cols, edges):
        patch.set_facecolor(fc); patch.set_alpha(0.75); patch.set_edgecolor(ec)
    rng = np.random.default_rng(seed)
    for xi, (vals, fc, ec, mk) in enumerate(zip(data, cols, edges, marks)):
        ax.scatter(xi + rng.normal(0, 0.07, len(vals)), vals, s=11, marker=mk, facecolor=fc, edgecolor=ec, linewidth=0.4, alpha=0.9, zorder=3)
    ax.set_xticks(range(len(data))); ax.set_xticklabels(labels, fontsize=7.5); ax.set_xlim(-0.6, len(data) - 0.4)


plt.rcParams.update(BASE | {'font.size': 8, 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8})
acc = st[st.ACC == 1].copy(); acc['st2'] = np.where(acc.stage.isin([1, 2]), 0, np.where(acc.stage.isin([3, 4]), 1, -1))
STC = ['#E8A3A3', '#7A1F24']; STE = ['#B03A3A', '#3D0E10']; STM = ['o', '^']
nE, nA = int((acc.st2 == 0).sum()), int((acc.st2 == 1).sum())
STL = [f'ENSAT I–II\n(n = {nE})', f'ENSAT III–IV\n(n = {nA})']
resS = {}
fig = plt.figure(figsize=(13, 12)); gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)
for i, (v, ttl) in enumerate(zip(VARS, TITLES)):
    ax = fig.add_subplot(gs[i // 3, i % 3]); data = [acc.loc[acc.st2 == s_, v].dropna().values for s_ in (0, 1)]
    p = stats.mannwhitneyu(data[0], data[1]).pvalue; resS[v] = dict(p=p, n=[len(x_) for x_ in data], med=[np.median(x_) for x_ in data])
    boxpanel(ax, data, STC, STE, STM, STL, 100 + i); ax.set_xlim(-0.5, 1.5)
    allv = np.concatenate(data); rng_ = allv.max() - allv.min(); hy = allv.max() + rng_ * 0.06
    ax.set_ylim(allv.min() - rng_ * 0.06, allv.max() + rng_ * 0.25)
    if p < 0.05:
        ax.plot([0, 0, 1, 1], [hy - rng_ * 0.02, hy, hy, hy - rng_ * 0.02], color='black', lw=0.8)
    ax.text(0.5, hy + rng_ * 0.03, f'P = {p:.3f}' if p >= 0.001 else 'P < 0.001', ha='center', va='bottom', fontsize=8.5,
            fontweight='bold' if p < 0.05 else 'normal')
    ax.set_ylabel(YL_E[i] if i < 3 else YL_S, fontsize=8)
    ax.text(-0.15, 1.06, 'abcdefghi'[i], transform=ax.transAxes, fontsize=12, fontweight='bold')
    ax.text(0.5, 1.07, ttl, transform=ax.transAxes, fontsize=10.5, fontweight='bold', ha='center')
fig.savefig(OUT / 'FigureS6.tiff', bbox_inches='tight', **TIF); fig.savefig(OUT / 'FigureS6_preview.png', dpi=80, bbox_inches='tight')
plt.close(fig)
import json
print(json.dumps({v: dict(p=round(float(r['p']),4), n=r['n']) for v, r in resS.items()}, indent=1))
