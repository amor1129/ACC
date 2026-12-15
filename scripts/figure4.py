"""Figure 4: three ELISA proteins (log2(ng/mL + 1)) and six steroid markers (shown as log2(concentration + 1))
in NFA, ACC without overt hormone excess and hormonally active ACC. Kruskal-Wallis and pairwise Mann-Whitney
(Bonferroni); steroid P values are computed on log2 values adjusted for age, sex and centre (whole cohort).
Usage: python figure4.py [DATA_DIR] [OUT_DIR] [log2p1|log2]   (default log2p1, as published)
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
st = pd.read_csv(T / 'ACC_plasma_log2.csv').merge(key[['rn', 'center', 'hormone']], on='rn')
cl = pd.read_csv(T / 'ACC_S_F_clean.csv', encoding='utf-8-sig'); st = st.merge(cl[['rn', 'stage']], on='rn', how='left')
st['snuh'] = (st.center == 'SNUH').astype(float)
P6 = ['11-deoxyF', 'P5-S', '20a-DHF/20a-DHE', 'DHEA-S/ P5-S', 'F/11-deoxyF', 'F/E']
import sys
MODE = sys.argv[3] if len(sys.argv) > 3 else 'log2p1'
for c_ in P6:
    st['raw_' + c_] = st[c_] if MODE == 'log2' else np.log2(2 ** st[c_] + 1)
for c_ in P6:   # age + sex + centre residuals (log2 / log2(10)); used only for the rank-based P values
    st[c_] = sm.OLS(st[c_], sm.add_constant(st[['age', 'sex', 'snuh']])).fit().resid / np.log2(10)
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
YL_S = None
sl = lambda p: '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'ns'
# greyscale-separable: light / medium / dark, with circle / square / triangle points
G3 = ['NFA', 'ACC_NF', 'ACC_Func']
G3C = ['#8DB8E8', '#9B59B6', '#7A2A12']; G3E = ['#1A5FA8', '#5B2C6F', '#3D1208']; G3M = ['o', 's', '^']
G3L = ['NFA\n(n = 53)', 'ACC without overt\nhormone excess\n(n = 29)', 'Hormonally\nactive ACC\n(n = 24)']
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
fig = plt.figure(figsize=(14, 14)); gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)
for i, (v, ttl) in enumerate(zip(VARS, TITLES)):
    ax = fig.add_subplot(gs[i // 3, i % 3]); pv = v if i < 3 else 'raw_' + v; data = [st.loc[st.g3 == g_, pv].dropna().values for g_ in G3]
    boxpanel(ax, data, G3C, G3E, G3M, G3L, i)
    allv = np.concatenate(data); step = (allv.max() - allv.min()) * 0.13; by = allv.max() + step * 0.5; k = 0
    for (x1, x2), p in res3[v]['pw'].items():
        if p >= 0.05: continue
        yy = by + k * step; ax.plot([x1, x1, x2, x2], [yy, yy + step * 0.15, yy + step * 0.15, yy], lw=0.8, color='black')
        ax.text((x1 + x2) / 2, yy + step * 0.18, sl(p), ha='center', va='bottom', fontsize=8, fontweight='bold'); k += 1
    ax.text(0.98, 0.02, f"KW: {sl(res3[v]['kw'])}", transform=ax.transAxes, ha='right', va='bottom', fontsize=7, color='#444444')
    ax.set_ylabel(YL_E[i] if i < 3 else (('log$_2$(' if MODE == 'log2' else 'log$_2$(') + TITLES[i] + (')' if MODE == 'log2' else ' + 1)') + (', ng/mL' if i in (3, 4) else '')), fontsize=7.5)
    ax.text(-0.15, 1.06, 'abcdefghi'[i], transform=ax.transAxes, fontsize=11, fontweight='bold')
    ax.text(0.5, 1.06, ttl, transform=ax.transAxes, fontsize=10, fontweight='bold', ha='center')
handles = [mpatches.Patch(facecolor=fc, alpha=0.75, edgecolor=ec, label=l.replace('\n', ' ')) for fc, ec, l in zip(G3C, G3E, G3L)]
fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.025))
fig.savefig(OUT / ('Figure4_' + MODE + '.tiff'), bbox_inches='tight', **TIF); fig.savefig(OUT / ('Figure4_' + MODE + '_preview.png'), dpi=80, bbox_inches='tight')
plt.close(fig)
print({v: res3[v]['n'] for v in VARS})
