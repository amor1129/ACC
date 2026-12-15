"""Figure 1(a)-(b), Figure 2(a)-(b), Supplemental Figure S8 and Supplemental Tables S13 and S29.

Figure 1(a), S8, S29: limma results of limma_proteins.R (OUT_DIR/limma_full_cohort.csv; matched pair as a
  random-effect block via duplicateCorrelation, covariates age, sex and centre). y = -log10 limma P; dashed line =
  largest P with BH FDR < 0.05; dotted lines = |log2 FC| 0.585 (fold change 1.5); colour = FDR < 0.05 and |log2FC| > 0.585.
  805 proteins: 42 higher, 763 lower in ACC.
Figure 2(a), S13: 47 steroid variables (log2), residualised for age and sex in the whole cohort, paired Wilcoxon
  signed-rank test in the 53 matched pairs, BH across the 47 variables (19 at FDR < 0.05).
Panels (b): PLS-DA of the 76/79 plasma-detectable proteins (FC15_80DEP_NPx.csv) and of the 47 steroid variables.
Run first: Rscript limma_proteins.R DATA_DIR OUT_DIR
Usage: python fig1a_fig2a_s8_volcano.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
import json, pathlib, numpy as np, pandas as pd, statsmodels.api as sm
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.transforms as transforms
from matplotlib.patches import Ellipse
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score

T = data_dir(); O = out_dir()
FS_SM, FS_MD = 16, 18
RED, BLUE = '#C44E52', '#4C72B0'
TIF = dict(dpi=600, format='tiff', bbox_inches='tight', facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
plt.rcParams['font.family'] = 'DejaVu Sans'
counts = {}

def style(ax):
    ax.set_facecolor('white'); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.tick_params(colors='black', labelsize=FS_SM); ax.grid(True, linestyle='--', alpha=0.30)

def volcano(ax, df, xcol, pcol, qcol, fc, labels, xlabel, size=(15, 25), line_label=None, legloc='upper right', ytop=None):
    df = df.copy(); df['lp'] = -np.log10(df[pcol])
    sig = df[qcol] < 0.05
    if fc: sig &= df[xcol].abs() > fc
    up, dn = df[sig & (df[xcol] > 0)], df[sig & (df[xcol] < 0)]
    ns = df[~sig]
    ax.scatter(ns[xcol], ns.lp, c='grey', alpha=0.30, s=size[0], label='Not significant', zorder=2, linewidths=0)
    ax.scatter(up[xcol], up.lp, c=RED, alpha=0.70, s=size[1], label=f'Higher in ACC (n = {len(up)})', zorder=3, linewidths=0)
    ax.scatter(dn[xcol], dn.lp, c=BLUE, alpha=0.70, s=size[1], label=f'Lower in ACC (n = {len(dn)})', zorder=3, linewidths=0)
    pthr = df.loc[df[qcol] < 0.05, pcol].max()
    ax.axhline(-np.log10(pthr), color='black', linestyle='--', lw=1.0, alpha=0.7)
    if line_label: ax.text(0.99, -np.log10(pthr), line_label, transform=ax.get_yaxis_transform(), ha='right', va='bottom', fontsize=FS_SM - 3, color='#444444')
    if fc:
        for v in (fc, -fc): ax.axvline(v, color='black', linestyle=':', lw=1.0, alpha=0.7)
    for name, (disp, (tx, ty)) in labels.items():
        r = df.loc[name]
        ax.scatter(r[xcol], r.lp, s=size[1] * 3.2, facecolor='none', edgecolor='black', linewidth=1.6, zorder=6)
        ax.annotate(disp, xy=(r[xcol], r.lp), xytext=(tx, ty), fontsize=FS_SM, fontweight='bold', ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', color='black', lw=1.0, shrinkA=2, shrinkB=6), zorder=7)
    ax.set_xlabel(xlabel, fontsize=FS_MD, labelpad=10); ax.set_ylabel('−log$_{10}$ P value', fontsize=FS_MD, labelpad=10)
    leg = ax.legend(loc=legloc, fontsize=FS_SM - 2, markerscale=1.6, frameon=True, facecolor='white', edgecolor='#CCCCCC')
    for lh in leg.legend_handles: lh.set_alpha(1.0)
    style(ax)
    if ytop: ax.set_ylim(top=ytop)
    return dict(n=len(df), up=len(up), down=len(dn), coloured=len(up) + len(dn), FDR_lt_005=int((df[qcol] < .05).sum()),
                P_line=float(pthr))

def ellipse(x, y_, ax, **kw):
    cov = np.cov(x, y_); pr = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    e = Ellipse((0, 0), width=2 * np.sqrt(1 + pr) * 2 * np.sqrt(cov[0, 0]), height=2 * np.sqrt(1 - pr) * 2 * np.sqrt(cov[1, 1]), **kw)
    e.set_transform(transforms.Affine2D().rotate_deg(45).translate(np.mean(x), np.mean(y_)) + ax.transData); ax.add_patch(e)

def plsda(ax, X, y):
    Xs = StandardScaler().fit_transform(SimpleImputer(strategy='median').fit_transform(X))
    pls = PLSRegression(n_components=2).fit(Xs, y); sc = pls.x_scores_
    r2y = r2_score(y, pls.predict(Xs).ravel()); press = 0.0
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Xs, y):
        press += np.sum((y[te] - PLSRegression(n_components=2).fit(Xs[tr], y[tr]).predict(Xs[te]).ravel()) ** 2)
    q2 = 1 - press / np.sum((y - y.mean()) ** 2)
    for g, c, l in [(0, BLUE, 'NFA'), (1, RED, 'ACC')]:
        m = y == g
        ax.scatter(sc[m, 0], sc[m, 1], c=c, label=l, alpha=0.8, s=100, edgecolors='white', linewidth=0.5, zorder=3)
        ellipse(sc[m, 0], sc[m, 1], ax, edgecolor=c, facecolor='none', linewidth=2.0, zorder=2)
    ax.set_xlabel('Component 1', fontsize=FS_MD, labelpad=10); ax.set_ylabel('Component 2', fontsize=FS_MD, labelpad=10)
    ax.legend(facecolor='white', edgecolor='#CCCCCC', fontsize=FS_SM, markerscale=1.5, loc='upper right')
    ax.text(0.03, 0.03, f'$R^2Y$ = {r2y:.3f}\n$Q^2$  = {q2:.3f}\n5-fold CV', transform=ax.transAxes, fontsize=FS_SM, va='bottom',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#CCCCCC', alpha=0.92))
    style(ax); return round(r2y, 3), round(q2, 3)

def letter(ax, s): ax.text(-0.10, 1.03, s, transform=ax.transAxes, fontsize=26, fontweight='bold', va='bottom', ha='left')

def save(fig, name):
    fig.savefig(O / f'{name}.tiff', **TIF); fig.savefig(O / f'{name}_preview.png', dpi=150, bbox_inches='tight', facecolor='white'); plt.close(fig)

# ---------------- proteins (limma) ----------------
L = pd.read_csv(O / 'limma_full_cohort.csv', index_col=0)
PANEL = {'FAP': ('FAP', (-0.2, 13.8)), 'SNCA': ('SNCA', (-3.2, 13.8)), 'S100A12': ('S100A12', (0.9, 8.5)), 'PSG1': ('PSG1', (2.4, 11.5))}
PUB = {'IL6': ('IL-6', (2.3, 4.5)), 'RARRES2': ('RARRES2', (-1.6, 5.5)), 'DLK1': ('DLK1', (2.6, 8.0)),
       'AGRP': ('AgRP', (2.4, 13.0)), 'APOA4': ('ApoA4', (-1.9, 8.5))}
XL = 'log$_2$ fold change (ACC / NFA)'
fig, ax = plt.subplots(figsize=(10, 8)); counts['Figure1a'] = volcano(ax, L, 'logFC', 'P.Value', 'adj.P.Val', 0.585, PANEL, XL); save(fig, 'Figure1a')
fig, ax = plt.subplots(figsize=(10, 8)); counts['FigureS8'] = volcano(ax, L, 'logFC', 'P.Value', 'adj.P.Val', 0.585, PUB, XL); save(fig, 'FigureS8')
dp = pd.read_csv(T / 'FC15_80DEP_NPx.csv'); pc = [c for c in dp.columns[dp.columns.get_loc('PDLIM1'):] if not c.startswith('Unnamed')]
fig, (a, b) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={'wspace': 0.22})
volcano(a, L, 'logFC', 'P.Value', 'adj.P.Val', 0.585, PANEL, XL); counts['Figure1b_R2Y_Q2'] = plsda(b, dp[pc].values, dp.Group.map({'NFA': 0, 'ACC': 1}).values)
letter(a, 'a'); letter(b, 'b'); save(fig, 'Figure1ab')
pub = L.loc[list(PUB), ['logFC', 'AveExpr', 't', 'P.Value', 'adj.P.Val']]; pub['meets_FC1.5'] = pub.logFC.abs() > 0.585
pub.to_csv(O / 'S29_limma.csv'); counts['S29'] = pub.round(6).reset_index().to_dict('records')

# ---------------- steroids (paired signed-rank) ----------------
st = pd.read_csv(T / 'ACC_plasma_log2.csv')
F47 = list(pd.read_csv(T / 'ACC_plasma_log10_residual_adjusted.csv').columns[10:])
npx = pd.read_csv(T / 'HB00014631.csv', usecols=['Sample', 'Pair.ID'], encoding='utf-8-sig')
st = st.merge(npx, left_on='rn', right_on='Sample', how='left')
R = st.copy()
for c in F47:
    x = st[[c, 'age', 'sex']].dropna(); R.loc[x.index, c] = sm.OLS(x[c], sm.add_constant(x[['age', 'sex']].astype(float))).fit().resid
chk0 = pd.read_csv(T / 'ACC_plasma_log2_residual_adjusted.csv'); F45 = list(chk0.columns[10:]); chk = chk0.set_index('rn')
assert np.allclose(R.set_index('rn').loc[chk.index, F45].values,
                   chk[F45].values, equal_nan=True)
A = R[R.ACC == 1].set_index('Pair.ID').sort_index(); N = R[R.ACC == 0].set_index('Pair.ID').sort_index()
pid = A.index.intersection(N.index); assert len(pid) == 53
rows = []
for c in F47:
    d = (A.loc[pid, c] - N.loc[pid, c])
    rows.append(dict(var=c, NFA_median=N.loc[pid, c].median(), ACC_median=A.loc[pid, c].median(), mean_diff=d.mean(),
                     median_diff=d.median(), p=stats.wilcoxon(A.loc[pid, c], N.loc[pid, c]).pvalue))
S = pd.DataFrame(rows).set_index('var'); S['FDR'] = multipletests(S.p, method='fdr_bh')[1]
S = S.sort_values(['FDR', 'p']); S.to_csv(O / 'S13_signed_rank_all47.csv')
nice = lambda s: (s.replace('20a', '20α').replace('17a', '17α').replace('6b', '6β').replace('/ ', '/').replace('a-cortolone', 'α-cortolone')
                  .replace('b-cortolone', 'β-cortolone').replace('a/b', 'α/β'))
S13 = S[S.FDR < 0.05].copy(); S13.index = [nice(i) for i in S13.index]; S13.to_csv(O / 'S13_signed_rank.csv')
P6 = {'11-deoxyF': ('11-deoxyF', (1.75, 7.9)), 'P5-S': ('P5-S', (2.5, 5.6)), 'DHEA-S/ P5-S': ('DHEA-S/P5-S', (-1.15, 6.9)),
      '20a-DHF/20a-DHE': ('20α-DHF/20α-DHE', (1.0, 7.2)), 'F/11-deoxyF': ('F/11-deoxyF', (-1.2, 4.7)), 'F/E': ('F/E', (0.2, 5.0))}
XS = 'Difference in adjusted log$_2$ value (ACC − matched NFA)'
fig, ax = plt.subplots(figsize=(10, 8)); counts['Figure2a'] = volcano(ax, S, 'mean_diff', 'p', 'FDR', None, P6, XS, size=(80, 80), line_label='FDR = 0.05', legloc='lower right', ytop=8.4)
save(fig, 'Figure2a')
l10 = pd.read_csv(T / 'ACC_plasma_log10_residual_adjusted.csv'); meta = ['Sample NO', 'ACC', 'status', 'rn', 'pd_dexa', 'sex', 'age', 'weight', 'height', 'BMI']
fig, (a, b) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={'wspace': 0.22})
volcano(a, S, 'mean_diff', 'p', 'FDR', None, P6, XS, size=(80, 80), line_label='FDR = 0.05', legloc='lower right', ytop=8.4)
counts['Figure2b_R2Y_Q2'] = plsda(b, l10.drop(columns=[c for c in meta if c in l10.columns]).values.astype(float), l10.ACC.values)
letter(a, 'a'); letter(b, 'b'); save(fig, 'Figure2ab')
counts['S13_rows'] = len(S13); counts['S13_variables'] = list(S13.index)
json.dump(counts, open(O / 'figure_counts.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
print(json.dumps(counts, ensure_ascii=False, indent=1, default=str))
print(S13.round(4).to_string())
