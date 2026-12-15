"""Figure 3, Figure 5 and Supplemental Figure S5 (600 dpi TIFF).
Figure 3 (a)-(c): restricted-cohort proteome from the R limma results (OUT_DIR/limma_restricted_cohort.csv and
  OUT_DIR/limma_full_cohort.csv from limma_proteins.R: age, sex and centre, duplicateCorrelation on Pair.ID;
  706 differentially abundant proteins, 62 plasma-measurable candidates);
  (d): ROC of the restricted cohort (n = 56). Figure 5 and S5: full cohort (n = 104). Out-of-fold probabilities,
  calibration and AUCs from OUT_DIR/final_model_table3_s13_s14_s21.xlsx (steroids adjusted for age, sex and
  centre within training folds).
Run first: final_model_table3_s13_s14_s21.py and Rscript limma_proteins.R (with and without --restricted).
Usage: python figures_3_5_S5.py [DATA_DIR] [OUT_DIR]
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
RR = OUT / 'final_model_table3_s13_s14_s21.xlsx'  # written by final_model_table3_s13_s14_s21.py
TIF = dict(dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
X = pd.read_excel(RR, sheet_name=None)
perf, oof = X['performance'], X['mean_OOF_probabilities']
BASE = {'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False}


def oofs(cohort):
    sel = (oof.cohort == cohort) & (oof.covariates == 'agesexcentre')
    P = {m: oof[sel & (oof.model == m)].sort_values('Sample') for m in ['Combined', 'ELISA', 'Steroid']}
    assert all((P[m].Sample.values == P['Combined'].Sample.values).all() for m in P)
    cv = {m: perf[(perf.cohort == cohort) & (perf.covariates == 'agesexcentre') & (perf.model == m)].iloc[0] for m in P}
    return P, P['Combined'].y.values, cv


C = {'Combined': '#1D9E75', 'ELISA': '#185FA5', 'Steroid': '#7F77DD'}
LAB = {'Combined': 'Combined', 'ELISA': 'ELISA only', 'Steroid': 'Steroid only'}
STY = {'Combined': (3.5, '-'), 'ELISA': (2.5, '-.'), 'Steroid': (2.5, '--')}
MK = {'Combined': 'o', 'ELISA': 's', 'Steroid': '^'}

# ============================== Figure 5 ==============================
P, y, cv = oofs('full')
plt.rcParams.update(BASE | {'font.size': 18, 'axes.linewidth': 1.2, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
                            'xtick.labelsize': 16, 'ytick.labelsize': 16})
fig = plt.figure(figsize=(20, 10)); gs = fig.add_gridspec(1, 2, wspace=0.1, width_ratios=[0.9, 1])
ax = fig.add_subplot(gs[0, 0])
for m in ['Combined', 'ELISA', 'Steroid']:
    f, t, _ = roc_curve(y, P[m].p.values)
    ax.plot(f, t, color=C[m], lw=STY[m][0], ls=STY[m][1], label=f"{LAB[m]} (CV AUC = {cv[m].CV_AUC:.3f})")
ax.plot([0, 1], [0, 1], color='#BBBBBB', lw=1.5, ls=':', label='Reference')
ax.set_xlabel('1 − Specificity'); ax.set_ylabel('Sensitivity')
ax.text(-0.10, 1.03, 'A', transform=ax.transAxes, fontsize=24, fontweight='bold')
ax.legend(fontsize=16, loc='lower right', frameon=False, handlelength=3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
for a in (ax.xaxis, ax.yaxis):
    a.set_major_locator(MultipleLocator(0.2)); a.set_minor_locator(MultipleLocator(0.05))
ax2 = fig.add_subplot(gs[0, 1]); th = np.arange(0.01, 0.96, 0.01); n = len(y); prev = y.mean()
nb = lambda p, t: ((p >= t) & (y == 1)).sum() / n - ((p >= t) & (y == 0)).sum() / n * t / (1 - t)
for m in ['Combined', 'ELISA', 'Steroid']:
    ax2.plot(th, [nb(P[m].p.values, t) for t in th], color=C[m], lw=STY[m][0], ls=STY[m][1],
             label=f"{LAB[m]} (Brier = {cv[m].Brier_OOF:.3f})")
ax2.plot(th, prev - (1 - prev) * th / (1 - th), color='#7F7F7F', lw=2.0, ls=(0, (1, 1.5)), label='Treat all')
ax2.plot(th, np.zeros_like(th), color='#000000', lw=2.0, label='Treat none')
ax2.set_xlabel('Threshold probability'); ax2.set_ylabel('Net benefit')
ax2.text(-0.10, 1.03, 'B', transform=ax2.transAxes, fontsize=24, fontweight='bold')
ax2.legend(fontsize=16, loc='lower left', frameon=True, framealpha=0.95, edgecolor='#CCCCCC', fancybox=False, handlelength=3)
ax2.set_xlim(0.01, 0.95); ax2.set_ylim(-0.05, 0.58)
for a in (ax2.xaxis, ax2.yaxis):
    a.set_major_locator(MultipleLocator(0.2)); a.set_minor_locator(MultipleLocator(0.05))
fig.savefig(OUT / 'Figure5.tiff', bbox_inches='tight', **TIF); fig.savefig(OUT / 'Figure5_preview.png', dpi=110, bbox_inches='tight')
plt.close(fig)
fig5_auc = {m: round(cv[m].CV_AUC, 3) for m in cv}; fig5_brier = {m: round(cv[m].Brier_OOF, 3) for m in cv}

# ============================== Supplemental Figure S5 (calibration) ==============================
cal = X['S14_calibration'].set_index('model')
plt.rcParams.update(BASE | {'font.size': 16, 'axes.linewidth': 1.2})
fig, ax = plt.subplots(figsize=(11, 10))
ax.plot([0, 1], [0, 1], color='#AAAAAA', ls=(0, (4, 3)), lw=2, label='Ideal')
g = np.linspace(0.002, 0.998, 300); lg = np.log(g / (1 - g)); calfit = {}
for m in ['Combined', 'ELISA', 'Steroid']:
    p = np.clip(P[m].p.values, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    fit = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit(); calfit[m] = fit.params
    ax.plot(g, fit.predict(sm.add_constant(lg)), color=C[m], lw=3.2, ls=STY[m][1],
            label=f"{LAB[m]} (intercept = {cal.loc[m, 'intercept']:.2f}, slope = {cal.loc[m, 'slope']:.2f})")
    q = pd.qcut(p, 10, labels=False, duplicates='drop')
    ax.scatter([p[q == k].mean() for k in np.unique(q)], [y[q == k].mean() for k in np.unique(q)], s=70, marker=MK[m],
               color=C[m], edgecolor='white', linewidth=0.8, zorder=5)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xlabel('Mean predicted probability', fontsize=18); ax.set_ylabel('Observed proportion of ACC', fontsize=18)
ax.tick_params(labelsize=16); ax.legend(fontsize=15, loc='upper left', frameon=False, handlelength=3)
fig.tight_layout(); fig.savefig(OUT / 'FigureS5_calibration.tiff', **TIF); fig.savefig(OUT / 'FigureS5_calibration_preview.png', dpi=110)
plt.close(fig)

# ============================== Figure 3 ==============================
rs = pd.read_csv(OUT / 'limma_restricted_cohort.csv', index_col=0)[['logFC', 'P.Value', 'adj.P.Val']].astype(float)
rf_ = pd.read_csv(OUT / 'limma_full_cohort.csv', index_col=0)
rs['logFC_full'] = rf_['logFC'].reindex(rs.index).astype(float); rs['adjP_full'] = rf_['adj.P.Val'].reindex(rs.index).astype(float)
msdf = pd.read_csv(T / 'blood_ms_concentration.tsv', sep='\t'); msdf.columns = ['Gene', 'ENSG', 'conc']
msdf['Gene'] = msdf.Gene.str.strip(); msdf['conc'] = pd.to_numeric(msdf.conc.astype(str).str.strip(), errors='coerce')
conc = msdf.drop_duplicates('Gene').set_index('Gene').conc
im = set(pd.read_csv(T / 'Blood_immunoassay.csv', encoding='utf-8-sig')['gene'].str.strip())
dap_r = rs[(rs['adj.P.Val'] < 0.05) & (rs.logFC.abs() > np.log2(1.5))]
cand = sorted([g for g in dap_r.index if (g in im) or (conc.get(g, 0) > 1e7)], key=lambda g: rs.loc[g, 'P.Value'])
print('Figure 3: DAP', len(dap_r), 'down', int((dap_r.logFC < 0).sum()), 'up', int((dap_r.logFC > 0).sum()), '| plasma candidates', len(cand))
PANEL4 = ['FAP', 'SNCA', 'S100A12', 'PSG1']
npx = pd.read_csv(T / 'HB00014631.csv', encoding='utf-8-sig'); key = pd.read_csv(T / 'NF_subset_inputs/subset_key.csv')
mm = npx[['Sample', 'Group', 'Pair.ID']].merge(key, left_on='Sample', right_on='rn', how='left')
nfp = mm.loc[(mm.Group == 'ACC') & (mm.hormone == 'NFAI'), 'Pair.ID']; sub = mm[mm['Pair.ID'].isin(nfp)]
ysub = (sub.Group == 'ACC').astype(int).values
Xc = npx.loc[sub.index, cand]; Xc = Xc.fillna(Xc.median()).values
Xs = StandardScaler().fit_transform(Xc); pls = PLSRegression(n_components=2).fit(Xs, ysub); pred = pls.predict(Xs).ravel()
r2 = 1 - ((ysub - pred) ** 2).sum() / ((ysub - ysub.mean()) ** 2).sum(); press = 0
for tr, te in KFold(5, shuffle=True, random_state=42).split(Xc):
    sc = StandardScaler().fit(Xc[tr]); pp = PLSRegression(n_components=2).fit(sc.transform(Xc[tr]), ysub[tr]).predict(sc.transform(Xc[te])).ravel()
    press += ((ysub[te] - pp) ** 2).sum()
q2 = 1 - press / ((ysub - ysub.mean()) ** 2).sum(); scores = pls.x_scores_
Pr, yr, cvr = oofs('restricted')
plt.rcParams.update(BASE | {'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
                            'legend.frameon': False})
C_ACC, C_NFA, GREY = '#C0392B', '#2E6DA4', '#B8B8B8'
fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.4)); (a, b), (c, d) = axs
x = rs.logFC; yv = -np.log10(rs['adj.P.Val']); sig = (rs['adj.P.Val'] < 0.05) & (x.abs() > np.log2(1.5))
a.scatter(x[~sig], yv[~sig], s=3, c=GREY, lw=0, rasterized=True)
a.scatter(x[sig & (x < 0)], yv[sig & (x < 0)], s=4, c=C_NFA, lw=0, rasterized=True)
a.scatter(x[sig & (x > 0)], yv[sig & (x > 0)], s=4, c=C_ACC, lw=0, rasterized=True)
a.axhline(-np.log10(0.05), color='k', lw=0.5, ls=':')
for v in (-np.log2(1.5), np.log2(1.5)): a.axvline(v, color='k', lw=0.4, ls=':')
pos = {'FAP': (0.35, 5.9), 'SNCA': (-3.4, 6.0), 'S100A12': (0.45, 3.9), 'PSG1': (1.9, 4.3)}
for gname in PANEL4:
    a.scatter(x[gname], yv[gname], s=22, facecolor='none', edgecolor='k', lw=0.9, zorder=5)
    a.annotate(gname, (x[gname], yv[gname]), xytext=pos[gname], fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
a.set_xlabel('log$_2$ fold change (ACC / NFA), primary comparison', fontsize=8.5); a.set_ylabel('−log$_{10}$ FDR'); a.margins(0.04); a.set_ylim(top=6.6)
fd = rs.index[(rs.adjP_full < 0.05) & (rs.logFC_full.abs() > np.log2(1.5))]
b.scatter(rs.loc[fd, 'logFC_full'], rs.loc[fd, 'logFC'], s=4, c=GREY, lw=0, rasterized=True)
lim = [min(rs.loc[fd, 'logFC_full'].min(), rs.loc[fd, 'logFC'].min()) - 0.3, max(rs.loc[fd, 'logFC_full'].max(), rs.loc[fd, 'logFC'].max()) + 0.3]
b.plot(lim, lim, color='k', lw=0.5, ls=':')
offb = {'FAP': (0.9, -0.9), 'SNCA': (1.0, -0.2), 'S100A12': (-0.2, -1.3), 'PSG1': (-1.9, 0.5)}
for gname in PANEL4:
    xx, yy = rs.loc[gname, 'logFC_full'], rs.loc[gname, 'logFC']
    b.scatter(xx, yy, s=22, facecolor='none', edgecolor='k', lw=0.9, zorder=5)
    b.annotate(gname, (xx, yy), xytext=(xx + offb[gname][0], yy + offb[gname][1]), fontsize=8, arrowprops=dict(arrowstyle='-', lw=0.5, color='k'))
rr = np.corrcoef(rs.loc[fd, 'logFC_full'], rs.loc[fd, 'logFC'])[0, 1]
print(f'Figure 3: r = {rr:.3f} (n = {len(fd)}); PLS-DA R2Y = {r2:.3f}, Q2 = {q2:.3f}; S100A12 FDR = {rs.loc["S100A12", "adj.P.Val"]:.3f}')
b.set_xlabel('log$_2$ fold change, full cohort', fontsize=8.5); b.set_ylabel('log$_2$ fold change, primary comparison', fontsize=8.5); b.set_xlim(lim); b.set_ylim(lim)
c.scatter(scores[ysub == 0, 0], scores[ysub == 0, 1], s=16, c=C_NFA, marker='o', lw=0, label='NFA (n = 29)')
c.scatter(scores[ysub == 1, 0], scores[ysub == 1, 1], s=18, c=C_ACC, marker='^', lw=0, label='ACC without overt hormone excess (n = 29)')
c.set_xlabel('PLS-DA component 1'); c.set_ylabel('PLS-DA component 2'); c.margins(0.08); c.set_ylim(bottom=-13.5); c.legend(loc='lower left', handletextpad=0.2)
RC = {'ELISA': ('#2E6DA4', 1.2, '-.', 'Protein panel (ELISA)'), 'Steroid': ('#E08E0B', 1.2, '--', 'Steroid panel'), 'Combined': ('#222222', 1.8, '-', 'Combined')}
for m in ['ELISA', 'Steroid', 'Combined']:
    col, lw, ls, lab = RC[m]; f, t, _ = roc_curve(yr, Pr[m].p.values)
    d.plot(f, t, color=col, lw=lw, ls=ls, label=f'{lab}: {cvr[m].CV_AUC:.3f}')
d.plot([0, 1], [0, 1], color=GREY, lw=0.5, ls=':'); d.set_xlabel('1 − specificity'); d.set_ylabel('Sensitivity')
d.legend(loc='lower right', handlelength=2.6, title='Cross-validated AUC', title_fontsize=8); d.set_xlim(-0.02, 1.02); d.set_ylim(-0.02, 1.02)
for ax_, l in zip([a, b, c, d], 'abcd'): ax_.text(-0.18, 1.02, l, transform=ax_.transAxes, fontsize=11, fontweight='bold', va='bottom')
fig.tight_layout(h_pad=1.6, w_pad=1.4)
fig.savefig(OUT / 'Figure3.tiff', bbox_inches='tight', **TIF); fig.savefig(OUT / 'Figure3_preview.png', dpi=200, bbox_inches='tight')
plt.close(fig)
fig3 = dict(n_down=int((sig & (x < 0)).sum()), n_up=int((sig & (x > 0)).sum()), r=round(rr, 3), n_full_dap=len(fd), n_cand=len(cand),
            R2Y=round(r2, 3), Q2=round(q2, 3), auc={m: round(cvr[m].CV_AUC, 3) for m in cvr})

