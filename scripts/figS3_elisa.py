"""Supplemental Figure S3 redrawn with ELISA concentrations as log2(ng/mL + 1), zeros included.

Same layout and style as notebook ACC_final.ipynb cell 126. Changes: (1) boxplots use log2(x + 1) for all
104 participants (cell 126 used log2(x) and dropped zero readings, 7 SNCA values); (2) y-axis label.
Single-marker ROC curves and P values (Mann-Whitney) are rank-based and unchanged.
Panel D is drawn twice:  _rawpanel = 3-protein logistic model on raw ng/mL (as in cell 114, AUC 0.921, as reported);
                          _log2panel = the same model on log2(x + 1) inputs (as in the diagnostic models).
Manuscript item: Supplemental Figure S3 (ELISA confirmation). Panel D: the reported in-sample panel AUC
(0.921) is from the 3-protein logistic model on raw ng/mL ('rawpanel', as in the original notebook);
'log2panel' is the same model on log2(x + 1) inputs (0.922).
Usage: python figS3_elisa.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.ticker import MultipleLocator
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
DATA, HERE = data_dir(), out_dir()
el = pd.read_csv(DATA / 'NF_subset_inputs' / 'ELISA_deid.csv')
for c in ['FAP_avg','SNCA_avg','S100A12_avg','PSG1_avg']: el[c] = pd.to_numeric(el[c], errors='coerce')
el['Group'] = el['Label'].astype(str).str.startswith('ACC').astype(int)
df = el.dropna(subset=['FAP_avg','SNCA_avg','S100A12_avg','PSG1_avg']).reset_index(drop=True)
acc, nfa = df[df.Group == 1], df[df.Group == 0]
y = df.Group.values
print('n', len(df), 'ACC', y.sum())

C_PANEL, C_SNCA, C_FAP, C_S100, C_REF, C_ACC, C_NFA = '#1D9E75','#185FA5','#D85A30','#7F77DD','#CCCCCC','#C44E52','#4C72B0'
FS_TITLE, FS_MD, FS_LABEL, FS_SM = 22, 18, 18, 16
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS_MD, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 1.2, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
                     'xtick.labelsize': FS_SM, 'ytick.labelsize': FS_SM})

def panel_scores(X):
    Xs = StandardScaler().fit_transform(X)
    return LogisticRegression(max_iter=1000).fit(Xs, y).predict_proba(Xs)[:, 1]

raw = df[['FAP_avg','SNCA_avg','S100A12_avg']].values * np.array([-1, -1, 1])
variants = {'rawpanel': panel_scores(raw), 'log2panel': panel_scores(np.log2(df[['FAP_avg','SNCA_avg','S100A12_avg']].values + 1))}
single = {'SNCA': -df.SNCA_avg.values, 'FAP': -df.FAP_avg.values, 'S100A12': df.S100A12_avg.values}

for vname, pscore in variants.items():
    roc = {k: roc_curve(y, s) for k, s in list(single.items()) + [('Panel', pscore)]}
    A = {k: auc(f, t) for k, (f, t, _) in roc.items()}
    print(vname, {k: round(v, 4) for k, v in A.items()})
    fig = plt.figure(figsize=(16, 14))
    gs_outer = gridspec.GridSpec(2, 1, figure=fig, hspace=0.4, height_ratios=[1, 1.1])
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0], wspace=0.35)
    gs_bottom = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[1], wspace=0.35)
    first_ax = None
    for i, (col, name, color) in enumerate(zip(['FAP_avg','SNCA_avg','S100A12_avg'], ['FAP','SNCA','S100A12'], [C_FAP, C_SNCA, C_S100])):
        ax = fig.add_subplot(gs_top[0, i]); first_ax = first_ax or ax
        data_nfa = np.log2(nfa[col].values + 1); data_acc = np.log2(acc[col].values + 1)
        p = stats.mannwhitneyu(acc[col].values, nfa[col].values, alternative='two-sided').pvalue
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else f'p={p:.3f}'
        bp = ax.boxplot([data_nfa, data_acc], positions=[0, 1], widths=0.4, patch_artist=True,
                        medianprops=dict(color='white', linewidth=2.5), whiskerprops=dict(linewidth=1.2),
                        capprops=dict(linewidth=1.2), flierprops=dict(marker='o', markersize=4, alpha=0.5), boxprops=dict(linewidth=1.2))
        bp['boxes'][0].set_facecolor(C_NFA + '99'); bp['boxes'][1].set_facecolor(C_ACC + '99')
        np.random.seed(0)
        ax.scatter(np.random.normal(0, 0.04, len(data_nfa)), data_nfa, color=C_NFA, s=25, alpha=0.6, zorder=3)
        ax.scatter(np.random.normal(1, 0.04, len(data_acc)), data_acc, color=C_ACC, s=25, alpha=0.6, zorder=3)
        y_max = max(data_nfa.max(), data_acc.max()); y_min = min(data_nfa.min(), data_acc.min())
        y_line = y_max + (y_max - y_min) * 0.12
        ax.plot([0, 1], [y_line, y_line], 'k-', lw=1.0)
        ax.text(0.5, y_line + (y_max - y_min) * 0.03, sig, ha='center', va='bottom', fontsize=FS_SM, color='black', fontweight='bold')
        ax.set_xticks([0, 1]); ax.set_xticklabels(['NFA', 'ACC'], fontsize=FS_SM)
        ax.set_ylabel('log2(ng/mL + 1)', fontsize=FS_LABEL)
        ax.set_title(name, fontsize=FS_TITLE, fontweight='bold', color=color, pad=12)
        ax.set_xlim(-0.6, 1.6); ax.set_ylim(y_min - (y_max - y_min) * 0.1, y_line + (y_max - y_min) * 0.2)
        ax.text(-0.16 if i == 0 else -0.16, 1.14, 'ABC'[i], transform=ax.transAxes, fontsize=FS_TITLE, fontweight='bold')
    ax_roc = fig.add_subplot(gs_bottom[0, :2])
    for k, c, lw, ls, lab in [('Panel', C_PANEL, 2.0, '--', 'Panel in-sample'), ('SNCA', C_SNCA, 2.5, '-', 'SNCA'),
                              ('FAP', C_FAP, 2.5, '-', 'FAP'), ('S100A12', C_S100, 2.5, '-', 'S100A12')]:
        ax_roc.plot(roc[k][0], roc[k][1], color=c, lw=lw, ls=ls, label=f'{lab} (AUC={A[k]:.3f})')
    ax_roc.plot([0, 1], [0, 1], color=C_REF, lw=1.5, ls='--')
    ax_roc.set_xlabel('1 − Specificity (FPR)', fontsize=FS_LABEL); ax_roc.set_ylabel('Sensitivity (TPR)', fontsize=FS_LABEL)
    ax_roc.legend(fontsize=FS_SM, loc='lower right', frameon=False)
    ax_roc.set_xlim(0, 1); ax_roc.set_ylim(0, 1)
    for a in (ax_roc.xaxis, ax_roc.yaxis):
        a.set_major_locator(MultipleLocator(0.2)); a.set_minor_locator(MultipleLocator(0.05))
    ax_roc.text(-0.09, 1.08, 'D', transform=ax_roc.transAxes, fontsize=FS_TITLE, fontweight='bold')
    fig.subplots_adjust(top=0.90, bottom=0.08, left=0.06, right=0.96)
    fig.savefig(HERE / f'FigS3_ELISA_{vname}.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
    fig.savefig(HERE / f'FigS3_ELISA_{vname}_preview.png', dpi=60, bbox_inches='tight')
    plt.close(fig)
