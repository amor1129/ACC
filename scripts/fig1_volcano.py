"""Figure 1 (A volcano + B PLS-DA) with the four panel proteins labelled, and a supplementary
volcano plot marking previously reported circulating markers (Supplemental Table S18).
Reviewer 1, comment 3.

Usage: python fig1_volcano.py [DATA_DIR] [OUT_DIR]
DATA_DIR must contain HB00014631.csv (or HB00014631_MAD_filtered.csv) and FC15_80DEP_NPx.csv.
Statistics and styling of panels A and B are those of the original notebook (cell 178):
Mann-Whitney U test, log2 fold change = difference in mean NPX, Benjamini-Hochberg FDR < 0.05
and |log2FC| > 0.58 for colouring, y axis = -log10 of the unadjusted P value. Only the labels are new.
Outputs: Fig1_Volcano_PLSDA_labelled.png/.tiff, FigS_Volcano_published_markers.png/.tiff, volcano_label_coordinates.csv
"""
import sys, os
import matplotlib
matplotlib.use('Agg')
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
U = str(data_dir()) + os.sep
os.chdir(out_dir())
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
from matplotlib.patches import Ellipse
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import r2_score

# ── 폰트 크기 상수 ────────────────────────────────────────────
FS_SM  = 16   # 최소 (눈금, 박스 텍스트)
FS_MD  = 18   # 중간 (축 라벨, 범례)
FS_LG  = 22   # 대형 (제목, 패널 레이블)

# ════════════════════════════════════════════════════════════
# 1. Volcano Plot 데이터 준비
# ════════════════════════════════════════════════════════════
if os.path.exists(U + 'HB00014631_MAD_filtered.csv'):
    df_v = pd.read_csv(U + 'HB00014631_MAD_filtered.csv')
    protein_cols_v = df_v.columns[df_v.columns.get_loc('ESYT2'):]
else:   # rebuild the MAD filter: drop proteins whose MAD is in the lowest 10th percentile
    df_v = pd.read_csv(U + 'HB00014631.csv')
    allp = [c for c in df_v.columns[df_v.columns.get_loc('ESYT2'):] if not c.startswith('Unnamed') and c != 'hormone']
    mad = df_v[allp].apply(lambda c: np.median(np.abs(c - c.median())))
    protein_cols_v = mad[mad > mad.quantile(0.10)].index.tolist()
print('proteins after MAD filter:', len(protein_cols_v))
results = []

_acc = df_v[df_v['Group'] == 'ACC']; _nfa = df_v[df_v['Group'] == 'NFA']   # same test as the original, groups split once
for col in protein_cols_v:
    acc = _acc[col].dropna()
    nfa = _nfa[col].dropna()
    if len(acc) < 5:
        continue
    stat, p_val = mannwhitneyu(acc, nfa, alternative='two-sided')
    log2_fc = acc.mean() - nfa.mean()
    results.append({'Protein': col, 'log2FC': log2_fc, 'p_val': p_val})

res_df = pd.DataFrame(results)
res_df['adj_p_val'] = multipletests(res_df['p_val'], method='fdr_bh')[1]
res_df['log_p']     = -np.log10(res_df['p_val'].replace(0, 1e-20))

sig_up   = res_df[(res_df['adj_p_val'] < 0.05) & (res_df['log2FC'] >  0.58)]
sig_down = res_df[(res_df['adj_p_val'] < 0.05) & (res_df['log2FC'] < -0.58)]
non_sig  = res_df[~res_df.index.isin(sig_up.index) &
                   ~res_df.index.isin(sig_down.index)]

print(f"Volcano — Up: {len(sig_up)}, Down: {len(sig_down)}, "
      f"Non-sig: {len(non_sig)}")

# ════════════════════════════════════════════════════════════
# 2. PLS-DA 데이터 준비
# ════════════════════════════════════════════════════════════
df_p = pd.read_csv(U + 'FC15_80DEP_NPx.csv')
protein_cols_p = [c for c in df_p.columns[df_p.columns.get_loc('PDLIM1'):]
                  if not c.startswith('Unnamed')]
X = df_p[protein_cols_p].copy()
y = df_p['Group'].map({'NFA': 0, 'ACC': 1}).values

imputer  = SimpleImputer(strategy='median')
X_imp    = imputer.fit_transform(X)
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_imp)

# PLS-DA full model
pls = PLSRegression(n_components=2)
pls.fit(X_scaled, y)
scores = pls.x_scores_

# R²Y
r2y = r2_score(y, pls.predict(X_scaled).ravel())

# Q² (5-fold CV)
SS_total = np.sum((y - y.mean()) ** 2)
PRESS    = 0.0
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, te in cv.split(X_scaled, y):
    pls_cv = PLSRegression(n_components=2)
    pls_cv.fit(X_scaled[tr], y[tr])
    PRESS += np.sum((y[te] - pls_cv.predict(X_scaled[te]).ravel()) ** 2)
Q2 = 1 - PRESS / SS_total

print(f"PLS-DA — R²Y = {r2y:.3f}, Q² = {Q2:.3f}")

# ════════════════════════════════════════════════════════════
# 3. 신뢰 타원 함수
# ════════════════════════════════════════════════════════════
def confidence_ellipse(x, y_, ax, n_std=2.0, **kwargs):
    if len(x) < 3:
        return
    cov = np.cov(x, y_)
    if not np.isfinite(cov).all():
        return
    if cov[0, 0] * cov[1, 1] <= 0:
        return
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1] + 1e-15)
    rx = np.sqrt(max(0, 1 + pearson)) * n_std * np.sqrt(cov[0, 0])
    ry = np.sqrt(max(0, 1 - pearson)) * n_std * np.sqrt(cov[1, 1])
    ell = Ellipse((0, 0), width=rx * 2, height=ry * 2, **kwargs)
    ell.set_transform(
        transforms.Affine2D()
        .rotate_deg(45)
        .translate(np.mean(x), np.mean(y_))
        + ax.transData
    )
    ax.add_patch(ell)

# ════════════════════════════════════════════════════════════
# 4. Figure 구성 (A + B 나란히)
# ════════════════════════════════════════════════════════════
fig, axes = plt.subplots(
    1, 2,
    figsize=(20, 8),
    facecolor='white',
    gridspec_kw={'wspace': 0.2}
)

COLORS = {0: '#4C72B0', 1: '#C44E52'}
LABELS = {0: 'NFA',     1: 'ACC'}

# ── Panel A: Volcano Plot ─────────────────────────────────────
ax_v = axes[0]
ax_v.set_facecolor('white')
for spine in ax_v.spines.values():
    spine.set_color('black')
ax_v.spines['top'].set_visible(False)
ax_v.spines['right'].set_visible(False)
ax_v.tick_params(colors='black', labelsize=FS_SM)

ax_v.scatter(non_sig['log2FC'],  non_sig['log_p'],
             c='grey',    alpha=0.30, s=15, label='Non-significant', zorder=2)
ax_v.scatter(sig_up['log2FC'],   sig_up['log_p'],
             c='#C44E52', alpha=0.65, s=25, label=f'Up-regulated', zorder=3)
ax_v.scatter(sig_down['log2FC'], sig_down['log_p'],
             c='#4C72B0', alpha=0.65, s=25, label=f'Down-regulated', zorder=3)

ax_v.axhline(-np.log10(0.05), color='black', linestyle='--', lw=1.0, alpha=0.7)
ax_v.axvline( 0.58,           color='black', linestyle=':',  lw=1.0, alpha=0.7)
ax_v.axvline(-0.58,           color='black', linestyle=':',  lw=1.0, alpha=0.7)

ax_v.set_xlabel('Log₂ (Fold Change)', fontsize=FS_MD, labelpad=10)
ax_v.set_ylabel('−Log₁₀ (P-value)',   fontsize=FS_MD, labelpad=10)

leg_v = ax_v.legend(
    loc='upper right', fontsize=FS_SM,
    markerscale=1.8, frameon=True,
    facecolor='white', edgecolor='#CCCCCC'
)
for lh in leg_v.legend_handles:
    lh.set_alpha(1.0)

ax_v.grid(True, linestyle='--', alpha=0.30)

# ── NEW: labels for the four panel proteins ───────────────────
PANEL = {'FAP': (-0.25, 13.3), 'SNCA': (-3.75, 8.9), 'S100A12': (1.25, 7.5), 'PSG1': (2.75, 4.2)}   # label positions (data units)
def label_points(ax, names, fs):
    for g, (tx, ty) in names.items():
        r = res_df[res_df['Protein'] == g].iloc[0]
        ax.scatter(r['log2FC'], r['log_p'], s=70, facecolor='none', edgecolor='black', linewidth=1.6, zorder=6)
        ax.annotate(g, xy=(r['log2FC'], r['log_p']), xytext=(tx, ty), fontsize=fs, fontweight='bold', ha='center', va='center',
                    arrowprops=dict(arrowstyle='-', color='black', lw=1.0, shrinkA=2, shrinkB=5), zorder=7)
label_points(ax_v, PANEL, FS_SM)

# 패널 레이블 A
ax_v.text(-0.10, 1.04, 'A',
          transform=ax_v.transAxes,
          fontsize=FS_LG + 4, fontweight='bold',
          va='bottom', ha='left')

# ── Panel B: PLS-DA Score Plot ────────────────────────────────
ax_p = axes[1]
ax_p.set_facecolor('white')
for spine in ax_p.spines.values():
    spine.set_color('black')
ax_p.spines['top'].set_visible(False)
ax_p.spines['right'].set_visible(False)
ax_p.tick_params(colors='black', labelsize=FS_SM)

for group in [0, 1]:
    mask = (y == group)
    ax_p.scatter(
        scores[mask, 0], scores[mask, 1],
        c=COLORS[group], label=LABELS[group],
        alpha=0.80, s=100,
        edgecolors='white', linewidth=0.5,
        zorder=3
    )
    confidence_ellipse(
        scores[mask, 0], scores[mask, 1], ax_p,
        n_std=2.0,
        edgecolor=COLORS[group],
        facecolor='none',
        linewidth=2.0,
        linestyle='-',
        zorder=2
    )

ax_p.set_xlabel('Component 1', fontsize=FS_MD, labelpad=10)
ax_p.set_ylabel('Component 2', fontsize=FS_MD, labelpad=10)

ax_p.legend(
    facecolor='white', edgecolor='#CCCCCC',
    framealpha=1.0, fontsize=FS_SM,
    markerscale=1.5, loc='upper right'
)

# R²Y / Q² 텍스트 박스
stats_text = (
    f"$R^2Y$ = {r2y:.3f}\n"
    f"$Q^2$  = {Q2:.3f}\n"
    "5-fold CV"
)
ax_p.text(
    0.03, 0.03, stats_text,
    transform=ax_p.transAxes,
    fontsize=FS_SM,
    verticalalignment='bottom',
    horizontalalignment='left',
    bbox=dict(
        boxstyle='round,pad=0.5',
        facecolor='white',
        edgecolor='#CCCCCC',
        alpha=0.92
    )
)

ax_p.grid(True, linestyle='--', alpha=0.30)

# 패널 레이블 B
ax_p.text(-0.10, 1.04, 'B',
          transform=ax_p.transAxes,
          fontsize=FS_LG + 4, fontweight='bold',
          va='bottom', ha='left')

# ════════════════════════════════════════════════════════════
# 5. 저장
# ════════════════════════════════════════════════════════════
plt.tight_layout()

plt.savefig('Fig1_Volcano_PLSDA_labelled.tiff',
            dpi=600, format='tiff',
            bbox_inches='tight',
            pil_kwargs={'compression': 'tiff_lzw'})
plt.savefig('Fig1_Volcano_PLSDA_labelled.png',
            dpi=200, bbox_inches='tight')
plt.close()


# ════════════════════════════════════════════════════════════
# 6. Supplementary volcano: previously reported circulating markers (Supplemental Table S18)
# ════════════════════════════════════════════════════════════
PUBLISHED = {'IL6': ('IL-6', (2.35, 1.9)), 'RARRES2': ('RARRES2', (0.0, 9.9)), 'DLK1': ('DLK1', (2.55, 3.6)),
             'AGRP': ('AgRP', (2.75, 7.4)), 'APOA4': ('ApoA4', (0.35, 7.3))}
fig, ax = plt.subplots(figsize=(10, 8), facecolor='white')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
ax.tick_params(colors='black', labelsize=FS_SM)
ax.scatter(non_sig['log2FC'], non_sig['log_p'], c='grey', alpha=0.30, s=15, label='Non-significant', zorder=2)
ax.scatter(sig_up['log2FC'], sig_up['log_p'], c='#C44E52', alpha=0.65, s=25, label='Up-regulated', zorder=3)
ax.scatter(sig_down['log2FC'], sig_down['log_p'], c='#4C72B0', alpha=0.65, s=25, label='Down-regulated', zorder=3)
ax.axhline(-np.log10(0.05), color='black', linestyle='--', lw=1.0, alpha=0.7)
ax.axvline(0.58, color='black', linestyle=':', lw=1.0, alpha=0.7); ax.axvline(-0.58, color='black', linestyle=':', lw=1.0, alpha=0.7)
for g, (name, (tx, ty)) in PUBLISHED.items():
    r = res_df[res_df['Protein'] == g].iloc[0]
    ax.scatter(r['log2FC'], r['log_p'], s=90, facecolor='none', edgecolor='black', linewidth=1.8, zorder=6)
    ax.annotate(name, xy=(r['log2FC'], r['log_p']), xytext=(tx, ty), fontsize=FS_SM, fontweight='bold', ha='center', va='center',
                arrowprops=dict(arrowstyle='-', color='black', lw=1.0, shrinkA=2, shrinkB=6), zorder=7)
ax.set_xlabel('Log₂ (Fold Change)', fontsize=FS_MD, labelpad=10); ax.set_ylabel('−Log₁₀ (P-value)', fontsize=FS_MD, labelpad=10)
leg = ax.legend(loc='upper right', fontsize=FS_SM, markerscale=1.8, frameon=True, facecolor='white', edgecolor='#CCCCCC')
for lh in leg.legend_handles: lh.set_alpha(1.0)
ax.grid(True, linestyle='--', alpha=0.30)
plt.tight_layout()
plt.savefig('FigS_Volcano_published_markers.tiff', dpi=600, format='tiff', bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
plt.savefig('FigS_Volcano_published_markers.png', dpi=200, bbox_inches='tight')
plt.close()

coords = res_df[res_df['Protein'].isin(list(PANEL) + list(PUBLISHED))].copy()
coords['class'] = np.where(coords.index.isin(sig_up.index), 'up', np.where(coords.index.isin(sig_down.index), 'down', 'ns'))
coords.to_csv('volcano_label_coordinates.csv', index=False)
print(coords.round(4).to_string(index=False))
