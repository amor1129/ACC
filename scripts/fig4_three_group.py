"""Figure 4 (three-group comparison) redrawn with ELISA concentrations as log2(ng/mL + 1).

Manuscript item: Figure 4 (NFA vs ACC without overt hormone excess vs hormonally active ACC).
ELISA panels A-C: log2(x + 1). Steroid panels D-I: age- and sex-adjusted residuals of the log10 values
(ACC_plasma_log10_residual_adjusted.csv), as in the published figure; the tests are rank-based
(Kruskal-Wallis, Mann-Whitney with Bonferroni x3), so the scale does not affect any P value.
Usage: python fig4_three_group.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec, matplotlib.patches as mpatches
from scipy import stats
import warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
DATA, HERE = data_dir(), out_dir()
ELISA_FILE = DATA / 'NF_subset_inputs' / 'ELISA_deid.csv'
STEROID_FILE = DATA / 'ACC_plasma_log10_residual_adjusted.csv'
CLINICAL_FILE = DATA / 'ACC_S_F_clean.csv'
el = pd.read_csv(ELISA_FILE)
for col in ['FAP_avg','SNCA_avg','S100A12_avg','PSG1_avg']:
    el[col] = pd.to_numeric(el[col], errors='coerce')
el['rn']    = pd.to_numeric(el['RN'], errors='coerce')
el['Group'] = el['Label'].apply(lambda x: 1 if str(x).startswith('ACC') else 0)

# log2(x + 1); zero readings (SNCA) become 0
el['FAP_log']     = np.log2(el['FAP_avg'] + 1)
el['SNCA_log']    = np.log2(el['SNCA_avg'] + 1)
el['S100A12_log'] = np.log2(el['S100A12_avg'] + 1)

# ── 스테로이드 로딩 ───────────────────────────────────────────
st = pd.read_csv(STEROID_FILE)
STEROID_COLS = [
    '11-deoxyF', 'P5-S', '20a-DHF/20a-DHE',
    'DHEA-S/ P5-S', 'F/11-deoxyF', 'F/E'
]

# ── 임상 데이터 로딩 ──────────────────────────────────────────
cl = pd.read_csv(CLINICAL_FILE)
cl = cl.rename(columns={'death ': 'death'})  # 끝 공백 제거

CLINICAL_KEEP = [
    'rn','ACC','code','sex','age','bmi','HTN','DM','DL',
    'image_site','size','hormone',
    'pra','pac','arr','acth','cort','odst1','dheas',
    'T','N','M','stage','Weiss_score','Ki67','Mitotic_counts',
    'rec','rec_state','fu_state','death'
]
cl_sub = cl[[c for c in CLINICAL_KEEP if c in cl.columns]].copy()

# ── rn 기반 3-way merge ───────────────────────────────────────
ELISA_KEEP   = ['rn','Group','FAP_log','SNCA_log','S100A12_log']
STEROID_KEEP = ['rn'] + STEROID_COLS

merged = (
    el[ELISA_KEEP]
    .merge(st[STEROID_KEEP], on='rn', how='inner')
    .merge(cl_sub,           on='rn', how='inner')
)
if 'ACC' in merged.columns:
    merged = merged.drop(columns=['ACC'])

# ── 3개 그룹 정의 ─────────────────────────────────────────────
merged['group3'] = 'ACC_NFAI'
merged.loc[merged['Group'] == 0, 'group3'] = 'NFA'
merged.loc[
    (merged['Group'] == 1) &
    (merged['hormone'].isin(['cortisol', 'aldosterone'])),
    'group3'
] = 'ACC_Functional'

print('그룹별 n:')
print(merged['group3'].value_counts())
print(f'\nMerged shape: {merged.shape}')

##### CELL 10
ELISA_VARS   = ['FAP_log', 'SNCA_log', 'S100A12_log']
STEROID_VARS = STEROID_COLS
ALL_VARS     = ELISA_VARS + STEROID_VARS

GROUPS    = ['NFA', 'ACC_NFAI', 'ACC_Functional']
PAIR_KEYS = [
    ('NFA', 'ACC_NFAI'),
    ('NFA', 'ACC_Functional'),
    ('ACC_NFAI', 'ACC_Functional'),
]

g_data = {g: merged[merged['group3'] == g] for g in GROUPS}

def sig_label(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

# 통계 결과 저장
stat_results = {}
print(f"{'Variable':<22} {'KW p':>8}  "
      f"{'NFA-NFAI':>10} {'NFA-Func':>10} {'NFAI-Func':>10}")
print('-' * 68)

for var in ALL_VARS:
    vals = [g_data[g][var].dropna().values for g in GROUPS]
    _, p_kw = stats.kruskal(*vals)

    pw = {}
    for g1, g2 in PAIR_KEYS:
        v1 = g_data[g1][var].dropna().values
        v2 = g_data[g2][var].dropna().values
        _, p = stats.mannwhitneyu(v1, v2, alternative='two-sided')
        pw[(g1, g2)] = min(p * 3, 1.0)  # Bonferroni ×3, cap at 1.0

    stat_results[var] = {'kw_p': p_kw, 'pw': pw}

    print(f"{var:<22} {p_kw:>8.4f}  "
          f"{pw[('NFA','ACC_NFAI')]:>10.4f} "
          f"{pw[('NFA','ACC_Functional')]:>10.4f} "
          f"{pw[('ACC_NFAI','ACC_Functional')]:>10.4f}")
# ── 색상 설정 ─────────────────────────────────────────────────
C_NFA  = '#378ADD';  E_NFA  = '#1A5FA8'
C_NFAI = '#9B59B6';  E_NFAI = '#6C3483'
C_FUNC = '#D85A30';  E_FUNC = '#A0380E'

G_COLORS = [C_NFA,  C_NFAI,  C_FUNC]
G_EDGES  = [E_NFA,  E_NFAI,  E_FUNC]
G_LABELS = ['NFA\n(n=53)', 'ACC-NFAI\n(n=29)', 'ACC-Func\n(n=24)']

ELISA_TITLES   = ['FAP', 'SNCA', 'S100A12']
ELISA_YLABELS  = [
    'log\u2082(FAP+1)\n(ng/mL)',
    'log\u2082(SNCA+1)\n(ng/mL)',
    'log\u2082(S100A12+1)\n(ng/mL)'
]
STEROID_TITLES = [
    '11-deoxyF', 'P5-S', '20a-DHF/20a-DHE',
    'DHEA-S/P5-S', 'F/11-deoxyF', 'F/E'
]
STEROID_YLABELS = ['Age/sex-adj.\nlog\u2081\u2080'] * 6

ALL_VARS_PLOT = ELISA_VARS + STEROID_VARS
ALL_TITLES    = ELISA_TITLES + STEROID_TITLES
ALL_YLABELS   = ELISA_YLABELS + STEROID_YLABELS
PANEL_LETTERS = list('ABCDEFGHI')

# ── Figure 생성 ───────────────────────────────────────────────
plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'font.size':         8,
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.linewidth':    0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

fig = plt.figure(figsize=(14, 14))
gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

panel_positions = [
    (0,0),(0,1),(0,2),
    (1,0),(1,1),(1,2),
    (2,0),(2,1),(2,2),
]

for panel_i, ((row, col), var, title, ylabel) in enumerate(
    zip(panel_positions, ALL_VARS_PLOT, ALL_TITLES, ALL_YLABELS)
):
    ax = fig.add_subplot(gs[row, col])
    data_list = [g_data[g][var].dropna().values for g in GROUPS]

    # Boxplot
    bp = ax.boxplot(
        data_list, positions=[0, 1, 2], widths=0.45,
        patch_artist=True,
        medianprops=dict(color='white', linewidth=2.0),
        whiskerprops=dict(linewidth=0.8, color='#555555'),
        capprops=dict(linewidth=0.8, color='#555555'),
        flierprops=dict(marker='o', markersize=2.5, alpha=0.3),
        boxprops=dict(linewidth=0.8),
    )
    for patch, fc, ec in zip(bp['boxes'], G_COLORS, G_EDGES):
        patch.set_facecolor(fc + 'AA')
        patch.set_edgecolor(ec)

    # Jitter
    np.random.seed(panel_i)
    for xi, (vals, fc) in enumerate(zip(data_list, G_COLORS)):
        jitter = np.random.normal(0, 0.07, len(vals))
        ax.scatter(xi + jitter, vals, color=fc, s=12,
                   alpha=0.55, zorder=3, edgecolors='none')

    # Significance brackets (유의한 쌍만 표시)
    pw = stat_results[var]['pw']
    y_vals_all = np.concatenate(data_list)
    y_max   = np.max(y_vals_all)
    y_min   = np.min(y_vals_all)
    y_range = y_max - y_min
    step    = y_range * 0.13
    bracket_y = y_max + step * 0.5

    bracket_specs = [
        (0, 1, ('NFA', 'ACC_NFAI')),
        (0, 2, ('NFA', 'ACC_Functional')),
        (1, 2, ('ACC_NFAI', 'ACC_Functional')),
    ]
    drawn = 0
    for x1, x2, key in bracket_specs:
        p_val = pw[key]
        slbl  = sig_label(p_val)
        if slbl == 'ns':
            continue
        bry = bracket_y + drawn * step
        ax.plot([x1, x1, x2, x2],
                [bry, bry + step*0.15, bry + step*0.15, bry],
                lw=0.8, color='black')
        ax.text((x1 + x2) / 2, bry + step*0.18, slbl,
                ha='center', va='bottom', fontsize=8, fontweight='bold')
        drawn += 1

    # KW p 표기
    p_kw   = stat_results[var]['kw_p']
    kw_str = f'KW: {sig_label(p_kw)}'
    ax.text(0.98, 0.02, kw_str, transform=ax.transAxes,
            ha='right', va='bottom', fontsize=7, color='#666666')

    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(G_LABELS, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.set_xlim(-0.6, 2.6)

    title_color = '#185FA5' if row == 0 else '#6C3483'
    ax.set_title(title, fontsize=10, fontweight='bold', color=title_color)
    ax.text(-0.15, 1.06, PANEL_LETTERS[panel_i] + '.',
            transform=ax.transAxes, fontsize=11, fontweight='bold')

# 범례
legend_patches = [
    mpatches.Patch(facecolor=C_NFA  + 'AA', edgecolor=E_NFA,  label='NFA (n=53)'),
    mpatches.Patch(facecolor=C_NFAI + 'AA', edgecolor=E_NFAI, label='ACC-NFAI (n=29)'),
    mpatches.Patch(facecolor=C_FUNC + 'AA', edgecolor=E_FUNC, label='ACC-Functional (n=24)'),
]
fig.legend(handles=legend_patches, loc='lower center',
           ncol=3, fontsize=9, frameon=False,
           bbox_to_anchor=(0.5, -0.01))

plt.savefig(HERE / 'Fig4_three_group.tiff', dpi=600, bbox_inches='tight', pil_kwargs={'compression': 'tiff_lzw'})
plt.savefig(HERE / 'Fig4_three_group.png', dpi=300, bbox_inches='tight')
print('saved')
