"""Supplemental Figure S7: PCA of the standardised nine-marker profile (n = 104 with complete ELISA).
Inputs as in the release code (tae_common.load_core): ELISA FAP, SNCA, S100A12 as log2(ng/mL + 1);
six panel steroids (log2) residualised for age and sex in the whole cohort (centre NOT removed, since the
point is to see centre structure).
Supplemental Figure S7. Usage: python figS7_pca.py [DATA_DIR] [OUT_DIR] All nine z-scored; PCA on the correlation matrix.
|r| = Pearson (point-biserial) correlation of PC scores with diagnosis (ACC = 1) and centre (SNUH = 1)."""
import sys, pathlib, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir, load_core, PANEL_STER, ELISA3, COVARIATES, residualise
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
HERE = out_dir()
D = load_core(data_dir()); y = D.y.values; snuh = (D.Center == 'SNUH').astype(int).values
rows = []
for name, cov in [('age + sex (reported)', 'agesex'), ('none', None), ('age + sex + centre', 'agesexcentre')]:
    S = D[PANEL_STER].values if cov is None else residualise(D[PANEL_STER].values, D[COVARIATES[cov]].values, np.arange(len(D)))
    Z = StandardScaler().fit_transform(np.column_stack([D[ELISA3].values, S]))
    p = PCA(2).fit(Z); pc = p.transform(Z)
    rows.append(dict(steroid_adjustment=name, n=len(D), PC1_var=p.explained_variance_ratio_[0], PC2_var=p.explained_variance_ratio_[1],
                     PC1_r_diagnosis=abs(pearsonr(pc[:, 0], y)[0]), PC1_r_centre=abs(pearsonr(pc[:, 0], snuh)[0]),
                     PC2_r_diagnosis=abs(pearsonr(pc[:, 1], y)[0]), PC2_r_centre=abs(pearsonr(pc[:, 1], snuh)[0])))
    if cov == 'agesex':
        keep = (pc, p.explained_variance_ratio_, p.components_)
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False))
pc, ev, comp = keep
if np.corrcoef(pc[:, 0], y)[0, 1] < 0: pc[:, 0] *= -1   # ACC to the right, as in the published panel
print('PC1 loadings:', dict(zip(ELISA3 + PANEL_STER, np.round(comp[0], 2))))
R.to_csv(HERE / 'pca_s7_results.csv', index=False)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
for a, lab, (v, names), mk in [(ax[0], '(a)', (y, ['NFA', 'ACC']), ['o', '^']), (ax[1], '(b)', (snuh, ['AMC', 'SNUH']), ['s', 'D'])]:
    for k, (nm, col) in enumerate(zip(names, ['white', '0.25'])):
        m = v == k
        a.scatter(pc[m, 0], pc[m, 1], s=18, marker=mk[k], facecolor=col, edgecolor='black', linewidth=0.5, label=nm)
    a.set_xlabel(f'PC1 ({ev[0]*100:.0f}%)'); a.legend(frameon=False, loc='upper right')
    a.text(-0.12, 1.02, lab, transform=a.transAxes, fontweight='bold', fontsize=11)
ax[0].set_ylabel(f'PC2 ({ev[1]*100:.0f}%)')
fig.tight_layout()
fig.savefig(HERE / 'FigureS7_PCA.tiff', dpi=600, pil_kwargs={'compression': 'tiff_lzw'})
fig.savefig(HERE / 'FigureS7_PCA_preview.png', dpi=120)
