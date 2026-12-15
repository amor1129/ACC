"""Fully nested cross-validation of the protein, steroid and combined models (ACC vs NFA).

Every outcome-dependent step is repeated inside each outer training fold:
  proteins  median imputation, MAD filter, limma (age, sex, centre), FDR < 0.05 and |FC| > 1.5,
            plasma-detectability filter, five-algorithm selection, two-up / two-down constraint
  steroids  residualisation for age, sex and centre (estimated in the training fold), Mann-Whitney FDR < 0.05 and VIP > 1,
            five-algorithm voting (selected by at least three)
  models    L2 logistic regression (C = 1) on standardised inputs
Outer loop: pair-grouped 5-fold cross-validation, repeated REPS times (default 20).
For comparison, the same folds are used for panel-conditional cross-validation with the
panels fixed (FAP, SNCA, S100A12, PSG1 and the six steroid markers).

2026-12-11 revision (TAE R1, Supplemental Table S5): steroid residualisation uses age, sex and
centre, estimated in each training fold (default); 'agesex' gives the age + sex sensitivity analysis.
The protein limma model uses age, sex and centre.
AGES=clean (default) replaces the ages of HB00014631.csv with those of ACC_S_F_clean.csv
(three samples differ); AGES=orig keeps HB00014631.csv ages.

Manuscript item: Supplemental Table S5 (and Supplemental Figure S1, schematic).
Reported values (20 repeats, clean ages, steroids age + sex + centre): fully nested / panel-conditional AUC
combined 0.933 / 0.952, protein 0.926 / 0.964, steroid 0.868 / 0.869.
Usage:  python nested_cv.py [DATA_DIR] [OUT_DIR] [REPS] [clean|orig] [agesex|agesexcentre]
DATA_DIR must contain HB00014631.csv, ACC_plasma_log2.csv, ACC_S_F_clean.csv,
  Blood_immunoassay.csv, blood_ms_concentration.tsv
Outputs (OUT_DIR): nested_cv_<tag>.xlsx and the per-repeat cache _nested_cache_<tag>/
Packages: numpy, pandas, scipy, statsmodels, scikit-learn, boruta, openpyxl
Run time: about 50 s per repeat on two cores (about 16 min for 20 repeats). Finished
repeats are cached, so an interrupted run resumes where it stopped.

Notes: the protein layer uses Olink NPX (ELISA exists only for three preselected proteins).
limma is re-implemented in Python without duplicateCorrelation. Each of the five algorithms
is applied once per training fold (no 50-fold subsampling inside the folds). Values below
the limit of quantification were imputed before this script and are not re-imputed in folds.
"""
import os
import sys
import time
import pickle
import pathlib
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from scipy import stats, special
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from boruta import BorutaPy

warnings.filterwarnings('ignore')
if not hasattr(np, 'int'):            # boruta still uses the removed numpy aliases
    np.int, np.float, np.bool = int, float, bool

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
DATA, HERE = data_dir(), out_dir()
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 20
AGES = sys.argv[4] if len(sys.argv) > 4 else 'clean'
SCOV = sys.argv[5] if len(sys.argv) > 5 else 'agesexcentre'   # 'agesex': sensitivity analysis
TAG = AGES if SCOV == 'agesexcentre' else f'{AGES}_{SCOV}'
SEED = 42
OUT = HERE / f'_nested_cache_{TAG}'
OUT.mkdir(exist_ok=True)
PANEL_PROT = ['FAP', 'SNCA', 'S100A12', 'PSG1']
PANEL_STER = ['11-deoxyF', 'P5-S', 'F/11-deoxyF', 'F/E', 'DHEA-S/ P5-S', '20a-DHF/20a-DHE']

# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
npx = pd.read_csv(DATA / 'HB00014631.csv')
start = npx.columns.get_loc('ESYT2')
prot_all = [c for c in npx.columns[start:] if not c.startswith('Unnamed') and c != 'hormone']
st = pd.read_csv(DATA / 'ACC_plasma_log2.csv').set_index('rn').loc[npx.Sample]
SFEAT = st.columns[st.columns.get_loc('BMI') + 1:].tolist()        # 47 analytes and ratios
ms = pd.read_csv(DATA / 'blood_ms_concentration.tsv', sep='\t')
ms.columns = ['Gene', 'ENSG', 'conc']
conc = pd.to_numeric(ms.conc.astype(str).str.strip(), errors='coerce')
conc.index = ms.Gene.str.strip()
conc = conc[~conc.index.duplicated()]
im = set(pd.read_csv(DATA / 'Blood_immunoassay.csv', encoding='utf-8-sig')['gene'].str.strip())
# plasma-detectable: listed in the immunoassay file, or MS concentration above 1e7 pg/L
plasma = np.array([(g in im) or (conc.get(g, 0) > 1e7) for g in prot_all])

PX = npx[prot_all].values.astype(float)
SX = st[SFEAT].values.astype(float)
y = (npx.Group == 'ACC').astype(int).values
grp = npx['Pair.ID'].values
if AGES == 'clean':
    _c = pd.read_csv(DATA / 'ACC_S_F_clean.csv', encoding='utf-8-sig').set_index('rn')['age']
    _new = _c.reindex(npx.Sample).values.astype(float)
    assert not np.isnan(_new).any()
    print('ages replaced:', int((npx.Age.values != _new).sum()))
    npx['Age'] = _new
COV = np.column_stack([npx.Age.values.astype(float), (npx.Sex == 2).astype(float).values,
                       (npx.Center == 'SNUH').astype(float).values])
COV_S = COV[:, :2] if SCOV == 'agesex' else COV                   # steroid residualisation covariates
print(f'{len(y)} participants ({int(y.sum())} ACC), {len(prot_all)} proteins '
      f'({int(plasma.sum())} plasma-detectable), {len(SFEAT)} steroid variables')


# ----------------------------------------------------------------------------
# 2. Building blocks
# ----------------------------------------------------------------------------
def trigamma_inverse(x):
    v = 0.5 + 1 / x
    for _ in range(50):
        tri = special.polygamma(1, v)
        dif = tri * (1 - tri / x) / special.polygamma(2, v)
        v += dif
        if abs(-dif / v) < 1e-8:
            break
    return v


def limma(Y, X, coef=1):
    """Linear model with empirical Bayes moderated t (complete data). Returns logFC, t, FDR."""
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ X.T @ Y
    R = Y - X @ B
    d = X.shape[0] - X.shape[1]
    s2 = (R ** 2).sum(0) / d
    e = np.log(s2) - special.digamma(d / 2) + np.log(d / 2)
    em = e.mean()
    evar = ((e - em) ** 2).sum() / (len(e) - 1) - special.polygamma(1, d / 2)
    if evar > 0:
        d0 = 2 * trigamma_inverse(evar)
        s02 = np.exp(em + special.digamma(d0 / 2) - np.log(d0 / 2))
        s2_post, df = (d0 * s02 + d * s2) / (d0 + d), d0 + d
        t = B[coef] / (np.sqrt(XtXi[coef, coef]) * np.sqrt(s2_post))
        p = 2 * stats.t.sf(np.abs(t), df)
    else:
        t = B[coef] / (np.sqrt(XtXi[coef, coef]) * np.sqrt(np.exp(em)))
        p = 2 * stats.norm.sf(np.abs(t))
    return B[coef], t, multipletests(p, method='fdr_bh')[1]


def vip(X, yv):
    pls = PLSRegression(n_components=2).fit(X, yv)
    t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
    ss = (t ** 2).sum(0) * (q ** 2).sum(0)
    return np.sqrt(w.shape[0] * ((w ** 2) * ss).sum(1) / ss.sum())


def select_proteins(A, ytr, logfc, tstat, n_select=10):
    """Five algorithms vote; the panel is the two best up- and two best down-regulated candidates."""
    k = A.shape[1]
    votes = np.zeros(k)
    votes += (LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=3,
                                   max_iter=3000, n_jobs=-1).fit(A, ytr).coef_[0] != 0)
    votes += SelectKBest(f_classif, k=min(n_select, k)).fit(A, ytr).get_support()
    try:
        b = BorutaPy(RandomForestClassifier(n_estimators='auto', max_depth=5, n_jobs=-1, random_state=42),
                     n_estimators='auto', max_iter=20, random_state=42)
        b.fit(A, ytr)
        votes += b.support_
    except Exception:
        pass
    votes += RFE(RandomForestClassifier(n_estimators=100, random_state=42),
                 n_features_to_select=min(n_select, k), step=10).fit(A, ytr).support_
    votes += (LinearSVC(penalty='l1', dual=False, max_iter=3000, random_state=42, C=1).fit(A, ytr).coef_[0] != 0)
    order = np.lexsort((-np.abs(tstat), -votes))          # most votes first, ties broken by |t|
    up = [i for i in order if logfc[i] > 0][:2]
    down = [i for i in order if logfc[i] < 0][:2]
    sel = up + down
    if len(sel) < 4:
        sel += [i for i in order if i not in sel][:4 - len(sel)]
    return sel, len(up)


def select_steroids(A, ytr):
    """Stage 1: FDR < 0.05 and VIP > 1. Stage 2: selected by at least three of five algorithms."""
    p = [mannwhitneyu(A[ytr == 0, i], A[ytr == 1, i])[1] for i in range(A.shape[1])]
    padj = multipletests(p, method='fdr_bh')[1]
    s1 = np.where((padj < 0.05) & (vip(A, ytr) > 1.0))[0]
    if len(s1) < 2:
        s1 = np.argsort(p)[:2]
    X1 = A[:, s1]
    wt = np.zeros(len(s1))
    wt += (LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=2000).fit(X1, ytr).coef_.ravel() != 0)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X1, ytr)
    wt += (rf.feature_importances_ > rf.feature_importances_.mean())
    wt += RFE(RandomForestClassifier(n_estimators=50, random_state=42), n_features_to_select=min(10, len(s1))).fit(X1, ytr).support_
    wt += (LinearSVC(penalty='l1', dual=False, max_iter=2000, random_state=42).fit(X1, ytr).coef_.ravel() != 0)
    cr = np.array([abs(np.corrcoef(X1[:, i], ytr)[0, 1]) for i in range(len(s1))])
    wt += (cr > np.nanmedian(cr))
    sel = s1[wt >= 3]
    return sel if len(sel) else s1


def fit_predict(Atr, ytr, Ate):
    sc = StandardScaler().fit(Atr)
    return LogisticRegression(C=1, max_iter=2000).fit(sc.transform(Atr), ytr).predict_proba(sc.transform(Ate))[:, 1]


def preprocess(tr):
    """Fold-specific preprocessing: protein imputation and steroid residualisation fitted on the training fold."""
    P = np.where(np.isnan(PX), np.nanmedian(PX[tr], axis=0), PX)
    Xc = np.column_stack([np.ones(len(y)), COV_S])
    S = SX - Xc @ np.linalg.lstsq(Xc[tr], SX[tr], rcond=None)[0]
    return P, S


def nested_repeat(seed):
    oof = {k: np.zeros(len(y)) for k in ['protein', 'steroid', 'combined']}
    pc, sc, ncand, nup, nster = Counter(), Counter(), [], [], []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(PX, y, grp):
        P, S = preprocess(tr)
        # proteins
        mad = np.median(np.abs(P[tr] - np.median(P[tr], axis=0)), axis=0)
        keep = mad > np.quantile(mad, 0.10)
        Xd = np.column_stack([np.ones(len(tr)), y[tr].astype(float), COV[tr]])
        lfc, tt, fdr = limma(P[tr][:, keep], Xd)
        idx = np.where(keep)[0]
        cand = idx[(fdr < 0.05) & (np.abs(lfc) > np.log2(1.5)) & plasma[idx]]
        cm = np.isin(idx, cand)
        A = StandardScaler().fit_transform(P[tr][:, cand])
        sel, k_up = select_proteins(A, y[tr], lfc[cm], tt[cm])
        psel = cand[sel]
        ncand.append(len(cand)); nup.append(k_up); pc.update(prot_all[i] for i in psel)
        # steroids
        ssel = select_steroids(StandardScaler().fit_transform(S[tr]), y[tr])
        nster.append(len(ssel)); sc.update(SFEAT[i] for i in ssel)
        # models
        oof['protein'][te] = fit_predict(P[tr][:, psel], y[tr], P[te][:, psel])
        oof['steroid'][te] = fit_predict(S[tr][:, ssel], y[tr], S[te][:, ssel])
        oof['combined'][te] = fit_predict(np.hstack([P[tr][:, psel], S[tr][:, ssel]]), y[tr],
                                          np.hstack([P[te][:, psel], S[te][:, ssel]]))
    return dict(oof=oof, prot_counts=pc, ster_counts=sc, ncand=ncand, nup=nup, nster=nster)


def boot_diff(p1, p2, B=4000, seed=42):
    """Patient-level bootstrap of the AUC difference between two sets of out-of-fold probabilities."""
    rng = np.random.RandomState(seed)
    d = []
    for _ in range(B):
        i = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d)
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), 2 * min((d <= 0).mean(), (d >= 0).mean())


# ----------------------------------------------------------------------------
# 3. Fully nested cross-validation (cached per repeat)
# ----------------------------------------------------------------------------
t0 = time.time()
R = []
for r in range(REPS):
    f = OUT / f'rep{r:02d}.pkl'
    if f.exists():
        R.append(pickle.load(open(f, 'rb')))
        continue
    res = nested_repeat(SEED + r)
    pickle.dump(res, open(f, 'wb'))
    R.append(res)
    print(f'repeat {r + 1}/{REPS} ({time.time() - t0:.0f} s):',
          {k: round(roc_auc_score(y, v), 3) for k, v in res['oof'].items()}, flush=True)

MODELS = ['protein', 'steroid', 'combined']
oof = {k: np.vstack([r['oof'][k] for r in R]) for k in MODELS}
nested = {k: [roc_auc_score(y, v[j]) for j in range(len(R))] for k, v in oof.items()}
for k in MODELS:
    print(f'fully nested {k}: {np.mean(nested[k]):.3f} (SD {np.std(nested[k]):.3f})')
mean_p = {k: v.mean(0) for k, v in oof.items()}
comparisons = []
for a, b in [('combined', 'protein'), ('combined', 'steroid'), ('protein', 'steroid')]:
    d, lo, hi, p = boot_diff(mean_p[a], mean_p[b])
    comparisons.append(dict(comparison=f'{a} vs {b}', AUC_difference=d, CI_low=lo, CI_high=hi, P=p))
    print(f'{a} vs {b}: difference {d:.3f} (95% CI {lo:.3f} to {hi:.3f}), P = {p:.3f}')

n_folds = 5 * len(R)
pc, sc, ncand, nster = Counter(), Counter(), [], []
for r in R:
    pc.update(r['prot_counts']); sc.update(r['ster_counts']); ncand += r['ncand']; nster += r['nster']
prot_freq = (pd.Series(pc) / n_folds).sort_values(ascending=False)
ster_freq = (pd.Series(sc) / n_folds).sort_values(ascending=False)
print(f'candidate proteins per fold: median {np.median(ncand):.0f} (range {min(ncand)}-{max(ncand)}); '
      f'steroids selected per fold: median {np.median(nster):.0f} (range {min(nster)}-{max(nster)})')
print('protein reselection:', prot_freq.head(10).round(2).to_dict())
print('steroid reselection:', ster_freq.head(10).round(2).to_dict())

# ----------------------------------------------------------------------------
# 4. Panel-conditional cross-validation on the same folds
# ----------------------------------------------------------------------------
P4 = [prot_all.index(g) for g in PANEL_PROT]
S6 = [SFEAT.index(s) for s in PANEL_STER]
fixed = {k: np.zeros((len(R), len(y))) for k in MODELS}
for r in range(len(R)):
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(PX, y, grp):
        P, S = preprocess(tr)
        fixed['protein'][r, te] = fit_predict(P[tr][:, P4], y[tr], P[te][:, P4])
        fixed['steroid'][r, te] = fit_predict(S[tr][:, S6], y[tr], S[te][:, S6])
        fixed['combined'][r, te] = fit_predict(np.hstack([P[tr][:, P4], S[tr][:, S6]]), y[tr],
                                               np.hstack([P[te][:, P4], S[te][:, S6]]))
cond = {k: [roc_auc_score(y, v[j]) for j in range(len(R))] for k, v in fixed.items()}
mean_f = {k: v.mean(0) for k, v in fixed.items()}
for a, b in [('combined', 'protein'), ('combined', 'steroid'), ('protein', 'steroid')]:
    d, lo, hi, p = boot_diff(mean_f[a], mean_f[b])
    comparisons.append(dict(comparison=f'panel-conditional {a} vs {b}', AUC_difference=d, CI_low=lo, CI_high=hi, P=p))
    print(f'panel-conditional {a} vs {b}: difference {d:.3f} (95% CI {lo:.3f} to {hi:.3f}), P = {p:.3f}')
for k in MODELS:
    print(f'mean-probability AUC {k}: nested {roc_auc_score(y, mean_p[k]):.3f}, conditional {roc_auc_score(y, mean_f[k]):.3f}')
rows = []
for k in MODELS:
    rows.append(dict(model=k, fully_nested_AUC=np.mean(nested[k]), fully_nested_SD=np.std(nested[k]),
                     panel_conditional_AUC=np.mean(cond[k]), panel_conditional_SD=np.std(cond[k]),
                     optimism=np.mean(cond[k]) - np.mean(nested[k])))
    print(f'panel-conditional {k}: {np.mean(cond[k]):.3f} (SD {np.std(cond[k]):.3f}), '
          f'optimism {np.mean(cond[k]) - np.mean(nested[k]):+.3f}')

# ----------------------------------------------------------------------------
# 5. Output
# ----------------------------------------------------------------------------
with pd.ExcelWriter(HERE / f'nested_cv_{TAG}.xlsx') as w:
    pd.DataFrame(rows).to_excel(w, sheet_name='AUC', index=False)
    pd.DataFrame(comparisons).to_excel(w, sheet_name='model_comparisons', index=False)
    prot_freq.rename('reselection_frequency').to_frame().to_excel(w, sheet_name='protein_reselection')
    ster_freq.rename('reselection_frequency').to_frame().to_excel(w, sheet_name='steroid_reselection')
    pd.DataFrame(dict(ncand=ncand, nster=nster, nup=sum([r['nup'] for r in R], []))).describe().to_excel(w, sheet_name='per_fold_counts')
print(f"saved {HERE / f'nested_cv_{TAG}.xlsx'}")
