"""Protein stability selection with the settings stated in the original Methods
(correlation-based feature selection, Boruta maxRuns = 500).

COMPARISON / SENSITIVITY IMPLEMENTATION, NOT THE CODE THAT DERIVED THE FINAL PANEL.
The final panel (Supplemental Table S3) was derived with ACC_final.ipynb cell 33: a univariable
ANOVA F filter (SelectKBest, k = 10) in place of CFS and BorutaPy with max_iter = 20.
This script was written on 2026-12-11 to check how the selection frequencies change under the
Methods settings. CFS is Hall's (1999) merit with Pearson correlations and a best-first forward search
that stops after 5 non-improving expansions, implemented here because the original CFS tool was not recorded.
All other algorithms, the 50 stratified 80% subsamples (random_state = i) and the averaging are as in cell 33.

Input : FC15_80DEP_NPx.csv (79 differentially abundant proteins, columns Sample, Group, Pair.ID, proteins)
Result (2026-12-11): FAP 0.90, PSG1 0.78, S100A12 0.73, ENO3 0.69, CA3 0.66, PRDX1 0.64, CPB1 0.62,
AK1 0.59, SNCA 0.58, CCL21 0.56 (see stab_methods.csv, compare_top15.csv).
usage: python protein_stability_methods_settings.py DATA_CSV OUT_CSV
"""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegressionCV
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.utils import resample
from boruta import BorutaPy
warnings.filterwarnings('ignore')
np.int = int; np.float = float; np.bool = bool   # BorutaPy uses removed numpy aliases

path, out = sys.argv[1], sys.argv[2]
mode = 'methods'   # fixed: CFS + Boruta maxRuns 500
df = pd.read_csv(path)
X = df.drop(columns=[c for c in ['Sample', 'Group', 'Pair.ID', 'Center', 'Sex', 'Age'] if c in df.columns])
y = LabelEncoder().fit_transform(df['Group'])
names = X.columns.tolist()
Xs = pd.DataFrame(StandardScaler().fit_transform(X), columns=names)


def cfs(Xv, yv, max_fails=5):
    """Correlation-based feature selection (Hall 1999): best-first forward search maximising
    merit = k*mean|r_cf| / sqrt(k + k(k-1)*mean|r_ff|); Pearson correlations; stops after
    max_fails consecutive non-improving expansions (Weka default)."""
    rcf = np.abs([np.corrcoef(Xv[:, j], yv)[0, 1] for j in range(Xv.shape[1])])
    rff = np.abs(np.corrcoef(Xv, rowvar=False))
    def merit(S):
        k = len(S)
        if k == 1: return rcf[S[0]]
        sub = rff[np.ix_(S, S)]
        mff = (sub.sum() - k) / (k * (k - 1))
        return k * rcf[S].mean() / np.sqrt(k + k * (k - 1) * mff)
    best, best_m, fails, S = [], 0.0, 0, []
    while fails < max_fails:
        cand = [j for j in range(Xv.shape[1]) if j not in S]
        if not cand: break
        ms = [merit(S + [j]) for j in cand]
        j = cand[int(np.argmax(ms))]; S = S + [j]
        if max(ms) > best_m + 1e-12:
            best, best_m, fails = list(S), max(ms), 0
        else:
            fails += 1
    return best


def run(Xsub, ysub):
    sel = {a: np.zeros(len(names)) for a in ['ElasticNet', 'CFS', 'Boruta', 'RFE', 'SVM']}
    en = LogisticRegressionCV(penalty='elasticnet', solver='saga', l1_ratios=[0.1, 0.5, 0.9], cv=3,
                              max_iter=3000, n_jobs=-1).fit(Xsub, ysub)
    sel['ElasticNet'][en.coef_[0] != 0] = 1
    if mode == 'code':
        sel['CFS'][SelectKBest(f_classif, k=10).fit(Xsub, ysub).get_support()] = 1
    else:
        sel['CFS'][cfs(Xsub.values, ysub)] = 1
    rf = RandomForestClassifier(max_depth=5, n_jobs=-1, random_state=42)
    b = BorutaPy(rf, n_estimators='auto', max_iter=20 if mode == 'code' else 500, random_state=42)
    b.fit(Xsub.values, ysub)
    sel['Boruta'][b.support_] = 1
    sel['RFE'][RFE(RandomForestClassifier(n_estimators=100, random_state=42), n_features_to_select=10,
                   step=10).fit(Xsub, ysub).support_] = 1
    sel['SVM'][LinearSVC(penalty='l1', dual=False, max_iter=3000, random_state=42, C=1).fit(Xsub, ysub).coef_[0] != 0] = 1
    return sel


cnt = {a: np.zeros(len(names)) for a in ['ElasticNet', 'CFS', 'Boruta', 'RFE', 'SVM']}
for i in range(50):
    Xr, yr = resample(Xs, y, n_samples=int(0.8 * len(Xs)), stratify=y, random_state=i)
    r = run(Xr, yr)
    for a in cnt: cnt[a] += r[a]
    print(i, flush=True)
res = pd.DataFrame({f'{a}_Freq': cnt[a] / 50 for a in cnt}, index=names)
res['Max_Freq'] = res.max(axis=1); res['Average_Freq'] = res.iloc[:, :5].mean(axis=1)
res.sort_values('Average_Freq', ascending=False).to_csv(out)
print(res.sort_values('Average_Freq', ascending=False).head(15).round(2))
