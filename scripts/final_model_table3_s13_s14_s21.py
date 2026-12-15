"""Final combined model and model-level outputs of the revised manuscript (TAE R1, 2026-12-11).

Manuscript items: Table 3 (apparent AUC with DeLong 95% CI, .632+ bootstrap, cross-validated AUC),
Figure 5, Supplemental Tables S13 (net benefit), S14 (calibration), S21 (final model: transformation,
covariate-adjustment coefficients of each steroid, standardisation mean and SD, coefficients, intercept)
and the restricted-cohort Table 2. Steroid markers are adjusted for age, sex and recruiting centre with
coefficients estimated in the training data only (fold or bootstrap sample); the final S21 model is fitted
in the full cohort. The originally submitted values (age + sex adjusted once in the whole cohort) are
also reconstructed for comparison. Model comparisons (pair bootstrap) are also in panel_cv.py.
Usage:  python final_model_table3_s13_s14_s21.py [DATA_DIR] [OUT_DIR]
Output: OUT_DIR/final_model_table3_s13_s14_s21.xlsx
"""
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tae_common import (data_dir, out_dir, load_core, restricted, PANEL_STER, ELISA3, COVARIATES, build_X, fit_predict,
                        pair_grouped_cv, apparent_and_632plus, pair_bootstrap)
DATA, OUT = data_dir(), out_dir()

def delong_ci(y, p):
    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    auc = psi.mean(); v10 = psi.mean(1); v01 = psi.mean(0)
    se = np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n)
    return auc, max(0, auc - 1.96 * se), min(1, auc + 1.96 * se)

def net_benefit(y, p, t):
    n = len(y); tp = ((p >= t) & (y == 1)).sum(); fp = ((p >= t) & (y == 0)).sum()
    return tp / n - fp / n * t / (1 - t)

def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    icpt = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return icpt, slope

def calib_boot(y, p, B=1000, seed=42):
    rng = np.random.RandomState(seed); I, S = [], []
    for _ in range(B):
        i = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[i])) < 2: continue
        try:
            a, b = calib(y[i], p[i]); I.append(a); S.append(b)
        except Exception:
            pass
    return np.percentile(I, [2.5, 97.5]), np.percentile(S, [2.5, 97.5])

MODELS = {'Combined': (ELISA3, PANEL_STER), 'ELISA': (ELISA3, []), 'Steroid': ([], PANEL_STER),
          'Combined without SNCA': (['E_FAP', 'E_S100A12'], PANEL_STER), 'ELISA without SNCA': (['E_FAP', 'E_S100A12'], []),
          'SNCA alone': (['E_SNCA'], [])}
CMPS = [('Combined', 'ELISA'), ('Combined', 'Steroid'), ('ELISA', 'Steroid'),
        ('Combined without SNCA', 'Combined'), ('ELISA without SNCA', 'ELISA')]
D = load_core(DATA)
cohorts = {'full': D, 'restricted': restricted(D)}
SCHEMES = [('full', 'agesexcentre', 'infold'), ('restricted', 'agesexcentre', 'infold'),
           ('full', 'agesex', 'cohort'), ('restricted', 'agesex', 'cohort')]
perf, cmps, oofs, nbrows, calrows = [], [], [], [], []
for cname, covname, adj in SCHEMES:
    M = cohorts[cname]; covs = COVARIATES[covname]; y = M.y.values
    print(f'\n== {cname} n={len(M)} ({y.sum()}/{(y==0).sum()}) steroids {covname} [{adj}]', flush=True)
    P = {}
    for name, (pc, sc) in MODELS.items():
        m, s, Pm = pair_grouped_cv(M, pc, sc, covs, adj); P[name] = Pm
        X = build_X(M, np.arange(len(M)), pc, sc, covs, adj)
        app_p = fit_predict(X, y, X); app, dlo, dhi = delong_ci(y, app_p)
        _, b632, blo, bhi = apparent_and_632plus(M, pc, sc, covs, adj)
        _, clo, chi, _ = pair_bootstrap(M, Pm)
        r = dict(cohort=cname, covariates=covname, adjustment=adj, model=name, n=len(M), apparent_AUC=app,
                 DeLong_lo=dlo, DeLong_hi=dhi, boot632=b632, boot632_lo=blo, boot632_hi=bhi, CV_AUC=m, CV_SD=s,
                 meanOOF_AUC=roc_auc_score(y, Pm), CV_CI_lo=clo, CV_CI_hi=chi, Brier_OOF=float(np.mean((Pm - y) ** 2)))
        perf.append(r)
        print(f"  {name:22s} app {app:.3f} ({dlo:.3f}-{dhi:.3f}) | .632+ {b632:.3f} ({blo:.3f}-{bhi:.3f}) | CV {m:.3f} ({s:.3f}) "
              f"CI {clo:.3f}-{chi:.3f} | meanOOF AUC {r['meanOOF_AUC']:.3f} | Brier {r['Brier_OOF']:.3f}", flush=True)
        oofs.append(pd.DataFrame(dict(cohort=cname, covariates=covname, adjustment=adj, model=name, Sample=M.Sample, y=y, p=Pm)))
    for a, b in CMPS:
        d, lo, hi, p = pair_bootstrap(M, P[a], P[b])
        cmps.append(dict(cohort=cname, covariates=covname, adjustment=adj, comparison=f'{a} vs {b}', diff=d, lo=lo, hi=hi, P=p,
                         diff_meanCV=[x['CV_AUC'] for x in perf if x['cohort']==cname and x['covariates']==covname and x['model']==a][0]
                                    -[x['CV_AUC'] for x in perf if x['cohort']==cname and x['covariates']==covname and x['model']==b][0]))
        print(f'  {a} vs {b}: {d:+.3f} ({lo:+.3f} to {hi:+.3f}) P={p:.4f}')
    if covname == 'agesexcentre' and cname == 'full':
        for t in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            nbrows.append(dict(threshold=t, **{k: net_benefit(y, P[k], t) for k in ['Combined', 'ELISA', 'Steroid']},
                               treat_all=y.mean() - (1 - y.mean()) * t / (1 - t), treat_none=0.0))
        for k in ['Combined', 'ELISA', 'Steroid']:
            a, b = calib(y, P[k]); (ilo, ihi), (slo, shi) = calib_boot(y, P[k])
            calrows.append(dict(model=k, intercept=a, int_lo=ilo, int_hi=ihi, slope=b, slope_lo=slo, slope_hi=shi))
            print(f'  calibration {k}: intercept {a:.3f} ({ilo:.3f} to {ihi:.3f}), slope {b:.3f} ({slo:.3f} to {shi:.3f})')
        # 102 participants: exclude the two unpaired participants
        cnt = M.groupby('Pair.ID').Sample.transform('size'); M2 = M[cnt == 2].reset_index(drop=True)
        m2, s2, _ = pair_grouped_cv(M2, ELISA3, PANEL_STER, covs, adj)
        print(f'  combined in {len(M2)} participants with intact pairs: {m2:.3f} ({s2:.3f})')
        perf.append(dict(cohort='full_intact_pairs', covariates=covname, adjustment=adj, model='Combined', n=len(M2), CV_AUC=m2, CV_SD=s2))

# ---------------- S21: final combined model fitted in the full cohort ----------------
M = cohorts['full']; y = M.y.values; covs = COVARIATES['agesexcentre']
S = M[PANEL_STER].values.astype(float); C = np.column_stack([np.ones(len(M)), M[covs].values.astype(float)])
beta = np.linalg.lstsq(C, S, rcond=None)[0]           # rows: intercept, age, female, SNUH
R = S - C @ beta
X = np.hstack([M[ELISA3].values.astype(float), R])
sc = StandardScaler().fit(X); lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X), y)
names = ['FAP (ELISA)', 'SNCA (ELISA)', 'S100A12 (ELISA)'] + PANEL_STER
s21 = pd.DataFrame(dict(marker=names, mean=sc.mean_, SD=sc.scale_, coef_per_SD=lr.coef_.ravel(), OR_per_SD=np.exp(lr.coef_.ravel())))
cov = pd.DataFrame(beta.T, columns=['intercept', 'age_per_year', 'female', 'SNUH'], index=PANEL_STER)
print('\nS21 intercept', lr.intercept_[0]); print(s21.round(3).to_string()); print(cov.round(4).to_string())
# sensitivity only: liblinear solver (the reported models use the scikit-learn default, lbfgs)
lr2 = LogisticRegression(C=1.0, solver='liblinear', max_iter=2000).fit(sc.transform(X), y)
print('liblinear coef', np.round(lr2.coef_.ravel(), 3), 'intercept', round(lr2.intercept_[0], 3))

with pd.ExcelWriter(OUT / 'final_model_table3_s13_s14_s21.xlsx') as w:
    pd.DataFrame(perf).to_excel(w, sheet_name='performance', index=False)
    pd.DataFrame(cmps).to_excel(w, sheet_name='comparisons', index=False)
    pd.DataFrame(nbrows).to_excel(w, sheet_name='S13_net_benefit', index=False)
    pd.DataFrame(calrows).to_excel(w, sheet_name='S14_calibration', index=False)
    s21.to_excel(w, sheet_name='S21_model', index=False)
    cov.to_excel(w, sheet_name='S21_covariate_adjustment')
    pd.DataFrame([dict(intercept=lr.intercept_[0])]).to_excel(w, sheet_name='S21_intercept', index=False)
    pd.concat(oofs).to_excel(w, sheet_name='mean_OOF_probabilities', index=False)
print('saved', OUT / 'final_model_table3_s13_s14_s21.xlsx')
