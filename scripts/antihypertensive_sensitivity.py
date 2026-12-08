"""Antihypertensive medication as a potential confounder (TAE R1, Reviewer 2 comment 1).

Medication data: ACC_S_F_clean_rev.xlsx, columns 'NDHPCCB DDD' ... 'K sparing Diu DDD' (defined daily doses).
Medication status: user if any class DDD > 0; non-user if all classes are 0, or if all are missing
and the participant has no hypertension; otherwise unknown (excluded from medication analyses).
Ages from ACC_S_F_clean (as for the restricted cohort analysis).

1. Medication use by group (full cohort; restricted NF-ACC vs matched NFA).
2. Selected proteins (ELISA FAP, SNCA, S100A12; Olink NPX FAP, SNCA, S100A12, PSG1):
   linear models protein ~ group + age + sex + centre, with and without medication terms;
   within-group comparisons of users vs non-users.
3. Panel models (ELISA 3, steroid 6, combined) with in-fold residualisation:
   (a) reference (age, sex, centre; steroids only), on participants with known medication status
   (b) + medication (any use and total DDD) added to the in-fold residualisation of all panel inputs
   (c) restricted to medication non-users.
Manuscript item: Supplemental Table S28 (Reviewer 2, comment 1). ELISA as log2(x + 1).
Record-level corrections to the clinical file (for example a hypertension status corrected after
chart review, as in Table 1) are read from DATA_DIR/data_corrections.csv (columns rn, column, value).
Usage: python antihypertensive_sensitivity.py [DATA_DIR] [OUT_DIR]
"""
import sys, pathlib, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir, apply_corrections
DATA, HERE = data_dir(), out_dir()
SEED, REPS, NB = 42, 20, 4000
P6 = ['11-deoxyF', 'P5-S', 'F/11-deoxyF', 'F/E', 'DHEA-S/ P5-S', '20a-DHF/20a-DHE']
E3 = ['E_FAP', 'E_SNCA', 'E_S100A12']
OL = ['FAP', 'SNCA', 'S100A12', 'PSG1']

cl = pd.read_excel(DATA / 'ACC_S_F_clean_rev.xlsx')
cl = apply_corrections(cl, DATA)
MED = list(cl.columns[cl.columns.get_loc('NDHPCCB DDD'):cl.columns.get_loc('K sparing Diu DDD') + 1])
npx = pd.read_csv(DATA / 'HB00014631.csv', usecols=['Sample', 'Group', 'Pair.ID', 'Center', 'Sex'] + OL)
st = pd.read_csv(DATA / 'ACC_plasma_log2.csv')[['rn'] + P6]
key = pd.read_csv(DATA / 'NF_subset_inputs' / 'subset_key.csv')[['rn', 'hormone']]
el = pd.read_csv(DATA / 'NF_subset_inputs' / 'ELISA_deid.csv')[['RN', 'FAP_avg', 'SNCA_avg', 'S100A12_avg']]
D = (npx.rename(columns={g: 'NPX_' + g for g in OL})
     .merge(cl[['rn', 'age', 'HTN'] + MED], left_on='Sample', right_on='rn')
     .merge(st, on='rn').merge(key, on='rn').merge(el, left_on='Sample', right_on='RN', how='left'))
for g in ['FAP', 'SNCA', 'S100A12']:
    D['E_' + g] = np.log2(D[g + '_avg'] + 1)
D['y'] = (D.Group == 'ACC').astype(int); D['sex2'] = (D.Sex == 2).astype(float); D['snuh'] = (D.Center == 'SNUH').astype(float)
M = D[MED]
D['ddd'] = M.fillna(0).sum(1)
user = (M.fillna(0) > 0).any(axis=1)
allzero = (M.fillna(-1) == 0).all(axis=1)
allna_noHTN = M.isna().all(axis=1) & (D.HTN == 0)
D['med'] = np.where(user, 1.0, np.where(allzero | allna_noHTN, 0.0, np.nan))
D['n_class'] = (M.fillna(0) > 0).sum(1)
nf_pairs = D.loc[(D.y == 1) & (D.hormone == 'NFAI'), 'Pair.ID'].unique()
D['restricted'] = D['Pair.ID'].isin(nf_pairs)
print('medication status unknown:', D.loc[D.med.isna()].groupby('Group').size().to_dict())
out = {}

# 1. medication use by group ---------------------------------------------------------------
rows = []
for cname, sub in [('full', D), ('restricted', D[D.restricted])]:
    for lab, var in [('Hypertension', 'HTN'), ('Any antihypertensive', 'med')] + [(m.replace(' DDD', ''), m) for m in MED]:
        r = dict(cohort=cname, variable=lab)
        tab = []
        for gname, gy in [('ACC', 1), ('NFA', 0)]:
            s = sub[sub.y == gy]
            v = s[var] if var in ('HTN', 'med') else (s[var] > 0).where(s[var].notna())
            k, n = int((v == 1).sum()), int(v.notna().sum())
            r[gname] = f'{k}/{n} ({100 * k / n:.1f}%)'; tab.append([k, n - k])
        r['P_Fisher'] = fisher_exact(tab)[1]
        rows.append(r)
    for gname, gy in [('ACC', 1), ('NFA', 0)]:
        s = sub[(sub.y == gy) & (sub.med == 1)]
        rows.append(dict(cohort=cname, variable=f'{gname}: classes per user, median (range); total DDD median (IQR)',
                         ACC=f"{s.n_class.median():.0f} ({s.n_class.min()}-{s.n_class.max()}); {s.ddd.median():.2f} ({s.ddd.quantile(.25):.2f}-{s.ddd.quantile(.75):.2f})" if gy else '',
                         NFA='' if gy else f"{s.n_class.median():.0f} ({s.n_class.min()}-{s.n_class.max()}); {s.ddd.median():.2f} ({s.ddd.quantile(.25):.2f}-{s.ddd.quantile(.75):.2f})"))
out['medication_use'] = pd.DataFrame(rows)
print(out['medication_use'].to_string())

# 2. protein-level models -------------------------------------------------------------------
rows = []
for cname, sub0 in [('full', D), ('restricted', D[D.restricted])]:
    for prot in E3 + ['NPX_' + g for g in OL]:
        sub = sub0.dropna(subset=[prot, 'med']).rename(columns={prot: 'Y'})
        base = smf.ols('Y ~ y + age + sex2 + snuh', sub).fit()
        r = dict(cohort=cname, protein=prot, n=len(sub), beta_group=base.params['y'], P_group=base.pvalues['y'])
        for lab, f in [('any', 'Y ~ y + age + sex2 + snuh + med'), ('DDD', 'Y ~ y + age + sex2 + snuh + ddd'),
                       ('classes', 'Y ~ y + age + sex2 + snuh + Q("DHPCCB DDD") + Q("ARB DDD") + Q("ABB DDD") + Q("K sparing Diu DDD") + Q("K wasting Diu DDD")')]:
            sub2 = sub.copy()
            for m in MED: sub2[m] = (sub2[m].fillna(0) > 0).astype(float)
            fit = smf.ols(f, sub2).fit()
            r[f'beta_group_adj_{lab}'] = fit.params['y']; r[f'P_group_adj_{lab}'] = fit.pvalues['y']
            r[f'pct_change_{lab}'] = 100 * (fit.params['y'] - base.params['y']) / base.params['y']
            if lab != 'classes':
                term = 'med' if lab == 'any' else 'ddd'
                r[f'beta_{term}'] = fit.params[term]; r[f'P_{term}'] = fit.pvalues[term]
        inter = smf.ols('Y ~ y * med + age + sex2 + snuh', sub).fit()
        r['P_group_x_med'] = inter.pvalues['y:med']
        for gname, gy in [('NFA', 0), ('ACC', 1)]:
            s = sub[sub.y == gy]
            a, b = s.loc[s.med == 1, 'Y'], s.loc[s.med == 0, 'Y']
            r[f'{gname}_users_n'] = len(a); r[f'{gname}_median_users'] = a.median(); r[f'{gname}_median_nonusers'] = b.median()
            r[f'{gname}_P_MW'] = mannwhitneyu(a, b).pvalue if len(a) > 1 and len(b) > 1 else np.nan
        # group difference within non-users only
        nu = sub[sub.med == 0]
        r['nonusers_n'] = len(nu); r['nonusers_beta_group'] = smf.ols('Y ~ y + age + sex2 + snuh', nu).fit().params['y']
        r['nonusers_P_group'] = smf.ols('Y ~ y + age + sex2 + snuh', nu).fit().pvalues['y']
        try: r['nonusers_AUC'] = max(roc_auc_score(nu.y, nu.Y), 1 - roc_auc_score(nu.y, nu.Y))
        except ValueError: r['nonusers_AUC'] = np.nan
        r['all_AUC'] = max(roc_auc_score(sub.y, sub.Y), 1 - roc_auc_score(sub.y, sub.Y))
        rows.append(r)
out['protein_models'] = pd.DataFrame(rows)
print(out['protein_models'][['cohort', 'protein', 'n', 'beta_group', 'P_group', 'beta_group_adj_any', 'P_group_adj_any', 'pct_change_any',
                             'pct_change_DDD', 'pct_change_classes', 'P_med', 'P_ddd', 'P_group_x_med', 'NFA_P_MW', 'ACC_P_MW',
                             'nonusers_n', 'nonusers_P_group', 'nonusers_AUC', 'all_AUC']].round(3).to_string())

# 3. panel models -----------------------------------------------------------------------------
def resid(S, C, idx):
    X = np.column_stack([np.ones(len(S)), C]); return S - X @ np.linalg.lstsq(X[idx], S[idx], rcond=None)[0]

def feats(Mm, tr, cols, med_adj):
    parts = []
    E = [c for c in cols if c.startswith('E_')]; S = [c for c in cols if not c.startswith('E_')]
    if E:
        Ev = Mm[E].values
        if med_adj: Ev = resid(Ev, Mm[['med', 'ddd']].values, tr)
        parts.append(Ev)
    if S:
        cov = ['age', 'sex2', 'snuh'] + (['med', 'ddd'] if med_adj else [])
        parts.append(resid(Mm[S].values, Mm[cov].values, tr))
    return np.hstack(parts)

def cv(Mm, cols, med_adj):
    y, g = Mm.y.values, Mm['Pair.ID'].values; a = []; P = np.zeros(len(y))
    for r in range(REPS):
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Mm, y, g):
            X = feats(Mm, tr, cols, med_adj); sc = StandardScaler().fit(X[tr])
            oof[te] = LogisticRegression(C=1, max_iter=2000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X[te]))[:, 1]
        a.append(roc_auc_score(y, oof)); P += oof / REPS
    return np.mean(a), np.std(a), P

def pboot(Mm, p1, p2):
    y = Mm.y.values; u = Mm['Pair.ID'].values; uq = np.unique(u); rows_ = {k: np.where(u == k)[0] for k in uq}
    rng = np.random.RandomState(SEED); d = []
    for _ in range(NB):
        i = np.concatenate([rows_[k] for k in rng.choice(uq, len(uq))])
        if len(np.unique(y[i])) < 2: continue
        d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    d = np.array(d); return d.mean(), 2 * min((d <= 0).mean(), (d >= 0).mean())

MODELS = {'ELISA 3 proteins': E3, 'Steroid 6': P6, 'Combined ELISA3 + steroid6': E3 + P6}
rows, crow = [], []
for cname, sub0 in [('full', D), ('restricted', D[D.restricted])]:
    base = sub0.dropna(subset=E3 + P6 + ['med']).reset_index(drop=True)
    nonu = base[base.med == 0].reset_index(drop=True)
    for label, Mm, med_adj in [('reference (known medication status)', base, False),
                               ('+ medication in-fold adjustment', base, True),
                               ('medication non-users only', nonu, False)]:
        oof = {}
        for name, cols in MODELS.items():
            m, s, P = cv(Mm, cols, med_adj); oof[name] = P
            rows.append(dict(cohort=cname, analysis=label, model=name, n=len(Mm), ACC=int(Mm.y.sum()), NFA=int((Mm.y == 0).sum()),
                             CV_AUC=m, CV_SD=s))
            print(f'{cname:10s} {label:38s} {name:28s} n={len(Mm)} CV {m:.3f} (SD {s:.3f})')
        for a, b in [('Combined ELISA3 + steroid6', 'ELISA 3 proteins'), ('Combined ELISA3 + steroid6', 'Steroid 6')]:
            d, p = pboot(Mm, oof[a], oof[b])
            crow.append(dict(cohort=cname, analysis=label, comparison=f'{a} vs {b}', AUC_difference=d, P=p))
            print(f'    {a} vs {b}: {d:+.3f}, P = {p:.3f}')
out['panel_models'] = pd.DataFrame(rows); out['panel_comparisons'] = pd.DataFrame(crow)
out['medication_status'] = D[['Sample', 'Group', 'hormone', 'restricted', 'HTN', 'med', 'n_class', 'ddd'] + MED]
with pd.ExcelWriter(HERE / 'antihypertensive_sensitivity.xlsx') as w:
    for k, v in out.items(): v.to_excel(w, sheet_name=k, index=False)
print('saved')
