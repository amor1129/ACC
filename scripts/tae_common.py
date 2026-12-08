"""Shared helpers for the TAE R1 analysis scripts (ACC vs NFA, plasma proteomics + steroid metabolomics).

Paths
-----
DATA_DIR  folder with the (non-public) input files; see data/README.md.
          Resolved from the first command-line argument, else the TAE_DATA_DIR environment
          variable, else <repository>/data.
OUT_DIR   folder for results; second command-line argument, else TAE_OUT_DIR, else <repository>/outputs.
          Result files can contain participant-level values (for example out-of-fold probabilities)
          and are git-ignored.

Conventions used throughout the revision analyses
-------------------------------------------------
* ELISA concentrations (ng/mL) are transformed as log2(x + 1); zero readings are kept (log2(1) = 0).
  Because every model standardises its inputs, log2(x + 1) and the earlier log10(x + 1) give identical
  model results (the two differ by a constant factor).
* Steroid inputs are the log2-transformed values in ACC_plasma_log2.csv. Covariate adjustment is by
  residualisation (ordinary least squares on [1, covariates]); the coefficients are estimated on the
  training rows only (fold, bootstrap sample or training centre) and applied to all rows.
* Ages are taken from ACC_S_F_clean.csv (three ages in HB00014631.csv are incorrect).
* Cross-validation is pair-grouped (StratifiedGroupKFold on the matched-pair identifier), 5 folds,
  repeated 20 times with seeds 42 + r. In each repetition the out-of-fold predictions are pooled and
  one AUC is calculated; the mean and SD across repetitions are reported.
"""
import os
import sys
import pathlib
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore')
try:
    sys.stdout.reconfigure(encoding='utf-8')   # Windows consoles
except AttributeError:
    pass

REPO = pathlib.Path(__file__).resolve().parent.parent
SEED = 42

PANEL_PROT = ['FAP', 'SNCA', 'S100A12', 'PSG1']                     # Olink panel
ELISA3 = ['E_FAP', 'E_SNCA', 'E_S100A12']                              # ELISA panel (log2(x + 1))
PANEL_STER = ['11-deoxyF', 'P5-S', 'F/11-deoxyF', 'F/E', 'DHEA-S/ P5-S', '20a-DHF/20a-DHE']
COVARIATES = {'none': [], 'agesex': ['Age', 'sex2'], 'agesexcentre': ['Age', 'sex2', 'snuh']}


# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
def data_dir(argv=None):
    argv = sys.argv if argv is None else argv
    if len(argv) > 1 and argv[1]:
        return pathlib.Path(argv[1]).resolve()
    return pathlib.Path(os.environ.get('TAE_DATA_DIR', REPO / 'data')).resolve()


def out_dir(argv=None):
    argv = sys.argv if argv is None else argv
    p = pathlib.Path(argv[2]) if len(argv) > 2 and argv[2] else \
        pathlib.Path(os.environ.get('TAE_OUT_DIR', REPO / 'outputs'))
    p = p.resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def apply_corrections(df, data, key='rn'):
    """Apply optional record-level corrections kept with the data (data_corrections.csv: rn, column, value).
    Keeps participant-specific edits out of the code."""
    f = pathlib.Path(data) / 'data_corrections.csv'
    if not f.exists():
        return df
    corr = pd.read_csv(f)
    df = df.copy()
    for _, r in corr.iterrows():
        if r['column'] in df.columns:
            try:
                val = float(r['value'])
            except ValueError:
                val = r['value']
            df.loc[df[key] == r[key], r['column']] = val
    print(f'applied {len(corr)} correction(s) from {f.name}')
    return df


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def elisa_log2(x):
    """ELISA transform used in the revision: log2(concentration + 1), zeros kept."""
    return np.log2(np.asarray(x, dtype=float) + 1)


def load_core(data, ages='clean', with_npx=False, elisa_complete=True):
    """One row per participant: design variables, ELISA (log2(x + 1)), six steroid markers (log2),
    hormonal status and optionally the four Olink panel proteins (NPX)."""
    data = pathlib.Path(data)
    cols = ['Sample', 'Group', 'Pair.ID', 'Center', 'Sex', 'Age'] + (PANEL_PROT if with_npx else [])
    npx = pd.read_csv(data / 'HB00014631.csv', usecols=cols, encoding='utf-8-sig')
    if with_npx:
        npx = npx.rename(columns={g: 'NPX_' + g for g in PANEL_PROT})
    st = pd.read_csv(data / 'ACC_plasma_log2.csv')[['rn'] + PANEL_STER]
    key = pd.read_csv(data / 'NF_subset_inputs' / 'subset_key.csv')[['rn', 'hormone']]
    el = pd.read_csv(data / 'NF_subset_inputs' / 'ELISA_deid.csv')[['RN', 'FAP_avg', 'SNCA_avg', 'S100A12_avg']]
    D = (npx.merge(st, left_on='Sample', right_on='rn')
            .merge(key, on='rn')
            .merge(el, left_on='Sample', right_on='RN', how='left'))
    for g in ['FAP', 'SNCA', 'S100A12']:
        D['E_' + g] = elisa_log2(D[g + '_avg'])
    if ages == 'clean':
        cl = pd.read_csv(data / 'ACC_S_F_clean.csv', encoding='utf-8-sig')[['rn', 'age']]
        D = D.merge(cl.rename(columns={'rn': '_rn', 'age': '_age'}), left_on='Sample', right_on='_rn')
        D['Age'] = D['_age']
        D = D.drop(columns=['_rn', '_age'])
    D['y'] = (D.Group == 'ACC').astype(int)
    D['sex2'] = (D.Sex == 2).astype(float)
    D['snuh'] = (D.Center == 'SNUH').astype(float)
    # restricted cohort membership is defined on all participants, before any exclusion for missing ELISA
    D['nf_pair'] = D['Pair.ID'].isin(D.loc[(D.y == 1) & (D.hormone == 'NFAI'), 'Pair.ID'])
    if elisa_complete:
        D = D.dropna(subset=['FAP_avg', 'SNCA_avg', 'S100A12_avg'])
    return D.dropna(subset=PANEL_STER).reset_index(drop=True)


def restricted(D):
    """Matched pairs whose ACC case has no overt hormone excess (restricted cohort, primary comparison)."""
    return D[D['nf_pair']].reset_index(drop=True)


# ----------------------------------------------------------------------------
# Modelling building blocks
# ----------------------------------------------------------------------------
def residualise(S, C, fit_idx):
    """Residuals of S on [1, C]; coefficients estimated on rows fit_idx only."""
    Xc = np.column_stack([np.ones(len(S)), C])
    beta = np.linalg.lstsq(Xc[fit_idx], S[fit_idx], rcond=None)[0]
    return S - Xc @ beta


def build_X(M, fit_idx, prot_cols, ster_cols, covs, adjust='infold'):
    """Feature matrix. Steroid columns are residualised for `covs`, with the coefficients estimated on
    fit_idx (adjust='infold') or on the whole analysed cohort (adjust='cohort'). Protein columns are
    not adjusted."""
    parts = []
    if prot_cols:
        parts.append(M[prot_cols].values.astype(float))
    if ster_cols:
        S = M[ster_cols].values.astype(float)
        if covs:
            idx = fit_idx if adjust == 'infold' else np.arange(len(M))
            S = residualise(S, M[covs].values.astype(float), idx)
        parts.append(S)
    return np.hstack(parts)


def fit_predict(Xtr, ytr, Xte, C=1.0):
    """L2 logistic regression (C = 1) on inputs standardised with training-set mean and SD."""
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def pair_grouped_cv(M, prot_cols, ster_cols, covs, adjust='infold', reps=20, seed=SEED):
    """Mean and SD of the pooled out-of-fold AUC over `reps` repetitions of pair-grouped 5-fold CV,
    and each participant's out-of-fold probability averaged over repetitions."""
    y, g = M.y.values, M['Pair.ID'].values
    aucs, P = [], np.zeros(len(y))
    for r in range(reps):
        oof = np.zeros(len(y))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed + r).split(M, y, g):
            X = build_X(M, tr, prot_cols, ster_cols, covs, adjust)
            oof[te] = fit_predict(X[tr], y[tr], X[te])
        aucs.append(roc_auc_score(y, oof))
        P += oof / reps
    return float(np.mean(aucs)), float(np.std(aucs)), P


def apparent_and_632plus(M, prot_cols, ster_cols, covs, adjust='infold', nboot=1000, seed=SEED):
    """Apparent AUC and Efron-Tibshirani .632+ bootstrap AUC (adjustment re-estimated in each bootstrap sample)."""
    y = M.y.values
    n = len(y)
    X = build_X(M, np.arange(n), prot_cols, ster_cols, covs, adjust)
    app = roc_auc_score(y, fit_predict(X, y, X))
    rng = np.random.RandomState(seed)
    oobs = []
    for _ in range(nboot):
        idx = rng.choice(n, n, replace=True)
        oob = np.setdiff1d(np.arange(n), idx)
        if len(oob) == 0 or len(np.unique(y[idx])) < 2 or len(np.unique(y[oob])) < 2:
            continue
        Xb = build_X(M, idx, prot_cols, ster_cols, covs, adjust)
        oobs.append(roc_auc_score(y[oob], fit_predict(Xb[idx], y[idx], Xb[oob])))
    oobs = np.array(oobs)
    eo, ea = 1 - oobs.mean(), 1 - app
    R = max(0, min(1, (eo - ea) / (0.5 - ea))) if 0.5 - ea > 0 else 0
    w = min(0.632 / (1 - 0.368 * R), 1)
    return app, (1 - w) * app + w * oobs.mean(), np.percentile(oobs, 2.5), np.percentile(oobs, 97.5)


def pair_bootstrap(M, p1, p2=None, B=4000, seed=SEED):
    """Bootstrap of matched pairs (participants without a partner are their own unit) on mean
    out-of-fold probabilities: AUC (p2 None) or AUC difference p1 - p2, 95% CI and two-sided P."""
    y = M.y.values
    units = M['Pair.ID'].values
    uniq = np.unique(units)
    rows = {u: np.where(units == u)[0] for u in uniq}
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(B):
        i = np.concatenate([rows[u] for u in rng.choice(uniq, len(uniq), replace=True)])
        if len(np.unique(y[i])) < 2:
            continue
        a = roc_auc_score(y[i], p1[i])
        vals.append(a if p2 is None else a - roc_auc_score(y[i], p2[i]))
    vals = np.array(vals)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    p = None if p2 is None else 2 * min((vals <= 0).mean(), (vals >= 0).mean())
    return vals.mean(), lo, hi, p
