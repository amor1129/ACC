"""NF-ACC (n=29) vs matched NFA (n=29) subset reanalysis.

Manuscript items: restricted-cohort analyses (ACC without overt hormone excess vs matched NFA):
limma, plasma-detectable candidates, stability selection, steroid comparisons, Supplemental Table S15.
NOTE (R1 final): the subset limma here is a Python re-implementation without the within-pair correlation
(723 proteins, 64 plasma candidates). The published Figure 3(a)-(c) uses the R limma model with
duplicateCorrelation on Pair.ID (limma_proteins.R --restricted: 706 proteins, 688 lower / 18 higher,
62 plasma candidates) and is drawn by figures_3_5_S5.py.
The restricted-cohort model AUCs reported in the manuscript come from panel_cv.py (in-fold adjustment).
ELISA is log2(x + 1) (revision); model results are identical to log10(x + 1).
Usage:  python nf_subset_analysis.py [DATA_DIR] [OUT_DIR]
DATA_DIR (default: the folder that holds this script's parent, i.e. the TAE folder) must contain
  HB00014631.csv, FC15_80DEP_NPx.csv, ACC_plasma_log2.csv, ACC_plasma_log2_residual_adjusted.csv,
  Blood_immunoassay.csv, blood_ms_concentration.tsv,
  NF_subset_inputs/subset_key.csv, NF_subset_inputs/ELISA_deid.csv
Outputs (OUT_DIR): NF_subset_results.xlsx, NF_subset_summary.png, REPORT.md
Packages: numpy, pandas, scipy, statsmodels, scikit-learn, boruta, matplotlib, openpyxl
Step 7 (stability selection) takes several minutes.
"""
import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tae_common import data_dir, out_dir
HERE=out_dir()
U=str(data_dir())+os.sep
CACHE=str(HERE/'_cache_nf_subset'); os.makedirs(CACHE,exist_ok=True); os.chdir(HERE)

# ============================================================================
# 1. Load data, define the NF-ACC / matched NFA subset
# ============================================================================
import os, numpy as np, pandas as pd, pickle


print(os.getcwd()); import sklearn, scipy; print(sklearn.__version__, scipy.__version__)
npx=pd.read_csv(U+'HB00014631.csv')
print(npx.shape, list(npx.columns[:8]), [c for c in npx.columns if c.startswith('Unnamed')][:5], npx.columns[-3:].tolist())
key=pd.read_csv(U+'NF_subset_inputs/subset_key.csv')
print(key.groupby(['ACC','hormone']).size())
# join: Sample == rn ?
m=npx[['Sample','Group','Pair.ID','Center','Sex','Age']].merge(key,left_on='Sample',right_on='rn',how='left')
print('unmatched',m['rn'].isna().sum(),' dup rn',key['rn'].duplicated().sum())
print(pd.crosstab(m['Group'],m['ACC']), pd.crosstab(m['Center'],m['center']))
print(m.groupby('Pair.ID').size().value_counts())
# NF pairs
acc=m[m.Group=='ACC']
nf_pairs=acc.loc[acc.hormone=='NFAI','Pair.ID'].tolist()
sub=m[m['Pair.ID'].isin(nf_pairs)]
print('NF pairs',len(nf_pairs),'subset n',len(sub)); print(pd.crosstab(sub.Group,sub.Center)); print(pd.crosstab(sub.Group,sub.hormone))
print(sub.groupby('Group')[['Age']].agg(['mean','std']).round(1), pd.crosstab(sub.Group,sub.Sex))
print('full', pd.crosstab(m.Group,m.Center))
# ELISA missing in subset
el=pd.read_csv(U+'NF_subset_inputs/ELISA_deid.csv')
el=el.merge(m[['Sample','Group','Pair.ID','hormone']],left_on='RN',right_on='Sample')
print('ELISA missing:', el[el[['FAP_avg','SNCA_avg','S100A12_avg']].isna().any(axis=1)].groupby(['Group','hormone']).size().to_dict())
print(el.loc[el['Pair.ID'].isin(nf_pairs)].groupby('Group')['SNCA_avg'].apply(lambda s:(s==0).sum()))
# NPX missing
prot=[c for c in npx.columns[npx.columns.get_loc('ESYT2'):] if not c.startswith('Unnamed')]
print(len(prot), npx[prot].isna().sum().sum())
m.to_pickle(CACHE+'/meta.pkl'); pickle.dump(nf_pairs,open(CACHE+'/nf_pairs.pkl','wb'))

# ============================================================================
# 2. limma (Python implementation) and full-cohort reproduction check
# ============================================================================
import os, numpy as np, pandas as pd, pickle
from scipy import stats, special
from statsmodels.stats.multitest import multipletests

npx=pd.read_csv(U+'HB00014631.csv'); meta=pd.read_pickle(CACHE+'/meta.pkl'); nf_pairs=pickle.load(open(CACHE+'/nf_pairs.pkl','rb'))
prot_all=[c for c in npx.columns[npx.columns.get_loc('ESYT2'):] if not c.startswith('Unnamed') and c!='hormone']
def mad_filter(df,prots):
    mad=df[prots].apply(lambda c: np.median(np.abs(c-c.median())))
    return mad[mad>mad.quantile(0.10)].index.tolist()
def trigamma_inv(x):
    y=0.5+1/x
    for _ in range(50):
        tri=special.polygamma(1,y); dif=tri*(1-tri/x)/special.polygamma(2,y); y+=dif
        if abs(-dif/y)<1e-8: break
    return y
def limma(Y,X,coef=1):
    # Y: samples x genes (NaN allowed), X: design (n x p); returns DataFrame
    G=Y.shape[1]; beta=np.full(G,np.nan); s2=np.full(G,np.nan); dfr=np.full(G,np.nan); su=np.full(G,np.nan); ave=np.nanmean(Y,axis=0)
    nanmask=np.isnan(Y)
    full=~nanmask.any(axis=0)
    XtXi=np.linalg.inv(X.T@X); B=XtXi@X.T@Y[:,full]; R=Y[:,full]-X@B
    d=X.shape[0]-X.shape[1]
    beta[full]=B[coef]; s2[full]=(R**2).sum(0)/d; dfr[full]=d; su[full]=np.sqrt(XtXi[coef,coef])
    for j in np.where(~full)[0]:
        ok=~nanmask[:,j]; Xj=X[ok]; 
        keep=np.abs(Xj).sum(0)>0; Xj=Xj[:,keep]
        if not keep[coef] or np.linalg.matrix_rank(Xj)<Xj.shape[1] or ok.sum()-Xj.shape[1]<1: continue
        ci=int(keep[:coef].sum()); inv=np.linalg.inv(Xj.T@Xj); b=inv@Xj.T@Y[ok,j]; r=Y[ok,j]-Xj@b; dj=ok.sum()-Xj.shape[1]
        beta[j]=b[ci]; s2[j]=(r**2).sum()/dj; dfr[j]=dj; su[j]=np.sqrt(inv[ci,ci])
    v=~np.isnan(s2)&(s2>0)
    z=np.log(s2[v]); e=z-special.digamma(dfr[v]/2)+np.log(dfr[v]/2); em=e.mean()
    evar=((e-em)**2).sum()/(v.sum()-1)-special.polygamma(1,dfr[v]/2).mean()
    if evar>0: d0=2*trigamma_inv(evar); s02=np.exp(em+special.digamma(d0/2)-np.log(d0/2))
    else: d0=np.inf; s02=np.exp(em)
    s2p=(d0*s02+dfr*s2)/(d0+dfr) if np.isfinite(d0) else np.full(G,s02)
    t=beta/(su*np.sqrt(s2p)); dft=d0+dfr
    p=2*stats.t.sf(np.abs(t),dft)
    adj=np.full(G,np.nan); ok=~np.isnan(p); adj[ok]=multipletests(p[ok],method='fdr_bh')[1]
    return pd.DataFrame({'logFC':beta,'AveExpr':ave,'t':t,'P.Value':p,'adj.P.Val':adj}), d0, s02
def design_cov(m,center=True):
    cols=[np.ones(len(m)),(m.Group=='ACC').astype(float).values,m.Age.values.astype(float),(m.Sex==2).astype(float).values]
    if center: cols.append((m.Center=='SNUH').astype(float).values)
    return np.column_stack(cols)
def design_pair(m):
    P=pd.get_dummies(m['Pair.ID'].astype(str)).values.astype(float)
    return np.column_stack([P[:,0]*0+0,(m.Group=='ACC').astype(float).values,P])[:,1:]  # group col first? handle below
def run(m,df,prots,model):
    Y=df.loc[m.index,prots].values.astype(float)
    if model=='pair':
        P=pd.get_dummies(m['Pair.ID'].astype(str)).values.astype(float)
        X=np.column_stack([P[:,:1],(m.Group=='ACC').astype(float).values,P[:,1:]]); 
    else: X=design_cov(m,center=(model=='cov_center'))
    res,d0,s02=limma(Y,X,coef=1); res.index=prots
    return res
kept=mad_filter(npx,prot_all); print('MAD kept',len(kept),'removed',len(prot_all)-len(kept))
old80=[c for c in pd.read_csv(U+'FC15_80DEP_NPx.csv').columns if c not in('Sample','Group','Pair.ID')]; print('old candidate list n',len(old80))
ms=set(pd.read_csv(U+'blood_ms_concentration.tsv',sep='\t')['Gene'].str.strip()); im=set(pd.read_csv(U+'Blood_immunoassay.csv',encoding='utf-8-sig')['gene'].str.strip())
plasma=ms|im; print('HPA MS',len(ms),'IM',len(im),'union',len(plasma))
full_res={}
for model in ['cov_center','cov_nocenter','pair']:
    for pset,name in [(kept,'MAD'),]:
        r=run(meta,npx,pset,model); full_res[model]=r
        for thr in [np.log2(1.5),0.58]:
            dap=r[(r['adj.P.Val']<0.05)&(r.logFC.abs()>thr)]
            pl=[g for g in dap.index if g in plasma]
            print(model,f'thr{thr:.3f}','DAP',len(dap),'down',(dap.logFC<0).sum(),'up',(dap.logFC>0).sum(),'| plasma-filtered',len(pl),'overlap old80',len(set(pl)&set(old80)),'| SNCA logFC',round(r.loc['SNCA','logFC'],2))
pickle.dump({'full_res':full_res,'kept':kept,'old80':old80,'plasma':plasma,'ms':ms,'im':im},open(CACHE+'/full_limma.pkl','wb'))
r=full_res['cov_center']; print(r.loc[['FAP','SNCA','S100A12','PSG1']].round(4))
print('old80 not in plasma list:',[g for g in old80 if g not in plasma])

# ============================================================================
# 3. VIP helper and tests of how the previous candidate list was built
# ============================================================================
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
D=pickle.load(open(CACHE+'/full_limma.pkl','rb')); full_res,kept,old80,plasma,ms,im=[D[k] for k in ['full_res','kept','old80','plasma','ms','im']]
def vip_scores(X,y,ncomp=2):
    Xs=StandardScaler().fit_transform(X); pls=PLSRegression(n_components=ncomp).fit(Xs,y)
    t,w,q=pls.x_scores_,pls.x_weights_,pls.y_loadings_
    ss=(t**2).sum(0)*(q**2).sum(0); return np.sqrt(w.shape[0]*((w**2)*ss).sum(1)/ss.sum())
def impute_med(df): return df.fillna(df.median())
yfull=(meta.Group=='ACC').astype(int).values
print('old80 in MS',len(set(old80)&ms),'in IM',len(set(old80)&im))
for model in ['cov_center','cov_nocenter','pair']:
    r=full_res[model]; dap=r[(r['adj.P.Val']<0.05)&(r.logFC.abs()>0.58)].index.tolist()
    X=impute_med(npx[dap]); v=pd.Series(vip_scores(X.values,yfull),index=dap)
    for thr in [1.0,1.2]:
        A=[g for g in dap if v[g]>=thr and g in plasma]          # VIP on all DAP then plasma
        pl=[g for g in dap if g in plasma]; v2=pd.Series(vip_scores(impute_med(npx[pl]).values,yfull),index=pl)
        B=[g for g in pl if v2[g]>=thr]                            # plasma then VIP
        print(model,'VIP>=',thr,'| VIP n',(v>=thr).sum(),'| VIP->plasma',len(A),'ovl',len(set(A)&set(old80)),'| plasma->VIP',len(B),'ovl',len(set(B)&set(old80)))
r=full_res['cov_center']; print('old80 logFC abs min',r.loc[old80,'logFC'].abs().min().round(3),'max adjP',r.loc[old80,'adj.P.Val'].max()); 
r2=full_res['cov_nocenter']; print('nocenter: old80 abs logFC min',r2.loc[old80,'logFC'].abs().min().round(3),'max adjP',r2.loc[old80,'adj.P.Val'].max())

# ============================================================================
# 4. Plasma concentration of the previous candidates
# ============================================================================
msdf=pd.read_csv(U+'blood_ms_concentration.tsv',sep='\t'); msdf.columns=['Gene','ENSG','conc']; msdf['Gene']=msdf.Gene.str.strip(); msdf['conc']=pd.to_numeric(msdf.conc.astype(str).str.strip(),errors='coerce')
conc=msdf.drop_duplicates('Gene').set_index('Gene').conc
imdf=pd.read_csv(U+'Blood_immunoassay.csv',encoding='utf-8-sig'); print(imdf.Abundance.value_counts().to_dict())
for model in ['cov_center','cov_nocenter','pair']:
    r=full_res[model]; pl=r[(r['adj.P.Val']<0.05)&(r.logFC.abs()>0.58)&r.index.isin(list(plasma))].copy()
    pl['old']=pl.index.isin(old80); pl['conc']=conc.reindex(pl.index).values; pl['absFC']=pl.logFC.abs()
    print(model,len(pl),'old in',pl.old.sum())
    print(pl.groupby('old')[['conc','absFC','adj.P.Val']].describe(percentiles=[.5]).T.round(4).to_string())
    # threshold test on conc
    o=pl[pl.old]; n=pl[~pl.old]
    print(' min conc old',o.conc.min(),' n non-old with conc>=that',(n.conc>=o.conc.min()).sum())
    print(' min absFC old',o.absFC.min().round(3),' non-old with absFC>=',(n.absFC>=o.absFC.min()).sum())
old_in=[g for g in old80 if g in full_res['cov_center'].index]; print('old80 not in MAD-kept:',[g for g in old80 if g not in kept])
print(sorted(conc.reindex(old80).dropna().values)[:8])

# ============================================================================
# 5. Plasma-detectability rule check
# ============================================================================
for model in ['cov_center','cov_nocenter','pair']:
    r=full_res[model]; dap=r[(r['adj.P.Val']<0.05)&(r.logFC.abs()>0.58)].index
    for thr in [1e7]:
        for op in ['>','>=']:
            c=conc.reindex(dap); sel=[g for g in dap if (g in im) or ((c[g]>thr) if op=='>' else (c[g]>=thr))]
            print(model,op,thr,'n',len(sel),'ovl old',len(set(sel)&set(old80)),'extra',sorted(set(sel)-set(old80)),'missing',sorted(set(old80)-set(sel)))
print('old80 low-conc ones in IM?',{g:(conc.get(g),g in im) for g in old80 if conc.get(g,0)<=1e7})

# ============================================================================
# 6. Subset limma, plasma filter, concordance with the full cohort, PLS-DA
# ============================================================================
from sklearn.model_selection import KFold, StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
PANEL4=['FAP','SNCA','S100A12','PSG1']
def plasma_ok(g): return (g in im) or (conc.get(g,0)>1e7)
def dap_of(r,thr=np.log2(1.5)): return r[(r['adj.P.Val']<0.05)&(r.logFC.abs()>thr)]
sub=meta[meta['Pair.ID'].isin(nf_pairs)].copy()
kept_sub=mad_filter(npx.loc[sub.index],prot_all); print('subset MAD kept',len(kept_sub))
res={}
res['full']=full_res['cov_center']
res['sub_cov']=run(sub,npx,kept_sub,'cov_center')          # primary: age, sex, centre (manuscript model)
res['sub_pair']=run(sub,npx,kept_sub,'pair')               # sensitivity: paired by Pair.ID
m53=meta[(meta.Group=='NFA')|((meta.Group=='ACC')&(meta.hormone=='NFAI'))]
res['nf29_vs_53']=run(m53,npx,mad_filter(npx.loc[m53.index],prot_all),'cov_center')  # sensitivity
dap_rows=[]
for k,r in res.items():
    d=dap_of(r); pl=[g for g in d.index if plasma_ok(g)]
    dap_rows.append(dict(analysis=k,n_tested=len(r),DAP=len(d),down=(d.logFC<0).sum(),up=(d.logFC>0).sum(),plasma_candidates=len(pl),
                     overlap_full_DAP=len(set(d.index)&set(dap_of(res['full']).index))))
print(pd.DataFrame(dap_rows).to_string(index=False))
for k,r in res.items():
    rr=r.copy(); rr['rank_P']=rr['P.Value'].rank(); print(k); print(rr.loc[[g for g in PANEL4 if g in rr.index],['logFC','t','P.Value','adj.P.Val','rank_P']].round(4).to_string())
print('panel in subset MAD-kept:',{g:g in kept_sub for g in PANEL4})
# concordance
common=res['full'].index.intersection(res['sub_cov'].index)
print('logFC Pearson r (all common n=%d): %.3f'%(len(common),np.corrcoef(res['full'].loc[common,'logFC'],res['sub_cov'].loc[common,'logFC'])[0,1]))
fd=dap_of(res['full']).index.intersection(res['sub_cov'].index)
print('among full DAP (n=%d): r=%.3f, same sign %.1f%%, nominal P<0.05 in subset %.1f%%'%(len(fd),np.corrcoef(res['full'].loc[fd,'logFC'],res['sub_cov'].loc[fd,'logFC'])[0,1],100*(np.sign(res['full'].loc[fd,'logFC'])==np.sign(res['sub_cov'].loc[fd,'logFC'])).mean(),100*(res['sub_cov'].loc[fd,'P.Value']<0.05).mean()))
d_sub=dap_of(res['sub_cov']); cand=[g for g in d_sub.index if plasma_ok(g)]
cand=sorted(cand,key=lambda g:res['sub_cov'].loc[g,'P.Value']); print('subset plasma candidates',len(cand)); print(cand)
full_cand=[g for g in dap_of(res['full']).index if plasma_ok(g)]
print('overlap with full-cohort candidates (n=%d): %d'%(len(full_cand),len(set(cand)&set(full_cand))),'| with old 79 list:',len(set(cand)&set(old80)))
print('up-regulated subset candidates:',[g for g in cand if res['sub_cov'].loc[g,'logFC']>0])
# PLS-DA on candidates
ysub=(sub.Group=='ACC').astype(int).values
Xc=impute_med(npx.loc[sub.index,cand]); print('NaN in cand matrix',int(npx.loc[sub.index,cand].isna().sum().sum()))
def plsda_r2q2(X,y,seed=42):
    Xs=StandardScaler().fit_transform(X); pls=PLSRegression(n_components=2).fit(Xs,y); pred=pls.predict(Xs).ravel()
    r2=1-((y-pred)**2).sum()/((y-y.mean())**2).sum(); press=0
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(X):
        sc=StandardScaler().fit(X[tr]); p=PLSRegression(n_components=2).fit(sc.transform(X[tr]),y[tr]).predict(sc.transform(X[te])).ravel(); press+=((y[te]-p)**2).sum()
    return r2,1-press/((y-y.mean())**2).sum(),pls.x_scores_
r2,q2,scores=plsda_r2q2(Xc.values,ysub); print('PLS-DA subset candidates: R2Y=%.3f Q2=%.3f'%(r2,q2))
vip=pd.Series(vip_scores(Xc.values,ysub),index=cand).sort_values(ascending=False); print(vip.head(15).round(2).to_dict()); print('VIP of panel',vip.reindex(PANEL4).round(2).to_dict())
pickle.dump({'res':res,'cand':cand,'kept_sub':kept_sub,'vip':vip,'pls_scores':scores,'r2q2':(r2,q2),'full_cand':full_cand},open(CACHE+'/sub_prot.pkl','wb'))

# ============================================================================
# 7. Stability selection (5 algorithms, 50 subsamples) on the subset candidates
# ============================================================================
import warnings, time; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.feature_selection import RFE, SelectKBest, f_classif
from sklearn.utils import resample
from boruta import BorutaPy
if not hasattr(np,'int'): np.int=int; np.float=float; np.bool=bool
def run_fs(X_sub,y_sub,names,n_select=10):
    out={a:np.zeros(len(names)) for a in ['ElasticNet','CFS','Boruta','RFE','SVM']}
    en=LogisticRegressionCV(penalty='elasticnet',solver='saga',l1_ratios=[0.1,0.5,0.9],cv=3,max_iter=3000,n_jobs=-1).fit(X_sub,y_sub); out['ElasticNet'][en.coef_[0]!=0]=1
    out['CFS'][SelectKBest(f_classif,k=min(n_select,len(names))).fit(X_sub,y_sub).get_support()]=1
    try:
        b=BorutaPy(RandomForestClassifier(n_estimators='auto',max_depth=5,n_jobs=-1,random_state=42),n_estimators='auto',max_iter=20,random_state=42); b.fit(np.asarray(X_sub),y_sub); out['Boruta'][b.support_]=1
    except Exception as e: out['_err']=str(e)[:80]
    out['RFE'][RFE(RandomForestClassifier(n_estimators=100,random_state=42),n_features_to_select=min(n_select,len(names)),step=10).fit(X_sub,y_sub).support_]=1
    sv=GridSearchCV(LinearSVC(penalty='l1',dual=False,max_iter=3000,random_state=42),{'C':[1]},cv=3,n_jobs=-1).fit(X_sub,y_sub); out['SVM'][sv.best_estimator_.coef_[0]!=0]=1
    return out
def stability(X,y,names,n_iter=50):
    Xs=StandardScaler().fit_transform(X); cnt={a:np.zeros(len(names)) for a in ['ElasticNet','CFS','Boruta','RFE','SVM']}; errs=0
    for i in range(n_iter):
        Xr,yr=resample(Xs,y,n_samples=int(0.8*len(Xs)),stratify=y,random_state=i); r=run_fs(Xr,yr,names)
        errs+=('_err' in r)
        for a in cnt: cnt[a]+=r[a]
    df=pd.DataFrame({a+'_Freq':cnt[a]/n_iter for a in cnt},index=names); df['Average_Freq']=df.mean(axis=1); df['Max_Freq']=df.iloc[:,:5].max(axis=1)
    return df.sort_values('Average_Freq',ascending=False),errs
t0=time.time()
S=pickle.load(open(CACHE+'/sub_prot.pkl','rb')); cand=S['cand']; res=S['res']
stab_sub,errs=stability(npx.loc[sub.index,cand].values,ysub,cand)
stab_sub['logFC']=res['sub_cov'].loc[stab_sub.index,'logFC'].round(2); stab_sub['adjP']=res['sub_cov'].loc[stab_sub.index,'adj.P.Val']
print('boruta errors',errs,'time %.0fs'%(time.time()-t0)); print(stab_sub.head(15).round(3).to_string())
print('ranks of panel:',{g:(int(np.where(stab_sub.index==g)[0][0])+1 if g in stab_sub.index else None) for g in PANEL4})
stab_sub.to_pickle(CACHE+'/stab_sub.pkl')

# ============================================================================
# 8. Steroids: residual adjustment, group comparison, VIP, nested feature selection
# ============================================================================
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from collections import Counter
st_log2=pd.read_csv(U+'ACC_plasma_log2.csv'); st_adj_old=pd.read_csv(U+'ACC_plasma_log2_residual_adjusted.csv')
print('log2 cols[:11]',st_log2.columns[:11].tolist()); print('adjusted file cols[:11]',st_adj_old.columns[:11].tolist(), st_adj_old.shape)
FEAT_ALL=st_log2.columns[8:].tolist(); print('n steroid variables (after BMI):',len(FEAT_ALL),'| columns[10:] as in notebook:',len(st_log2.columns[10:]))
# were 17a-OHP4 and B adjusted in the existing file?
print('existing adjusted == raw for 17a-OHP4:',np.allclose(st_log2['17a-OHP4'],st_adj_old['17a-OHP4'],equal_nan=True),' B:',np.allclose(st_log2['B'],st_adj_old['B'],equal_nan=True),' THB:',np.allclose(st_log2['THB'],st_adj_old['THB'],equal_nan=True))
st_log2=st_log2.merge(meta[['Sample','Pair.ID','Center','hormone','Group']],left_on='rn',right_on='Sample',how='left'); print('unmatched',st_log2['Pair.ID'].isna().sum(), (st_log2.ACC==(st_log2.Group=='ACC')).all())
def residualize(df,feats):
    out=df.copy()
    for c in feats:
        d=df[[c,'age','sex']].dropna(); out.loc[d.index,c]=sm.OLS(d[c],sm.add_constant(d[['age','sex']])).fit().resid
    return out
st_sub=st_log2[st_log2['Pair.ID'].isin(nf_pairs)].reset_index(drop=True); st_sub_adj=residualize(st_sub,FEAT_ALL)
st_full_adj=residualize(st_log2,FEAT_ALL)
print('subset n',len(st_sub),'NaN',int(st_sub[FEAT_ALL].isna().sum().sum()))
PANEL6=['11-deoxyF','P5-S','F/11-deoxyF','F/E','DHEA-S/ P5-S','20a-DHF/20a-DHE']
def compare(dfa,feats):
    rows=[]
    a=dfa[dfa.ACC==1].sort_values('Pair.ID'); n=dfa[dfa.ACC==0].sort_values('Pair.ID')
    for f in feats:
        p_mw=mannwhitneyu(n[f],a[f]).pvalue; p_w=wilcoxon(a[f].values,n[f].values).pvalue
        rows.append(dict(Variable=f,diff_log2=a[f].mean()-n[f].mean(),p_MW=p_mw,p_Wilcoxon_paired=p_w))
    r=pd.DataFrame(rows).set_index('Variable'); r['FDR_MW']=multipletests(r.p_MW,method='fdr_bh')[1]; r['FDR_paired']=multipletests(r.p_Wilcoxon_paired,method='fdr_bh')[1]; return r
cmp_sub=compare(st_sub_adj,FEAT_ALL); cmp_full=compare(st_full_adj,FEAT_ALL)
print('significant (paired Wilcoxon FDR<0.05): subset',(cmp_sub.FDR_paired<0.05).sum(),'of',len(FEAT_ALL),'| full',(cmp_full.FDR_paired<0.05).sum())
print('subset, 6 panel markers:'); print(cmp_sub.loc[PANEL6].round(4).to_string()); print('full, 6 panel markers:'); print(cmp_full.loc[PANEL6,['diff_log2','FDR_paired']].round(4).to_string())
yS=st_sub_adj.ACC.values; XS=st_sub_adj[FEAT_ALL].values
vipS=pd.Series(vip_scores(SimpleImputer(strategy='median').fit_transform(XS),yS),index=FEAT_ALL).sort_values(ascending=False)
print('VIP>1 n',(vipS>1).sum()); print(vipS.head(12).round(2).to_dict()); print('VIP panel6',vipS[PANEL6].round(2).to_dict())
r2,q2,scS=plsda_r2q2(SimpleImputer(strategy='median').fit_transform(XS),yS); print('steroid PLS-DA subset R2Y=%.3f Q2=%.3f'%(r2,q2))
# nested feature selection as notebook cell 77 (two-stage + voting), 20x5
def get_vip(X,y): return vip_scores(X,y)
def fs_ens(Xtr,ytr):
    p=[mannwhitneyu(Xtr[ytr==0,i],Xtr[ytr==1,i])[1] for i in range(Xtr.shape[1])]; padj=multipletests(p,method='fdr_bh')[1]
    pls=PLSRegression(n_components=2).fit(Xtr,ytr); t,w,q=pls.x_scores_,pls.x_weights_,pls.y_loadings_; ss=(t**2).sum(0)*(q**2).sum(0); v=np.sqrt(w.shape[0]*((w**2)*ss).sum(1)/ss.sum())
    s1=np.where((padj<0.05)&(v>1.0))[0]
    if len(s1)<2: return s1
    X1=Xtr[:,s1]; wt=np.zeros(len(s1))
    wt+=(LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=0.5,max_iter=2000).fit(X1,ytr).coef_.ravel()!=0)
    rf=RandomForestClassifier(n_estimators=100,random_state=42).fit(X1,ytr); wt+=(rf.feature_importances_>rf.feature_importances_.mean())
    wt+=RFE(RandomForestClassifier(n_estimators=50,random_state=42),n_features_to_select=min(10,len(s1))).fit(X1,ytr).support_
    wt+=(LinearSVC(penalty='l1',dual=False,max_iter=2000,random_state=42).fit(X1,ytr).coef_.ravel()!=0)
    cr=np.array([abs(np.corrcoef(X1[:,i],ytr)[0,1]) for i in range(len(s1))]); wt+=(cr>np.nanmedian(cr))
    return s1[wt>=3]
def nested_fs(X,y,groups,feats,reps=20):
    cnt=Counter(); aucs=[]
    for r in range(reps):
        oof=np.zeros(len(y))
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=r).split(X,y,groups):
            imp=SimpleImputer(strategy='median').fit(X[tr]); sc=StandardScaler().fit(imp.transform(X[tr])); A=sc.transform(imp.transform(X[tr])); B=sc.transform(imp.transform(X[te]))
            sel=fs_ens(A,y[tr]); cnt.update([feats[i] for i in sel])
            oof[te]=LogisticRegression(C=1,max_iter=2000).fit(A[:,sel],y[tr]).predict_proba(B[:,sel])[:,1] if len(sel) else 0.5
        aucs.append(roc_auc_score(y,oof))
    return pd.Series(cnt).sort_values(ascending=False)/ (reps*5), np.mean(aucs), np.std(aucs)
freqS,aS,sS=nested_fs(XS,yS,st_sub_adj['Pair.ID'].values,FEAT_ALL)
print('nested (selection in fold) steroid AUC subset: %.3f (SD %.3f)'%(aS,sS)); print('selection frequency top 12:',freqS.head(12).round(2).to_dict()); print('panel6 freq:',freqS.reindex(PANEL6).fillna(0).round(2).to_dict())
pickle.dump({'cmp_sub':cmp_sub,'cmp_full':cmp_full,'vipS':vipS,'freqS':freqS,'nestedS':(aS,sS),'st_sub_adj':st_sub_adj,'st_full_adj':st_full_adj,'FEAT_ALL':FEAT_ALL,'scS':scS,'r2q2S':(r2,q2)},open(CACHE+'/sub_steroid.pkl','wb'))

# ============================================================================
# 9. Panel performance: Olink, ELISA, steroid and combined models
# ============================================================================
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_curve
def cv_grouped(X,y,groups,reps=20,seed=42):
    aucs=[]; P=np.zeros(len(y))
    for r in range(reps):
        oof=np.zeros(len(y))
        for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=seed+r).split(X,y,groups):
            sc=StandardScaler().fit(X[tr]); oof[te]=LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]),y[tr]).predict_proba(sc.transform(X[te]))[:,1]
        aucs.append(roc_auc_score(y,oof)); P+=oof/reps
    return np.mean(aucs),np.std(aucs),P
def cv_notebook(X,y,reps=20,seed=42):   # as in notebook cell 141 (not pair-grouped, fold-mean AUC)
    a=[]
    for r in range(reps):
        fa=[]
        for tr,te in RepeatedStratifiedKFold(n_splits=5,n_repeats=1,random_state=seed+r).split(X,y):
            sc=StandardScaler().fit(X[tr]); fa.append(roc_auc_score(y[te],LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]),y[tr]).predict_proba(sc.transform(X[te]))[:,1]))
        a.append(np.mean(fa))
    return np.mean(a),np.std(a)
def boot632(X,y,n_boot=1000,seed=42):
    rng=np.random.RandomState(seed); n=len(y); sc=StandardScaler(); lr=LogisticRegression(max_iter=1000)
    app=roc_auc_score(y,lr.fit(sc.fit_transform(X),y).predict_proba(sc.transform(X))[:,1]); oobs=[]
    for _ in range(n_boot):
        idx=rng.choice(n,n,replace=True); oob=np.setdiff1d(np.arange(n),idx)
        if len(oob)==0 or len(np.unique(y[idx]))<2 or len(np.unique(y[oob]))<2: continue
        s=StandardScaler().fit(X[idx]); oobs.append(roc_auc_score(y[oob],LogisticRegression(max_iter=1000).fit(s.transform(X[idx]),y[idx]).predict_proba(s.transform(X[oob]))[:,1]))
    oobs=np.array(oobs); eo=1-oobs.mean(); ea=1-app; R=max(0,min(1,(eo-ea)/(0.5-ea))) if 0.5-ea>0 else 0; w=min(0.632/(1-0.368*R),1)
    return app,(1-w)*app+w*oobs.mean(),np.percentile(oobs,2.5),np.percentile(oobs,97.5)
def boot_p(y,p1,p2,B=2000,seed=42):   # patient-level bootstrap of AUC difference (mean OOF probabilities)
    rng=np.random.RandomState(seed); d=[]; n=len(y)
    for _ in range(B):
        i=rng.choice(n,n,replace=True)
        if len(np.unique(y[i]))<2: continue
        d.append(roc_auc_score(y[i],p1[i])-roc_auc_score(y[i],p2[i]))
    d=np.array(d); return 2*min((d<=0).mean(),(d>=0).mean())
el=pd.read_csv(U+'NF_subset_inputs/ELISA_deid.csv')
def build(st_adj):
    M=st_adj[['rn','ACC','Pair.ID','Center']+PANEL6].merge(el[['RN','FAP_avg','SNCA_avg','S100A12_avg']],left_on='rn',right_on='RN').merge(npx[['Sample']+PANEL4].rename(columns={g:'NPX_'+g for g in PANEL4}),left_on='rn',right_on='Sample')
    for g in ['FAP','SNCA','S100A12']: M['E_'+g]=np.log2(M[g+'_avg']+1)
    return M
E3=['E_FAP','E_SNCA','E_S100A12']; N4=['NPX_'+g for g in PANEL4]
MODELS={'Olink 4 proteins':N4,'Olink 3 (no S100A12)':['NPX_FAP','NPX_SNCA','NPX_PSG1'],'ELISA 3 proteins':E3,'ELISA 2 (FAP+SNCA)':['E_FAP','E_SNCA'],'ELISA FAP only':['E_FAP'],'Steroid 6':PANEL6,
        'Combined ELISA3 + steroid6':E3+PANEL6,'Combined ELISA2 + steroid6':['E_FAP','E_SNCA']+PANEL6,'Combined FAP + steroid6':['E_FAP']+PANEL6}
perf={}; oofs={}
for tag,st_adj in [('full',st_full_adj),('subset',st_sub_adj)]:
    M=build(st_adj); Mc=M.dropna(subset=['FAP_avg','SNCA_avg','S100A12_avg']).reset_index(drop=True)
    print(f'\n== {tag}: n={len(M)}; ELISA-complete n={len(Mc)} (ACC {int(Mc.ACC.sum())}, NFA {int((Mc.ACC==0).sum())}); complete pairs {int((Mc.groupby("Pair.ID").size()==2).sum())}')
    y=Mc.ACC.values; g=Mc['Pair.ID'].values; rows=[]
    for name,cols in MODELS.items():
        X=Mc[cols].values; m,s,P=cv_grouped(X,y,g); app,b632,lo,hi=boot632(X,y); nb=cv_notebook(X,y) if tag=='full' and name in('ELISA 3 proteins','Steroid 6','Combined ELISA3 + steroid6') else (np.nan,np.nan)
        oofs[(tag,name)]=(y,P); rows.append(dict(model=name,n_feat=len(cols),apparent_AUC=app,boot632=b632,boot_lo=lo,boot_hi=hi,CV_AUC_pairgrouped=m,CV_SD=s,CV_AUC_notebookstyle=nb[0]))
    perf[tag]=pd.DataFrame(rows).set_index('model'); print(perf[tag].round(3).to_string())
    c='Combined ELISA3 + steroid6'
    for other in ['ELISA 3 proteins','Steroid 6','Combined ELISA2 + steroid6']:
        print(f'  bootstrap P ({c} vs {other}): {boot_p(y,oofs[(tag,c)][1],oofs[(tag,other)][1]):.3f}')
    if tag=='subset':
        Msub=Mc
        for gname in ['FAP_avg','SNCA_avg','S100A12_avg']:
            a=Mc.loc[Mc.ACC==1,gname]; n_=Mc.loc[Mc.ACC==0,gname]; print(f'  ELISA {gname}: NFA median {n_.median():.2f}, NF-ACC median {a.median():.2f}, MW P={mannwhitneyu(a,n_).pvalue:.2e}, single-marker AUC={max(roc_auc_score(Mc.ACC,Mc[gname]),1-roc_auc_score(Mc.ACC,Mc[gname])):.3f}')
        for gname in N4:
            au=roc_auc_score(Mc.ACC,Mc[gname]); print(f'  Olink {gname}: single-marker AUC={max(au,1-au):.3f}')
pickle.dump({'perf':perf,'oofs':oofs,'Msub':Msub},open(CACHE+'/perf.pkl','wb'))

# ============================================================================
# 10. Excel output and first version of the summary figure
# ============================================================================
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def apply_figure_style(sizes=(9,8,7)):
    plt.rcParams.update({'font.size':sizes[0],'axes.titlesize':sizes[0],'axes.labelsize':sizes[0],'legend.fontsize':sizes[1],
        'xtick.labelsize':sizes[2],'ytick.labelsize':sizes[2],'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left',
        'legend.frameon':False,'xtick.direction':'out','ytick.direction':'out','savefig.dpi':400,'savefig.bbox':'tight'})
def panel_letter(ax,letter): ax.text(-0.18,1.02,letter,transform=ax.transAxes,fontsize=10,fontweight='bold',va='bottom')

# ---------- Excel ----------
rs=res['sub_cov'].copy(); rf_=res['full']
t1=rs.join(rf_[['logFC','adj.P.Val']].rename(columns={'logFC':'logFC_full','adj.P.Val':'adjP_full'})).join(res['sub_pair'][['logFC','adj.P.Val']].rename(columns={'logFC':'logFC_paired_model','adj.P.Val':'adjP_paired_model'})).join(res['nf29_vs_53'][['logFC','adj.P.Val']].rename(columns={'logFC':'logFC_29vs53','adj.P.Val':'adjP_29vs53'}))
t1['DAP_subset']=(t1['adj.P.Val']<0.05)&(t1.logFC.abs()>np.log2(1.5)); t1['DAP_full']=(t1.adjP_full<0.05)&(t1.logFC_full.abs()>np.log2(1.5)); t1['plasma_detectable']=[plasma_ok(g) for g in t1.index]
t1=t1.sort_values('P.Value'); t1.index.name='Protein'
t2=stab_sub.copy(); t2['VIP']=vip.reindex(t2.index); t2['in_full_candidates']=t2.index.isin(S['full_cand']); t2['in_old_79_list']=t2.index.isin(old80); t2.index.name='Protein'
summ=pd.DataFrame(dap_rows)
with pd.ExcelWriter('NF_subset_results.xlsx') as w:
    summ.to_excel(w,sheet_name='DAP_summary',index=False)
    t1.to_excel(w,sheet_name='limma_subset_all')
    t1.loc[[g for g in PANEL4]].to_excel(w,sheet_name='panel4_proteins')
    t2.to_excel(w,sheet_name='stability_64_candidates')
    cmp_sub.join(cmp_full[['diff_log2','FDR_paired']].rename(columns={'diff_log2':'diff_log2_full','FDR_paired':'FDR_paired_full'})).join(vipS.rename('VIP_subset')).join(freqS.rename('nested_selection_freq')).sort_values('p_Wilcoxon_paired').to_excel(w,sheet_name='steroids_subset')
    perf['subset'].to_excel(w,sheet_name='models_subset_n56'); perf['full'].to_excel(w,sheet_name='models_full_n104')
# ---------- Figure ----------
# Methods:
# 1. 29 nonfunctional ACC and their 29 age- and sex-matched NFA controls were selected by Pair.ID.
# 2. Proteins were compared with a limma model adjusted for age, sex and centre (empirical Bayes moderated t, Benjamini-Hochberg FDR).
# 3. Panel b compares these log2 fold changes with those of the full cohort for the proteins that were differentially abundant in the full cohort.
# 4. Panel c is a two-component PLS-DA of the plasma-detectable differentially abundant proteins of the subset.
# 5. Panel d shows ROC curves from out-of-fold probabilities averaged over 20 repeats of pair-grouped five-fold cross-validation (logistic regression, standardised within folds).
apply_figure_style(sizes=(9,8,7))
C_ACC='#C0392B'; C_NFA='#2E6DA4'; GREY='#B8B8B8'
fig,axs=plt.subplots(2,2,figsize=(7.2,6.4)); (a,b),(c,d)=axs
x=rs.logFC; yv=-np.log10(rs['adj.P.Val']); sig=(rs['adj.P.Val']<0.05)&(x.abs()>np.log2(1.5))
a.scatter(x[~sig],yv[~sig],s=3,c=GREY,lw=0,rasterized=True); a.scatter(x[sig&(x<0)],yv[sig&(x<0)],s=4,c=C_NFA,lw=0,rasterized=True); a.scatter(x[sig&(x>0)],yv[sig&(x>0)],s=4,c=C_ACC,lw=0,rasterized=True)
a.axhline(-np.log10(0.05),color='k',lw=0.5,ls=':'); 
offs={'FAP':(1.2,1.0),'SNCA':(0.9,0.2),'S100A12':(1.0,1.2),'PSG1':(0.3,1.6)}
for g in PANEL4:
    a.scatter(x[g],yv[g],s=22,facecolor='none',edgecolor='k',lw=0.9,zorder=5); a.annotate(g,(x[g],yv[g]),xytext=(x[g]+offs[g][0],yv[g]+offs[g][1]),fontsize=8,arrowprops=dict(arrowstyle='-',lw=0.5,color='k'))
a.set_xlabel('log$_2$ fold change (nonfunctional ACC / NFA)'); a.set_ylabel('−log$_{10}$ FDR'); a.set_title('705 proteins lower, 18 higher in ACC'); a.margins(0.04)
fd=dap_of(rf_).index; b.scatter(rf_.loc[fd,'logFC'],rs.loc[fd,'logFC'],s=4,c=GREY,lw=0,rasterized=True)
lim=[min(rf_.loc[fd,'logFC'].min(),rs.loc[fd,'logFC'].min())-0.3,max(rf_.loc[fd,'logFC'].max(),rs.loc[fd,'logFC'].max())+0.3]; b.plot(lim,lim,color='k',lw=0.5,ls=':')
offb={'FAP':(0.9,-0.9),'SNCA':(1.0,-0.2),'S100A12':(-0.2,-1.3),'PSG1':(-1.9,0.5)}
for g in PANEL4:
    b.scatter(rf_.loc[g,'logFC'],rs.loc[g,'logFC'],s=22,facecolor='none',edgecolor='k',lw=0.9,zorder=5); b.annotate(g,(rf_.loc[g,'logFC'],rs.loc[g,'logFC']),xytext=(rf_.loc[g,'logFC']+offb[g][0],rs.loc[g,'logFC']+offb[g][1]),fontsize=8,arrowprops=dict(arrowstyle='-',lw=0.5,color='k'))
rr=np.corrcoef(rf_.loc[fd,'logFC'],rs.loc[fd,'logFC'])[0,1]
b.set_xlabel('log$_2$ fold change, full cohort (n = 106)'); b.set_ylabel('log$_2$ fold change, subset (n = 58)'); b.set_title(f'Fold changes agree (r = {rr:.2f}, 809 proteins)'); b.set_xlim(lim); b.set_ylim(lim)
sc_=S['pls_scores']; c.scatter(sc_[ysub==0,0],sc_[ysub==0,1],s=14,c=C_NFA,lw=0,label='NFA (n = 29)'); c.scatter(sc_[ysub==1,0],sc_[ysub==1,1],s=14,c=C_ACC,lw=0,label='Nonfunctional ACC (n = 29)')
c.set_xlabel('PLS-DA component 1'); c.set_ylabel('PLS-DA component 2'); c.set_title(f'64 candidate proteins: R$^2$Y = {S["r2q2"][0]:.2f}, Q$^2$ = {S["r2q2"][1]:.2f}'); c.legend(loc='lower left',handletextpad=0.2); c.margins(0.08)
cols={'ELISA 3 proteins':'#2E6DA4','Steroid 6':'#E08E0B','Combined ELISA3 + steroid6':'#222222'}; lab={'ELISA 3 proteins':'3 proteins (ELISA)','Steroid 6':'6 steroid markers','Combined ELISA3 + steroid6':'Combined'}
for k,col in cols.items():
    yy,pp=oofs[('subset',k)]; fpr,tpr,_=roc_curve(yy,pp); d.plot(fpr,tpr,color=col,lw=1.6 if 'Comb' in k else 1.1,label=f'{lab[k]}: {perf["subset"].loc[k,"CV_AUC_pairgrouped"]:.3f}')
d.plot([0,1],[0,1],color=GREY,lw=0.5,ls=':'); d.set_xlabel('1 − specificity'); d.set_ylabel('Sensitivity'); d.set_title('Cross-validated AUC (n = 56)'); d.legend(loc='lower right'); d.set_xlim(-0.02,1.02); d.set_ylim(-0.02,1.02)
for ax_,l in zip([a,b,c,d],'abcd'): panel_letter(ax_,l)
fig.tight_layout(h_pad=1.6,w_pad=1.4)
fig.savefig('NF_subset_summary.png')
plt.close(fig); print(summ.to_string(index=False))

# ============================================================================
# 11. Final summary figure and REPORT.md
# ============================================================================
# Methods:
# 1. 29 nonfunctional ACC and their 29 age- and sex-matched NFA controls were selected by Pair.ID.
# 2. Proteins were compared with a limma model adjusted for age, sex and centre (empirical Bayes moderated t, Benjamini-Hochberg FDR).
# 3. Panel b compares these log2 fold changes with those of the full cohort for the proteins that were differentially abundant in the full cohort.
# 4. Panel c is a two-component PLS-DA of the plasma-detectable differentially abundant proteins of the subset.
# 5. Panel d shows ROC curves from out-of-fold probabilities averaged over 20 repeats of pair-grouped five-fold cross-validation (logistic regression, standardised within folds).
apply_figure_style(sizes=(9,8,7))
fig,axs=plt.subplots(2,2,figsize=(7.2,6.4)); (a,b),(c,d)=axs
a.scatter(x[~sig],yv[~sig],s=3,c=GREY,lw=0,rasterized=True); a.scatter(x[sig&(x<0)],yv[sig&(x<0)],s=4,c=C_NFA,lw=0,rasterized=True); a.scatter(x[sig&(x>0)],yv[sig&(x>0)],s=4,c=C_ACC,lw=0,rasterized=True)
a.axhline(-np.log10(0.05),color='k',lw=0.5,ls=':')
pos={'FAP':(0.35,5.9),'SNCA':(-3.4,6.0),'S100A12':(0.45,3.9),'PSG1':(1.9,4.3)}
for g in PANEL4:
    a.scatter(x[g],yv[g],s=22,facecolor='none',edgecolor='k',lw=0.9,zorder=5); a.annotate(g,(x[g],yv[g]),xytext=pos[g],fontsize=8,arrowprops=dict(arrowstyle='-',lw=0.5,color='k'))
a.set_xlabel('log$_2$ fold change (nonfunctional ACC / NFA)'); a.set_ylabel('−log$_{10}$ FDR'); a.set_title('705 proteins lower, 18 higher in ACC'); a.margins(0.04); a.set_ylim(top=6.6)
b.scatter(rf_.loc[fd,'logFC'],rs.loc[fd,'logFC'],s=4,c=GREY,lw=0,rasterized=True); b.plot(lim,lim,color='k',lw=0.5,ls=':')
for g in PANEL4:
    b.scatter(rf_.loc[g,'logFC'],rs.loc[g,'logFC'],s=22,facecolor='none',edgecolor='k',lw=0.9,zorder=5); b.annotate(g,(rf_.loc[g,'logFC'],rs.loc[g,'logFC']),xytext=(rf_.loc[g,'logFC']+offb[g][0],rs.loc[g,'logFC']+offb[g][1]),fontsize=8,arrowprops=dict(arrowstyle='-',lw=0.5,color='k'))
b.set_xlabel('log$_2$ fold change, full cohort (n = 106)'); b.set_ylabel('log$_2$ fold change, subset (n = 58)'); b.set_title(f'Fold changes agree (r = {rr:.2f}, 809 proteins)'); b.set_xlim(lim); b.set_ylim(lim)
c.scatter(sc_[ysub==0,0],sc_[ysub==0,1],s=14,c=C_NFA,lw=0,label='NFA (n = 29)'); c.scatter(sc_[ysub==1,0],sc_[ysub==1,1],s=14,c=C_ACC,lw=0,label='Nonfunctional ACC (n = 29)')
c.set_xlabel('PLS-DA component 1'); c.set_ylabel('PLS-DA component 2'); c.set_title(f'64 candidate proteins: R$^2$Y = {S["r2q2"][0]:.2f}, Q$^2$ = {S["r2q2"][1]:.2f}'); c.margins(0.08); c.set_ylim(bottom=-13.5); c.legend(loc='lower left',handletextpad=0.2)
for k,col in cols.items():
    yy,pp=oofs[('subset',k)]; fpr,tpr,_=roc_curve(yy,pp); d.plot(fpr,tpr,color=col,lw=1.6 if 'Comb' in k else 1.1,label=f'{lab[k]}: {perf["subset"].loc[k,"CV_AUC_pairgrouped"]:.3f}')
d.plot([0,1],[0,1],color=GREY,lw=0.5,ls=':'); d.set_xlabel('1 − specificity'); d.set_ylabel('Sensitivity'); d.set_title('Cross-validated AUC (n = 56)'); d.legend(loc='lower right'); d.set_xlim(-0.02,1.02); d.set_ylim(-0.02,1.02)
for ax_,l in zip([a,b,c,d],'abcd'): panel_letter(ax_,l)
fig.tight_layout(h_pad=1.6,w_pad=1.4); fig.savefig('NF_subset_summary.png')
plt.close(fig)
ps=perf['subset']; pf=perf['full']; f3=lambda v:f'{v:.3f}'
rep=f"""# NF-ACC 대 matched NFA 재분석 요약

분석 대상은 비기능성 ACC 29명과 같은 Pair.ID의 NFA 29명(총 58명)입니다. 센터 구성은 ACC가 AMC 21, SNUH 8이고 NFA가 AMC 10, SNUH 19입니다. ELISA 결측 2건(ACC30, NFA37)이 모두 이 subset에 속해 ELISA 기반 모델은 56명(완전한 짝 27쌍)으로 분석했습니다.

![NF subset summary](NF_subset_summary.png)

그림. (a) subset limma volcano, (b) 전체 코호트 DAP 809개의 log2 fold change 비교, (c) 혈장 검출 후보 64개의 PLS-DA, (d) pair-grouped 교차검증 ROC.

## 방법

- limma는 노트북 밖 R에서 수행되어 코드가 없으므로 Python으로 구현했습니다(연령, 성별, 센터 보정, empirical Bayes, BH FDR < 0.05, |FC| > 1.5). 전체 코호트에서 DAP 809개(원고 805개), SNCA logFC {rf_.loc['SNCA','logFC']:.2f}(원고 −3.65)로 재현되었습니다.
- 혈장 검출 필터는 Blood_immunoassay 목록에 있거나 blood_ms_concentration 농도가 1e7 pg/L을 넘는 단백질로 정의했습니다. 이 기준은 기존 79개 후보 목록을 가장 잘 재현했습니다(센터 미보정 모형에서 80개 중 78개 일치).
- 교차검증은 원고 기술대로 pair-grouped 20회 반복 5-fold로 통일했고, 표준화와 로지스틱 회귀 적합은 fold 안에서 수행했습니다. 스테로이드 연령·성별 잔차 보정은 subset 58명 안에서 다시 추정했습니다.
- 전체 코호트에 같은 함수를 적용하면 combined {f3(pf.loc['Combined ELISA3 + steroid6','CV_AUC_pairgrouped'])}, ELISA {f3(pf.loc['ELISA 3 proteins','CV_AUC_pairgrouped'])}, steroid {f3(pf.loc['Steroid 6','CV_AUC_pairgrouped'])}로 원고 수치(0.960, 0.909, 0.905)와 가깝습니다.

## 단백체

| 분석 | DAP | 감소 | 증가 | 혈장 검출 후보 |
|---|---|---|---|---|
| 전체 106명 | 809 | 767 | 42 | 71 |
| Subset 58명 (연령·성별·센터 보정) | 723 | 705 | 18 | 64 |
| Subset 58명 (paired 모형) | 965 | 933 | 32 | 94 |
| NF-ACC 29 대 NFA 53 | 844 | 820 | 24 | 76 |

- 전체 코호트 DAP 809개의 logFC는 subset과 r = {rr:.3f}로 일치했고 방향은 모두 같았습니다.
- 패널 단백질 (subset logFC, FDR): FAP {rs.loc['FAP','logFC']:.2f}, {rs.loc['FAP','adj.P.Val']:.1e}; SNCA {rs.loc['SNCA','logFC']:.2f}, {rs.loc['SNCA','adj.P.Val']:.1e}; PSG1 {rs.loc['PSG1','logFC']:.2f}, {rs.loc['PSG1','adj.P.Val']:.4f}; S100A12 {rs.loc['S100A12','logFC']:.2f}, {rs.loc['S100A12','adj.P.Val']:.2f}.
- S100A12는 주 모형에서 DAP 기준을 충족하지 못했습니다. paired 모형(FDR {res['sub_pair'].loc['S100A12','adj.P.Val']:.3f})과 29 대 53 분석(FDR {res['nf29_vs_53'].loc['S100A12','adj.P.Val']:.3f})에서는 유의했지만 효과 크기는 전체 코호트(logFC {rf_.loc['S100A12','logFC']:.2f})보다 작았습니다.
- 후보 64개 중 ACC에서 증가한 단백질은 CNDP1과 PSG1 둘뿐입니다.
- Stability selection 평균 선택 빈도 상위: {', '.join(f'{g} {stab_sub.loc[g,"Average_Freq"]:.2f}' for g in stab_sub.index[:8])}. PSG1은 27위였습니다.

## 스테로이드

- 47개 변수 중 paired Wilcoxon FDR < 0.05는 subset에서 {int((cmp_sub.FDR_paired<0.05).sum())}개, 전체 코호트에서 {int((cmp_full.FDR_paired<0.05).sum())}개였습니다.
- 6-marker 패널의 subset FDR: {', '.join(f'{k} {cmp_sub.loc[k,"FDR_paired"]:.3f}' for k in PANEL6)}.
- fold 안에서 변수 선택을 반복한 nested AUC는 {aS:.3f} (SD {sS:.3f})였고, 선택 빈도는 P5-S {freqS['P5-S']:.2f}, DHEA-S/P5-S {freqS['DHEA-S/ P5-S']:.2f}, 11-deoxyF/17a-OHP4 {freqS['11-deoxyF/ 17a-OHP4']:.2f}, 20a-DHF/20a-DHE {freqS['20a-DHF/20a-DHE']:.2f}, 11-deoxyF {freqS['11-deoxyF']:.2f} 순이었습니다. F/11-deoxyF와 F/E는 거의 선택되지 않았습니다.

## 모델 성능 (subset, n = 56)

| 모델 | Apparent AUC | Bootstrap .632+ | CV AUC (SD) |
|---|---|---|---|
""" + '\n'.join(f"| {k} | {f3(ps.loc[k,'apparent_AUC'])} | {f3(ps.loc[k,'boot632'])} | {f3(ps.loc[k,'CV_AUC_pairgrouped'])} ({f3(ps.loc[k,'CV_SD'])}) |" for k in ps.index) + """

- Combined 모델과 ELISA 3-단백질 모델의 차이는 환자 단위 bootstrap P = 0.27로 유의하지 않았고, steroid 단독과의 차이는 P = 0.023이었습니다.
- S100A12를 뺀 모델(ELISA 2 + steroid 6)의 성능은 9-marker 모델과 차이가 없었습니다(P = 0.44).

## 한계와 확인할 점

- limma는 R 원본이 아니라 재구현이며 DAP 수가 원고와 4개 다릅니다.
- 기존 보정 파일(ACC_plasma_log2_residual_adjusted.csv)에서 17a-OHP4와 B는 잔차 보정이 적용되지 않았고, 노트북의 스테로이드 feature 범위(columns[10:])는 이 두 변수를 뺀 45개입니다. 이번 분석은 47개 모두 보정해 사용했습니다.
- NF-ACC는 임상 파일의 hormone 열(NFAI) 기준이며 ODST 기준의 엄격한 정의는 적용하지 않았습니다.
- 표본이 58명이므로 bootstrap 신뢰구간이 넓습니다.
"""
open('REPORT.md','w',encoding='utf-8').write(rep); print(len(rep))
