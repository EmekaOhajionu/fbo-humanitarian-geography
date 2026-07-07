#!/usr/bin/env python3
"""CORRECTED final analysis: authoritative classification + corrected DHS Muslim
shares, clean DRC aggregation (official territoire/province), recompute H1/H2/H3."""
import sys, os, re, unicodedata, json
import numpy as np, pandas as pd, pyreadstat
import statsmodels.formula.api as smf
from scipy.stats import chi2_contingency
UP="/sessions/jolly-beautiful-newton/mnt/uploads"; OUT="/sessions/jolly-beautiful-newton/mnt/outputs/repln"
def nlow(s): return s.astype(str).str.strip().str.lower()
def acc(s):
    s=str(s).lower().strip()
    s=''.join(c for c in unicodedata.normalize('NFKD',s) if not unicodedata.combining(c))
    return re.sub(r'\s+',' ',re.sub(r'[-_]',' ',s)).strip()
R={}

# ============== authoritative DRC province Muslim share (weighted) ==============
df,meta=pyreadstat.read_dta(f"{UP}/CDIR81FL.dta",usecols=['v024','v130','v005'])
lbl=meta.variable_value_labels['v024']
df['prov']=df['v024'].map(lbl); df['w']=df['v005']/1e6; df['m']=(df['v130']==5).astype(int)
prov=(df.groupby('prov').apply(lambda x:(x['m']*x['w']).sum()/x['w'].sum())
      .reset_index().rename(columns={0:'muslim_share'}))
prov['key']=prov['prov'].apply(acc)
prov[['prov','muslim_share']].to_csv(f"{OUT}/drc_province_muslim_authoritative.csv",index=False)
print("DRC corrected Muslim share: max=%.3f (%s) mean=%.3f"%(
    prov['muslim_share'].max(), prov.loc[prov['muslim_share'].idxmax(),'prov'], prov['muslim_share'].mean()))

# ============== NIGERIA ==============
nga=pd.read_csv(f"{UP}/nga_3w_master_geolocated.csv",low_memory=False)
codes=pd.read_csv(f"{UP}/nga_org_faithcodes_v2.csv")
nga['faith_code']=nlow(nga['organisation']).map(dict(zip(nlow(codes['organisation']),codes['faith_code']))).fillna('Ambiguous')
nga['is_fbo']=nga['faith_code'].isin(['Christian','Muslim']).astype(int)
def fbo_share(d,unit):
    dd=d[['organisation',unit,'faith_code']].drop_duplicates(['organisation',unit])
    tot=dd.groupby(unit).size().rename('n_total_raw')
    c=dd[dd.faith_code!='Ambiguous'].groupby(unit)['faith_code']
    s=pd.DataFrame({'n_classified':c.size(),
        'n_fbo':c.apply(lambda x:x.isin(['Christian','Muslim']).sum()),
        'n_secular':c.apply(lambda x:(x=='Secular').sum())}).join(tot)
    s['fbo_share']=s['n_fbo']/s['n_classified']
    s['log_total_orgs']=np.log(s['n_total_raw']+1)
    return s.reset_index()
nl=fbo_share(nga,'lga')
nm=pd.DataFrame({'state':['Adamawa','Borno','Yobe'],'muslim_share':[0.4395,0.9086,0.9894]})
sb=nga.groupby('lga')['sector'].nunique().rename('sector_breadth').reset_index()
ls=nga[['lga','state']].drop_duplicates()
ngareg=nl.merge(ls,on='lga').merge(nm,on='state').merge(sb,on='lga').dropna(subset=['fbo_share','muslim_share'])
nl.merge(ls,on='lga').merge(nm,on='state').to_csv(f"{OUT}/nga_lga_summary.csv",index=False)
print("\n[NIGERIA] LGAs=%d  reg N=%d"%(len(nl),len(ngareg)))
for lab,f in {"M1":"fbo_share~muslim_share","M2":"fbo_share~muslim_share+log_total_orgs",
  "M3":"fbo_share~muslim_share+log_total_orgs+sector_breadth","M4":"fbo_share~muslim_share+log_total_orgs+C(state)"}.items():
    m=smf.ols(f,data=ngareg).fit(cov_type="HC3")
    print(f"  {lab}: muslim={m.params.get('muslim_share',np.nan):+.3f}({m.bse.get('muslim_share',np.nan):.3f},p={m.pvalues.get('muslim_share',1):.3f}) "
          f"logorg={m.params.get('log_total_orgs',np.nan):+.3f}({m.bse.get('log_total_orgs',np.nan):.3f},p={m.pvalues.get('log_total_orgs',1):.3f}) R2={m.rsquared:.3f}")
    if lab=="M2": R['nga']={'muslim':round(m.params['muslim_share'],3),'muslim_p':round(m.pvalues['muslim_share'],4),
                            'logorg':round(m.params['log_total_orgs'],3),'logorg_p':round(m.pvalues['log_total_orgs'],4),'N':int(m.nobs)}

# H2 Nigeria
sub=nga[nga.faith_code.isin(['Christian','Muslim','Secular'])].copy()
sub['g']=np.where(sub.is_fbo==1,'FBO','NFBO')
pr=sub[['organisation','lga','sector','g']].drop_duplicates()  # presence records
ct=pd.crosstab(pr['g'],pr['sector']); chi,p,dof,_=chi2_contingency(ct)
print("  H2 chi2=%.1f df=%d p=%.4f (presence records)"%(chi,dof,p)); R['nga']['chi2']=round(chi,1); R['nga']['chi2_df']=dof
osec=sub[['organisation','sector','g']].drop_duplicates()
sh=pd.crosstab(osec['g'],osec['sector']); sh=(sh.div(sh.sum(1),0)*100).round(1).T
sh.to_csv(f"{OUT}/nga_sector_shares.csv");

# ============== DRC ==============
drc=pd.read_csv(f"{UP}/drc_3w_master_geolocated.csv",low_memory=False)
drc=drc[nlow(drc['organisation'])!='autre'].copy()
codes=pd.read_csv(f"{UP}/drc_org_faithcodes_v2.csv")
drc['faith_code']=nlow(drc['organisation']).map(dict(zip(nlow(codes['organisation']),codes['faith_code']))).fillna('Ambiguous')
drc['is_fbo']=drc['faith_code'].isin(['Christian','Muslim']).astype(int)
drc['unit']=drc['territoire_official'].fillna(drc['territoire'])
dl=fbo_share(drc,'unit')
tpr=drc[['unit','province_official']].dropna().drop_duplicates('unit'); tpr['key']=tpr['province_official'].apply(acc)
dl=dl.merge(tpr[['unit','province_official','key']],on='unit',how='left').merge(prov[['key','muslim_share']],on='key',how='left')
dl.to_csv(f"{OUT}/drc_terr_summary.csv",index=False)
drcreg=dl[dl['n_total_raw']>=5].dropna(subset=['fbo_share','muslim_share']).copy()
print("\n[DRC] territoires=%d  >=5&matched N=%d"%(len(dl),len(drcreg)))
for lab,f in {"M1":"fbo_share~muslim_share","M2":"fbo_share~muslim_share+log_total_orgs"}.items():
    m=smf.ols(f,data=drcreg).fit(cov_type="HC3")
    print(f"  {lab}: muslim={m.params.get('muslim_share',np.nan):+.3f}({m.bse.get('muslim_share',np.nan):.3f},p={m.pvalues.get('muslim_share',1):.3f}) "
          f"logorg={m.params.get('log_total_orgs',np.nan):+.3f} R2={m.rsquared:.3f}")
    if lab=="M2": R['drc']={'muslim':round(m.params['muslim_share'],3),'muslim_p':round(m.pvalues['muslim_share'],4),
                            'logorg':round(m.params['log_total_orgs'],3),'logorg_p':round(m.pvalues['log_total_orgs'],4),'N':int(m.nobs)}

# DRC sector standardization
SEC={'protection':'Protection','sante':'Health','cluster sante':'Health','nutrition':'Nutrition',
 'securite alimentaire':'Food Security','education':'Education','cluster education':'Education',
 'eau assainissement et hygiene':'WASH','eau hygiene et assainissement':'WASH','wash':'WASH','eau':'WASH',
 'assainissement':'WASH','eau hygiene assenissement':'WASH','abris/ame':'Shelter & NFI','abris':'Shelter & NFI',
 'ame':'Shelter & NFI','ame et abris':'Shelter & NFI','abris et non vivres':'Shelter & NFI','abri':'Shelter & NFI',
 'coordination et gestion des camps':'CCCM','cccm':'CCCM'}
def secstd(v):
    k=acc(v)
    if k.startswith('protection'): return 'Protection'
    return SEC.get(k,np.nan)
drc['sec']=drc['cluster'].apply(secstd)
ds=drc[drc.faith_code.isin(['Christian','Muslim','Secular'])].copy(); ds['g']=np.where(ds.is_fbo==1,'FBO','NFBO')
ds=ds.dropna(subset=['sec'])
pr=ds[['organisation','unit','sec','g']].drop_duplicates(); ct=pd.crosstab(pr['g'],pr['sec']); chi,p,dof,_=chi2_contingency(ct)
print("  H2 chi2=%.1f df=%d p=%.4f (presence records, %d sectors)"%(chi,dof,p,ct.shape[1])); R['drc']['chi2']=round(chi,1); R['drc']['chi2_df']=dof
osec=ds[['organisation','sec','g']].drop_duplicates(); sh=pd.crosstab(osec['g'],osec['sec']); (sh.div(sh.sum(1),0)*100).round(1).T.to_csv(f"{OUT}/drc_sector_shares.csv")
json.dump(R,open(f"{OUT}/key_results.json","w"),indent=2)
print("\n=== KEY RESULTS ==="); print(json.dumps(R,indent=2))
