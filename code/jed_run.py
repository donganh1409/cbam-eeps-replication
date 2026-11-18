import sys,time; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe, cluster_bootstrap
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); b['valm']=b.value_eur/1e6; b['qm']=b.qty_100kg/1e3
def cd(s): return pd.factorize(s,sort=True)[0]
def prep(d,cut='2026-01'):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['gt']=cd(d.ctrl_group+'|'+d.ym.astype(str)); d['st']=cd(d.sector+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    d['did']=d.cbam*(d.ym>=pd.Period(cut,'M')); return d
def pr(lab,r,i=0):
    be,se=r.beta[i],r.se[i]; print(f"{lab:62s} {100*(np.exp(be)-1):7.1f}% [{100*(np.exp(be-1.96*se)-1):6.1f},{100*(np.exp(be+1.96*se)-1):6.1f}] z={be/se:5.2f} N={r.nobs:,}",flush=True)
def fit(d,fe,y='valm',cl='p',X=None,names=['did']):
    X=d[['did']].to_numpy() if X is None else X
    c={'p':d.p.to_numpy(),'k':d.k.to_numpy(),'pk':d.pk.to_numpy(),'2':[d.p.to_numpy(),d.k.to_numpy()]}[cl]
    return ppmlhdfe(d[y].to_numpy(),X,fe=[d[f].to_numpy() for f in fe],cluster=c,names=names)
H1=b[b.ym<=pd.Period('2026-06','M')]
print('A. STEPWISE on common sample vs full sample (value, Jan-Jun 2026)')
d=prep(H1); pr('full sample, baseline FE (pk,pt,k)',fit(d,('pk','pt','k')))
c5=d[d.ctrl_group.isin(['cement','ch72','ch73','ch76','fert_n'])]
pr('common sample (5 groups), baseline FE (pk,pt,k)',fit(c5,('pk','pt','k')))
pr('common sample, chapter-by-month FE (pk,pt,gt)',fit(c5,('pk','pt','gt')))
print('   by ctrl_group, baseline FE within group (pk,pt) -- covered vs uncovered in that group')
for g in ['cement','ch72','ch73','ch76','fert_n']:
    x=c5[c5.ctrl_group==g]
    if x.cbam.nunique()<2: print(g,'one arm'); continue
    try: pr('  only '+g+f' (cov={x[x.cbam==1]["product"].nunique()},unc={x[x.cbam==0]["product"].nunique()})',fit(x,('pk','pt')))
    except Exception as e: print(g,'FAIL',e)
print('B. CLUSTERING (baseline, full sample)')
pr('cluster partner (45)',fit(d,('pk','pt','k'),cl='p'))
pr('cluster product (126)',fit(d,('pk','pt','k'),cl='k'))
pr('cluster partner-product',fit(d,('pk','pt','k'),cl='pk'))
pr('two-way partner & product',fit(d,('pk','pt','k'),cl='2'))
pr('within-sector (common), two-way',fit(c5,('pk','pt','gt'),cl='2'))
print('C. HS6/HS4 lines with mixed coverage dropped')
mixed=['250700']
x=d[~d['product'].isin(mixed)]; pr('drop 250700 (HS6 broader than Annex I CN8)',fit(x,('pk','pt','k')))
print('D. BOOTSTRAP 999 (baseline, partner clusters)'); t=time.time()
X=d[['did']].to_numpy()
bs=cluster_bootstrap(d.valm.to_numpy(),X,[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],d.p.to_numpy(),B=999,seed=1,names=['did']) if False else None
print('skipped heavy bootstrap in this block',time.time()-t)
print('DONE')
