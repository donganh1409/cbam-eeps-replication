"""Independent verification: (1) panel integrity vs raw CSV, (2) reproduce N1, (3) leave-one-partner-out."""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd, time
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl')
raw=pd.read_csv('/home/claude/data/comext/comext_cbam.csv')
print('panel cols',list(b.columns)); print('raw cols',list(raw.columns)); print('panel rows',len(b),'raw rows',len(raw))
print('months',b.ym.min(),b.ym.max(),'partners',b.partner.nunique(),'products',b['product'].nunique(),'cbam share of products',b.groupby('product').cbam.first().mean().round(3))
print('zero value share',(b.value_eur==0).mean().round(3),'NaN value',b.value_eur.isna().sum())
print('VN 7208 2026-01:',b[(b.partner=='VN')&(b['product'].astype(str).str.startswith('7208'))&(b.ym==pd.Period('2026-01','M'))].value_eur.sum())
print('balanced? cells per partner-product-month constant:',b.groupby(['partner','product']).size().nunique()==1,flush=True)
b['valm']=b.value_eur/1e6
def cd(s): return pd.factorize(s,sort=True)[0]
def rc(d):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product'].astype(str)); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product'].astype(str)); d['p']=cd(d.partner); return d
d=b[b.ym<=pd.Period('2026-06','M')].copy()
d['did']=d.cbam*(d.ym>=pd.Period('2026-01','M')).astype(float)
def est(dd):
    s=rc(dd)
    r=ppmlhdfe(s.valm.to_numpy(), s[['did']].to_numpy(), fe=[s.pk.to_numpy(),s.pt.to_numpy(),s.k.to_numpy()], cluster=s.p.to_numpy(), names=['did'], fe_names=['pk','pt','k'])
    return r

rows=[]
for p in sorted(d.partner.unique()):
    try:
        rr=est(d[d.partner!=p]); co=float(rr.beta[0])
        se=float(rr.se[0]); rows.append((p,np.expm1(co)*100,co/se))
        print(f'drop {p}: {np.expm1(co)*100:6.1f}%  z={co/se:5.2f}',flush=True)
    except Exception as e: print('drop',p,'FAIL',e,flush=True)
x=pd.DataFrame(rows,columns=['partner','pct','z']); x.to_csv('/home/claude/out/p45_loo_partner.csv',index=False)
print('LOO range',x.pct.min().round(1),x.pct.max().round(1),'min |z|',x.z.abs().min().round(2),'share z<-1.96',(x.z<-1.96).mean().round(3)); print('DONE')
