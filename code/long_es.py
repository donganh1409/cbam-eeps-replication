import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
res=pd.read_csv('out/long_randomisation.csv'); t=res[res.cut=='2026-01'].iloc[0]; p=res[res.cut!='2026-01']
for sp in (6,):
    cs=[str(pd.Period('2026-01','M')-sp*i) for i in range(1,40)]; q=p[p.cut.isin(cs)]
    k=(q.beta<=t.beta).sum(); print('6-month spaced placebos n=',len(q),'as neg',k,'p=',(1+k)/(1+len(q)),'min',q.pct.min().round(1))
b=pd.read_pickle('data/comext/panel45_long.pkl'); b['valm']=b.value_eur/1e6
d=b[b.ym<=pd.Period('2026-06','M')].copy()
def cd(s): return pd.factorize(s,sort=True)[0]
d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
yr=d.ym.dt.year; names=[];X=[]
for y in range(2015,2026):
    if y==2024: continue
    names.append(f'y{y}'); X.append((d.cbam*(yr==y)).to_numpy().astype(float))
for m,lab in [(pd.Period('2025-07','M'),None)]: pass
d['h2']=((d.ym>=pd.Period('2025-07','M'))&(d.ym<=pd.Period('2025-12','M')))
# split 2025 into H1/H2
X=[x for n,x in zip(names,X) if n!='y2025']; names=[n for n in names if n!='y2025']
X.append((d.cbam*((yr==2025)&~d.h2)).to_numpy().astype(float)); names.append('2025H1')
X.append((d.cbam*d.h2).to_numpy().astype(float)); names.append('2025H2')
X.append((d.cbam*(yr==2026)).to_numpy().astype(float)); names.append('2026H1')
r=ppmlhdfe(d.valm.to_numpy(),np.column_stack(X),fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],cluster=d.p.to_numpy(),names=names)
for n,b_,s in zip(names,r.beta,r.se): print(f"{n:8s} {100*(np.exp(b_)-1):7.1f}% [{100*(np.exp(b_-1.96*s)-1):6.1f},{100*(np.exp(b_+1.96*s)-1):6.1f}] z={b_/s:5.2f}")
print('N',r.nobs)
