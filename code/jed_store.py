import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); b['valm']=b.value_eur/1e6; b['qm']=b.qty_100kg/1e3
b=b[b.ym<=pd.Period('2026-06','M')].copy()
cd=lambda s: pd.factorize(s,sort=True)[0]
b['pk']=cd(b.partner+'|'+b['product']); b['pt']=cd(b.partner+'|'+b.ym.astype(str)); b['k']=cd(b['product']); b['p']=cd(b.partner)
print(b[b.cbam==1].groupby('sector')['product'].nunique())
h2=((b.ym>=pd.Period('2025-07','M'))&(b.ym<=pd.Period('2025-12','M'))).astype(float)
p26=(b.ym>=pd.Period('2026-01','M')).astype(float)
secs=['steel72','steel73','alu76','fert','cement']
X=[];names=[]
for s in secs:
    m=((b.cbam==1)&(b.sector==s)).astype(float)
    X+= [m*h2,m*p26]; names+=[f'{s}:2025H2',f'{s}:2026H1']
X=np.column_stack(X)
for y in ['valm','qm']:
    r=ppmlhdfe(b[y].to_numpy(),X,fe=[b.pk.to_numpy(),b.pt.to_numpy(),b.k.to_numpy()],cluster=b.p.to_numpy(),names=names)
    print('==',y)
    for i,n in enumerate(names): print(f"{n:18s} {100*(np.exp(r.beta[i])-1):7.1f}% [{100*(np.exp(r.beta[i]-1.96*r.se[i])-1):6.1f},{100*(np.exp(r.beta[i]+1.96*r.se[i])-1):6.1f}] z={r.beta[i]/r.se[i]:5.2f}")
# cumulative: sum of 2025H2+2026H1 vs same 12 months a year before, by sector (net of covered vs uncovered)
