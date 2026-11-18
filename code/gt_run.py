import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); b['valm']=b.value_eur/1e6
b=b[b.ctrl_group.isin(['cement','ch72','ch73','ch76','fert_n'])].copy()
def cd(s): return pd.factorize(s,sort=True)[0]
def prep(d,cut=None):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['gt']=cd(d.ctrl_group+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    if cut is not None: d['did']=d.cbam*(d.ym>=pd.Period(cut,'M'))
    return d
def fit(d,X,names,fe=('pk','pt','gt')):
    return ppmlhdfe(d.valm.to_numpy(),X,fe=[d[f].to_numpy() for f in fe],cluster=d.p.to_numpy(),names=names)
def pr(lab,r,i=0):
    be,se=r.beta[i],r.se[i]; print(f"{lab:48s} {100*(np.exp(be)-1):7.1f}% [{100*(np.exp(be-1.96*se)-1):6.1f},{100*(np.exp(be+1.96*se)-1):6.1f}] z={be/se:5.2f} N={r.nobs:,}",flush=True)
H1=b[b.ym<=pd.Period('2026-06','M')]
d=prep(H1,'2026-01'); r=fit(d,d[['did']].to_numpy(),['did']); pr('sector-by-month FE (5 groups), Jan-Jun',r)
dd=prep(b,'2026-01'); r=fit(dd,dd[['did']].to_numpy(),['did']); pr('sector-by-month FE, Jan-Aug',r)
r=fit(d,d[['did']].to_numpy(),['did'],fe=('pk','pt','gt','k')); pr('+ product FE',r)
# event study
e=H1[H1.ym>=pd.Period('2024-01','M')]; e=prep(e); ym=e.ym.astype(str); X=[];names=[]
e['h2']=(e.ym>=pd.Period('2025-07','M'))&(e.ym<=pd.Period('2025-12','M'))
X.append((e.cbam*((e.ym.dt.year==2025)&~e.h2)).to_numpy().astype(float)); names.append('2025H1')
X.append((e.cbam*e.h2).to_numpy().astype(float)); names.append('2025H2')
for m in sorted(e[e.ym.dt.year==2026].ym.unique()): X.append((e.cbam*(e.ym==m)).to_numpy().astype(float)); names.append(str(m))
r=fit(e,np.column_stack(X),names)
for i,n in enumerate(names): pr('ES '+n,r,i)
# RI
rows=[]
for c in pd.period_range('2020-07','2026-01',freq='M'):
    lo,hi=c-24,c+5
    if hi>b.ym.max(): continue
    x=prep(b[(b.ym>=lo)&(b.ym<=hi)],str(c))
    try: r=fit(x,x[['did']].to_numpy(),['did']); rows.append((str(c),r.beta[0],100*(np.exp(r.beta[0])-1),r.beta[0]/r.se[0]))
    except Exception as ex: print(c,'FAIL')
res=pd.DataFrame(rows,columns=['cut','beta','pct','z']); res.to_csv('/home/claude/out/gt_randomisation.csv',index=False)
t=res[res.cut=='2026-01'].iloc[0]; p=res[res.cut!='2026-01']; k=(p.beta<=t.beta).sum()
print(f"RI: true {t.pct:.1f}% z={t.z:.2f}; placebos n={len(p)} mean={p.pct.mean():+.1f} sd={p.pct.std():.1f} min={p.pct.min():.1f} max={p.pct.max():.1f}; as neg={k}; p={(1+k)/(1+len(p)):.3f}")
cs=[str(pd.Period('2026-01','M')-6*i) for i in range(1,40)]; q=p[p.cut.isin(cs)]; k2=(q.beta<=t.beta).sum(); print('6m-spaced n=',len(q),'p=',(1+k2)/(1+len(q)))
print('DONE')
