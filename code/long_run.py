import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45_long.pkl'); b['valm']=b.value_eur/1e6; b['qm']=b.qty_100kg/1e3
def cd(s): return pd.factorize(s,sort=True)[0]
def run(d,y,cut,label,lastm=None):
    d=d.copy(); c=pd.Period(cut,'M')
    d['did']=d.cbam*(d.ym>=c)
    d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    r=ppmlhdfe(d[y].to_numpy(),d[['did']].to_numpy(),fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],cluster=d.p.to_numpy(),names=['did'])
    be,se=r.beta[0],r.se[0]; lo,hi=100*(np.exp(be-1.96*se)-1),100*(np.exp(be+1.96*se)-1)
    print(f"{label:55s} {100*(np.exp(be)-1):7.1f}% [{lo:6.1f},{hi:6.1f}] z={be/se:6.2f} N={r.nobs:,}",flush=True); return be,se
H1=b[b.ym<=pd.Period('2026-06','M')]
print("MAIN SPEC, post Jan-Jun 2026, varying start of sample")
for s in ['2015-01','2017-01','2019-01']:
    run(H1[H1.ym>=pd.Period(s,'M')],'valm','2026-01',f'value, sample from {s}')
run(H1,'qm','2026-01','quantity, sample from 2015-01')
x=H1[~H1.ym.between(pd.Period('2020-03','M'),pd.Period('2021-12','M'))]
run(x,'valm','2026-01','value, 2015+ excl. Mar2020-Dec2021 (COVID)')
x=H1[~H1.ym.between(pd.Period('2022-02','M'),pd.Period('2022-12','M'))]
run(x,'valm','2026-01','value, 2015+ excl. Feb-Dec 2022 (war/energy)')
run(b,'valm','2026-01','value, 2015+, post Jan-Aug 2026')
# Randomisation
PRE,POST=24,5
rows=[]
for c in pd.period_range('2017-01','2026-01',freq='M'):
    lo,hi=c-PRE,c+POST
    if hi>b.ym.max(): continue
    d=b[(b.ym>=lo)&(b.ym<=hi)].copy(); d['did']=d.cbam*(d.ym>=c)
    d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    try:
        r=ppmlhdfe(d.valm.to_numpy(),d[['did']].to_numpy(),fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],cluster=d.p.to_numpy(),names=['did'])
        rows.append({'cut':str(c),'beta':r.beta[0],'se':r.se[0],'pct':100*(np.exp(r.beta[0])-1),'z':r.beta[0]/r.se[0],'N':r.nobs})
    except Exception as e: print(c,'FAIL',e)
res=pd.DataFrame(rows); res.to_csv('/home/claude/out/long_randomisation.csv',index=False)
t=res[res.cut=='2026-01'].iloc[0]; p=res[res.cut!='2026-01']
print(f"\nRI: true {t.pct:.1f}% z={t.z:.2f}; placebos n={len(p)} mean={p.pct.mean():+.1f}% sd={p.pct.std():.1f} min={p.pct.min():.1f} max={p.pct.max():.1f}")
k=(p.beta<=t.beta).sum(); print('as negative:',k,' p=',(1+k)/(1+len(p)))
q=p[~p.cut.between('2025-08','2025-12')]; k2=(q.beta<=t.beta).sum(); print('excl overlap Aug-Dec2025 n=',len(q),'min',q.pct.min(),'p=',(1+k2)/(1+len(q)))
nov=res[res.cut.isin(sorted(res.cut)[::-1][0:1])]
nonov=[c for c in p.cut if (pd.Period('2026-01','M')-pd.Period(c,'M')).n%30==0]
print('non-overlapping (30m spacing):',len(nonov))
k3=(p[p.cut.isin(nonov)].beta<=t.beta).sum(); print(' p=',(1+k3)/(1+len(nonov)))
print('placebos 2018-2019:',p[p.cut.between('2018-01','2019-12')].pct.describe()[['min','max']].round(1).to_dict())
print('DONE')
