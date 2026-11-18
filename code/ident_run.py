import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
def cd(s): return pd.factorize(s,sort=True)[0]
def pct(be,se): return 100*(np.exp(be)-1),100*(np.exp(be-1.96*se)-1),100*(np.exp(be+1.96*se)-1)
def show(lab,r,names=None):
    for i,n in enumerate(r.names):
        p,l,h=pct(r.beta[i],r.se[i]); print(f"{lab:46s} {n:18s} {p:7.1f}% [{l:6.1f},{h:6.1f}] z={r.beta[i]/r.se[i]:5.2f} N={r.nobs:,}",flush=True)
def prep(d):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    d['kt']=cd(d['product']+'|'+d.ym.astype(str)); d['gt']=cd(d.ctrl_group+'|'+d.ym.astype(str)); return d
def fit(d,X,fe,cl='p'):
    return ppmlhdfe(d.valm.to_numpy(),np.column_stack([d[x].to_numpy() for x in X]),fe=[d[f].to_numpy() for f in fe],cluster=d[cl].to_numpy(),names=X)
P=lambda s:pd.Period(s,'M')
b45=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); b45['valm']=b45.value_eur/1e6
b47=pd.read_pickle('/home/claude/data/comext/panel.pkl'); b47['product']=b47['product'].astype(str); b47['valm']=b47.value_eur/1e6
def addper(d):
    d=d.copy(); d['h2']=((d.ym>=P('2025-07'))&(d.ym<=P('2025-12'))).astype(float); d['p26']=(d.ym>=P('2026-01')).astype(float)
    d['c_h2']=d.cbam*d.h2; d['c_26']=d.cbam*d.p26; return d
print('='*100); print('I1. NET TIMING TEST: single post window Jul 2025 - Jun 2026 (12 months), 45 partners'); print('='*100)
H=b45[b45.ym<=P('2026-06')]
d=prep(H); d['did']=d.cbam*(d.ym>=P('2025-07')); r=fit(d,['did'],['pk','pt','k']); show('baseline FE',r)
g=H[H.ctrl_group.isin(['cement','ch72','ch73','ch76','fert_n'])]; d=prep(g); d['did']=d.cbam*(d.ym>=P('2025-07')); r=fit(d,['did'],['pk','pt','gt']); show('sector-by-month FE',r)
d=addper(prep(H)); r=fit(d,['c_h2','c_26'],['pk','pt','k']); show('baseline, H2-2025 and 2026 separately',r)
g=addper(prep(g)); r=fit(g,['c_h2','c_26'],['pk','pt','gt']); show('sector FE, H2-2025 and 2026 separately',r)
# RI for net window
rows=[]
for c in pd.period_range('2020-07','2025-07',freq='M'):
    lo,hi=c-24,c+11
    x=prep(b45[(b45.ym>=lo)&(b45.ym<=hi)]); x['did']=x.cbam*(x.ym>=c)
    try: rr=fit(x,['did'],['pk','pt','k']); rows.append((str(c),rr.beta[0]))
    except Exception: pass
res=pd.DataFrame(rows,columns=['cut','beta']); t=res[res.cut=='2025-07'].iloc[0]; pl=res[res.cut!='2025-07']
k=(pl.beta<=t.beta).sum(); print(f"RI net 12-month window: true {100*(np.exp(t.beta)-1):.1f}%; placebos n={len(pl)} mean {100*(np.exp(pl.beta.mean())-1):+.1f}% min {100*(np.exp(pl.beta.min())-1):.1f}% max {100*(np.exp(pl.beta.max())-1):.1f}%; as negative={k}; p={(1+k)/(1+len(pl)):.3f}",flush=True)
print('\n'+'='*100); print('I2. EXPOSED vs EXEMPT PARTNERS WITHIN THE SAME PRODUCT-MONTH (47 partners, product x month FE)'); print('='*100)
B=b47[(b47.ym<=P('2026-06'))].copy(); B['nx']=(~B.partner.isin(['CH','NO'])).astype(float)
B=addper(B); B['x_h2']=B.c_h2*B.nx; B['x_26']=B.c_26*B.nx
d=prep(B)
r=fit(d,['x_h2','x_26'],['pk','pt','kt'],cl='k'); show('triple diff, cluster by product',r)
d['x_h2_pre']=0
r=fit(d,['x_26'],['pk','pt','kt'],cl='k'); show('triple diff, 2026 only (no H2-2025 term)',r)
# only covered products and only the 2024+ window for event timing
E=d[d.ym>=P('2024-01')].copy(); E=prep(E.drop(columns=['pk','pt','k','p','kt','gt'])); 
mon=[m for m in sorted(E[E.ym.dt.year==2026].ym.unique())]
for m in mon: E['m_'+str(m)]=E.cbam*E.nx*(E.ym==m)
E['x_h1_25']=E.cbam*E.nx*((E.ym.dt.year==2025)&(E.ym<=P('2025-06')))
Xs=['x_h1_25','x_h2']+['m_'+str(m) for m in mon]
r=fit(E,Xs,['pk','pt','kt'],cl='k'); show('triple-diff event study 2024+',r)
print('\n'+'='*100); print('I3. DOSE-RESPONSE BY PERIOD: does front-loading scale with default intensity?'); print('='*100)
dv=pd.read_csv('/home/claude/data/cbam_dv/dv_intensity.csv',dtype={'product':str})
C=addper(b45[(b45.ym<=P('2026-06'))&(b45.cbam==1)].copy()); C=C.merge(dv,on=['partner','product'],how='left'); C=C[C.intensity.notna()]
C['i_h2']=C.intensity*C.h2; C['i_26']=C.intensity*C.p26
d=prep(C); r=fit(d,['i_h2','i_26'],['pk','pt','kt']); show('intensity x H2-2025 and x 2026, product x month FE',r)
print('\n'+'='*100); print('I4. SECTOR HETEROGENEITY IN TIMING (within-group contrasts, 2024+ window, ref 2024)'); print('='*100)
for grp in ['ch72','ch73','ch76','cement','fert_n']:
    G=addper(b45[(b45.ctrl_group==grp)&(b45.ym>=P('2024-01'))&(b45.ym<=P('2026-06'))].copy()); d=prep(G)
    try: r=fit(d,['c_h2','c_26'],['pk','pt','k']); show(grp,r)
    except Exception as e: print(grp,'FAIL',e)
print('DONE')
