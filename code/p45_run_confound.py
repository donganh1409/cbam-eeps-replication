"""Separate the CBAM onset (Jan 2026) from the EU steel overcapacity regime (1 Jul 2026)."""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl')
b['valm']=b.value_eur/1e6; b['qtyk']=b.qty_100kg/1e3
def cd(s): return pd.factorize(s,sort=True)[0]
def rc(d):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str))
    d['k']=cd(d['product']); d['p']=cd(d.partner); return d
def run(d,y,label):
    s=d[[y,'did','pk','pt','k','p']].dropna()
    try:
        r=ppmlhdfe(s[y].to_numpy(), s[['did']].to_numpy(),
                   fe=[s.pk.to_numpy(),s.pt.to_numpy(),s.k.to_numpy()],
                   cluster=s.p.to_numpy(), names=['did'], fe_names=['pk','pt','k'])
    except Exception as e:
        print(f'\n[{label}] FAILED: {e}', flush=True); return None
    print('\n'+r.summary(title=label), flush=True); return r

STEEL={'steel72','steel73','iron_ore'}
print('='*104)
print('CONFOUND: EU Regulation 2026/1384 replaced the steel safeguard and applies from 1 July 2026')
print('(out-of-quota duty 25% -> 50%). The post-window Jan-Aug 2026 therefore mixes two policies.')
print('='*104, flush=True)

print('\n--- 1. CLEAN WINDOW: post = 2026-01..2026-06 only (drop Jul-Aug 2026) ---', flush=True)
d=b[b.ym<=pd.Period('2026-06','M')].copy()
d['post']=(d.ym>=pd.Period('2026-01','M')).astype(float); d['did']=d.cbam*d.post
run(rc(d),'valm','N1 value, all products, post=Jan-Jun 2026')
run(rc(d),'qtyk','N2 quantity, all products, post=Jan-Jun 2026')

print('\n--- 2. ONLY Jul-Aug 2026 as post (steel regime active) ---', flush=True)
d2=b[(b.ym<=pd.Period('2025-12','M'))|(b.ym>=pd.Period('2026-07','M'))].copy()
d2['post']=(d2.ym>=pd.Period('2026-07','M')).astype(float); d2['did']=d2.cbam*d2.post
run(rc(d2),'valm','N3 value, post=Jul-Aug 2026 (CBAM + new steel regime)')

print('\n--- 3. NON-STEEL ONLY (aluminium, fertilisers, cement, chemicals): not in the steel regime ---', flush=True)
ns=b[~b.sector.isin(STEEL)].copy()
ns['post']=(ns.ym>=pd.Period('2026-01','M')).astype(float); ns['did']=ns.cbam*ns.post
print(f'  cells={len(ns):,} sectors={sorted(ns.sector.unique())}', flush=True)
run(rc(ns),'valm','N4 value, non-steel, post=Jan-Aug 2026')
ns6=ns[ns.ym<=pd.Period('2026-06','M')].copy()
ns6['post']=(ns6.ym>=pd.Period('2026-01','M')).astype(float); ns6['did']=ns6.cbam*ns6.post
run(rc(ns6),'valm','N5 value, non-steel, post=Jan-Jun 2026 (cleanest)')

print('\n--- 4. STEEL ONLY, clean window Jan-Jun 2026 ---', flush=True)
st=b[b.sector.isin(STEEL)].copy()
st=st[st.ym<=pd.Period('2026-06','M')]
st['post']=(st.ym>=pd.Period('2026-01','M')).astype(float); st['did']=st.cbam*st.post
run(rc(st),'valm','N6 value, steel only, post=Jan-Jun 2026')

print('\n--- 5. Unit values, clean window ---', flush=True)
uv=b[(b.value_eur>0)&(b.qty_100kg>0)&(b.ym<=pd.Period('2026-06','M'))].copy()
uv['uv']=uv.value_eur/(uv.qty_100kg*0.1)
uv['post']=(uv.ym>=pd.Period('2026-01','M')).astype(float); uv['did']=uv.cbam*uv.post
run(rc(uv),'uv','N7 unit value EUR/tonne, post=Jan-Jun 2026')
print('\nDONE', flush=True)
