"""Robustness: drop Russia and Belarus (EU fertiliser tariffs from Jul 2025; aluminium sanctions)."""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl')
b['valm']=b.value_eur/1e6
def cd(s): return pd.factorize(s,sort=True)[0]
def rc(d):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str))
    d['k']=cd(d['product']); d['p']=cd(d.partner); return d
def run(d,label,y='valm'):
    s=d[[y,'did','pk','pt','k','p']].dropna()
    try:
        r=ppmlhdfe(s[y].to_numpy(), s[['did']].to_numpy(),
                   fe=[s.pk.to_numpy(),s.pt.to_numpy(),s.k.to_numpy()],
                   cluster=s.p.to_numpy(), names=['did'], fe_names=['pk','pt','k'])
    except Exception as e:
        print(f'\n[{label}] FAILED: {e}', flush=True); return
    print('\n'+r.summary(title=label), flush=True)
EX={'RU','BY'}
print('='*104); print('ROBUSTNESS: excluding Russia and Belarus'); print('='*104, flush=True)
for lab, sub in [('all months', b), ('post=Jan-Jun 2026', b[b.ym<=pd.Period('2026-06','M')])]:
    d=sub[~sub.partner.isin(EX)].copy()
    d['post']=(d.ym>=pd.Period('2026-01','M')).astype(float); d['did']=d.cbam*d.post
    run(rc(d), f'R1 value, no RU/BY, {lab}  (partners={d.partner.nunique()})')
print('\n--- fertilisers only, with and without RU/BY, clean window ---', flush=True)
f=b[(b.ctrl_group=='fert_n')&(b.ym<=pd.Period('2026-06','M'))].copy()
for lab, dd in [('incl RU/BY', f), ('excl RU/BY', f[~f.partner.isin(EX)])]:
    d=dd.copy(); d['post']=(d.ym>=pd.Period('2026-01','M')).astype(float); d['did']=d.cbam*d.post
    if d.cbam.nunique()<2: print(f'[{lab}] no contrast', flush=True); continue
    run(rc(d), f'R2 fertilisers {lab} (partners={d.partner.nunique()})')
print('\n--- non-steel, no RU/BY, clean window (tightest spec) ---', flush=True)
ns=b[(~b.sector.isin({'steel72','steel73','iron_ore'}))&(~b.partner.isin(EX))&(b.ym<=pd.Period('2026-06','M'))].copy()
ns['post']=(ns.ym>=pd.Period('2026-01','M')).astype(float); ns['did']=ns.cbam*ns.post
run(rc(ns), f'R3 non-steel, no RU/BY, post=Jan-Jun 2026 (cells={len(ns):,})')
print('\nDONE', flush=True)
