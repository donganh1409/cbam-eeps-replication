import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
def cd(s): return pd.factorize(s, sort=True)[0]
def est(b, last, y):
    d=b[b.ym<=pd.Period(last,'M')].copy()
    d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    d['valm']=d.value_eur/1e6; d['qtyk']=d.qty_100kg/1e3
    r=ppmlhdfe(d[y].to_numpy(), d[['did']].to_numpy(), fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()], cluster=d.p.to_numpy(), names=['did'], fe_names=['pk','pt','k'])
    return r
old=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); new=pd.read_pickle('/home/claude/eeps/panel46.pkl')
for nm,b in [('old vintage (Oct 2026)',old),('new vintage (13 Nov 2026)',new)]:
    for last in ['2026-06','2026-08','2026-09']:
        if last>b.ym.max().strftime('%Y-%m'): continue
        for y in ['valm','qtyk']:
            r=est(b,last,y); print(nm,last,y); print(r.summary(title=''))
