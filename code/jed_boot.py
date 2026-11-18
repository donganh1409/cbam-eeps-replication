import sys,time; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import cluster_bootstrap
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl'); b['valm']=b.value_eur/1e6
b=b[b.ym<=pd.Period('2026-06','M')].copy()
cd=lambda s: pd.factorize(s,sort=True)[0]
b['pk']=cd(b.partner+'|'+b['product']); b['pt']=cd(b.partner+'|'+b.ym.astype(str)); b['k']=cd(b['product']); b['p']=cd(b.partner)
b['did']=b.cbam*(b.ym>=pd.Period('2026-01','M'))
t=time.time()
r=cluster_bootstrap(b.valm.to_numpy(),b[['did']].to_numpy(),[b.pk.to_numpy(),b.pt.to_numpy(),b.k.to_numpy()],b.p.to_numpy(),B=999,seed=1,names=['did'])
print(r,time.time()-t,flush=True)
try:
    print(type(r)); print(100*(np.exp(r['ci'])-1) if isinstance(r,dict) else '')
except Exception as e: print(e)
