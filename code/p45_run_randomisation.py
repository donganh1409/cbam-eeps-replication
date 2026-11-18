"""
Randomisation inference over the cut date.

The conventional placebo tests at 2021-03, 2023-10 and 2025-01 are all positive and
marginally significant, which says the covered/not-covered ratio moves enough from
year to year that a single significant DiD is weak evidence. So instead of trusting
one cutoff, estimate the same specification at EVERY candidate cutoff with the same
window length, and ask where the true cutoff (2026-01) sits in that distribution.
"""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe

b = pd.read_pickle('/home/claude/data/comext/panel45.pkl')
b['valm'] = b.value_eur/1e6
def cd(s): return pd.factorize(s, sort=True)[0]

PRE, POST = 24, 5          # months before the cut, and months from the cut (c..c+5 = 6 months)
cands = pd.period_range('2020-07','2026-01',freq='M')
rows=[]
for c in cands:
    lo, hi = c - PRE, c + POST
    if hi > b.ym.max(): continue
    d = b[(b.ym>=lo)&(b.ym<=hi)].copy()
    d['post']=(d.ym>=c).astype(float); d['did']=d.cbam*d.post
    d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str))
    d['k']=cd(d['product']); d['p']=cd(d.partner)
    try:
        r=ppmlhdfe(d.valm.to_numpy(), d[['did']].to_numpy(),
                   fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],
                   cluster=d.p.to_numpy(), names=['did'])
        rows.append({'cut':str(c),'beta':r.beta[0],'se':r.se[0],'pct':100*(np.exp(r.beta[0])-1),
                     'z':r.beta[0]/r.se[0],'N':r.nobs,'conv':r.converged})
        print(f"  {c}  pct={100*(np.exp(r.beta[0])-1):>7.1f}%  z={r.beta[0]/r.se[0]:>6.2f}  N={r.nobs:,}", flush=True)
    except Exception as e:
        print(f"  {c}  FAILED {e}", flush=True)
res=pd.DataFrame(rows)
res.to_csv('/home/claude/out/p45_randomisation.csv', index=False)
true=res[res.cut=='2026-01']
plac=res[res.cut!='2026-01']
print('\n'+'='*90)
print('RANDOMISATION INFERENCE OVER THE CUT DATE')
print('='*90)
print(f"  placebo cutoffs: {len(plac)}   window: {PRE} months pre, {POST+1} months post")
if len(true):
    tb=float(true.beta.iloc[0]); tp=float(true.pct.iloc[0]); tz=float(true.z.iloc[0])
    print(f"  TRUE cut 2026-01 : {tp:+.1f}%   (z={tz:.2f})")
    print(f"  placebo mean     : {plac.pct.mean():+.1f}%   sd={plac.pct.std():.1f}pp")
    print(f"  placebo min/max  : {plac.pct.min():+.1f}% / {plac.pct.max():+.1f}%")
    share = float((plac.beta <= tb).mean())
    print(f"  share of placebos at least as negative: {share:.3f}  -> one-sided RI p = {share:.3f}")
    print(f"  share of placebos at least as extreme (|.|): {float((plac.beta.abs()>=abs(tb)).mean()):.3f}")
    print("\n  placebo quantiles of the effect (pct):")
    print(plac.pct.describe(percentiles=[.05,.1,.25,.5,.75,.9,.95]).round(2).to_string())
print('\nDONE', flush=True)
