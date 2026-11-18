"""
Event study with a POOLED pre-period reference, plus randomisation inference by chapter.

The first event study used a single base month (2025-12). Monthly bilateral trade is
volatile enough that one base month is a poor reference, which made every pre-period
coefficient look large. Here the reference is all of 2024, and the coefficients are
2025H1, 2025H2 and each month of 2026 (clean window, so Jan-Jun only).
"""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl')
b['valm']=b.value_eur/1e6
def cd(s): return pd.factorize(s,sort=True)[0]

print('='*100); print('EVENT STUDY, reference = all of 2024, clean window to 2026-06'); print('='*100, flush=True)
d=b[(b.ym>=pd.Period('2024-01','M'))&(b.ym<=pd.Period('2026-06','M'))].copy()
ys=d.ym.astype(str)
blocks=[('2025H1', (ys>='2025-01')&(ys<='2025-06')),
        ('2025H2', (ys>='2025-07')&(ys<='2025-12'))]
for m in ['2026-01','2026-02','2026-03','2026-04','2026-05','2026-06']:
    blocks.append((m, ys==m))
cb=d.cbam.astype(float).to_numpy()
X=np.column_stack([cb*m.to_numpy().astype(float) for _,m in blocks])
d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str))
d['k']=cd(d['product']); d['p']=cd(d.partner)
r=ppmlhdfe(d.valm.to_numpy(), X, fe=[d.pk.to_numpy(),d.pt.to_numpy(),d.k.to_numpy()],
           cluster=d.p.to_numpy(), names=['cbam_x_'+n for n,_ in blocks], fe_names=['pk','pt','k'])
print('\n'+r.summary(title='ES2  base = 2024 (all months)'), flush=True)

print('\n'+'='*100); print('RANDOMISATION INFERENCE BY CONTROL GROUP (window 24 pre / 6 post)'); print('='*100, flush=True)
PRE,POST=24,5
cands=pd.period_range('2021-01','2026-01',freq='M')
for grp in ['ch73','ch72','ch76','fert_n','cement']:
    g=b[b.ctrl_group==grp]
    if g.cbam.nunique()<2: print(f'\n[{grp}] no contrast', flush=True); continue
    out=[]
    for c in cands:
        lo,hi=c-PRE,c+POST
        if hi>b.ym.max(): continue
        dd=g[(g.ym>=lo)&(g.ym<=hi)].copy()
        if dd.cbam.nunique()<2: continue
        dd['post']=(dd.ym>=c).astype(float); dd['did']=dd.cbam*dd.post
        dd['pk']=cd(dd.partner+'|'+dd['product']); dd['pt']=cd(dd.partner+'|'+dd.ym.astype(str))
        dd['k']=cd(dd['product']); dd['p']=cd(dd.partner)
        try:
            rr=ppmlhdfe(dd.valm.to_numpy(), dd[['did']].to_numpy(),
                        fe=[dd.pk.to_numpy(),dd.pt.to_numpy(),dd.k.to_numpy()],
                        cluster=dd.p.to_numpy(), names=['did'])
            out.append({'cut':str(c),'beta':rr.beta[0],'pct':100*(np.exp(rr.beta[0])-1),'z':rr.beta[0]/rr.se[0]})
        except Exception: pass
    o=pd.DataFrame(out)
    if not len(o) or '2026-01' not in set(o.cut): print(f'\n[{grp}] insufficient', flush=True); continue
    t=o[o.cut=='2026-01'].iloc[0]; pl=o[o.cut!='2026-01']
    neg=float((pl.beta<=t.beta).mean()); ext=float((pl.beta.abs()>=abs(t.beta)).mean())
    print(f"\n[{grp}]  true 2026-01 = {t.pct:+.1f}% (z={t.z:.2f})   placebos n={len(pl)}  "
          f"mean={pl.pct.mean():+.1f}%  sd={pl.pct.std():.1f}pp  range [{pl.pct.min():+.1f}%, {pl.pct.max():+.1f}%]")
    print(f"         RI p one-sided(<=) = {neg:.3f}   two-sided(|.|) = {ext:.3f}", flush=True)
    o.to_csv(f'/home/claude/out/p45_ri_{grp}.csv', index=False)
print('\nDONE', flush=True)
