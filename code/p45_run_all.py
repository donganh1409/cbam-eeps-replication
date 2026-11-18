"""Full estimation run for the CBAM definitive-regime paper."""
import sys, time
sys.path.insert(0, '/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe, cluster_bootstrap

b = pd.read_pickle('/home/claude/data/comext/panel45.pkl')
b['valm'] = b.value_eur / 1e6
b['qtyk'] = b.qty_100kg / 1e3
FE = ['pk', 'pt', 'k']

def cd(s): return pd.factorize(s, sort=True)[0]

def run(d, y, regs, label, fes=FE, cluster='p'):
    sub = d[[y] + regs + fes + [cluster]].dropna()
    try:
        r = ppmlhdfe(sub[y].to_numpy(), sub[regs].to_numpy(),
                     fe=[sub[f].to_numpy() for f in fes],
                     cluster=sub[cluster].to_numpy(), names=regs, fe_names=fes)
    except Exception as e:
        print(f"\n[{label}] FAILED: {type(e).__name__}: {e}", flush=True)
        return None
    print('\n' + r.summary(title=label), flush=True)
    return r

def recode(d):
    d = d.copy()
    d['pk'] = cd(d.partner + '|' + d['product'])
    d['pt'] = cd(d.partner + '|' + d.ym.astype(str))
    d['k'] = cd(d['product'])
    d['p'] = cd(d.partner)
    return d

print('='*104); print('A. MAIN DiD — definitive regime, cut 2026-01'); print('='*104, flush=True)
m_val = run(b, 'valm', ['did'], 'A1 value, all products')
m_qty = run(b, 'qtyk', ['did'], 'A2 quantity, all products')

print('\n'+'='*104); print('C. WITHIN-CHAPTER DESIGNS'); print('='*104, flush=True)
for grp, nm in [('ch73','iron/steel articles ch.73'), ('ch76','aluminium ch.76'),
                ('ch72','iron & steel ch.72 vs ferro-alloys/scrap'),
                ('fert_n','fertilisers N/NPK vs P/K'), ('cement','cement vs articles of cement')]:
    s = b[b.ctrl_group == grp]
    if s.cbam.nunique() < 2:
        print(f"\n[{grp}] no contrast", flush=True); continue
    d = recode(s)
    run(d, 'valm', ['did'], f'C-{grp} value — {nm}')

print('\n'+'='*104); print('D. TIMING / PLACEBO'); print('='*104, flush=True)
pre = recode(b[b.ym < pd.Period('2023-10','M')].copy())
pre['post'] = (pre.ym >= pd.Period('2021-03','M')).astype(float); pre['did'] = pre.cbam*pre.post
run(pre, 'valm', ['did'], 'D1 placebo at EP resolution 2021-03 (sample ends 2023-09)')
mid = recode(b[b.ym < pd.Period('2026-01','M')].copy())
mid['post'] = (mid.ym >= pd.Period('2023-10','M')).astype(float); mid['did'] = mid.cbam*mid.post
run(mid, 'valm', ['did'], 'D2 transitional phase 2023-10 (sample ends 2025-12)')
fake = recode(b[b.ym < pd.Period('2026-01','M')].copy())
fake['post'] = (fake.ym >= pd.Period('2025-01','M')).astype(float); fake['did'] = fake.cbam*fake.post
run(fake, 'valm', ['did'], 'D3 placebo one year early 2025-01 (sample ends 2025-12)')

print('\n'+'='*104); print('E. EVENT STUDY, monthly, base 2025-12'); print('='*104, flush=True)
es = recode(b[(b.ym>=pd.Period('2024-07','M'))&(b.ym<=pd.Period('2026-08','M'))].copy())
months=[str(m) for m in sorted(es.ym.unique())]; base='2025-12'
cols=[m for m in months if m!=base]
X=np.column_stack([es.cbam.to_numpy()*(es.ym.astype(str)==m).to_numpy() for m in cols])
try:
    r=ppmlhdfe(es.valm.to_numpy(), X, fe=[es.pk.to_numpy(),es.pt.to_numpy(),es.k.to_numpy()],
               cluster=es.p.to_numpy(), names=['cbam_x_'+m for m in cols], fe_names=FE)
    print('\n'+r.summary(title='E1 event study (value)'), flush=True)
except Exception as e:
    print('event study failed:', e, flush=True)

print('\n'+'='*104); print('F. DE MINIMIS TEST — 50t threshold from 2026-01 exempts small flows')
print('   split partner-product series by mean monthly tonnes in 2024-2025'); print('='*104, flush=True)
pre_q = (b[(b.ym>=pd.Period('2024-01','M'))&(b.ym<=pd.Period('2025-12','M'))]
         .groupby(['partner','product'])['qty_100kg'].mean()*0.1)   # 100kg -> tonnes
b2 = b.merge(pre_q.rename('pre_t'), left_on=['partner','product'], right_index=True, how='left')
b2['pre_t'] = b2.pre_t.fillna(0.0)
for lab, m in [('small: <50 t/month', b2.pre_t < 50),
               ('medium: 50-1000 t/month', (b2.pre_t>=50)&(b2.pre_t<1000)),
               ('large: >=1000 t/month', b2.pre_t>=1000)]:
    s=b2[m]
    if len(s)==0 or s.cbam.nunique()<2: print(f'\n[{lab}] no contrast', flush=True); continue
    d=recode(s)
    run(d,'valm',['did'],f'F-{lab}  (cells={len(s):,}, series={s.groupby(["partner","product"]).ngroups:,})')

print('\n'+'='*104); print('G. UNIT VALUES — value falls less than quantity?'); print('='*104, flush=True)
uv = b[(b.value_eur>0)&(b.qty_100kg>0)].copy()
uv['uv'] = uv.value_eur/(uv.qty_100kg*0.1)      # EUR per tonne
d = recode(uv)
run(d,'uv',['did'],'G1 unit value (EUR/tonne), PPML')

print('\n'+'='*104); print('H. BY SECTOR'); print('='*104, flush=True)
for sec in ['steel72','steel73','alu76','fert','cement']:
    s=b[b.sector==sec]
    if s.cbam.nunique()<2: print(f'\n[{sec}] no within-sector contrast', flush=True); continue
    d=recode(s); run(d,'valm',['did'],f'H-{sec}')

print('\n'+'='*104); print('I. VIETNAM AND COMPARATORS — share of CBAM goods in EU-bound exports, 2025')
print('='*104, flush=True)
sh=(b[b.ym.astype(str).str[:4]=='2025'].groupby(['partner','cbam'])['value_eur'].sum().unstack()
      .rename(columns={0:'ctrl',1:'cbam'}).fillna(0))
sh['total_bn']=(sh['cbam']+sh['ctrl'])/1e9; sh['cbam_share']=sh['cbam']/(sh['cbam']+sh['ctrl'])
print(sh.sort_values('total_bn',ascending=False)[['total_bn','cbam_share']].head(20).round(3).to_string(), flush=True)
print('\n'+'='*104); print('Z. CLUSTER BOOTSTRAP for A1 (60 replicates)'); print('='*104, flush=True)
t=time.time()
try:
    cb = cluster_bootstrap(b.valm.to_numpy(), b[['did']].to_numpy(),
                           fe=[b.pk.to_numpy(), b.pt.to_numpy(), b.k.to_numpy()],
                           cluster=b.p.to_numpy(), B=60, seed=11, names=['did'])
    lo, hi = 100*(np.exp(cb['ci_lo'][0])-1), 100*(np.exp(cb['ci_hi'][0])-1)
    print(f"  bootstrap SE={cb['se'][0]:.4f} (analytic {m_val.se[0]:.4f})  "
          f"95% CI [{lo:.1f}%, {hi:.1f}%]  B_used={cb['B_used']}  [{time.time()-t:.0f}s]", flush=True)
except Exception as e:
    print('  bootstrap failed:', e, flush=True)


print('\nDONE', flush=True)
