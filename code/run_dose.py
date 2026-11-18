"""Dose-response using EC default emission values; exempt-partner (CH, NO) placebo."""
import sys; sys.path.insert(0,'/home/claude/scripts')
import numpy as np, pandas as pd
from ppmlhdfe import ppmlhdfe
b=pd.read_pickle('/home/claude/data/comext/panel.pkl'); b['product']=b['product'].astype(str); b['valm']=b.value_eur/1e6
dv=pd.read_csv('/home/claude/data/cbam_dv/dv_intensity.csv',dtype={'product':str})
print('dv rows',len(dv),'partners',dv.partner.nunique(),'products',dv['product'].nunique())
b=b[b.ym<=pd.Period('2026-06','M')].copy()
b['post']=(b.ym>=pd.Period('2026-01','M')).astype(float); b['did']=b.cbam*b.post
b=b.merge(dv,on=['partner','product'],how='left')
b['exempt']=b.partner.isin(['CH','NO']).astype(float)
def cd(s): return pd.factorize(s,sort=True)[0]
def rc(d):
    d=d.copy(); d['pk']=cd(d.partner+'|'+d['product']); d['pt']=cd(d.partner+'|'+d.ym.astype(str)); d['k']=cd(d['product']); d['p']=cd(d.partner)
    d['kt']=cd(d['product']+'|'+d.ym.astype(str)); d['kc']=d['k']; return d
def run(d,y,X,fe,label,cluster='p'):
    s=d[[y]+X+fe+[cluster]].dropna()
    r=ppmlhdfe(s[y].to_numpy(), s[X].to_numpy(), fe=[s[f].to_numpy() for f in fe], cluster=s[cluster].to_numpy(), names=X, fe_names=fe)
    print('\n'+r.summary(title=label), flush=True); return r
print('='*90); print('A. EXEMPT PARTNERS (Norway, Switzerland: Annex III of Reg. 2023/956)'); print('='*90)
d=rc(b)
nx=rc(b[b.exempt==0]); run(nx,'valm',['did'],['pk','pt','k'],'A1 main spec EXCLUDING exempt partners (CH,NO)')
ex=rc(b[b.exempt==1]); run(ex,'valm',['did'],['pk','pt','k'],'A2 exempt partners ONLY (placebo; cluster = product)',cluster='kc')
d['did_ex']=d.did*d.exempt
run(d,'valm',['did','did_ex'],['pk','pt','k'],'A3 triple: did + did x exempt (all 47 partners)')
print('\n'+'='*90); print('B. DOSE-RESPONSE: default embedded emissions (tCO2/t) x post, covered products'); print('='*90)
c=b[(b.cbam==1)].copy(); c['int_post']=c.intensity*c.post
nn=c[(c.exempt==0)&c.intensity.notna()].copy(); print('covered, non-exempt, with DV: rows',len(nn),'pairs',nn.groupby(['partner','product']).ngroups,'partners',nn.partner.nunique())
sd=nn.groupby(['partner','product']).intensity.first().std(); print('SD of intensity across partner-product',round(sd,3))
nn['int_post']=nn.intensity*nn.post; nn['zint_post']=nn.int_post/sd
B1=run(rc(nn),'valm',['int_post'],['pk','pt','k'],'B1 value: intensity x post; FE pk, pt, k')
B2=run(rc(nn),'valm',['int_post'],['pk','pt','kt'],'B2 value: intensity x post; FE pk, pt, PRODUCT x MONTH (global product shocks absorbed)')
B3=run(rc(nn),'valm',['zint_post'],['pk','pt','kt'],'B3 as B2 but intensity standardised (per 1 SD)')
nn['qtyk']=nn.qty_100kg/1e3
run(rc(nn),'qtyk',['int_post'],['pk','pt','kt'],'B4 quantity (tonnes): intensity x post; FE pk, pt, kt')
# include exempt partners with intensity 0
c2=c[(c.exempt==1)|c.intensity.notna()].copy(); c2['intensity']=c2.intensity.fillna(0.0); c2['int_post']=c2.intensity*c2.post
run(rc(c2),'valm',['int_post'],['pk','pt','kt'],'B5 incl. exempt partners (intensity=0 for CH,NO)')
# sector split
for lab,pref in [('steel (72,73)',('72','73')),('aluminium (76)',('76',)),('fertiliser (28,31)',('28','31')),('cement (25)',('25',))]:
    s=nn[nn['product'].str.startswith(pref)]
    try: run(rc(s),'valm',['int_post'],['pk','pt','kt'],f'B6 sector {lab}')
    except Exception as e: print('sector',lab,'FAILED',e)
# leave out China (largest intensities)
run(rc(nn[nn.partner!='CN']),'valm',['int_post'],['pk','pt','kt'],'B7 excluding China')
run(rc(nn[~nn.partner.isin(['RU','BY'])]),'valm',['int_post'],['pk','pt','kt'],'B8 excluding Russia, Belarus')
print('\nDONE')
