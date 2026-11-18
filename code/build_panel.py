"""Build the estimation panel (partner x product x month, 2019-01 onward) from Comext extracts.
Run from the repository root:
  python3 code/build_panel.py 2026-08 none panel_oct2026.pkl                              # vintage used for all results in the paper
  python3 code/build_panel.py 2026-09 data/comext_refresh_2026-11-13_release.csv panel_nov2026.pkl   # robustness vintage
Pairs are the 4,815 partner-product pairs with positive trade in the sample (data/pair_attributes_4815.csv); missing months are zeros."""
import sys, pandas as pd
last, refresh, out = sys.argv[1:4]
attrs = pd.read_csv('data/pair_attributes_4815.csv', dtype={'product': str})
raw = pd.read_csv('data/comext_extract_2026-10-24.csv', dtype={'product': str})
if refresh != 'none':
    new = pd.read_csv(refresh, dtype={'product': str})
    raw = pd.concat([raw[raw.time < new.time.min()], new])
raw = raw[(raw.time >= '2019-01') & (raw.time <= last)]
w = raw.pivot_table(index=['partner','product','time'], columns='indicator', values='value', aggfunc='sum').reset_index()
months = pd.period_range('2019-01', last, freq='M')
g = attrs[['partner','product']].merge(pd.DataFrame({'ym': months}), how='cross')
w['ym'] = pd.PeriodIndex(w.time, freq='M')
g = g.merge(w[['partner','product','ym','V','Q']], on=['partner','product','ym'], how='left').fillna({'V':0,'Q':0})
g = g.rename(columns={'V':'value_eur','Q':'qty_100kg'}).merge(attrs, on=['partner','product'])
g['post'] = (g.ym >= pd.Period('2026-01','M')).astype(float); g['did'] = g.cbam * g.post
def cd(s): return pd.factorize(s, sort=True)[0]
g['pk'] = cd(g.partner+'|'+g['product']); g['pt'] = cd(g.partner+'|'+g.ym.astype(str)); g['k'] = cd(g['product']); g['p'] = cd(g.partner)
g = g.sort_values(['partner','product','ym']).reset_index(drop=True)
g.to_pickle(out); print(g.shape, g.ym.min(), g.ym.max())
