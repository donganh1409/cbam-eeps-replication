"""Fetch Eurostat Comext DS-045409 (EU27 imports, flow=1) for given months, 45 partners x 126 products.
Usage: python3 -I fetch_comext.py <first_month> <last_month> <out_csv>
Output columns: partner,product,time,indicator,value  (indicator V=value in EUR, Q=quantity in 100 kg)."""
import sys, json, itertools, csv, time, urllib.request, urllib.parse
import pandas as pd
BASE='https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-045409'
first,last,out=sys.argv[1:4]
prod=pd.read_csv('/home/claude/send/product_codes_126.csv',dtype=str).iloc[:,0].tolist() if False else None
old=pd.read_csv('/home/claude/data/comext/comext_2015_2026_45.csv',dtype={'product':str})
partners=sorted(old.partner.unique()); products=sorted(old['product'].unique())
months=[str(p) for p in pd.period_range(first,last,freq='M')]
def get(partner):
    q=[('format','JSON'),('lang','EN'),('freq','M'),('reporter','EU27_2020'),('flow','1'),('partner',partner)]
    q+= [('product',p) for p in products]+[('time',m) for m in months]
    q+= [('indicators','VALUE_IN_EUROS'),('indicators','QUANTITY_IN_100KG')]
    url=BASE+'?'+urllib.parse.urlencode(q)
    for a in range(4):
        try:
            with urllib.request.urlopen(url,timeout=120) as r: return json.load(r)
        except Exception as e:
            err=e; time.sleep(3)
    raise err
rows=[]
for p in partners:
    j=get(p)
    ids=j['id']; size=j['size']; dim=j['dimension']
    cats={d:list(dim[d]['category']['index'].keys()) if isinstance(dim[d]['category']['index'],dict) else dim[d]['category']['index'] for d in ids}
    vals=j.get('value',{})
    for k,v in vals.items():
        k=int(k); idx=[]
        for s in reversed(size): idx.append(k%s); k//=s
        idx=idx[::-1]; rec=dict(zip(ids,[cats[d][i] for d,i in zip(ids,idx)]))
        rows.append((rec['partner'],rec['product'],rec['time'],'V' if rec['indicators']=='VALUE_IN_EUROS' else 'Q',v))
    print(p,len(vals),flush=True)
pd.DataFrame(rows,columns=['partner','product','time','indicator','value']).to_csv(out,index=False)
