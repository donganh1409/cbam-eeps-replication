import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
pool=pd.read_csv('/home/claude/data/comext/pool_hs4.csv',dtype={'product':str,'time':str})
ann=pd.read_csv('/home/claude/cbam/cbam_annex1.csv',dtype=str)
cls=pd.read_csv('/home/claude/cbam/product_classification.csv',dtype={'code':str})
b=pd.read_pickle('/home/claude/data/comext/panel45.pkl')
months=[str(m) for m in pd.period_range('2019-01','2026-06',freq='M')]
W=pool.pivot_table(index='product',columns='time',values='value',aggfunc='sum').reindex(columns=months).fillna(0)
# exclude any HS4 overlapping an Annex I code, and any HS4 that is one of our own covered/uncovered study products' parent
cov=[c[:4] for c in ann.code]; own=set(p[:4] for p in cls.code)
donors=[p for p in W.index if p[:4] not in set(cov) and p not in own and p[:4] not in own]
# restrict to industrial chapters 25-85 (inputs and metal/mineral/chemical goods) and non-trivial volume
pre=[m for m in months if '2019-01'<=m<='2025-06']
D=W.loc[donors]; D=D[(D[pre].min(axis=1)>0)&(D[pre].mean(axis=1)>=2e6)]
ch=D.index.str[:2].astype(int); D=D[(ch>=25)&(ch<=85)]
print('donors',len(D))
# treated series
bb=b.copy(); bb['time']=bb.ym.astype(str)
def tseries(mask):
    s=bb[mask].groupby('time').value_eur.sum().reindex(months); return s
sets={'all covered':bb.cbam==1,'steel (72,73)':(bb.cbam==1)&bb.sector.isin(['steel72','steel73']),'aluminium':(bb.cbam==1)&(bb.sector=='alu76'),'fertiliser':(bb.cbam==1)&(bb.sector=='fert')}
fit=[m for m in months if '2021-01'<=m<='2025-06']; post=[m for m in months if m>='2026-01']; h2=[m for m in months if '2025-07'<=m<='2025-12']
L=np.log(D[months].clip(lower=1))
from scipy.optimize import nnls
def sc(y,Lm,lam=1e-3):
    ly=np.log(y.clip(lower=1)); X=Lm[fit].to_numpy().T; yy=ly[fit].to_numpy()
    mx=X.mean(0); my=yy.mean(); Xc=X-mx; yc=yy-my; n=X.shape[1]; T=len(yc); M=50.0
    A=np.vstack([Xc/np.sqrt(T), np.sqrt(lam)*np.eye(n), M*np.ones((1,n))]); bb_=np.concatenate([yc/np.sqrt(T),np.zeros(n),[M]])
    w,_=nnls(A,bb_,maxiter=20*n); w=w/w.sum()
    syn=(Lm.to_numpy().T@w)-mx@w+my
    gap=ly.to_numpy()-syn
    return w,pd.Series(gap,index=months),np.sqrt(((gap[[months.index(m) for m in fit]])**2).mean())
out={}
for name,mask in sets.items():
    y=tseries(mask); w,gap,rm=sc(y,L)
    g_post=gap[post].mean(); g_h2=gap[h2].mean()
    # placebo-in-space using random subset of donors as pseudo-treated
    pl=[]
    rng=np.random.default_rng(1); names=list(L.index)
    for j in rng.choice(len(names),size=min(60,len(names)),replace=False):
        yj=D.loc[names[j],months]; Lm=L.drop(index=names[j])
        try:
            wj,gj,rj=sc(yj,Lm)
            pl.append((names[j],gj[post].mean(),gj[h2].mean(),rj))
        except Exception as e: pass
    pl=pd.DataFrame(pl,columns=['p','post','h2','rmspe'])
    good=pl[pl.rmspe<=2*rm]
    k=(good.post<=g_post).sum()
    print(f"\n{name}: pre-RMSPE={rm:.3f}  gap 2025H2={100*(np.exp(g_h2)-1):+.1f}%  gap 2026H1={100*(np.exp(g_post)-1):+.1f}%  top weights={dict(w.round(3)[np.argsort(-w)[:4]] if False else {})}")
    tw=pd.Series(w,index=L.index).sort_values(ascending=False).head(5); print('  top donors',tw.round(2).to_dict())
    print(f"  placebos n={len(pl)} (pre-fit ok n={len(good)}): mean post gap {100*(np.exp(good.post.mean())-1):+.1f}% sd {100*good.post.std():.1f}pp; as negative={k}; p=(1+k)/(1+n)={(1+k)/(1+len(good)):.3f}")
    out[name]=gap
pd.DataFrame(out).to_csv('/home/claude/out/sc_gaps.csv')
print('DONE')
