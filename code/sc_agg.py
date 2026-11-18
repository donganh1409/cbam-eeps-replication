import re
src=open('/home/claude/scripts/sc_run.py').read()
head=src[:src.index("out={}")]
exec(head)
rng=np.random.default_rng(7); names=list(D.index); y=tseries(sets['all covered'] if False else (bb.cbam==1)); w,gap,rm=sc(y,L); gp=gap[post].mean(); gh=gap[h2].mean()
res=[]
for it in range(150):
    sel=list(rng.choice(len(names),size=75,replace=False)); ids=[names[i] for i in sel]
    ya=D.loc[ids,months].sum(axis=0); Lm=L.drop(index=ids)
    wj,gj,rj=sc(ya,Lm); res.append((gj[post].mean(),gj[h2].mean(),rj))
r=pd.DataFrame(res,columns=['post','h2','rm']); g=r[r.rm<=2*rm]
k=(g.post<=gp).sum(); k2=(g.h2>=gh).sum()
print(f"true: pre-RMSPE {rm:.3f}, gap 2026H1 {100*(np.exp(gp)-1):+.1f}%, gap 2025H2 {100*(np.exp(gh)-1):+.1f}%")
print(f"random 75-product aggregates: n={len(r)}, pre-fit ok={len(g)}; post gap mean {100*(np.exp(g.post.mean())-1):+.1f}% sd {100*g.post.std():.1f}pp min {100*(np.exp(g.post.min())-1):.1f}%")
print(f"as negative as true (2026H1): {k} -> p={(1+k)/(1+len(g)):.3f}; 2025H2 as positive: {k2} -> p={(1+k2)/(1+len(g)):.3f}")
print('DONE')
