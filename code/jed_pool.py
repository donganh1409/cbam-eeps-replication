exec(open('jed_store.py').read().split("secs=")[0])
m=(b.cbam==1).astype(float)
for y in ['valm','qm']:
    r=ppmlhdfe(b[y].to_numpy(),np.column_stack([m*h2,m*p26]),fe=[b.pk.to_numpy(),b.pt.to_numpy(),b.k.to_numpy()],cluster=b.p.to_numpy(),names=['H2','H1'])
    for i,n in enumerate(['2025H2','2026H1']): print(y,n,f"{100*(np.exp(r.beta[i])-1):.1f}% z={r.beta[i]/r.se[i]:.2f}")
