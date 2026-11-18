exec(open('jed_store.py').read().split("secs=")[0])
HI={'AE','AU','BH','CA','CL','GB','IL','JP','KR','OM','QA','SA','TW','US'}
b['did']=b.cbam*(b.ym>=pd.Period('2026-01','M'))
for lab,m in [('high-income (14)',b.partner.isin(HI)),('other (31)',~b.partner.isin(HI))]:
    x=b[m].copy(); x['pk']=cd(x.partner+'|'+x['product']); x['pt']=cd(x.partner+'|'+x.ym.astype(str)); x['k']=cd(x['product']); x['p']=cd(x.partner)
    r=ppmlhdfe(x.valm.to_numpy(),x[['did']].to_numpy(),fe=[x.pk.to_numpy(),x.pt.to_numpy(),x.k.to_numpy()],cluster=x.p.to_numpy(),names=['did'])
    be,se=r.beta[0],r.se[0]; print(f"{lab:20s} {100*(np.exp(be)-1):6.1f}% [{100*(np.exp(be-1.96*se)-1):6.1f},{100*(np.exp(be+1.96*se)-1):6.1f}] z={be/se:5.2f}")
# interaction test
x=b.copy(); hi=x.partner.isin(HI).astype(float)
X=np.column_stack([x.did,x.did*hi])
r=ppmlhdfe(x.valm.to_numpy(),X,fe=[x.pk.to_numpy(),x.pt.to_numpy(),x.k.to_numpy()],cluster=x.p.to_numpy(),names=['did','did_hi'])
print('interaction hi:',100*(np.exp(r.beta[1])-1),r.beta[1]/r.se[1])
