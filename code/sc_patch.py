s=open('/home/claude/scripts/sc_run.py').read()
a=s.index("def sc("); b=s.index("out={}")
new='''from scipy.optimize import nnls
def sc(y,Lm,lam=1e-3):
    ly=np.log(y.clip(lower=1)); X=Lm[fit].to_numpy().T; yy=ly[fit].to_numpy()
    mx=X.mean(0); my=yy.mean(); Xc=X-mx; yc=yy-my; n=X.shape[1]; T=len(yc); M=50.0
    A=np.vstack([Xc/np.sqrt(T), np.sqrt(lam)*np.eye(n), M*np.ones((1,n))]); bb_=np.concatenate([yc/np.sqrt(T),np.zeros(n),[M]])
    w,_=nnls(A,bb_,maxiter=20*n); w=w/w.sum()
    syn=(Lm.to_numpy().T@w)-mx@w+my
    gap=ly.to_numpy()-syn
    return w,pd.Series(gap,index=months),np.sqrt(((gap[[months.index(m) for m in fit]])**2).mean())
'''
open('/home/claude/scripts/sc_run.py','w').write(s[:a]+new+s[b:]); print('patched')
