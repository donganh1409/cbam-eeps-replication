import pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
d=pd.read_csv('/home/claude/out/p45_randomisation.csv'); d['dt']=pd.to_datetime(d.cut)
t=d[d.cut=='2026-01']; p=d[d.cut!='2026-01']
fig,ax=plt.subplots(figsize=(6.3,3.4)); ax.axhline(0,color='0.45',lw=.8)
ax.plot(p.dt,p.pct,'o',mfc='white',mec='black',ms=4,mew=.8,label='Placebo cut dates')
ax.plot(t.dt,t.pct,'D',color='black',ms=8,label='True cut (January 2026)')
ax.set_ylabel('Estimated effect (%)'); ax.set_xlabel('Cut date'); ax.legend(frameon=False,loc='upper left')
for s in ['top','right']: ax.spines[s].set_visible(False)
plt.tight_layout()
for ext,kw in [('eps',{}),('pdf',{}),('png',{'dpi':600}),('tiff',{'dpi':600,'pil_kwargs':{'compression':'tiff_lzw'}})]:
    plt.savefig(f'/home/claude/eeps/figs/Fig1.{ext}',**kw)
