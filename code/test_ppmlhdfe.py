"""Validation of ppmlhdfe against independent references."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ppmlhdfe import ppmlhdfe

rng = np.random.default_rng(7)
FAIL = []
def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + ("  " + detail if detail else ""))
    if not cond: FAIL.append(name)

# ---------- reference: PPML with explicit dummies, plain Newton ----------
def ppml_dummies(y, Z):
    y = np.asarray(y,float); Z = np.asarray(Z,float)
    b = np.zeros(Z.shape[1])
    for _ in range(200):
        mu = np.exp(np.clip(Z@b, -500, 500))
        g = Z.T @ (y-mu)
        H = Z.T @ (Z*mu[:,None])
        try: s = np.linalg.solve(H,g)
        except np.linalg.LinAlgError: s = np.linalg.lstsq(H,g,rcond=None)[0]
        b = b + s
        if np.max(np.abs(s)) < 1e-11: break
    return b, mu

def dummies(g, drop_first=True):
    k = int(g.max())+1
    D = np.zeros((len(g), k))
    D[np.arange(len(g)), g] = 1.0
    return D[:,1:] if drop_first else D

# ---------- small panel: 2 FE dimensions ----------
nI, nT = 25, 14
i = np.repeat(np.arange(nI), nT)
t = np.tile(np.arange(nT), nI)
n = nI*nT
treat = (i % 3 == 0).astype(float)
post  = (t >= 8).astype(float)
did   = treat*post
x2    = rng.normal(size=n)
ai = rng.normal(0,.6,nI)[i]; at = rng.normal(0,.4,nT)[t]
eta = 2.0 + 0.30*did - 0.20*x2 + ai + at
y = rng.poisson(np.exp(eta)).astype(float)
X = np.column_stack([did, x2])

r = ppmlhdfe(y, X, fe=[i,t], names=["did","x2"], fe_names=["unit","time"])
Z = np.column_stack([np.ones(n), X, dummies(i), dummies(t)])
bd,_ = ppml_dummies(y, Z)
d = np.max(np.abs(r.beta - bd[1:3]))
check("absorbed coefs == explicit-dummy PPML", d < 1e-6, f"max|diff|={d:.2e}  absorbed={np.round(r.beta,6)} dummies={np.round(bd[1:3],6)}")
check("converged", r.converged, f"{r.iters} iters")
check("recovers true DGP within 4 SE",
      np.all(np.abs(r.beta - np.array([0.30,-0.20])) < 4*r.se),
      f"z={np.round((r.beta-np.array([0.30,-0.20]))/r.se,2)}")

# ---------- three-way FE (properly identified triple interaction) ----------
# NOTE: a regressor like covered_k * post_t is ABSORBED by k-by-t fixed effects.
# The identified object with pk/kt/pt FE is the triple interaction, which varies
# across all three dimensions. This mirrors the paper's triple-difference design.
nP, nK, nT2 = 14, 10, 18
idx = np.array([(p_,k_,t_) for p_ in range(nP) for k_ in range(nK) for t_ in range(nT2)])
pi, ki, ti = idx[:,0], idx[:,1], idx[:,2]
n2 = len(idx)
covered = (ki % 2 == 0).astype(float)
post2   = (ti >= 11).astype(float)
exposed = (pi % 3 == 0).astype(float)
triple  = covered*post2*exposed
pk = pi*nK + ki; kt = ki*nT2 + ti; pt = pi*nT2 + ti
eta2 = (1.6 + 0.35*triple
        + rng.normal(0,.30,nP*nK)[pk]
        + rng.normal(0,.20,nK*nT2)[kt]
        + rng.normal(0,.20,nP*nT2)[pt])
y2 = rng.poisson(np.exp(eta2)).astype(float)
r2 = ppmlhdfe(y2, triple[:,None], fe=[pk,kt,pt], cluster=pi,
              names=["triple"], fe_names=["pk","kt","pt"])
check("3-way FE converges", r2.converged, f"{r2.iters} iters")
check("3-way FE recovers truth within 4 SE", abs(r2.beta[0]-0.35) < 4*r2.se[0],
      f"beta={r2.beta[0]:.4f} se={r2.se[0]:.4f}")
Z2 = np.column_stack([np.ones(n2), triple, dummies(pk), dummies(kt), dummies(pt)])
bd2,_ = ppml_dummies(y2, Z2)
d2 = abs(r2.beta[0]-bd2[1])
check("3-way absorbed == explicit dummies", d2 < 1e-5, f"|diff|={d2:.2e}")

# ---------- absorption guard must fire ----------
try:
    ppmlhdfe(y2, (covered*post2)[:,None], fe=[pk,kt,pt], names=["covered_x_post"])
    check("guard catches regressor absorbed by FE", False)
except ValueError as e:
    check("guard catches regressor absorbed by FE", "absorbed by the fixed effects" in str(e))

# ---------- cluster SE vs cluster bootstrap ----------
B=300; bs=[]
units=np.unique(i)
for b in range(B):
    pick=rng.choice(units,len(units),replace=True)
    sel=np.concatenate([np.where(i==u)[0] for u in pick])
    newi=np.concatenate([np.full((i==u).sum(),m) for m,u in enumerate(pick)])
    try:
        rb=ppmlhdfe(y[sel],X[sel],fe=[newi,t[sel]],names=["did","x2"])
        bs.append(rb.beta)
    except Exception: pass
bs=np.array(bs)
rc = ppmlhdfe(y, X, fe=[i,t], cluster=i, names=["did","x2"])
bse = bs.std(axis=0, ddof=1)
rel = np.abs(rc.se-bse)/bse
check("cluster SE within 25% of cluster bootstrap", np.all(rel<0.25),
      f"rel={np.round(rel,3)} clust={np.round(rc.se,4)} boot={np.round(bse,4)} (B={len(bs)})")

# ---------- zeros handled ----------
y3 = y.copy(); y3[rng.random(n)<0.35] = 0.0
r3 = ppmlhdfe(y3, X, fe=[i,t], cluster=i, names=["did","x2"])
check("handles many zeros", r3.converged and np.all(np.isfinite(r3.se)),
      f"share zero={np.mean(y3==0):.2f} N={r3.nobs}")

# ---------- errors ----------
try:
    ppmlhdfe(np.array([-1.0,1,2]), np.ones((3,1))); check("rejects negative y", False)
except ValueError: check("rejects negative y", True)


# ---------- cluster_bootstrap helper agrees with analytic cluster SE ----------
from ppmlhdfe import cluster_bootstrap
cb = cluster_bootstrap(y, X, fe=[i, t], cluster=i, B=200, seed=1, names=["did", "x2"])
rel2 = np.abs(rc.se - cb["se"]) / cb["se"]
check("cluster_bootstrap SE close to analytic cluster SE", np.all(rel2 < 0.30),
      f"rel={np.round(rel2,3)} boot={np.round(cb['se'],4)} B={cb['B_used']}")

# ---------- HEAVY-TAILED DATA: the case that broke the first implementation ----------
# Real monthly bilateral trade spans ~9 orders of magnitude. A constant start plus a
# full Newton step overflows mu; without step-halving the fit silently returns the
# first IRLS step and a near-zero standard error. This block guards that regression.
nI2, nT3 = 40, 60
ih = np.repeat(np.arange(nI2), nT3)
th = np.tile(np.arange(nT3), nI2)
nh = len(ih)
treat_h = (ih % 2 == 0).astype(float)
post_h = (th >= 40).astype(float)
did_h = treat_h * post_h
scale = np.exp(rng.normal(8, 3.0, nI2))[ih]          # huge cross-unit dispersion
mu_h = scale * np.exp(-0.25 * did_h + rng.normal(0, .6, nh))
y_h = rng.poisson(np.minimum(mu_h, 1e9)).astype(float)
y_h[rng.random(nh) < 0.30] = 0.0                      # many zeros
rh = ppmlhdfe(y_h, did_h[:, None], fe=[ih, th], cluster=ih, names=["did"])
check("heavy-tailed: converges", rh.converged, f"{rh.iters} iters")
check("heavy-tailed: SE is not degenerate", rh.se[0] > 1e-6, f"se={rh.se[0]:.3g}")
check("heavy-tailed: recovers truth within 4 SE", abs(rh.beta[0] + 0.25) < 4 * rh.se[0],
      f"beta={rh.beta[0]:.4f} se={rh.se[0]:.4f}")
# invariance to rescaling y (PPML slope must not move)
r_s = ppmlhdfe(y_h / 1e3, did_h[:, None], fe=[ih, th], cluster=ih, names=["did"])
check("heavy-tailed: slope invariant to y scaling",
      abs(rh.beta[0] - r_s.beta[0]) < 1e-6, f"diff={abs(rh.beta[0]-r_s.beta[0]):.2e}")
# SE agrees with a cluster bootstrap on the same heavy-tailed data
cbh = cluster_bootstrap(y_h, did_h[:, None], fe=[ih, th], cluster=ih, B=150, seed=5, names=["did"])
relh = abs(rh.se[0] - cbh["se"][0]) / cbh["se"][0]
check("heavy-tailed: cluster SE within 35% of bootstrap", relh < 0.35,
      f"rel={relh:.3f} analytic={rh.se[0]:.4f} boot={cbh['se'][0]:.4f} B={cbh['B_used']}")

print("\n" + ("ALL CHECKS PASSED" if not FAIL else f"FAILURES: {FAIL}"))
sys.exit(1 if FAIL else 0)
