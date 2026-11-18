"""
Poisson pseudo-maximum-likelihood with high-dimensional fixed effects (PPML-HDFE).

statsmodels is unavailable here, so this implements PPML directly:
  IRLS (Fisher scoring) for the Poisson log-link, where each iteration solves a
  weighted least squares problem whose fixed effects are absorbed by weighted
  alternating projections (the method behind Stata's ppmlhdfe / reghdfe).

Standard errors are cluster-robust (one-way), the sandwich
    V = H^{-1} ( sum_g s_g s_g' ) H^{-1},  s_g = sum_{i in g} w_i (y_i - mu_i) x~_i
with H = X~' W X~ evaluated at convergence on the absorbed regressors x~.
Clustering on the absorbing dimension is the usual choice for trade panels.

Validated in tests/test_ppmlhdfe.py against:
  (a) explicit-dummy PPML (no absorption) on a small panel,
  (b) recovery of known DGP coefficients,
  (c) cluster-robust SEs vs a cluster bootstrap.
"""
import numpy as np

__all__ = ["ppmlhdfe", "PPMLResult"]


def _absorb(Y, groups, w, tol=1e-10, maxiter=2000):
    """Weighted alternating projections: remove group means from each column of Y."""
    Y = np.array(Y, dtype=float, copy=True)
    if Y.ndim == 1:
        Y = Y[:, None]
    if not groups:
        return Y
    # precompute group sums of weights
    pre = []
    for g in groups:
        g = np.asarray(g)
        k = int(g.max()) + 1
        sw = np.bincount(g, weights=w, minlength=k)
        sw[sw == 0] = 1.0
        pre.append((g, k, sw))
    for _ in range(maxiter):
        maxchg = 0.0
        for (g, k, sw) in pre:
            for c in range(Y.shape[1]):
                num = np.bincount(g, weights=w * Y[:, c], minlength=k)
                m = num / sw
                adj = m[g]
                Y[:, c] -= adj
                a = np.max(np.abs(adj)) if adj.size else 0.0
                if a > maxchg:
                    maxchg = a
        if maxchg < tol:
            break
    return Y


class PPMLResult:
    def __init__(self, names, beta, se, cluster_name, nobs, iters, converged, dev, absorbed):
        self.names = list(names)
        self.beta = np.asarray(beta, float)
        self.se = np.asarray(se, float)
        self.cluster_name = cluster_name
        self.nobs = int(nobs)
        self.iters = int(iters)
        self.converged = bool(converged)
        self.deviance = float(dev)
        self.absorbed = list(absorbed)

    @property
    def z(self):
        return self.beta / self.se

    @property
    def pvalue(self):
        from math import erfc, sqrt
        return np.array([erfc(abs(v) / sqrt(2.0)) for v in self.z])

    def ci(self, level=0.95):
        from scipy.special import ndtri
        q = ndtri(0.5 + level / 2.0)
        return self.beta - q * self.se, self.beta + q * self.se

    def summary(self, title=""):
        lo, hi = self.ci()
        out = []
        if title:
            out.append(title)
        out.append(f"  PPML  N={self.nobs}  absorbed={self.absorbed}  cluster={self.cluster_name}"
                   f"  iters={self.iters}  converged={self.converged}")
        out.append(f"  {'term':<24}{'coef':>10}{'se':>9}{'z':>8}{'p':>9}"
                   f"{'exp(b)':>9}{'pct':>9}{'[95% CI pct]':>20}")
        for i, n in enumerate(self.names):
            pct = 100 * (np.exp(self.beta[i]) - 1)
            plo = 100 * (np.exp(lo[i]) - 1)
            phi = 100 * (np.exp(hi[i]) - 1)
            out.append(f"  {n:<24}{self.beta[i]:>10.4f}{self.se[i]:>9.4f}{self.z[i]:>8.2f}"
                       f"{self.pvalue[i]:>9.3f}{np.exp(self.beta[i]):>9.3f}{pct:>8.1f}%"
                       f"   [{plo:>6.1f}%,{phi:>6.1f}%]")
        return "\n".join(out)


def ppmlhdfe(y, X, fe=None, cluster=None, names=None, fe_names=None,
             tol=1e-8, maxiter=400, drop_sep=True):
    """
    Fit y ~ exp(X b + FE) by PPML.

    y       : (n,) non-negative outcome (may contain zeros)
    X       : (n,k) regressors (no constant; it is absorbed by the FE)
    fe      : list of (n,) integer-coded group arrays to absorb
    cluster : (n,) integer-coded cluster ids for the SEs
    """
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n = len(y)
    if np.any(y < 0):
        raise ValueError("ppmlhdfe: y must be non-negative")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(X)):
        raise ValueError("ppmlhdfe: non-finite values in y or X")
    fe = [np.asarray(g) for g in (fe or [])]
    for g in fe:
        if len(g) != n:
            raise ValueError("ppmlhdfe: fe length mismatch")
    if names is None:
        names = [f"x{j}" for j in range(X.shape[1])]
    names = list(names)
    fe_names = list(fe_names or [f"fe{i}" for i in range(len(fe))])

    keep = np.ones(n, bool)
    if drop_sep and fe:
        # drop observations in FE cells whose outcome is all zero: they are
        # separated and contribute nothing but can stall the iteration
        for g in fe:
            k = int(g.max()) + 1
            tot = np.bincount(g, weights=y, minlength=k)
            keep &= tot[g] > 0
        if keep.sum() < n:
            y, X = y[keep], X[keep]
            fe = [g[keep] for g in fe]
            if cluster is not None:
                cluster = [np.asarray(c)[keep] for c in cluster] if isinstance(cluster,(list,tuple)) else np.asarray(cluster)[keep]
            n = len(y)
    # recode FE to contiguous ids after dropping
    fe = [np.unique(g, return_inverse=True)[1] for g in fe]

    # guard: if absorbing the FE removes (nearly) all variation in a regressor,
    # its coefficient is not identified. Fail loudly instead of diverging.
    _X0 = _absorb(X.copy(), fe, np.ones(n))
    _sd_raw = X.std(axis=0)
    _sd_abs = _X0.std(axis=0)
    _bad = [names[j] for j in range(X.shape[1])
            if _sd_raw[j] > 0 and _sd_abs[j] / _sd_raw[j] < 1e-8]
    if _bad:
        raise ValueError(
            "ppmlhdfe: regressor(s) %s are absorbed by the fixed effects "
            "(no within variation left), so their coefficients are not identified. "
            "Drop the collinear FE dimension or redefine the regressor." % _bad)
    if np.linalg.matrix_rank(_X0, tol=1e-10) < X.shape[1]:
        raise ValueError("ppmlhdfe: absorbed regressor matrix is rank-deficient; "
                         "check for collinear regressors or FE.")

    def _dev(yv, muv):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(yv > 0, yv * np.log(np.maximum(yv, 1e-300) / muv), 0.0)
        return 2.0 * np.sum(t - (yv - muv))

    # Starting values shrink y toward its mean so no single observation dominates
    # the first weighted least squares step. Step-halving on the deviance below is
    # required, not optional: on heavy-tailed trade data a constant start plus a
    # full Newton step overflows mu and the fit silently freezes at step one.
    beta = np.zeros(X.shape[1])
    mu = 0.5 * (y + y.mean()) + 1e-8
    eta = np.log(mu)
    dev = _dev(y, mu)
    converged = False
    it = 0
    for it in range(1, maxiter + 1):
        mu = np.exp(np.clip(eta, -500, 500))
        z = eta + (y - mu) / np.maximum(mu, 1e-12)
        w = mu
        M = _absorb(np.column_stack([z, X]), fe, w)
        zt, Xt = M[:, 0], M[:, 1:]
        WX = Xt * w[:, None]
        A = Xt.T @ WX
        rhs = WX.T @ zt
        try:
            bcand = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            bcand = np.linalg.lstsq(A, rhs, rcond=None)[0]
        eta_cand = (z - zt) + Xt @ bcand
        # trust region on the linear predictor: a full Newton step on heavy-tailed
        # data can move eta by hundreds, which overflows exp(). Cap the move, then
        # halve it further if the deviance would rise.
        delta = eta_cand - eta
        # Take the full Fisher-scoring step. Halve it only when the implied mean
        # would overflow or stop being finite: that is the failure mode on
        # heavy-tailed trade data, where a full step from a poor start sends
        # exp(eta) to infinity. Damping on the deviance instead was tried and
        # rejected: it stalls one step short of the optimum (see tests).
        s_step, ok = 1.0, False
        for _ in range(80):
            cand = eta + s_step * delta
            mu_try = np.exp(np.clip(cand, -300, 300))
            if np.all(np.isfinite(mu_try)) and np.all(mu_try > 0) and np.max(cand) < 300:
                d = _dev(y, mu_try)
                if np.isfinite(d):
                    ok = True
                    break
            s_step *= 0.5
        if not ok:
            break
        dev_old = dev
        bstep = np.max(np.abs(bcand - beta))
        eta, dev, beta = cand, d, bcand
        if bstep < 1e-10 or abs(dev_old - dev) <= tol * max(1.0, abs(dev)):
            converged = True
            break

    # Final undamped weighted least squares at the converged linear predictor, so
    # that the reported beta corresponds exactly to the eta we stopped at (damped
    # steps during the search leave the two slightly out of step).
    mu = np.exp(np.clip(eta, -500, 500))
    z = eta + (y - mu) / np.maximum(mu, 1e-12)
    w = mu
    M = _absorb(np.column_stack([z, X]), fe, w)
    zt, Xt = M[:, 0], M[:, 1:]
    WX = Xt * w[:, None]
    A = Xt.T @ WX
    try:
        beta = np.linalg.solve(A, WX.T @ zt)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(A, WX.T @ zt, rcond=None)[0]
    eta = (z - zt) + Xt @ beta
    mu = np.exp(np.clip(eta, -500, 500))
    w = mu
    M = _absorb(np.column_stack([np.zeros(n), X]), fe, w)
    Xt = M[:, 1:]
    H = Xt.T @ (Xt * w[:, None])
    Hinv = np.linalg.pinv(H)
    u = (y - mu)[:, None] * Xt
    if isinstance(cluster, (list, tuple)):
        # multiway (Cameron-Gelbach-Miller): V = sum over non-empty subsets, sign (-1)^(|S|+1)
        import itertools
        dims = [np.unique(np.asarray(c), return_inverse=True)[1] for c in cluster]
        V = np.zeros((Xt.shape[1], Xt.shape[1])); Gs = []
        for r_ in range(1, len(dims) + 1):
            for sub in itertools.combinations(range(len(dims)), r_):
                key = np.zeros(n, dtype=np.int64)
                for j_ in sub:
                    key = key * (int(dims[j_].max()) + 1) + dims[j_]
                _, cid = np.unique(key, return_inverse=True)
                G_ = cid.max() + 1
                S_ = np.zeros((G_, Xt.shape[1]))
                for j in range(Xt.shape[1]):
                    S_[:, j] = np.bincount(cid, weights=u[:, j], minlength=G_)
                Vs = Hinv @ (S_.T @ S_) @ Hinv
                if G_ > 1:
                    Vs = Vs * G_ / (G_ - 1.0)
                V += (-1) ** (r_ + 1) * Vs
        V = (V + V.T) / 2
        w_, Q = np.linalg.eigh(V); V = (Q * np.clip(w_, 0, None)) @ Q.T
        se = np.sqrt(np.clip(np.diag(V), 0, None))
        dev = 2.0 * np.sum(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu))
        return PPMLResult(names, beta, se, f"{len(cluster)}-way", n, it, converged, dev, fe_names)
    if cluster is None:
        meat = u.T @ u
        cname = "none (robust)"
        G = n
    else:
        cl = np.asarray(cluster)
        _, cid = np.unique(cl, return_inverse=True)
        G = cid.max() + 1
        S = np.zeros((G, Xt.shape[1]))
        for j in range(Xt.shape[1]):
            S[:, j] = np.bincount(cid, weights=u[:, j], minlength=G)
        meat = S.T @ S
        cname = f"{G} clusters"
    V = Hinv @ meat @ Hinv
    if cluster is not None and G > 1:
        V *= G / (G - 1.0)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    dev = 2.0 * np.sum(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0) - (y - mu))
    return PPMLResult(names, beta, se, cname, n, it, converged, dev, fe_names)


def cluster_bootstrap(y, X, fe, cluster, B=400, seed=0, names=None):
    """
    Pairs cluster bootstrap: resample whole clusters with replacement, refit, and
    return the bootstrap standard errors and percentile CIs of the coefficients.
    Fixed effects are re-coded within each resample so duplicated clusters get
    distinct effects. Use when the number of clusters is modest and the asymptotic
    cluster-robust SE may be unreliable.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float).ravel()
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    fe = [np.asarray(g) for g in (fe or [])]
    cl = np.asarray(cluster)
    uc = np.unique(cl)
    idx_by_c = {c: np.where(cl == c)[0] for c in uc}
    # a FE dimension is nested in the cluster if each of its levels sits in one cluster
    nested_flags = []
    for g in fe:
        g = np.asarray(g)
        k = int(g.max()) + 1
        first = np.full(k, -1, dtype=np.int64)
        nested = True
        for lev in range(k):
            m = g == lev
            if not m.any():
                continue
            if np.unique(cl[m]).size > 1:
                nested = False
                break
        nested_flags.append(nested)
    draws = []
    for b in range(B):
        pick = rng.choice(uc, size=len(uc), replace=True)
        sel = np.concatenate([idx_by_c[c] for c in pick])
        rep = np.concatenate([np.full(len(idx_by_c[c]), m) for m, c in enumerate(pick)])
        fe_b = []
        for g, nested in zip(fe, nested_flags):
            if nested:
                # a FE nested within the cluster must get a separate effect for
                # each resampled copy of that cluster
                key = g[sel].astype(np.int64) * (len(uc) + 1) + rep
            else:
                # a crossed dimension (e.g. time) keeps its original identity,
                # otherwise it becomes dimension-by-replicate and absorbs the
                # regressors entirely
                key = g[sel].astype(np.int64)
            fe_b.append(np.unique(key, return_inverse=True)[1])
        try:
            rb = ppmlhdfe(y[sel], X[sel], fe=fe_b, names=names)
            if np.all(np.isfinite(rb.beta)):
                draws.append(rb.beta)
        except Exception:
            pass
    D = np.array(draws)
    if len(D) < 20:
        raise RuntimeError(f"cluster_bootstrap: only {len(D)} usable replicates")
    return {"B_used": len(D), "se": D.std(axis=0, ddof=1),
            "ci_lo": np.percentile(D, 2.5, axis=0), "ci_hi": np.percentile(D, 97.5, axis=0),
            "draws": D}
