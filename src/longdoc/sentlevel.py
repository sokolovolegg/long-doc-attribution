import os
import re
import numpy as np
from .budget import enc, build_pool, kernel_est

SPLIT = re.compile(r"(?<!U\.S)(?<=[.!?])\s+(?=[A-Z])")


def split_sentences(units):
    # (paragraph index, sentence) pairs
    return [(p, s) for p, u in enumerate(units) for s in SPLIT.split(u)]


def pool_cached(m, texts, path, mult=8, seed=7):
    if os.path.exists(path):
        return {k: v[()] if v.ndim == 0 else v for k, v in np.load(path).items()}
    P = build_pool(m, list(texts), P=mult * len(texts), seed=seed)
    np.savez(path, **{k: v for k, v in P.items() if v is not None})
    return P


def kernel_cv(P):
    # KernelSHAP after removing a smooth curve g(|S|); the size game gives everyone g(N)/n
    k = P["masks"].sum(1) / P["n"]
    X = np.c_[k, k ** 2, k ** 3]
    d = P["draws"]
    c = np.linalg.lstsq(X[d], P["vals"][d], rcond=None)[0]
    gN = c.sum()
    Q = dict(P, vals=P["vals"] - X @ c, v_full=P["v_full"] - gN)
    return kernel_est(Q) + gN / P["n"]


class Oracle:
    def __init__(s, m, units):
        s.m, s.u, s.n = m, list(units), len(units)
        s.f = enc(m, [" ".join(s.u)])[0]
        s.v_full = float(s.f @ s.f)

    def v(s, Z):
        Z = np.atleast_2d(Z).astype(bool)
        t = [" ".join(u for u, k in zip(s.u, z) if k) for z in Z]
        out = np.zeros(len(t))
        keep = [i for i, x in enumerate(t) if x.strip()]
        if keep:
            out[keep] = enc(s.m, [t[i] for i in keep]) @ s.f
        return out


# stratified marginal estimator (ssq)

def eff(p, total=1.0): return p + (total - p.sum()) / len(p)


def solo_loo(O):
    n = O.n
    return O.v(np.eye(n)), O.v_full - O.v(1 - np.eye(n))


def est_ssq(O, B, rng):
    n = O.n
    so, lo = solo_loo(O)
    q = max(0, (B - 1 - 2 * n) // (n + 1))
    pts = [[(0, so[i]), (n - 1, lo[i])] for i in range(n)]
    if q > 0:
        ks = np.clip(np.round(np.linspace(0, n - 1, q + 2)[1:-1]).astype(int), 1, n - 1)
        for kj in ks:
            z = np.zeros(n); z[rng.choice(n, size=kj, replace=False)] = 1
            Zf = np.tile(z, (n, 1)); Zf[np.arange(n), np.arange(n)] = 1 - z
            vv = O.v(np.vstack([z[None], Zf])); vS, vf = vv[0], vv[1:]
            for i in range(n):
                pts[i].append((kj, vf[i] - vS) if z[i] == 0 else (kj - 1, vS - vf[i]))
    ka = np.arange(n, dtype=float)
    basis = lambda k: np.stack([np.ones_like(k, float), 1 / (k + 1.0), 1 / (n - k + 0.0)], 1)
    phi = np.zeros(n)
    for i in range(n):
        x = np.array([p[0] for p in pts[i]], float); y = np.array([p[1] for p in pts[i]])
        Bm = basis(x)
        coef = np.linalg.solve(Bm.T @ Bm + 1e-9 * np.eye(3), Bm.T @ y)
        phi[i] = (basis(ka) @ coef).mean()
    return eff(phi, O.v_full)
