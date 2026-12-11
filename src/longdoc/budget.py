import os
import time
import numpy as np
import pandas as pd
from math import comb
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LassoCV
from .core import run


def enc(m, texts, bs=None):
    return m.encode(texts, batch_size=bs or getattr(m, "bs", 32), show_progress_bar=False)


def pr(a, b):
    return np.nan if np.std(a) < 1e-12 or np.std(b) < 1e-12 else pearsonr(a, b)[0]


def size_probs(n):
    s = np.arange(1, n)
    return s, (n - 1) / (s * (n - s))


def build_pool(m, units, P=None, seed=0, exact_max=12):
    n = len(units)
    txt = lambda z: " ".join(u for u, k in zip(units, z) if k)
    f = enc(m, [" ".join(units)])[0]
    if n <= exact_max:
        ks = np.arange(2 ** n)
        masks = ((ks[:, None] >> np.arange(n)) & 1).astype(bool)
        draws = None
    else:
        r = np.random.default_rng(seed)
        s, p = size_probs(n)
        p /= p.sum()
        npair = (P or 32 * n) // 2
        sz = r.choice(s, npair, p=p)
        base = np.zeros((npair, n), bool)
        for j, k in enumerate(sz):
            base[j, r.choice(n, k, replace=False)] = True
        allm = np.empty((2 * npair, n), bool)
        allm[0::2], allm[1::2] = base, ~base
        masks, inv = np.unique(allm, axis=0, return_inverse=True)
        draws = inv.reshape(-1)
    texts = [txt(z) for z in masks]
    keep = [i for i, t in enumerate(texts) if t.strip()]
    embs = np.zeros((len(masks), len(f)), np.float32)
    embs[keep] = enc(m, [texts[i] for i in keep])
    vals = embs @ f  # v(S) = <f(S), f(full)>
    return dict(n=n, f=f, v_full=float(f @ f), masks=masks, vals=vals,
                embs=embs.astype(np.float16), draws=draws)


def exact_shapley(pool):
    n, v = pool["n"], pool["vals"]
    assert pool["draws"] is None, "exact only for n <= exact_max"
    ks = np.arange(2 ** n)
    pc = np.array([bin(k).count("1") for k in ks])
    w = np.array([1 / (n * comb(n - 1, s)) for s in range(n)])
    phi = np.zeros(n)
    for i in range(n):
        no = ks[(ks >> i) & 1 == 0]
        phi[i] = (w[pc[no]] * (v[no | (1 << i)] - v[no])).sum()
    return phi


# estimators

def kernel_est(pool, b=None, paired=True):
    d = pool["draws"]
    if b is not None:
        d = d[:b] if paired else d[0::2][:b]
    Z = pool["masks"][d].astype(float)
    y = pool["vals"][d]
    delta = pool["v_full"]
    X = Z[:, :-1] - Z[:, -1:]
    yy = y - Z[:, -1] * delta
    ph = np.linalg.lstsq(X, yy, rcond=None)[0]
    return np.append(ph, delta - ph.sum())


def est_lasso(P, b):
    d = P["draws"][:b]
    Z = P["masks"][d].astype(float)
    y = P["vals"][d]
    c = LassoCV(cv=3, max_iter=5000).fit(Z, y).coef_
    return c + (P["v_full"] - c.sum()) / len(c)


def est_shrink(P, b, phi0, k):
    d = P["draws"][:b]
    Z = P["masks"][d].astype(float)
    y = P["vals"][d] - Z @ phi0
    X = Z[:, :-1] - Z[:, -1:]
    a = k * b * 0.25
    ph = np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y)
    return phi0 + np.append(ph, -ph.sum())


def det_masks(n, b, r):
    # singletons + their complements, rest sampled
    s = np.arange(2, n - 1)
    p = (n - 1) / (s * (n - s))
    mass = p.sum()
    p = p / p.sum()
    k = max(b - 2 * n, 2)
    k -= k % 2
    sz = r.choice(s, k // 2, p=p)
    base = np.zeros((k // 2, n), bool)
    for j, q in enumerate(sz):
        base[j, r.choice(n, q, replace=False)] = True
    I = np.eye(n, dtype=bool)
    Mx = np.vstack([I, ~I, base, ~base])
    wt = np.concatenate([np.full(2 * n, 1 / n), np.full(k, mass / k)])
    return Mx, wt


def pool_det(m, u, b, seed):
    f = enc(m, [" ".join(u)])[0]
    Mx, wt = det_masks(len(u), b, np.random.default_rng(seed))
    uq, inv = np.unique(Mx, axis=0, return_inverse=True)
    E = enc(m, [" ".join(x for x, z in zip(u, mk) if z) for mk in uq])
    return Mx, E[inv.reshape(-1)] @ f, wt, float(f @ f)


def est_det(Mx, y, wt, vf):
    Z = Mx.astype(float)
    X = Z[:, :-1] - Z[:, -1:]
    yy = y - Z[:, -1] * vf
    sw = np.sqrt(wt)
    ph = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)[0]
    return np.append(ph, vf - ph.sum())


# lookups into an exact pool (no extra model calls)

idx = lambda M: (M.astype(np.int64) * (1 << np.arange(M.shape[1]))).sum(1)


def samp_lookup(Pex, P, seed):
    n = Pex["n"]
    r = np.random.default_rng(seed)
    s, p = size_probs(n)
    p /= p.sum()
    npair = P // 2
    sz = r.choice(s, npair, p=p)
    base = np.zeros((npair, n), bool)
    for j, q in enumerate(sz):
        base[j, r.choice(n, q, replace=False)] = True
    allm = np.empty((2 * npair, n), bool)
    allm[0::2], allm[1::2] = base, ~base
    masks, inv = np.unique(allm, axis=0, return_inverse=True)
    return dict(n=n, f=Pex["f"], v_full=Pex["v_full"], masks=masks, vals=Pex["vals"][idx(masks)], draws=inv.reshape(-1))


def det_lookup(Pex, b, seed):
    Mx, wt = det_masks(Pex["n"], b, np.random.default_rng(seed))
    return Mx, Pex["vals"][idx(Mx)], wt, Pex["v_full"]


def bud(c, n):
    return 2 * ((c * n) // 2)


# experiments

def seed_stability(m, docs, mults=(4, 16, 64), seeds=3):
    rng = np.random.default_rng(0)
    smp = [d for d in rng.choice(sorted(docs), 40, replace=False) if 14 <= len(docs[d]) <= 80][:10]
    rows = []
    for d in smp:
        u = docs[d]
        n = len(u)
        for mult in mults:
            S = [run(m, u, budget=min(mult * n, 2 ** n), seed=s) for s in range(seeds)]
            prs = [pr(S[a], S[b]) for a in range(seeds) for b in range(a + 1, seeds)]
            rows.append(dict(doc_id=d, n=n, mult=mult, seed_rho=np.mean(prs), phi_std=np.mean([x.std() for x in S])))
        print(d, n, "done")
    return pd.DataFrame(rows)


def _score(rows, base, E_, ref, col):
    rows.append(dict(base, **{col: np.nanmean([pr(e, ref) for e in E_])},
                     agree=np.nanmean([pr(E_[i], E_[j]) for i in range(3) for j in range(i + 1, 3)])))


def vs_exact_small(m, U):
    # n = 6..12, real model calls
    exs = [(d, lv) for lv in ["semantic", "sentence", "token"] for d in U[lv] if 6 <= len(U[lv][d]) <= 12][:30]
    rows = []
    for d, lv in exs:
        u = U[lv][d]
        n = len(u)
        Pex = build_pool(m, u)
        phi = exact_shapley(Pex)
        single = enc(m, u) @ Pex["f"]
        phi0 = single * Pex["v_full"] / single.sum()
        rows.append(dict(doc=d, lv=lv, n=n, c=0, method="single", vs_exact=pr(single, phi), agree=np.nan))
        pools = [build_pool(m, u, P=16 * n, seed=s, exact_max=0) for s in (21, 22, 23)]
        for cb in (4, 8, 16):
            b = bud(cb, n)
            o = {"plain": [], "shrink_k1": [], "shrink_k10": [], "det": [], "lasso": []}
            for s, P in zip((21, 22, 23), pools):
                o["plain"].append(kernel_est(P, b))
                o["shrink_k1"].append(est_shrink(P, b, phi0, 1))
                o["shrink_k10"].append(est_shrink(P, b, phi0, 10))
                o["lasso"].append(est_lasso(P, b))
                o["det"].append(est_det(*pool_det(m, u, b, s)))
            for k_, E_ in o.items():
                _score(rows, dict(doc=d, lv=lv, n=n, c=cb, method=k_), E_, phi, "vs_exact")
        print(d, lv, n)
    return pd.DataFrame(rows)


def vs_exact_13_15(m, U):
    # n = 13..15, samples looked up in the exact pool
    ex2 = [(d, lv) for lv in ["semantic", "sentence", "token"] for d in U[lv] if 13 <= len(U[lv][d]) <= 15][:12]
    rows = []
    for d, lv in ex2:
        u = U[lv][d]
        n = len(u)
        t0 = time.time()
        Pex = build_pool(m, u, exact_max=15)
        phi = exact_shapley(Pex)
        single = enc(m, u) @ Pex["f"]
        phi0 = single * Pex["v_full"] / single.sum()
        rows.append(dict(doc=d, lv=lv, n=n, c=0, method="single", vs_exact=pr(single, phi), agree=np.nan))
        pools = [samp_lookup(Pex, 32 * n, s) for s in (21, 22, 23)]
        for cb in (4, 8, 16, 32):
            b = bud(cb, n)
            o = {"plain": [], "shrink_k10": [], "det": [], "lasso": []}
            for s, P in zip((21, 22, 23), pools):
                o["plain"].append(kernel_est(P, b))
                o["shrink_k10"].append(est_shrink(P, b, phi0, 10))
                o["lasso"].append(est_lasso(P, b))
                o["det"].append(est_det(*det_lookup(Pex, b, s)))
            for k_, E_ in o.items():
                _score(rows, dict(doc=d, lv=lv, n=n, c=cb, method=k_), E_, phi, "vs_exact")
        print(d, lv, n, f"{time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def large_n(m, U):
    # n = 20..60, reference = lasso on 64n
    cand = sorted([(len(U[lv][d]), d, lv) for lv in ["semantic", "sentence"] for d in U[lv] if 20 <= len(U[lv][d]) <= 60])
    sel = [cand[i] for i in np.linspace(0, len(cand) - 1, 12).astype(int)]
    rows = []
    for n, d, lv in sel:
        u = U[lv][d]
        A = build_pool(m, u, P=64 * n, seed=1)
        B = build_pool(m, u, P=64 * n, seed=2)
        L = len(A["draws"])
        refL, refL2, refP = est_lasso(A, L), est_lasso(B, L), kernel_est(A)
        single = enc(m, u) @ A["f"]
        phi0 = single * A["v_full"] / single.sum()
        base = dict(doc=d, lv=lv, n=n, ceil_lasso=pr(refL, refL2), single_vs_lasso=pr(single, refL), single_vs_plain=pr(single, refP))
        pools = [build_pool(m, u, P=16 * n, seed=s) for s in (21, 22, 23)]
        for cb in (4, 8, 16):
            b = bud(cb, n)
            for k_, fn in [("plain", lambda P: kernel_est(P, b)), ("lasso", lambda P: est_lasso(P, b)),
                           ("shrink_k10", lambda P: est_shrink(P, b, phi0, 10))]:
                E = [fn(P) for P in pools]
                rows.append(dict(base, c=cb, method=k_, vs_lasso64=np.nanmean([pr(e, refL) for e in E]),
                                 vs_plain64=np.nanmean([pr(e, refP) for e in E]),
                                 agree=np.nanmean([pr(E[i], E[j]) for i in range(3) for j in range(i + 1, 3)])))
        print(d, lv, n, "ceiling:", round(base["ceil_lasso"], 2))
    return pd.DataFrame(rows)


# deletion test

def prefix_sizes(u, order, grid):
    w = np.array([len(x.split()) for x in u])
    cs = np.cumsum(w[order])
    return [min(int(np.searchsorted(cs, p * w.sum()) + 1), len(u) - 1) for p in grid]


def rem_texts(u, order, ks):
    out = []
    for k in ks:
        gone = set(order[:k])
        out.append(" ".join(x for i, x in enumerate(u) if i not in gone))
    return out


def faith(m, u, attr, rng, grid, R):
    # faith_top: random minus top-first deletion, higher = better
    f = enc(m, [" ".join(u)])[0]
    n = len(u)
    orders = {}
    for k_, a in attr.items():
        orders[(k_, "top")] = np.argsort(-a)
        orders[(k_, "bottom")] = np.argsort(a)
    for j in range(R):
        orders[("random", j)] = rng.permutation(n)
    keys, texts = list(orders), []
    for k in keys:
        texts += rem_texts(u, orders[k], prefix_sizes(u, orders[k], grid))
    S = (enc(m, texts) @ f / (f @ f)).reshape(len(keys), len(grid))
    cur = dict(zip(keys, S))
    rand = np.mean([cur[("random", j)] for j in range(R)], axis=0)
    return {k_: (np.mean(rand - cur[(k_, "top")]), np.mean(cur[(k_, "bottom")] - rand)) for k_ in attr}


def budget_docs(U, meta):
    sel = []
    for lv in ["semantic", "sentence"]:
        for _, grp in meta.groupby(["genre", "length_bucket"]):
            sel += [(d, lv) for d in [d for d in grp.index if 13 <= len(U[lv][d]) <= 60][:2]]
    return sel


def deletion_estimators(m, U, meta):
    rng = np.random.default_rng(0)
    grid = np.linspace(0.05, 0.5, 10)
    rows = []
    for d, lv in budget_docs(U, meta):
        u = U[lv][d]
        n = len(u)
        P = build_pool(m, u, P=16 * n, seed=21)
        b4, b8, b16 = [2 * (x // 2) for x in (max(60, 4 * n), 8 * n, 16 * n)]
        attr = {"plain4n": kernel_est(P, b4), "plain16n": kernel_est(P, b16), "lasso8n": est_lasso(P, b8),
                "lasso16n": est_lasso(P, b16), "single": enc(m, u) @ enc(m, [" ".join(u)])[0]}
        for k_, (ft, fb) in faith(m, u, attr, rng, grid, 10).items():
            rows.append(dict(doc=d, lv=lv, n=n, method=k_, faith_top=ft, faith_bottom=fb))
        print(d, lv, n)
    return pd.DataFrame(rows)


# full sweep with lasso 8n

def sweep_lasso(m, U, meta, MP, AP, max_n=None, fresh=False):
    meta_rows = pd.read_parquet(MP).to_dict("records") if os.path.exists(MP) and not fresh else []
    attr_rows = pd.read_parquet(AP).to_dict("records") if os.path.exists(AP) and not fresh else []
    done = {(r["doc_id"], r["level"]) for r in meta_rows}
    calls = [0]
    _enc = m.encode
    def counted(texts, *a, **k):
        calls[0] += len(texts)
        return _enc(texts, *a, **k)
    m.encode = counted
    keys = sorted((len(U[lv][d]), d, lv) for lv in U for d in U[lv] if max_n is None or len(U[lv][d]) <= max_n)
    for n, d, lv in keys:
        if (d, lv) in done:
            continue
        u = U[lv][d]
        c0, t0 = calls[0], time.time()
        if n <= 12:
            s, method, b = run(m, u), "exact", np.nan
        else:
            P = build_pool(m, u, P=8 * n, seed=7)
            s, method, b = est_lasso(P, len(P["draws"])), "lasso8n", 8 * n
        meta_rows.append(dict(doc_id=d, level=lv, genre=meta.loc[d, "genre"], length_bucket=meta.loc[d, "length_bucket"],
                              n_units=n, method=method, budget=b, n_calls=calls[0] - c0, seconds=time.time() - t0))
        attr_rows.extend(dict(doc_id=d, level=lv, unit_index=i, unit_text=t, score=float(x)) for i, (t, x) in enumerate(zip(u, s)))
        done.add((d, lv))
        pd.DataFrame(meta_rows).to_parquet(MP)
        pd.DataFrame(attr_rows).to_parquet(AP)
        print(len(done), d, lv, n, method, f"{time.time() - t0:.0f}s")
    m.encode = _enc


def deletion_old_vs_new(m, U, meta, old_attr, new_attr, keys, grid, R):
    # only documents that fit the model window
    get = lambda df, d, lv: df[(df.doc_id == d) & (df.level == lv)].sort_values("unit_index").score.values
    rng = np.random.default_rng(0)
    rows, skipped = [], 0
    for d, lv in keys:
        u = U[lv][d]
        if len(m.tokenizer(" ".join(u))["input_ids"]) > m.max_seq_length:
            skipped += 1
            continue
        A = {"old_4n": get(old_attr, d, lv), "new_lasso8n": get(new_attr, d, lv)}
        for k_, (ft, fb) in faith(m, u, A, rng, grid, R).items():
            rows.append(dict(doc=d, lv=lv, n=len(u), bucket=meta.loc[d, "length_bucket"], version=k_, faith_top=ft, faith_bottom=fb))
    print("skipped (do not fit the window):", skipped)
    return pd.DataFrame(rows)

class Oracle:
    def __init__(s, m, units):
        s.m, s.u, s.n = m, list(units), len(units)
        s.f = enc(m, [" ".join(s.u)])[0]
        s.v_full = float(s.f @ s.f)

    def v(s, Z):
        Z = np.atleast_2d(Z).astype(bool)
        t = [" ".join(u for u, k in zip(s.u, z) if k) for z in Z]
        out = np.zeros(len(t))
        keep = [i for i, x in enumerate(t) if x.strip()]   # v(empty) = 0
        if keep:
            out[keep] = enc(s.m, [t[i] for i in keep]) @ s.f
        return out