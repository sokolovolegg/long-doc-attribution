import os, re, time
import numpy as np
import pandas as pd
import shapiq
from scipy.stats import spearmanr

IDX = ["SII", "STII", "FSII"]


class Toy(shapiq.Game):
    # additive weights 1..n plus two known interactions: +3 for (0,1), -2 for (2,3)
    def __init__(self, n=5):
        self.w = np.arange(1, n + 1)
        super().__init__(n_players=n, normalization_value=0)

    def value_function(self, c):
        return c @ self.w + 3 * (c[:, 0] * c[:, 1]) - 2 * (c[:, 2] * c[:, 3])


class TextGame(shapiq.Game):
    # v(S) = sim(ref, join(S)), empty value subtracted by shapiq
    def __init__(self, m, ref, units, sim="cos"):
        self.m, self.units, self.sim = m, units, sim
        self.r = m.encode([ref])[0]
        self.empty = self.score([""])[0]
        super().__init__(n_players=len(units), normalization_value=self.empty)

    def score(self, texts):
        E = self.m.encode(texts, batch_size=64)
        s = E @ self.r
        return s / (np.linalg.norm(E, axis=1) * np.linalg.norm(self.r)) if self.sim == "cos" else s

    def value_function(self, C):
        return self.score([" ".join(u for u, k in zip(self.units, c) if k) for c in C])


class PairGame(shapiq.Game):
    # players = units of A then units of B, v(S) = sim(A ∩ S, B ∩ S), 0 if one side is empty
    def __init__(self, m, ua, ub, sim="cos", join=" ".join):
        self.join, self.m, self.ua, self.ub, self.na, self.sim, self.cache = join, m, ua, ub, len(ua), sim, {}
        super().__init__(n_players=len(ua) + len(ub), normalization_value=0)

    def emb(self, texts):
        new = [t for t in set(texts) if t not in self.cache]
        if new:
            for t, e in zip(new, self.m.encode(new, batch_size=64, convert_to_numpy=True)):
                self.cache[t] = e
        return [self.cache[t] for t in texts]

    def value_function(self, C):
        C = C.astype(bool)
        ta = [self.join([u for u, k in zip(self.ua, c[:self.na]) if k]) for c in C]
        tb = [self.join([u for u, k in zip(self.ub, c[self.na:]) if k]) for c in C]
        ea, eb = self.emb(ta), self.emb(tb)
        out = np.zeros(len(C))
        for i, (a, b, x, y) in enumerate(zip(ta, tb, ea, eb)):
            if a and b:
                out[i] = x @ y / (np.linalg.norm(x) * np.linalg.norm(y)) if self.sim == "cos" else x @ y
        return out


def cross(iv, na, nb):
    # A x B block of the order-2 interactions
    return np.array([[iv[(i, na + j)] for j in range(nb)] for i in range(na)])


def idx_values(game, index, budget=None, seed=0):
    n = game.n_players
    if budget is None or budget >= 2 ** n:
        return shapiq.ExactComputer(n_players=n, game=game)(index=index, order=2)
    if index == "SII":
        ap = shapiq.KernelSHAPIQ(n, max_order=2, index="SII", random_state=seed)
    elif index == "STII":
        ap = shapiq.SHAPIQ(n, max_order=2, index="STII", random_state=seed)
    else:
        ap = shapiq.RegressionFSII(n, max_order=2, random_state=seed)
    return ap.approximate(budget, game)


def rank_of(C, t):
    return (C.ravel() > C[t]).sum() + 1


def gini(x):
    x = np.sort(np.abs(x.ravel())); n = len(x)
    return (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()) if x.sum() > 0 else np.nan


def load_pairs():
    # STS-B test: lexical = high score + high word overlap, paraphrase = 40 lowest-overlap pairs with score >= 4
    from datasets import load_dataset
    sts = load_dataset("mteb/stsbenchmark-sts", split="test").to_pandas()
    tok = lambda s: set(re.findall(r"\w+", s.lower()))
    sts["jac"] = [len(tok(a) & tok(b)) / len(tok(a) | tok(b)) for a, b in zip(sts.sentence1, sts.sentence2)]
    hi = sts[sts.score >= 4.5]
    pairs = {"lexical": hi[hi.jac >= 0.6].reset_index(drop=True),
             "paraphrase": sts[sts.score >= 4.0].sort_values("jac").head(40).reset_index(drop=True)}
    return pairs, sts.sentence1.tolist() + sts.sentence2.tolist()


def make(row, k, rng, pool):
    # hide the pair among k-1 random distractor sentences on each side
    bad = {row.sentence1, row.sentence2}
    d = [s for s in rng.choice(pool, 6 * k, replace=False) if s not in bad]
    da, db = d[:k - 1], d[k - 1:2 * (k - 1)]
    i, j = int(rng.integers(k)), int(rng.integers(k))
    return da[:i] + [row.sentence1] + da[i:], db[:j] + [row.sentence2] + db[j:], (i, j)


def one(m, row, k, typ, pid, budgets, pool, seeds=(0, 1)):
    rng = np.random.default_rng(1000 * k + pid)
    ua, ub, t = make(row, k, rng, pool)
    g = PairGame(m, ua, ub)
    ex = {ix: cross(idx_values(g, ix), k, k) for ix in IDX} if k <= 5 else {}
    rec = []
    for ix in IDX:
        for b in budgets:
            for s in ((0,) if b is None else seeds):
                C = ex[ix] if b is None else cross(idx_values(g, ix, b, s), k, k)
                r = rank_of(C, t)
                rec.append(dict(index=ix, k=k, type=typ, pair=pid, budget=b if b else 2 ** (2 * k), seed=s, rank=r, rr=1 / r,
                                hit1=int(r == 1), hit3=int(r <= 3), gini=gini(C),
                                err=spearmanr(C.ravel(), ex[ix].ravel())[0] if ix in ex else np.nan, flat=C.ravel()))
    return rec


def needle_run(m, path, plan, n_pairs=20):
    # resumable: finished (type, k) blocks are kept in the parquet
    pairs, pool = load_pairs()
    R = pd.read_parquet(path) if os.path.exists(path) else pd.DataFrame()
    done = set(zip(R.type, R.k)) if len(R) else set()
    for typ, df in pairs.items():
        for k, bs in plan.items():
            if (typ, k) in done:
                continue
            t0 = time.time(); rec = []
            for pid in range(min(n_pairs, len(df))):
                rec += one(m, df.iloc[pid], k, typ, pid, bs, pool)
            R = pd.concat([R, pd.DataFrame(rec)], ignore_index=True)
            R.to_parquet(path)
            print(typ, "k =", k, f"{time.time() - t0:.0f}s")
    return R
