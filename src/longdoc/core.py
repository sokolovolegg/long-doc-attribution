import os
import numpy as np
import torch
import pandas as pd
import shapiq
from scipy.stats import spearmanr, pearsonr

from .paths import DATA

D = os.environ.get("THESIS_DIR", str(DATA)) + "/"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MGTE_REV = "af8c4b61c0bac8568c4c16badeb936581347d561"  # pinned: newer configs break transformers 4.46


def rebuild(units, text):
    pos, st = 0, []
    for u in units:
        p = text.find(u[:40], pos)
        if p < 0:
            return None
        st.append(p)
        pos = p + 1
    en = st[1:] + [len(text)]
    return [text[s:e].strip() for s, e in zip(st, en)]


def covered(units, text):
    f = lambda x: "".join(x.split())
    return f("".join(units)) == f(text)


def load_data(level="sentence"):
    res = pd.read_parquet(D + "segmentation_results.parquet")
    exp = pd.read_parquet(D + "experiment_set.parquet").set_index("doc_id")
    sel = res[res.level == level].sort_values(["doc_id", "unit_index"])
    docs, bad = {}, []
    for d, g in sel.groupby("doc_id", sort=False):
        u = rebuild(g.unit_text.tolist(), exp.full_text[d])
        if u is None or not covered(u, exp.full_text[d]):
            bad.append(d)
            continue
        docs[d] = u
    print(level, len(docs), "docs rebuilt,", len(bad), "failed", bad[:5])
    return docs, exp[["genre", "length_bucket"]]


def load_model(name="base", L=None, normalize=False):
    from sentence_transformers import SentenceTransformer, models
    if name == "mgte":
        m = SentenceTransformer("Alibaba-NLP/gte-multilingual-base",
                                trust_remote_code=True, device=DEVICE, revision=MGTE_REV)
        m.max_seq_length = L or 8192
        m.bs = 4
        e = m.encode(["test sentence"])
        print("mgte norm of embedding:", np.linalg.norm(e[0]))
        print(m)
        return m
    if name == "base":
        m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device=DEVICE)
    else:
        path = "sentence-transformers/all-mpnet-base-v2" if name == "xp" else "microsoft/mpnet-base"
        t = models.Transformer(path)
        dim = getattr(t, "get_word_embedding_dimension", None) or t.get_embedding_dimension
        mods = [t, models.Pooling(dim(), "mean")]
        if normalize:
            mods.append(models.Normalize())
        m = SentenceTransformer(modules=mods, device=DEVICE)
        m.max_seq_length = L or 512
    m.bs = 32
    print(name, "max_seq_length:", m.max_seq_length, "| normalize:", name == "base" or normalize)
    return m


class Game(shapiq.Game):
    def __init__(self, m, units):
        self.m, self.units = m, units
        self.full = self.enc([" ".join(units)])[0]
        super().__init__(n_players=len(units), normalize=False)

    def enc(self, texts):
        return self.m.encode(texts, batch_size=getattr(self.m, "bs", 32),
                             show_progress_bar=False)

    def value_function(self, coalitions):
        texts = [" ".join(u for u, k in zip(self.units, c) if k) for c in coalitions]
        keep = [i for i, t in enumerate(texts) if t.strip()]
        out = np.zeros(len(texts))
        if keep:
            out[keep] = self.enc([texts[i] for i in keep]) @ self.full
        return out


def exact(m, units):
    n = len(units)
    r = shapiq.ExactComputer(n_players=n, game=Game(m, units))(index="FSII", order=1)
    return np.array([r[(i,)] for i in range(n)])


def run(m, units, budget=None, seed=0):
    n = len(units)
    if budget is None and n <= 12:
        return exact(m, units)
    b = budget or max(60, 4 * n)
    r = shapiq.RegressionFSII(n=n, max_order=1, random_state=seed).approximate(budget=b, game=Game(m, units))
    return np.array([r[(i,)] for i in range(n)])


def visible(tok, units, L=384):
    n = [len(i) for i in tok(units, add_special_tokens=False)["input_ids"]]
    return (np.cumsum(n) + 2) <= L


def rho(x):
    return pearsonr(np.arange(len(x)), x)[0] if len(x) >= 4 else np.nan


def rho_s(x):
    return spearmanr(np.arange(len(x)), x)[0] if len(x) >= 4 else np.nan


def fidelity(phi, ref, k=3):
    top = lambda a: set(np.argsort(-a)[:k])
    return dict(
        pearson=pearsonr(phi, ref)[0],
        spearman=spearmanr(phi, ref)[0],
        topk=len(top(phi) & top(ref)) / k,
        relerr=np.linalg.norm(phi - ref) / np.linalg.norm(ref),
        effgap=abs(phi.sum() - ref.sum()),
    )