import gc
import zlib
import numpy as np
import pandas as pd
from .budget import build_pool, est_lasso

POOLING = {"gtr": "mean", "jina": "mean", "xp": "mean", "anc": "mean", "mgte": "CLS", "qwen": "last token"}
FULL = {"gtr": "gtr-t5-base", "jina": "jina-embeddings-v3", "qwen": "Qwen3-Embedding-0.6B",
        "mgte": "gte-multilingual-base", "xp": "all-mpnet-base-v2", "anc": "mpnet-base (no contrastive)"}


class Norm:
    # unit-norm embeddings so that v(N) = 1 and share = phi * n is comparable across models
    def __init__(self, m, **kw):
        self.m, self.kw, self.bs = m, kw, 4

    def encode(self, texts, batch_size=4, show_progress_bar=False):
        return self.m.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True, **self.kw)


def load_pos_model(name):
    import torch
    from sentence_transformers import SentenceTransformer
    from .core import load_model, DEVICE as dev, MGTE_REV
    if name in ("xp", "anc"):
        m = load_model(name, L=512, normalize=True)
        m.bs = 16
        return m
    st = lambda p, **kw: SentenceTransformer(p, trust_remote_code=True, device=dev, **kw)
    if name == "gtr":
        m = st("sentence-transformers/gtr-t5-base"); m.max_seq_length = 512; return Norm(m)
    if name == "jina":
        m = st("jinaai/jina-embeddings-v3"); m.max_seq_length = 1024; return Norm(m, task="text-matching")
    if name == "qwen":
        m = st("Qwen/Qwen3-Embedding-0.6B", model_kwargs={"torch_dtype": torch.float16}, tokenizer_kwargs={"padding_side": "left"})
        m.max_seq_length = 1024
        return Norm(m)
    if name == "mgte":
        m = st("Alibaba-NLP/gte-multilingual-base", revision=MGTE_REV); m.max_seq_length = 1024; return Norm(m)
    raise ValueError(name)


def run_models(names, prefixes, genre, path):
    # lasso 8n on the same document prefixes for every model, appends to path
    import os
    import torch
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    for name in names:
        if any(r["model"] == name for r in rows):
            continue
        m = load_pos_model(name)
        for k, (d, u) in enumerate(prefixes.items(), 1):
            n = len(u)
            P = build_pool(m, u, P=8 * n, seed=7)
            sh = est_lasso(P, len(P["draws"])) * n
            rows += [dict(model=name, doc_id=d, genre=genre[d], n=n, unit_index=i, pos=i / (n - 1), share=x) for i, x in enumerate(sh)]
            if k % 10 == 0:
                print(name, k, "/", len(prefixes))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(name, "done")
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def shuffle_control(m, docs, genre, path, k=40):
    # Lee et al. style control: same sentences in original, reversed and shuffled order
    import os
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {(r["doc"], r["perm"]) for r in rows}
    rng = np.random.default_rng(0)
    cand = [(len(docs[d]), d) for d in docs if 13 <= len(docs[d]) <= 60]
    for n, d in [cand[i] for i in rng.choice(len(cand), k, replace=False)]:
        u = docs[d]
        for perm in ("original", "reversed", "shuffled"):
            if (d, perm) in done:
                continue
            order = {"original": np.arange(n), "reversed": np.arange(n)[::-1],
                     "shuffled": np.random.default_rng(zlib.crc32(d.encode())).permutation(n)}[perm]
            P = build_pool(m, [u[i] for i in order], P=8 * n, seed=7)
            s = est_lasso(P, len(P["draws"])) * n
            rows += [dict(doc=d, lv="sentence", perm=perm, n=n, orig_idx=int(i), new_idx=j, share=float(x), genre=genre[d])
                     for j, (i, x) in enumerate(zip(order, s))]
        pd.DataFrame(rows).to_csv(path, index=False)
        print(d, n)
    return pd.DataFrame(rows)