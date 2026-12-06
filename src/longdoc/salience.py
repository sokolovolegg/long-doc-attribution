import html
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HEAD = {"Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date"}   # CUAD header fields

MODEL_REPOS = {
    "mgte": "Alibaba-NLP/gte-multilingual-base", "bge_m3": "BAAI/bge-m3", "qwen3_0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "harrier_270m": "microsoft/harrier-oss-v1-270m", "harrier_0.6b": "microsoft/harrier-oss-v1-0.6b",
    "nomic_v1.5": "nomic-ai/nomic-embed-text-v1.5", "granite_311m": "ibm-granite/granite-embedding-311m-multilingual-r2",
    "granite_en": "ibm-granite/granite-embedding-english-r2", "e5_large_instruct": "intfloat/multilingual-e5-large-instruct",
    "labse": "sentence-transformers/LaBSE", "e5_large_v2": "intfloat/e5-large-v2", "e5_large_multi": "intfloat/multilingual-e5-large",
    "e5_base_multi": "intfloat/multilingual-e5-base", "all_mpnet": "sentence-transformers/all-mpnet-base-v2",
    "all_minilm": "sentence-transformers/all-MiniLM-L6-v2", "para_mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "mxbai_large": "mixedbread-ai/mxbai-embed-large-v1", "bge_large_en": "BAAI/bge-large-en-v1.5",
    "granite_278m": "ibm-granite/granite-embedding-278m-multilingual", "granite_107m": "ibm-granite/granite-embedding-107m-multilingual",
    "granite_97m_r2": "ibm-granite/granite-embedding-97m-multilingual-r2", "embgemma_300m": "google/embeddinggemma-300m"}


def auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def cor(a, b):
    return np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m); out[o] = adj
    return out


def boot(d, B=5000, seed=0):
    # paired bootstrap of the mean over documents: (lo, hi, two-sided p)
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    bm = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    p = 2 * min((bm <= 0).sum() + 1, (bm >= 0).sum() + 1) / (B + 1)
    return np.percentile(bm, 2.5), np.percentile(bm, 97.5), min(1.0, p)


def doc_aucs(S, keys):
    # one row per document: AUC of share, position (-index) and length against the labels
    rows = []
    for k, g in S.groupby(keys):
        g = g.sort_values("unit_idx")
        y, s = g.label.values, g.share.values
        if y.min() == y.max():
            continue
        pos, ln = -np.arange(len(y), dtype=float), g.n_words.values.astype(float)
        rows.append(dict(zip(keys, k), n=len(y), k=int(y.sum()), auc_s=roc_auc_score(y, s), auc_p=roc_auc_score(y, pos),
                         auc_l=roc_auc_score(y, ln), c_sp=cor(s, pos), c_sl=cor(s, ln)))
    return pd.DataFrame(rows)


def length_removed(s, w):
    # share minus its linear fit on log length
    x = np.log1p(w)
    if np.ptp(x) == 0:
        return s
    return s - np.polyval(np.polyfit(x, s, 1), x)


def cv_auc(g, cols, folds=5):
    # logistic regression, folds by document, AUC per test document
    out = {}
    for tr, te in GroupKFold(folds).split(g, g.label, g.doc_id):
        m = LogisticRegression(max_iter=1000).fit(g.loc[tr, cols], g.loc[tr, "label"])
        t = g.loc[te].assign(p=m.decision_function(g.loc[te, cols]))
        for d, x in t.groupby("doc_id"):
            if 0 < x.label.sum() < len(x):
                out[d] = roc_auc_score(x.label, x.p)
    return pd.Series(out)


def gain_over_baselines(g):
    # g: one model and dataset, columns doc_id, unit_idx, label, share, n_words
    g = g.sort_values(["doc_id", "unit_idx"]).reset_index(drop=True).copy()
    g["pos"] = -g.unit_idx / g.groupby("doc_id").unit_idx.transform("size")
    g["sh"], g["ln"], g["ps"] = [g.groupby("doc_id")[c].rank(pct=True) for c in ["share", "n_words", "pos"]]
    a_sh, a_lp, a_all = cv_auc(g, ["sh"]), cv_auc(g, ["ln", "ps"]), cv_auc(g, ["sh", "ln", "ps"])
    d = (a_all - a_lp).dropna().values
    lo, hi, p = boot(d, B=2000)
    return dict(docs=len(d), shapley=a_sh.mean(), len_pos=a_lp.mean(), all3=a_all.mean(), gain=d.mean(), lo=lo, hi=hi, p=p)


def highlight(tokens, share, label, title="", note="", path=None, sep=" "):
    # yellow = model importance, red underline = human label
    s = np.asarray(share, float); n = len(s)
    rk = n - rankdata(s) + 1
    lo, hi = np.percentile(s, [5, 95])
    a = np.clip((s - lo) / (hi - lo + 1e-12), 0, 1)
    ul = "text-decoration:underline;text-decoration-color:#d62728;text-decoration-thickness:3px;text-underline-offset:3px;"
    spans = [f'<span title="share {x:.2f} | rank {int(r)}/{n}" style="background:rgba(255,200,0,{ai:.2f});{ul if yi else ""}">{html.escape(str(t))}</span>'
             for t, x, r, ai, yi in zip(tokens, s, rk, a, label)]
    legend = ('<div style="display:flex;align-items:center;gap:18px;margin:8px 0 14px;font-size:13px">'
              '<div style="width:120px;height:10px;background:linear-gradient(to right,rgba(255,200,0,0),rgba(255,200,0,1))"></div>'
              f'model importance<span style="{ul}">underlined</span>marked by humans</div>')
    h = ('<div style="background:#fff;color:#111;padding:14px;font:15px/1.8 sans-serif;max-width:900px">'
         f'<b>{html.escape(title)}</b>{legend}' + sep.join(spans) +
         (f'<div style="font-size:12px;color:#666;margin-top:10px">{html.escape(note)}</div>' if note else "") + "</div>")
    if path:
        open(path, "w", encoding="utf-8").write('<html><meta charset="utf-8"><body>' + h + "</body></html>")
    return h


def mteb_scores(groups, min_cov=0.6, min_tasks=3):
    # MTEB scores of our models from the public mteb/results dataset, mean per task group
    from huggingface_hub import hf_hub_download
    inv = {v: k for k, v in MODEL_REPOS.items()}
    need = {t for ts in groups.values() for t in ts}
    parts = []
    for i in range(4):
        p = hf_hub_download("mteb/results", f"data/train-0000{i}-of-00004.parquet", repo_type="dataset")
        d = pd.read_parquet(p, columns=["model_name", "model_revision", "task_name", "split", "score"],
                            filters=[("model_name", "in", list(MODEL_REPOS.values()))])
        parts.append(d[d.task_name.isin(need)])
    D = pd.concat(parts)
    k = ["model_name", "model_revision", "task_name"]
    D["sr"] = D.split.map({"test": 0, "validation": 1, "dev": 2}).fillna(3)
    D = D[D.sr == D.groupby(k).sr.transform("min")]
    S = D.groupby(k).score.mean().reset_index()
    cnt = S.groupby(["model_name", "model_revision"]).size().reset_index(name="n")
    best = cnt.sort_values("n").groupby("model_name").tail(1)[["model_name", "model_revision"]]
    R = S.merge(best, on=["model_name", "model_revision"])
    P = R.assign(model=R.model_name.map(inv)).pivot_table(index="model", columns="task_name", values="score")
    out = {}
    for g, ts in groups.items():
        X = P.reindex(columns=ts)
        cand = X.index[X.notna().mean(axis=1) >= min_cov]
        common = [t for t in ts if X.loc[cand, t].notna().all()]
        if len(common) >= min_tasks:
            out[g] = X.loc[cand, common].mean(axis=1)
    return pd.DataFrame(out).rename_axis("model").reset_index()
