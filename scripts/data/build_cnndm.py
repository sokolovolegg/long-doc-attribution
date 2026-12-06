# CNN/DailyMail validation articles with their highlights, split into sentences
# first batch: 100 articles from the first 3000; confirmation batch: 200 new articles from the first 8000
# kept: 15-60 sentences, at least 2 highlights, no Daily Mail "PUBLISHED/UPDATED" header
import itertools, json, re
import pandas as pd
from datasets import load_dataset
from longdoc.paths import DATA
from _common import out


def split_units(t):
    res = []
    for p in (x.strip() for x in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9\"“'(])", t)):
        if not p:
            continue
        if res and len(p.split()) < 5:   # glue very short pieces to the previous sentence
            res[-1] += " " + p
        else:
            res.append(p)
    return res


def articles(n_scan, skip=()):
    try:
        ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="validation", streaming=True)
    except Exception:
        ds = load_dataset("cnn_dailymail", "3.0.0", split="validation", streaming=True)
    rows = []
    for i, ex in enumerate(itertools.islice(ds, n_scan)):
        if f"cnn_{i}" in skip or re.search(r"PUBLISHED:|UPDATED:|Last updated", ex["article"]):
            continue
        u = split_units(ex["article"])
        a = [x.strip() for x in ex["highlights"].split("\n") if x.strip()]
        if 15 <= len(u) <= 60 and len(a) >= 2:
            rows.append(dict(doc_id=f"cnn_{i}", units=json.dumps(u), abstract=" ".join(a), n_abs=len(a)))
    return pd.DataFrame(rows)


p = out("cnndm_docs.parquet")
if p:
    d = articles(3000)
    d = d.sample(min(100, len(d)), random_state=0).reset_index(drop=True)
    d.to_parquet(p)
    print(len(d), "articles")

p = out("cnndm_confirm_docs.parquet")
if p:
    first = set(pd.read_parquet(DATA / "cnndm_docs.parquet").doc_id)
    d = articles(8000, skip=first)
    d = d.sample(min(200, len(d)), random_state=1).reset_index(drop=True)
    d.to_parquet(p)
    print(len(d), "new articles")
