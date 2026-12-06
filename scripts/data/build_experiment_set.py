# 90 documents (news: CNN/DailyMail test, scientific: arXiv test), 15 per genre x length bucket
# built in two rounds, exactly as in the thesis: 5 per bucket (seed 42), then 10 more per bucket (seed 43)
import random
import pandas as pd
from datasets import load_dataset
from _common import out

SCI = "hf://datasets/armanc/scientific_papers@refs%2Fconvert%2Fparquet/arxiv/partial-test/0000.parquet"


def bucket(n_words):
    return "short" if n_words < 500 else "medium" if n_words < 1000 else "long"


def build(ds, text_field, query_field, genre, source, n, exclude=(), is_pandas=False):
    # walk the dataset in order, keep 3n candidates per bucket, then sample n of them
    buckets = {"short": [], "medium": [], "long": []}
    for i in range(len(ds)):
        if i in exclude:
            continue
        row = ds.iloc[i] if is_pandas else ds[i]
        b = bucket(len(row[text_field].strip().split()))
        if len(buckets[b]) < n * 3:
            buckets[b].append(i)
        if all(len(v) >= n * 3 for v in buckets.values()):
            break
    rows = []
    for b, idx in buckets.items():
        for i in random.sample(idx, min(n, len(idx))):
            row = ds.iloc[i] if is_pandas else ds[i]
            text = row[text_field].strip()
            rows.append(dict(doc_id=f"{genre}_{b}_{i}", genre=genre, length_bucket=b, query_text=row[query_field],
                             full_text=text, n_words=len(text.split()), source_dataset=source))
    return pd.DataFrame(rows)


p = out("experiment_set.parquet")
if p:
    try:
        news = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test")
    except Exception:
        news = load_dataset("cnn_dailymail", "3.0.0", split="test")
    sci = pd.read_parquet(SCI)

    random.seed(42)
    first = pd.concat([build(news, "article", "highlights", "news", "cnn_dailymail/3.0.0/test", 5),
                       build(sci, "article", "abstract", "scientific", "armanc/scientific_papers/arxiv/partial-test", 5, is_pandas=True)])

    used = lambda g: {int(d.rsplit("_", 1)[1]) for d in first[first.genre == g].doc_id}
    random.seed(43)
    more = pd.concat([build(news, "article", "highlights", "news", "cnn_dailymail", 10, used("news")),
                      build(sci, "article", "abstract", "scientific", "armanc/scientific_papers", 10, used("scientific"), is_pandas=True)])

    df = pd.concat([first, more], ignore_index=True)
    df.to_parquet(p)
    print(df.groupby(["genre", "length_bucket"]).size())
    print("duplicate doc_id:", df.doc_id.duplicated().sum(), "| duplicate text:", df.full_text.duplicated().sum(),
          "| bucket mismatch:", (df.n_words.map(bucket) != df.length_bucket).sum())
