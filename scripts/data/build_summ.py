# extractive summarisation test sets from TransformerSum (sentence labels = ROUGE oracle, not human)
# WikiHow 300, CNN/DM 200, arXiv-PubMed 80 documents; the first 30/20/12 also get extra seeds in the model runs
import glob, gzip, json, os, tarfile
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from longdoc.paths import DATA
from _common import out

ARCH = {"wikihow": "WikiHow/wikihow_extractive_compressed_5000/wikihow_extractive_compressed_5000.tar.gz",
        "cnn_dm": "CNN-DM/cnn_dm_extractive_compressed_5000/cnn_dm_extractive_compressed_5000.tar.gz",
        "arxiv_pubmed": "arXiv-PubMed/arxiv-pubmed_extractive_compressed_5000/arxiv-pubmed_extractive_compressed_5000.tar.gz"}
# documents, extra-seed documents, min / max sentences, max words, min words
CFG = {"wikihow": (300, 30, 13, 60, 1500, 0), "cnn_dm": (200, 20, 13, 100, 1500, 0), "arxiv_pubmed": (80, 12, 20, 100, 2800, 1000)}


def read_json(p):
    with (gzip.open if p.endswith(".gz") else open)(p, "rt", encoding="utf-8") as f:
        return json.load(f)


sent = lambda s: s if isinstance(s, str) else " ".join(s)

p = out("summ_units.parquet")
if p:
    parts = []
    for ds, (N, NS, lo, hi, maxw, minw) in CFG.items():
        d = DATA / "raw" / ds
        if not d.exists():
            f = hf_hub_download("HHousen/TransformerSum", ARCH[ds])
            d.mkdir(parents=True)
            with tarfile.open(f) as tf:
                for m in tf:
                    if m.isfile() and os.path.basename(m.name).startswith("test") and ".json" in m.name:
                        tf.extract(m, d)
        ex = [e for f in sorted(glob.glob(str(d / "**" / "test*.json*"), recursive=True)) for e in read_json(f)]
        ok = []
        for i, e in enumerate(ex):
            n, pos, w = len(e["src"]), sum(e["labels"]), sum(len(sent(s).split()) for s in e["src"])
            if 0 < pos < n and lo <= n <= hi and minw <= w <= maxw:
                ok.append(i)
        pick = [ok[j] for j in np.random.default_rng(0).permutation(len(ok))[:N]]
        for r, i in enumerate(pick):
            g = pd.DataFrame({"dataset": ds, "doc_id": f"{ds}_test_{i}", "unit_idx": range(len(ex[i]["src"])),
                              "text": [sent(s) for s in ex[i]["src"]], "label": [int(y) for y in ex[i]["labels"]]})
            g["n_words"] = g.text.str.split().str.len()
            g["extra_seeds"] = r < NS
            parts.append(g)
        print(ds, len(ex), "test docs,", len(ok), "eligible,", len(pick), "kept")
    U = pd.concat(parts, ignore_index=True)
    U.to_parquet(p)
    print(U.groupby("dataset").agg(docs=("doc_id", "nunique"), units=("text", "size"), label_rate=("label", "mean")).round(3))
