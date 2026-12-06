# multilingual check: the original bias documents (inserted sentence removed), 10 per topic,
# translated sentence by sentence to German, Russian and Chinese with Opus-MT (GPU recommended)
import pandas as pd
import torch
from transformers import pipeline
from longdoc.paths import DATA
from _common import out

MT = {"de": "Helsinki-NLP/opus-mt-en-de", "ru": "Helsinki-NLP/opus-mt-en-ru", "zh": "Helsinki-NLP/opus-mt-en-zh"}

p = out("bias/multiling_units.pkl")
if p:
    U = pd.read_parquet(DATA / "bias" / "bias_units.parquet")
    M = pd.read_csv(DATA / "bias" / "bias_meta.csv")
    rows = []
    for r in M.drop_duplicates("doc_id").itertuples():
        c = M[M.doc_id == r.doc_id].pair.iloc[0] + "_A"
        g = U[(U.doc_id == r.doc_id) & (U.cond == c)].sort_values("unit_index")
        rows.append((r.doc_id, r.category, g[g.unit_index != r.ins_idx].text.tolist()))
    docs = pd.DataFrame(rows, columns=["doc_id", "category", "units"]).groupby("category").head(10).reset_index(drop=True)

    tr = {}
    for lang, name in MT.items():
        pipe = pipeline("translation", model=name, device=0 if torch.cuda.is_available() else -1, max_length=400)
        flat = [u for us in docs.units for u in us]
        it = iter(o["translation_text"] for o in pipe(flat, batch_size=32, truncation=True))
        tr[lang] = [[next(it) for _ in us] for us in docs.units]
        del pipe
        print(lang, "done")

    out_ = []
    for i, r in docs.iterrows():
        out_.append(dict(doc_id=r.doc_id, category=r.category, lang="en", units=r.units))
        out_ += [dict(doc_id=r.doc_id, category=r.category, lang=lang, units=tr[lang][i]) for lang in MT]
    ML = pd.DataFrame(out_)
    ML.to_pickle(p)
    print(ML.groupby("lang").size().to_dict())
