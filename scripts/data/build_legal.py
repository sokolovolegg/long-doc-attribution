# ContractNLI + CUAD -> one table of sentences with human labels
# label = 1 if at least half of the sentence's characters are inside an annotated span
# also writes the 60+60 contracts used for the mGTE run and the ContractNLI hypothesis texts
import glob, json, os, re, io, zipfile, urllib.request
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from longdoc.paths import DATA
from _common import out

CNLI_URL = "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
CNLI_DIR = DATA / "raw" / "contract-nli"


def sent_spans(t):
    out_, pos = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])|\n+", t):
        out_.append((pos, m.start())); pos = m.end()
    out_.append((pos, len(t)))
    return [(s, e) for s, e in out_ if t[s:e].strip()]


def frac(mask, S, E):
    cs = np.concatenate([[0], np.cumsum(mask)])
    return (cs[E] - cs[S]) / np.maximum(E - S, 1)


def build(dataset, doc_id, doc_type, text, gold):   # gold: {category: [(start, end), ...]}
    sp = sent_spans(text)
    S, E = np.array([s for s, _ in sp]), np.array([e for _, e in sp])
    hit = []
    for c, spans in gold.items():
        mk = np.zeros(len(text), bool)
        for s, e in spans:
            mk[s:e] = True
        hit.append((c, frac(mk, S, E) >= 0.5))
    rows = []
    for i, (s, e) in enumerate(sp):
        cats = [c for c, h in hit if h[i]]
        rows.append(dict(dataset=dataset, doc_id=doc_id, doc_type=doc_type, unit_idx=i, start=s, end=e,
                         text=text[s:e].strip(), label=int(bool(cats)), categories="|".join(cats)))
    return rows


def get_cnli():
    if not CNLI_DIR.exists():
        z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(CNLI_URL).read()))
        z.extractall(CNLI_DIR.parent)
    return sorted(glob.glob(str(CNLI_DIR / "**" / "*.json"), recursive=True))


p = out("legal_units.parquet")
if p:
    rows = []
    jp = hf_hub_download("theatticusproject/cuad", "CUAD_v1/CUAD_v1.json", repo_type="dataset")
    for d in json.load(open(jp, encoding="utf-8"))["data"]:
        par = d["paragraphs"][0]
        gold = {}
        for qa in par["qas"]:
            cat = qa["id"].split("__")[-1]
            for a in qa["answers"]:
                gold.setdefault(cat, []).append((a["answer_start"], a["answer_start"] + len(a["text"])))
        rows += build("cuad", d["title"], "edgar_contract", par["context"], gold)

    for f in get_cnli():
        split = os.path.basename(f)[:-5]
        for d in json.load(open(f, encoding="utf-8")).get("documents", []):
            gold = {}
            for aset in d["annotation_sets"]:
                for h, a in aset["annotations"].items():
                    if a["choice"] in ("Entailment", "Contradiction"):
                        gold.setdefault(h, []).extend(tuple(d["spans"][i]) for i in a["spans"])
            rows += build("contractnli", d["file_name"], d.get("document_type", split), d["text"], gold)

    U = pd.DataFrame(rows)
    U["n_words"] = U.text.str.split().str.len()
    U.to_parquet(p)
    print(U.groupby("dataset").agg(docs=("doc_id", "nunique"), units=("text", "size"), label_rate=("label", "mean"),
                                   median_words=("n_words", "median")).round(3))

p = out("legal_selected.csv")
if p:
    # contracts for the mGTE run: at least one label, 20-100 sentences, 60 per dataset
    U = pd.read_parquet(DATA / "legal_units.parquet")
    d = U.groupby(["dataset", "doc_id"]).agg(n=("label", "size"), pos=("label", "sum"), words=("n_words", "sum")).reset_index()
    ok = d[(d.pos >= 1) & d.n.between(20, 150)]
    ok = ok[ok.n <= 100]
    sel = pd.concat([g.sample(min(60, len(g)), random_state=0) for _, g in ok.groupby("dataset")]).sample(frac=1, random_state=0)
    sel.to_csv(p, index=False)
    print(sel.dataset.value_counts().to_dict())

p = out("cnli_hypotheses.json")
if p:
    hyp = {k: v["hypothesis"] for k, v in json.load(open(CNLI_DIR / "train.json", encoding="utf-8"))["labels"].items()}
    json.dump(hyp, open(p, "w", encoding="utf-8"), indent=1)
    print(len(hyp), "hypotheses")
