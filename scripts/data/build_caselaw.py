# Swiss Federal Supreme Court leading decisions (BGE) from OpenCaseLaw (CC0), German, with a regeste
# units = numbered Erwaegungen (considerations) in document order; the regeste is kept separately, not as a unit
# kept: 8-60 Erwaegungen, each >= 20 characters, at most 25,000 characters in total (fits mGTE's 8192 tokens)
import os
import pandas as pd
from _common import out

SRC = os.environ.get("CASELAW_SRC", "hf://datasets/voilaj/swiss-caselaw")
N_DOCS = 30
META = ["decision_id", "docket_number", "decision_date", "legal_area", "title", "regeste", "bge_reference", "language"]

p = out("caselaw_units.parquet")
if p:
    D = pd.read_parquet(f"{SRC}/data/bge.parquet", columns=META, filters=[("language", "==", "de")])
    D = D[D.regeste.fillna("").str.strip().str.len() > 0]
    print(len(D), "German BGE decisions with a regeste")

    E = pd.read_parquet(f"{SRC}/structure/erwaegungen_paragraphs.parquet",
                        columns=["decision_id", "e_number", "depth", "text"],
                        filters=[("decision_id", "in", D.decision_id.tolist())])
    E = E[(E.depth >= 1) & (E.text.fillna("").str.strip().str.len() >= 20)].copy()
    E["text"] = E.text.str.split().str.join(" ")          # one line per paragraph
    E["unit_idx"] = E.groupby("decision_id").cumcount()   # file order = document order
    g = E.groupby("decision_id").agg(n=("unit_idx", "size"), chars=("text", lambda x: x.str.len().sum()))
    ok = g[g.n.between(8, 60) & (g.chars <= 25_000)].index
    print(len(ok), "decisions fit (8-60 Erwaegungen, <= 25k characters)")

    pick = pd.Series(sorted(ok)).sample(min(N_DOCS, len(ok)), random_state=0)
    U = E[E.decision_id.isin(pick)].reset_index(drop=True)
    U["n_words"] = U.text.str.split().str.len()
    U[["decision_id", "unit_idx", "e_number", "depth", "text", "n_words"]].to_parquet(p)

    M = D[D.decision_id.isin(pick)].merge(g, left_on="decision_id", right_index=True)
    M.to_parquet(p.with_name("caselaw_docs.parquet"))
    print(M.legal_area.value_counts().head(10).to_dict())
    print(M[["n", "chars"]].describe().round(0))
