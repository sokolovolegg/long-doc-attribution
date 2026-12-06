# split the 90 documents into units at three levels: token (15 words), sentence, semantic
# needs: pip install "chonkie[semantic]"  (the thesis used the chonkie version from September 2026)
# output keeps the columns core.load_data needs; the old Shapley scores of the first pilot are not rebuilt
import pandas as pd
from chonkie import TokenChunker, SentenceChunker, SemanticChunker
from longdoc.paths import DATA
from _common import out

p = out("segmentation_results.parquet")
if p:
    chunkers = {
        "token": TokenChunker(tokenizer="word", chunk_size=15),
        "sentence": SentenceChunker(chunk_size=1),
        "semantic": SemanticChunker(embedding_model="sentence-transformers/all-mpnet-base-v2",
                                    threshold=0.9, chunk_size=64, similarity_window=1),
    }
    docs = pd.read_parquet(DATA / "experiment_set.parquet")
    rows = []
    for r in docs.itertuples():
        for level, ch in chunkers.items():
            units = [c.text.strip() for c in ch(r.full_text)]
            rows += [dict(doc_id=r.doc_id, genre=r.genre, level=level, n_units=len(units), unit_index=i, unit_text=u)
                     for i, u in enumerate(units)]
        print(r.doc_id, "done")
    S = pd.DataFrame(rows)
    S.to_parquet(p)
    print(S.drop_duplicates(["doc_id", "level"]).groupby("level").n_units.describe().round(1))
