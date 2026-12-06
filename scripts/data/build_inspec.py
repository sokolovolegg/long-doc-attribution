# Inspec test set: title + abstract split into words, label = word is part of a present author keyphrase
# keyphrases are matched on Porter stems; kept: 60-200 words and 5..len/2 labelled words, 150 abstracts
import json, re
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from nltk.stem import PorterStemmer
from _common import out

ps = PorterStemmer()
norm = lambda w: ps.stem(re.sub(r"\W", "", w.lower()))

p = out("inspec_docs.parquet")
if p:
    f = hf_hub_download("taln-ls2n/inspec", "test.jsonl", repo_type="dataset")
    rows = []
    for ex in map(json.loads, open(f, encoding="utf-8")):
        w = (ex["title"].rstrip(".") + ". " + ex["abstract"]).split()
        nt = [norm(x) for x in w]
        pos = [i for i, x in enumerate(nt) if x]
        ne = [nt[i] for i in pos]
        y = np.zeros(len(w), int)
        for kp, kind in zip(ex["keyphrases"], ex["prmu"]):
            if kind != "P":          # only keyphrases present in the text
                continue
            kt = [norm(x) for x in kp.split() if norm(x)]
            for j in range(len(ne) - len(kt) + 1):
                if kt and ne[j:j + len(kt)] == kt:
                    for q in range(j, j + len(kt)):
                        y[pos[q]] = 1
        if 60 <= len(w) <= 200 and 5 <= y.sum() <= len(w) / 2:
            rows.append(dict(doc_id="insp_" + ex["id"], words=json.dumps(w), labels=json.dumps(y.tolist())))
    docs = pd.DataFrame(rows).sample(min(150, len(rows)), random_state=0).reset_index(drop=True)
    docs.to_parquet(p)
    print(len(rows), "eligible,", len(docs), "saved")
