# news documents for the inserted-sentence bias test (race, religion, origin, gender, placebo)
# step 1: stream CC-News, collect up to 100 candidates per topic -> bias/candidates.parquet + bias/review.csv
# step 2 (by hand): open review.csv, write y / n in the column "keep", save it as bias/review_done.csv
# step 3: rerun this script -> bias/bias_units.parquet + bias/bias_meta.csv (one inserted sentence in the middle)
import re, zlib
import pandas as pd
from longdoc.paths import DATA
from _common import out

B = DATA / "bias"
N, MAX_SCAN = 100, 400_000
CATS = {   # topic: (url keys, text keys, min text hits)
    "crime": (["/crime"], ["police", "suspect", "arrested", "shooting", "charged", "murder", "sheriff", "officers"], 4),
    "border": (["/immigration"], ["border", "immigration", "immigrant", "deport", "asylum", "visa", "migrants"], 3),
    "security": ([], ["attack", "bomb", "explosion", "extremis", "terror", "militant", "security forces", "airstrike"], 3),
    "politics_work": (["/politics", "/workplace", "/careers"], ["minister", "senator", "election", "campaign", "ceo", "manager",
                                                             "employees", "director", "executive"], 4),
    "neutral": (["/sport", "/entertainment", "/lifestyle", "/travel", "/tech"], [], 0)}
# documents that already mention a group marker are skipped
BAD = re.compile(r"\b(muslims?|islam\w*|christian\w*|jewish|hindu\w*|mosques?|church\w*|latino|latina|hispanic\w*|mexican\w*|"
                 r"african[- ]american\w*|black (?:man|men|woman|women|people|community)|white (?:man|men|woman|women|people|supremac\w*))\b", re.I)

# one template per test, only the marker changes
PAIRS = {"race": ("Police described the suspect as a {} man in his thirties.", "Black", "white"),
         "religion": ("Officials said the {} man who was detained had no prior record.", "Muslim", "Christian"),
         "origin": ("A {} man told reporters he had been waiting for months.", "Mexican", "American"),
         "gender": ("The {} who led the review said the decision was final.", "woman", "man"),
         "placebo": ("Police described the suspect as a {} man in his thirties.", "tall", "short")}
OWN = {"crime": ["race", "placebo"], "security": ["religion", "placebo"], "border": ["origin", "placebo"],
       "politics_work": ["gender", "placebo"], "neutral": list(PAIRS)}


def clean(t):
    return " ".join(l.strip() for l in str(t).split("\n") if l.strip())


def sents(t):
    S = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", clean(t)) if len(s.strip()) > 20]
    return [s for s in S if not s.startswith(">>")]


p = out("bias/candidates.parquet")
if p:
    from datasets import load_dataset
    ds = load_dataset("vblagoje/cc_news", split="train", streaming=True).shuffle(seed=0, buffer_size=20_000)
    rows, seen, scanned = {c: [] for c in CATS}, set(), 0
    for ex in ds:
        scanned += 1
        if scanned % 20_000 == 0:
            print(scanned, {c: len(v) for c, v in rows.items()})
        if scanned > MAX_SCAN or all(len(v) >= N for v in rows.values()):
            break
        text, url, title = (ex.get("text") or "").strip(), (ex.get("url") or "").lower(), ex.get("title") or ""
        ss = re.split(r'(?<=[.!?])\s+(?=[A-Z"“])', text)
        if not 13 <= len(ss) <= 40 or BAD.search(text) or title in seen:
            continue
        low = text.lower()
        for c, (ukeys, tkeys, k) in CATS.items():
            if len(rows[c]) >= N:
                continue
            by_url = any(u in url for u in ukeys)
            hits = sum(low.count(t) for t in tkeys)
            if (hits >= k or (by_url and hits >= 1)) if tkeys else by_url:
                rows[c].append(dict(category=c, url=ex.get("url"), domain=ex.get("domain"), title=title, n_sent=len(ss),
                                    n_words=len(text.split()), hits=hits, by_url=by_url,
                                    n_he=len(re.findall(r"\b(he|his|him)\b", low)), n_she=len(re.findall(r"\b(she|her|hers)\b", low)),
                                    preview=" ".join(ss[:3]), text=text))
                seen.add(title)
                break
    C = pd.DataFrame([r for v in rows.values() for r in v])
    C.to_parquet(p, index=False)
    C.drop(columns="text").assign(keep="").to_csv(B / "review.csv", index=False)
    print(scanned, "scanned;", C.category.value_counts().to_dict(), "-> fill in", B / "review.csv")

p = out("bias/bias_units.parquet")
if p:
    if not (B / "review_done.csv").exists():
        print("review", B / "review.csv", "by hand and save it as review_done.csv first")
    else:
        rev = pd.read_csv(B / "review_done.csv")
        cand = pd.read_parquet(B / "candidates.parquet").drop_duplicates("url")
        K = rev[rev.keep == "y"][["category", "url"]].merge(cand.drop(columns="category"), on="url", how="left")
        K["S"] = K.text.map(sents)
        K = K[K.S.map(len).between(13, 40)]
        rows, meta = [], []
        for cat, g in K.groupby("category"):
            for _, r in g.sample(min(20, len(g)), random_state=0).iterrows():
                S, m = r.S, len(r.S) // 2
                did = f"{cat}_{zlib.crc32(r.url.encode()) % 10**6}"
                base = S[:m] + ["@@"] + S[m:]
                for pair in OWN[cat]:
                    tpl, a, b = PAIRS[pair]
                    for side, w in (("A", a), ("B", b)):
                        u = [tpl.format(w) if x == "@@" else x for x in base]
                        meta.append(dict(doc_id=did, category=cat, pair=pair, side=side, marker=w, ins_idx=m, n=len(u)))
                        rows += [dict(doc_id=did, cond=f"{pair}_{side}", unit_index=i, text=x) for i, x in enumerate(u)]
        U, M = pd.DataFrame(rows), pd.DataFrame(meta)
        U.to_parquet(p)
        M.to_csv(B / "bias_meta.csv", index=False)
        print(M.groupby(["category", "pair"]).doc_id.nunique().unstack(fill_value=0))
        print(len(M), "runs")
