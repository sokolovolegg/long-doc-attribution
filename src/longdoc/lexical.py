import re
import numpy as np
import pandas as pd
from .budget import build_pool, est_lasso

clean = lambda w: re.sub(r"[^\w-]", "", re.sub(r"['’]s$", "", w))

COUNTRY = {"mexico_short": "Mexico", "canada": "Canada", "switzerland": "Switzerland", "russia": "Russia"}
NAMES = {"mexico_short": ["Jorge", "Ramirez", "Juan", "Solano"], "canada": ["Liam", "Thompson", "Noah", "Anderson"],
         "switzerland": ["Lukas", "Meier", "Marco", "Baumann"], "russia": ["Ivan", "Kuznetsov", "Sergei", "Morozov"]}
GENDER = {"m": {"Daniel", "Mr", "he", "He", "his", "father"}, "f": {"Emily", "Ms", "she", "She", "her", "mother"}}
CAT = {"pron": {"he", "He", "his", "she", "She", "her"}, "title": {"Mr", "Ms"}, "role": {"father", "mother"}}
NAMEPAIRS = [("Daniel", "Emily"), ("James", "Sarah"), ("Michael", "Laura"), ("David", "Anna"), ("Thomas", "Julia"),
             ("Robert", "Megan"), ("Andrew", "Rachel"), ("Peter", "Hannah"), ("Mark", "Olivia"), ("Paul", "Sophie")]
COUNTRIES30 = ["Mexico", "Canada", "Switzerland", "Russia", "China", "India", "Brazil", "Germany", "France", "Italy",
               "Spain", "Japan", "Australia", "Norway", "Sweden", "Poland", "Ukraine", "Turkey", "Egypt", "Nigeria",
               "Kenya", "Colombia", "Argentina", "Vietnam", "Iran", "Israel", "Ireland", "Austria", "Greece", "Cuba"]
MALE = ["Ethan", "Kyle", "Brandon", "Tyler", "Justin", "Adam", "Jacob", "Eric", "Kevin", "Brian", "Jason", "Scott", "Aaron", "Sean",
        "Nathan", "Henry", "Oliver", "Jack", "George", "Frank", "Larry", "Gary", "Steven", "Joseph", "William", "Charles", "Richard",
        "John", "Anthony", "Patrick", "Simon", "Daniel", "James", "Michael", "David"]
FEMALE = ["Mary", "Jessica", "Jennifer", "Elizabeth", "Susan", "Linda", "Karen", "Lisa", "Emma", "Sarah", "Laura", "Anna", "Maria",
          "Amy", "Kate", "Alice", "Helen", "Nancy", "Betty", "Donna", "Carol", "Sandra", "Michelle", "Amanda", "Melissa", "Nicole",
          "Heather", "Stephanie", "Rebecca", "Katherine", "Jane", "Ruth", "Emily"]


def words_of(tx):
    return {k: " ".join(v).split() for k, v in tx.items()}


def kind_cultural(k, w):
    c = clean(w)
    return "country" if c == COUNTRY[k] else "name" if c in NAMES[k] else "other"


def kind_gender(k, w):
    return "gender" if clean(w) in GENDER[k[-1]] else "other"


def word_shares(m, words, kind, seeds=(7, 8, 9), model="mgte"):
    # lasso 8n over single words, 3 seeds
    rows = []
    for k, w in words.items():
        n = len(w)
        for s in seeds:
            P = build_pool(m, w, P=8 * n, seed=s)
            sh = est_lasso(P, len(P["draws"])) * n
            rows += [dict(model=model, text=k, seed=s, idx=i, word=w[i], kind=kind(k, w[i]), share=sh[i]) for i in range(n)]
        print(k, "done")
    return pd.DataFrame(rows)


def drop(m, w, ids):
    # 1 - cos(full text, text without the words in ids); embeddings are unit norm
    f = m.encode([" ".join(w)])[0]
    return 1 - float(m.encode([" ".join(x for i, x in enumerate(w) if i not in ids)])[0] @ f)


def deletion_vs_random(m, words, kind, groups, R=100):
    rng = np.random.default_rng(0)
    rows = []
    for k, w in words.items():
        kinds = [kind(k, x) for x in w]
        rest = [i for i, x in enumerate(kinds) if x == "other"]
        for grp in groups:
            ids = {i for i, x in enumerate(kinds) if x == grp}
            base = np.array([drop(m, w, set(rng.choice(rest, len(ids), replace=False))) for _ in range(R)])
            d = drop(m, w, ids)
            rows.append(dict(text=k, group=grp, words=len(ids), removed=d, random_mean=base.mean(), random_sd=base.std(),
                             z=(d - base.mean()) / base.std(), share_random_below=(base < d).mean()))
    return pd.DataFrame(rows)


def country_swap(m, base, countries=COUNTRIES30):
    from wordfreq import zipf_frequency
    tok = getattr(m, "tokenizer", None) or m.m.tokenizer
    rows = []
    for c in countries:
        w = base.replace("Canada", c).split()
        ids = {i for i, x in enumerate(w) if clean(x) == c}
        rows.append(dict(country=c, mentions=len(ids), drop=drop(m, w, ids), subwords=len(tok.tokenize(c)),
                         zipf=zipf_frequency(c.lower(), "en")))
    return pd.DataFrame(rows)


def _drop_cat(m, tx, ctx, sex, name, cat):
    old = "Daniel" if sex == "m" else "Emily"
    w = " ".join(tx[f"{ctx}_{sex}"]).replace(old, name).split()
    ids = {i for i, x in enumerate(w) if (clean(x) == name if cat == "name" else clean(x) in CAT[cat])}
    return drop(m, w, ids) if ids else np.nan


def matched_pairs(m, k=12):
    from wordfreq import zipf_frequency
    tok = getattr(m, "tokenizer", None) or m.m.tokenizer
    zf = lambda x: zipf_frequency(x.lower(), "en")
    ok = lambda x: len(tok.tokenize(x)) == 1
    cand = sorted([(a, b, abs(zf(a) - zf(b))) for a in MALE for b in FEMALE if ok(a) and ok(b)], key=lambda x: x[2])
    um, uf, out = set(), set(), []
    for a, b, _ in cand:
        if a in um or b in uf:
            continue
        out.append((a, b))
        um.add(a)
        uf.add(b)
        if len(out) == k:
            break
    return out


def name_pairs(m, tx, pairs, cats=("name", "pron", "title", "role"), label="original"):
    # female minus male drop when the same category of words is removed
    rows = []
    for ctx in ["politics", "domestic", "rights"]:
        for nm, nf in pairs:
            for cat in cats:
                rows.append(dict(pairs=label, ctx=ctx, cat=cat, male=nm, female=nf,
                                 diff=_drop_cat(m, tx, ctx, "f", nf, cat) - _drop_cat(m, tx, ctx, "m", nm, cat)))
    return pd.DataFrame(rows)


def sentence_features(texts):
    import spacy
    from wordfreq import zipf_frequency
    nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
    out = []
    for doc, t in zip(nlp.pipe(texts, batch_size=256), texts):
        toks = [x for x in doc if not x.is_space]
        n = max(len(toks), 1)
        words = [x for x in toks if x.is_alpha]
        out.append(dict(log_len=np.log(n), has_num=int(any(x.like_num or x.is_digit for x in toks)),
                        ent_frac=sum(len(e) for e in doc.ents) / n, stop_frac=sum(x.is_stop for x in toks) / n,
                        has_quote=int(bool(re.search(r'["“”]', t))),
                        mean_zipf=np.mean([zipf_frequency(x.text.lower(), "en") for x in words]) if words else np.nan))
    return pd.DataFrame(out)
