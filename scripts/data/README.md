# Data scripts

Each script downloads one source and writes the processed file to `data/processed/`.
Run them from the repository root, e.g. `python scripts/data/build_inspec.py`.
A script skips files that already exist; add `--force` to rebuild.

| script | source | output (`data/processed/`) | used in |
|---|---|---|---|
| `build_experiment_set.py` | CNN/DailyMail 3.0.0 test, arXiv (`armanc/scientific_papers`) | `experiment_set.parquet` (90 docs) | 01, 02, 03 |
| `build_segmentation.py` | `experiment_set.parquet`, chonkie | `segmentation_results.parquet` (token / sentence / semantic units) | 01, 02, 03 |
| `build_legal.py` | CUAD v1 (HF `theatticusproject/cuad`), ContractNLI (Stanford zip) | `legal_units.parquet`, `legal_selected.csv`, `cnli_hypotheses.json` | 04, 05 |
| `build_inspec.py` | Inspec test (HF `taln-ls2n/inspec`) | `inspec_docs.parquet` (150 abstracts) | 04, 05 |
| `build_cnndm.py` | CNN/DailyMail 3.0.0 validation | `cnndm_docs.parquet` (100), `cnndm_confirm_docs.parquet` (200) | 03, 04 |
| `build_summ.py` | TransformerSum extractive sets (HF `HHousen/TransformerSum`) | `summ_units.parquet` (WikiHow 300, CNN/DM 200, arXiv-PubMed 80) | 05 |
| `build_bias_docs.py` | CC-News (HF `vblagoje/cc_news`) + manual review | `bias/candidates.parquet`, `bias/review.csv`, `bias/bias_units.parquet`, `bias/bias_meta.csv` | bias test |
| `translate_bias_docs.py` | `bias_units.parquet`, Opus-MT | `bias/multiling_units.pkl` (en, de, ru, zh) | multilingual check |

Not built by a script:
- STS-B pairs for the needle test (notebook 00) are loaded on the fly by `longdoc.pairs.load_pairs()`.
- `cultural_texts.json` and `gender_texts.json` (notebook 03) are hand-written texts.
- `build_bias_docs.py` has one manual step: mark `keep` = y / n in `bias/review.csv` and save it as `bias/review_done.csv`.

Notes:
- `build_segmentation.py` reproduces the units, not the old Shapley scores of the first pilot (those are no longer used).
  The semantic chunker depends on the chonkie version, so the original file should be kept.
- The model runs (Shapley shares) are not here; they live in the notebooks with `RUN = True`.
- Extra packages: `datasets`, `nltk` (Inspec), `chonkie[semantic]` (segmentation), `transformers` (translation).
