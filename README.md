# long-doc-attribution

The thesis explains document embeddings with Shapley values. A document is split into units
(words or sentences), and the self-similarity game v(S) = ⟨f(S), f(N)⟩ asks how much each unit contributes
to the embedding of the whole document. Attributions are estimated with a LASSO regression on 8n sampled
coalitions (exact Shapley values for n ≤ 12). Results are reported as `share` = attribution × n, so 1 means an average unit.

## Notebooks

One notebook per thesis chapter. Each one prints its own results, saves tables as CSV to `results/<topic>/`
and figures as PDF and PNG to `results/figures/`.

| notebook | topic |
|---|---|
| `00_interaction_indices` | Which Shapley interaction index (SII, STII, FSII) fits text similarity: toy game, efficiency, needle-in-a-haystack on STS-B, comparison with integrated Jacobians |
| `01_estimator_config` | Sampling budget and estimator: 4n vs. LASSO 8n, agreement with exact values, seed stability, deletion faithfulness |
| `02_position_bias` | Position bias of mGTE and other models, with shuffle and reversed-order controls |
| `03_cultural_lexical` | Country and name words, gender words, lexical and sentence features of important units |
| `04_human_salience` | RQ3: do attributions agree with human labels (ContractNLI, CUAD, Inspec, CNN/DM highlights, query-conditioned game) |
| `05_shapley_auc_metric` | RQ4: can ROC-AUC against labels compare embedding models once length and position baselines are accounted for |

Every notebook has two flags at the top:
- `RUN = False` (default): read precomputed model outputs from `results/<topic>/raw/` and only do the analysis (CPU, minutes).
- `RUN = True`: recompute missing model outputs (GPU recommended). `FORCE = True` recomputes everything.

## Repository layout

```
long-doc-attribution/
├── src/longdoc/          # shared code, installed with pip install -e .
│   ├── paths.py          # project paths (data/processed, results/)
│   ├── core.py           # model loading, data loading, Shapley games
│   ├── budget.py         # coalition sampling, LASSO / kernel estimators, budget experiments
│   ├── position.py       # position-bias runs for several models
│   ├── lexical.py        # word-level and sentence-level feature analyses
│   ├── salience.py       # per-document AUC, baselines, bootstrap, regression gain, MTEB scores
│   └── pairs.py          # interaction indices, pair game, needle test
├── scripts/data/         # scripts that download and build the datasets (see scripts/data/README.md)
├── data/processed/       # datasets used by the notebooks
├── notebooks/            # 00-05
└── results/
    ├── <topic>/raw/      # precomputed model outputs (Shapley shares etc.)
    ├── <topic>/*.csv     # tables written by the notebooks
    └── figures/          # figures written by the notebooks
```

## Installation

Tested on Windows 11 with an RTX 3060 (6 GB) and Python 3.12.

```bash
conda create -n longdoc -c conda-forge --override-channels python=3.12
conda activate longdoc
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
python -m spacy download en_core_web_sm
pip install xplainsim --no-deps     # only for notebook 00, section 5
```

The versions of `transformers` (4.46.3), `sentence-transformers` (3.3.1) and `huggingface-hub` (0.36.2) are pinned on purpose:
newer versions break gte-multilingual-base (mGTE). For the same reason `core.py` loads mGTE at a fixed revision.
Install `xplainsim` with `--no-deps` so it does not upgrade these packages.

## Data

The datasets live in `data/processed/`. They were built with the scripts in `scripts/data/`:

| file | source |
|---|---|
| `experiment_set.parquet`, `segmentation_results.parquet` | 90 documents from CNN/DailyMail and arXiv, split into token / sentence / semantic units |
| `legal_units.parquet`, `legal_selected.csv` | ContractNLI and CUAD contracts, sentence labels from lawyer annotations |
| `inspec_docs.parquet` | 150 Inspec abstracts, word labels from author keyphrases |
| `cnndm_docs.parquet`, `cnndm_confirm_docs.parquet` | 100 + 200 CNN/DailyMail articles with highlights |
| `summ_units.parquet` | WikiHow, CNN/DM and arXiv-PubMed with extractive oracle labels (TransformerSum) |
| `bias/` | CC-News documents for the inserted-sentence bias test and their translations |

Running a script again does not overwrite existing files (use `--force` to rebuild).
STS-B pairs for notebook 00 are loaded on the fly. The short texts for notebook 03 (`cultural_texts.json`, `gender_texts.json`) were written by hand.

## Models

Main model: `Alibaba-NLP/gte-multilingual-base` (mGTE). Other models: `all-mpnet-base-v2`, GTR, Jina v3,
Qwen3-Embedding-0.6B, and for the model comparison in notebook 05 up to 21 sentence-embedding models
(the full list is `MODEL_REPOS` in `src/longdoc/salience.py`).
