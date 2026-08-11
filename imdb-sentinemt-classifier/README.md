# IMDB Sentiment Classifier

A movie review sentiment classifier (positive/negative) trained from scratch on the IMDB 50K Reviews dataset, using a word-embedding + GRU model built in PyTorch. Built as a step up from my earlier two portfolio projects (both tabular regression with scikit-learn) — this one is text classification with a neural net I trained myself, not a pretrained model.

*(Note: the repo folder is named `imdb-sentinemt-classifier` — a typo from when I first created it that I didn't catch until it was already in a few file paths, so I left it as is.)*

## Overview

- **Input:** a movie review (free text)
- **Output:** `positive` or `negative`, with a confidence percentage
- **Data:** 50,000 IMDB reviews (49,582 after removing duplicates), perfectly balanced between classes
- **Model:** word-level tokenizer with a custom vocabulary (67,432 words, min. frequency 2) → `nn.Embedding` → `nn.GRU` → `nn.Linear` → sigmoid
- **Training:** from scratch, no pretrained embeddings, 5 epochs, `BCELoss` + Adam

## Project structure

```
imdb-sentinemt-classifier/
├── data/
│   ├── IMDB Dataset.csv          # raw dataset (not in repo, see data/DATASET.txt)
│   └── DATASET.txt               # how to download the dataset
├── models/
│   ├── model.pt                   # trained GRU weights
│   └── vocab.pkl                  # vocabulary + max_len, needed to reload the model
├── src/
│   ├── exploration.py             # shape, class balance, review-length stats
│   ├── etl.py                     # load csv, clean text, train/test split
│   ├── dataset.py                 # builds the vocabulary, PyTorch Dataset class
│   ├── dataloader.py              # train/test DataLoaders
│   ├── model.py                   # the GRU model (nn.Module)
│   ├── train.py                   # training loop, saves model.pt + vocab.pkl
│   ├── evaluate.py                # accuracy/precision/recall/F1/ROC-AUC/confusion matrix
│   ├── predict.py                 # CLI: enter a review, get a prediction
│   └── app.py                     # Streamlit UI
└── tests/
    └── test_etl.py                # unit tests for the text-cleaning step
```

## Setup

```bash
pip install -r requirements.txt
```

Then download the dataset — see `data/DATASET.txt` for the two options (browser or Kaggle API). After downloading, `data/IMDB Dataset.csv` should exist.

## Usage

Run everything from `src/` (the scripts use relative paths like `../models/`):

```bash
cd src
python etl.py         # sanity-check the cleaned data (shapes, class balance)
python train.py       # trains the GRU, saves models/model.pt + models/vocab.pkl
python evaluate.py    # prints accuracy/precision/recall/F1/ROC-AUC + confusion matrix
python predict.py     # CLI: type a review, get positive/negative + confidence
```

Or launch the interactive app (also from `src/`):

```bash
cd src
streamlit run app.py
```

Run tests (from the project root):

```bash
pytest tests/
```

## Model performance

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.8948 |
| Precision | 0.8793 |
| Recall    | 0.9162 |
| F1        | 0.8974 |
| ROC-AUC   | 0.9609 |

Confusion matrix: `[[4314, 626], [417, 4560]]`

Solid result for a GRU trained from scratch (no pretrained word vectors) for only 5 epochs.

## What was hardest

This project pushed me a lot further than my first two, since it's my first time with PyTorch and NLP instead of pandas/scikit-learn regression. The parts that gave me the most trouble:

- **Building the vocabulary and understanding `<PAD>`/`<UNK>`** — turning words into numbers, and figuring out why every review needs to be padded/truncated to the same length before it can go into a batch.
- **`Dataset`/`DataLoader`** — I wrote `IMDBDataset` step by step and it worked, but I didn't actually understand *why* it was structured that way until I asked for a full walkthrough of the whole file afterward. Writing code line-by-line doesn't automatically mean it clicks.
- **GRU's `hidden_dim`** — I was confused why the model needed both `embedding_dim` and `hidden_dim`, since I thought `hidden_dim` was a separate design choice instead of just a parameter of the GRU layer itself.
- **`nn.GRU`'s forward pass returns two things** (`output, hidden`) and I only needed `hidden` — easy to trip over if you don't know that going in.
- Also lost some time to a Windows-specific `pip install torch` failure (path-too-long error), fixed by installing into a venv in a shorter path.

I used AI (Claude) as a guide along the way — mainly to explain new PyTorch/NLP concepts before I wrote the code, and to review/debug things I wrote myself, rather than to write the project for me.

## Limitations & possible improvements

- Only 5 training epochs, no hyperparameter tuning.
- No pretrained embeddings (e.g. GloVe) — the model learns its own word vectors from just this dataset.
- Struggles with genuinely mixed-sentiment sentences (e.g. "not the best, but its good") — predicts the right direction but with low confidence, which is expected but could improve with a bigger/better model.
- Single train/test split, no cross-validation.

## Tech stack

Python, PyTorch, pandas, scikit-learn, Streamlit, pytest
