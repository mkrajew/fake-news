# fake-news

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

## Overview

This repository studies **binary fake-news detection** by comparing a **fine-tuned encoder-only classifier** with a **decoder-only instruction model** on the same supervised task. Both approaches are trained (or evaluated) on news-like text labeled as genuine or not, and results are compared on a **shared held-out test split** using standard classification metrics (accuracy, precision, recall, F1) and confusion matrices.

The experimental setting is intentionally pragmatic: same dataset, same label semantics, different model families and inference interfaces—so differences in behavior and efficiency are easier to interpret.

## Dataset and task

- **Corpus:** [GonzaloA/fake_news](https://huggingface.co/datasets/GonzaloA/fake_news) on the Hugging Face Hub.
- **Task:** Binary classification—whether the information in a short text is **true** or **false** (dataset labels are mapped to `yes` / `no` for the generative setup).
- **Splits:** Official **train**, **validation**, and **test** splits are downloaded to `data/raw/` and preprocessed into encoder- and decoder-specific formats under `data/processed/`.

## Models compared

| Role | Model | Adaptation |
|------|--------|------------|
| **Encoder** | [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) | Full fine-tuning with a sequence-classification head (`AutoModelForSequenceClassification`, 2 labels) via Hugging Face `Trainer`. |
| **Decoder** | [`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) | **LoRA** fine-tuning on chat-formatted prompts (8-bit loading, PEFT); inference can use **zero-shot** generation constrained to `yes` / `no` replies for a direct baseline against the encoder. |

The encoder sees tokenized article text with DistilBERT’s tokenizer; the decoder sees a **chat template** with a fixed system instruction and a user prompt asking for a one-word answer, aligned with the same labels.

## Tooling

- **[uv](https://docs.astral.sh/uv/)** — dependency and environment management (`uv sync`, optional CUDA-indexed PyTorch source in `pyproject.toml`).
- **[Typer](https://typer.tiangolo.com/)** — all entrypoints under `src/` expose subcommands for download, preprocessing, training, prediction, and plotting (`src.config` also registers a small Typer app for environment inspection).

## Typical workflow

Install dependencies:

```bash
uv sync
```

**Data:** download raw splits, then build processed tensors for each model family:

```bash
uv run src/dataset.py download
uv run src/dataset.py tokenize-encoder
uv run src/dataset.py tokenize-decoder
```

**Training:**

```bash
uv run src/modeling/train.py encoder
uv run src/modeling/train.py decoder-lora
```

**Evaluation (save predictions, then metrics / figures):**

```bash
uv run src/modeling/predict.py encoder
uv run src/modeling/predict.py decoder
uv run src/modeling/predict.py decoder -z

uv run src/plots.py encoder
uv run src/plots.py decoder
uv run src/plots.py decoder --input-path data/predictions/decoder-zero-shot
```

Optional: **embedding visualization** (t-SNE / UMAP on a DistilBERT `[CLS]` subset) via `uv run src/plots.py plot-embeddings`.

> **Hardware:** Decoder training uses GPU-friendly 8-bit loading and LoRA; a CUDA-capable GPU is recommended for reasonable runtimes.

--------

### Example results (test set)

| Setup | Accuracy | Precision | Recall | F1 |
|--------|----------|-----------|--------|------|
| **Encoder** — fine-tuned DistilBERT | 0.9904  | 0.9924 | 0.9896 | 0.9910 |
| **Decoder** — Phi-4-mini-instruct, zero-shot  | 0.6519 | 0.6076 | 0.9642 | 0.7454 |
| **Decoder** — Phi-4-mini-instruct, LoRa-tuned | 0.7555 | 0.7476 | 0.8104 | 0.7778 |

---

## Project organization

```
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── predictions    <- Model predictions saved for downstream analysis.
│   ├── processed      <- The prepared data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         src and configuration for tools like black
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
└── src   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes src a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```
