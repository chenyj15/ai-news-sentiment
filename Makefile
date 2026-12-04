SHELL := /bin/bash
PY ?= python

.PHONY: help install install-models lint test download clean-corpus dedup label-sheet all-data import-labels old-model predict evaluate

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-15s %s\n", $$1, $$2}'

install: ## package and dev tools (no model stack)
	$(PY) -m pip install -e ".[dev]"

install-models: ## add torch, transformers, datasets (sentiment models)
	$(PY) -m pip install -e ".[dev,models]"

lint: ## ruff lint + format check
	ruff check . && ruff format --check .

test: ## pytest on synthetic fixtures
	$(PY) -m pytest

download: ## raw parquet (about 1 GB) into data/raw/
	ainews download

clean-corpus: ## boilerplate removal, leads, source types -> data/interim/docs.parquet
	ainews clean

dedup: ## exact and near-duplicate clusters -> data/interim/dedup.parquet
	ainews dedup

label-sheet: ## labeling/labels.xlsx (refuses to overwrite a filled one)
	ainews label-sheet

all-data: download clean-corpus dedup ## everything up to the labelled sample

import-labels: ## make import-labels XLSX=labeling/labels_annotated.xlsx
	ainews import-labels $(XLSX)

old-model: ## re-train the original DistilBERT (financial tweets, 2 epochs)
	ainews train-old-model

predict: ## run every model on the labelled items (needs make install-models and Ollama)
	ainews predict all

evaluate: ## docs/results/SENTIMENT.md
	ainews evaluate
