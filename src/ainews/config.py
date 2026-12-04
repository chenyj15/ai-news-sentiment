"""Paths and tunable thresholds. Override paths with environment variables."""

from __future__ import annotations

import os
from pathlib import Path


def _root() -> Path:
    env = os.getenv("AINEWS_HOME")
    if env:
        return Path(env).resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "ainews").exists():
            return parent
    return Path.cwd()


ROOT = _root()
RAW_URL = (
    "https://storage.googleapis.com/msca-bdp-data-open/news_final_project/"
    "news_final_project.parquet"
)


def raw_file() -> Path:
    return Path(os.getenv("AINEWS_RAW", str(ROOT / "data" / "raw" / "news_final_project.parquet")))


def interim_dir() -> Path:
    return Path(os.getenv("AINEWS_INTERIM", str(ROOT / "data" / "interim")))


LABELING_DIR = ROOT / "labeling"
RESULTS_DIR = ROOT / "docs" / "results"

# Boilerplate: a line is site furniture if it repeats under many different article titles,
# either within one host or across the corpus. Counting distinct titles (not documents)
# keeps syndicated copies of one article from flagging that article's own sentences.
CANDIDATE_LINE_MIN_WORDS = 4
HOST_MIN_TITLES = 3
HOST_MIN_TITLE_SHARE = 0.01
GLOBAL_MIN_TITLES = 25

# Content and lead extraction.
CONTENT_LINE_MIN_WORDS = 8
LEAD_SENTENCES = 3
LEAD_MAX_CHARS = 700
SENTENCE_MIN_WORDS = 4

# Near-duplicate detection (MinHash on word 5-grams of title + lead).
SHINGLE_WORDS = 5
MINHASH_PERMUTATIONS = 64
LSH_BANDS = 16
NEAR_DUP_JACCARD = 0.8
