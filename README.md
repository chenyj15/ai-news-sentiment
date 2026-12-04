# AI News Sentiment

![ci](https://github.com/chenyj15/ai-news-sentiment/actions/workflows/ci.yml/badge.svg)

How positive or negative is news coverage of AI, measured in a way that holds up? This project
takes 199,742 scraped web pages that mention AI (2022 to mid-2026), turns them into a clean
corpus of articles, and compares sentiment models against a hand-labelled test set before
using any of them.

> **Model comparison complete.** The few-shot Qwen 2.5 7B model was selected on the development set and achieved **0.792 macro-F1** on 186 held-out test articles (95% CI 0.732–0.847). See the [evaluation report](docs/results/SENTIMENT.md).

## Why the data needs work first

A scraped page is mostly site furniture. On the raw corpus:

| | Pages |
|---|---|
| Raw pages | 199,742 |
| Duplicates of another article (syndication, re-posts, wire copies) | 46,779 of those with a lead |
| Press releases | 38,267 |
| Not news at all (stock-image pages, exchange price pages, job and product listings) | 15,190 |
| Canonical news and press articles about AI, with a usable lead | 134,571 |

Taking "the first three sentences" of a raw page mostly returns navigation. For one press
release the old approach produced "Introducing Cognizant Neuro® Edge … Resources Blog
Journalists Log In Sign Up Data Privacy Send a Release …".

## Pipeline

1. **Clean** (`ainews clean`): a line is site furniture if it appears under many different
   article titles, within its host or across the corpus. Counting distinct titles rather than
   pages keeps syndicated copies of one story from flagging that story's own sentences. The
   lead is the first sentences of the densest block of prose after the headline.
2. **De-duplicate** (`ainews dedup`): exact matches on title and lead, then MinHash with LSH
   on word 5-grams (Jaccard ≥ 0.8). Each cluster keeps its earliest copy.
3. **Label** (`ainews label-sheet`): 300 articles (230 random, 70 from articles with a
   negative-event word, so the rare class is represented), split into 100 dev and 200 test
   before labelling. Each gets a tone label and a check that the extracted lead is the real
   opening. A second sheet checks 50 leads built the old way.
4. **Model evaluation.** Compare six sentiment configurations against human labels. Use the development set to select a model and the held-out test set to report performance with confidence intervals.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install
make test
make all-data
make label-sheet
```

`make all-data` downloads the 1 GB source file and runs the cleaning and de-duplication
stages (about 10 minutes on a laptop).

## Data

The corpus is a course dataset published at
`storage.googleapis.com/msca-bdp-data-open/news_final_project/`. Nothing derived from article
text is committed; the labels are stored by document id.
