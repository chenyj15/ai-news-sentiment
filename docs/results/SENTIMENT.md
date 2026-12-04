# Sentiment models against human labels

Three-class tone (positive / neutral / negative) on articles the labeller judged to be
about AI. The model is chosen on the dev split and reported on the held-out test split.
Predictions of off_topic or unparseable output count as errors. 95% bootstrap intervals.

| run | dev macro-F1 | test macro-F1 | 95% CI | test accuracy | n test |
|---|---|---|---|---|---|
| old_pipeline | 0.224 | 0.316 | 0.245–0.388 | 43.5% | 186 |
| old_distilbert | 0.258 | 0.358 | 0.283–0.434 | 45.2% | 186 |
| finbert | 0.561 | 0.591 | 0.516–0.661 | 59.7% | 186 |
| twitter_roberta | 0.573 | 0.623 | 0.544–0.696 | 64.5% | 186 |
| llm_zero_shot | 0.756 | 0.833 | 0.773–0.885 | 83.3% | 186 |
| llm_few_shot **(chosen)** | 0.780 | 0.792 | 0.732–0.847 | 79.0% | 186 |

## What each model says the coverage looks like

Share of random-sample test articles per predicted class, against the human labels.

| run | positive | neutral | negative |
|---|---|---|---|
| **human labels** | 45.4% | 37.6% | 17.0% |
| old_pipeline | 5.0% | 93.6% | 1.4% |
| old_distilbert | 5.7% | 91.5% | 2.8% |
| finbert | 28.4% | 61.7% | 9.9% |
| twitter_roberta | 36.2% | 56.7% | 7.1% |
| llm_zero_shot | 47.5% | 33.3% | 18.4% |
| llm_few_shot | 50.4% | 29.1% | 18.4% |

## Paired comparison with llm_few_shot (test)

| run | only chosen right | only this right | exact McNemar p |
|---|---|---|---|
| old_pipeline | 96 | 30 | 0.000 |
| old_distilbert | 93 | 30 | 0.000 |
| finbert | 56 | 20 | 0.000 |
| twitter_roberta | 56 | 29 | 0.005 |
| llm_zero_shot | 9 | 17 | 0.169 |

## llm_few_shot: per class and confusion (test)

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| positive | 0.83 | 0.94 | 0.88 | 72 |
| neutral | 0.84 | 0.58 | 0.68 | 71 |
| negative | 0.75 | 0.88 | 0.81 | 43 |

| gold \ predicted | positive | neutral | negative |
|---|---|---|---|
| positive | 68 | 4 | 0 |
| neutral | 13 | 41 | 13 |
| negative | 1 | 4 | 38 |
