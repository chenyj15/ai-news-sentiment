import pandas as pd
import pytest
from openpyxl import load_workbook

from ainews import clean, dedup, evaluate, labeling, sentiment, stats


def test_stats_against_hand_computed_values():
    gold = ["positive", "positive", "neutral", "negative"]
    pred = ["positive", "neutral", "neutral", "positive"]
    f1 = stats.per_class_f1(gold, pred, sentiment.SENTIMENT)
    assert f1["positive"]["f1"] == pytest.approx(0.5)
    assert f1["neutral"]["f1"] == pytest.approx(2 / 3)
    assert f1["negative"]["f1"] == 0.0
    assert stats.macro_f1(gold, pred, sentiment.SENTIMENT) == pytest.approx((0.5 + 2 / 3) / 3)
    assert stats.confusion(gold, pred, sentiment.SENTIMENT) == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
    lo, hi = stats.wilson(5, 50)
    assert round(lo, 3) == 0.043 and round(hi, 3) == 0.214
    assert stats.mcnemar_exact(9, 2) == pytest.approx(0.0654, abs=1e-3)
    a = stats.bootstrap_ci(gold * 10, pred * 10, stats.accuracy, seed=3)
    assert a == stats.bootstrap_ci(gold * 10, pred * 10, stats.accuracy, seed=3)


def test_llm_reply_parsing():
    assert sentiment.parse_label("Negative.") == "negative"
    assert sentiment.parse_label("Label: off-topic") == "off_topic"
    assert sentiment.parse_label("I think this is positive news") == "positive"
    assert sentiment.parse_label("cannot tell") == "unparsed"


def test_model_input_joins_title_and_lead():
    assert sentiment.model_input("Nvidia rises", "Shares rose.") == "Nvidia rises. Shares rose."
    assert sentiment.model_input("Is AI a bubble?", "Maybe.") == "Is AI a bubble? Maybe."


@pytest.fixture
def labelled(raw_file, tmp_path):
    interim, lab_dir = tmp_path / "interim", tmp_path / "labeling"
    clean.run(raw_file, interim, workers=1)
    dedup.run(interim / "docs.parquet", interim)
    corpus = labeling.analysis_corpus(interim)
    sample = labeling.draw_sample(corpus, n_random=6, n_enriched=0, n_dev=2)
    old = labeling.draw_old_leads(interim, n=3)
    lab_dir.mkdir()
    sample[["item_id", "doc_id", "url", "date", "source_type", "stratum", "split"]].to_csv(
        lab_dir / "items.csv", index=False
    )
    old[["item_id", "doc_id", "url"]].to_csv(lab_dir / "old_lead_items.csv", index=False)
    xlsx = lab_dir / "labels.xlsx"
    labeling.write_workbook(sample, old, xlsx)
    wb = load_workbook(xlsx)
    gold = ["positive", "neutral", "negative", "positive", "off_topic", "neutral"]
    for i, g in enumerate(gold[: len(sample)], start=2):
        wb["label"][f"D{i}"], wb["label"][f"E{i}"] = g, "yes" if i % 3 else "no"
    for i in range(2, 2 + len(old)):
        wb["old_leads"][f"C{i}"] = "no"
    wb.save(xlsx)
    return interim, lab_dir, xlsx


def test_import_labels_and_label_report(labelled, tmp_path):
    interim, lab_dir, xlsx = labelled
    labeling.import_labels(xlsx, lab_dir, interim)
    labels = pd.read_csv(lab_dir / "labels.csv")
    assert {"item_id", "doc_id", "split", "label", "lead_ok", "text_hash"} <= set(labels.columns)
    assert "lead" not in labels.columns  # no article text in committed files
    summary = evaluate.label_report(lab_dir, tmp_path / "results")
    assert summary["lead is the real opening (original method)"] == {"k": 0, "n": 3}
    assert (tmp_path / "results" / "LABELS.md").exists()


def test_import_refuses_when_leads_changed(labelled):
    interim, lab_dir, xlsx = labelled
    wb = load_workbook(xlsx)
    wb["label"]["C2"] = "A different lead than the corpus has now."
    wb.save(xlsx)
    with pytest.raises(ValueError, match="differ from the current corpus"):
        labeling.import_labels(xlsx, lab_dir, interim)


def test_sentiment_report_chooses_on_dev(labelled, tmp_path):
    interim, lab_dir, xlsx = labelled
    labeling.import_labels(xlsx, lab_dir, interim)
    labels = pd.read_csv(lab_dir / "labels.csv")
    pred_dir = tmp_path / "pred"
    pred_dir.mkdir()
    perfect = labels[["item_id"]].assign(pred=labels["label"], in_prompt=False)
    always_neutral = labels[["item_id"]].assign(pred="neutral", in_prompt=False)
    perfect.to_parquet(pred_dir / "items_finbert.parquet")
    always_neutral.to_parquet(pred_dir / "items_old_pipeline.parquet")
    out = evaluate.sentiment_report(lab_dir, pred_dir, tmp_path / "results")
    assert out["chosen"] == "finbert" and out["test_macro_f1"] == pytest.approx(1.0)
    text = (tmp_path / "results" / "SENTIMENT.md").read_text()
    assert "finbert **(chosen)**" in text and "old_pipeline" in text


def test_fewshot_examples_come_from_dev_only(labelled):
    interim, lab_dir, xlsx = labelled
    labeling.import_labels(xlsx, lab_dir, interim)
    labels = pd.read_csv(lab_dir / "labels.csv")
    inputs = sentiment.labelled_inputs(interim, labels)
    ex = sentiment.fewshot_examples(labels, inputs[["item_id", "title", "lead"]])
    assert set(ex["split"]) <= {"dev"}
