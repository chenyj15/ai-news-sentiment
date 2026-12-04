import pandas as pd
import pytest
from openpyxl import load_workbook

from ainews import clean, dedup, labeling


@pytest.fixture
def interim(raw_file, tmp_path):
    clean.run(raw_file, tmp_path, workers=1)
    dedup.run(tmp_path / "docs.parquet", tmp_path)
    return tmp_path


def test_corpus_keeps_canonical_ai_articles_only(interim):
    corpus = labeling.analysis_corpus(interim)
    assert set(corpus["source_type"]) <= {"news", "press_release"}
    assert corpus["is_canonical"].all() and corpus["ai_in_title_or_lead"].all()
    assert not corpus["url"].str.contains("rawpixel").any()


def test_sample_strata_and_split(interim):
    corpus = labeling.analysis_corpus(interim)
    s = labeling.draw_sample(corpus, n_random=8, n_enriched=2, n_dev=4)
    assert len(s) <= 10 and s["item_id"].is_unique
    assert set(s["split"]) == {"dev", "test"}
    again = labeling.draw_sample(corpus, n_random=8, n_enriched=2, n_dev=4)
    pd.testing.assert_frame_equal(s, again)


def test_workbook_has_dropdowns_and_round_trips(interim, tmp_path):
    corpus = labeling.analysis_corpus(interim)
    sample = labeling.draw_sample(corpus, n_random=6, n_enriched=0, n_dev=2)
    old = labeling.draw_old_leads(interim, n=3)
    path = tmp_path / "labels.xlsx"
    labeling.write_workbook(sample, old, path)

    wb = load_workbook(path)
    ws = wb["label"]
    formulas = {dv.formula1 for dv in ws.data_validations.dataValidation}
    assert '"positive,neutral,negative,off_topic"' in formulas and '"yes,no"' in formulas
    ws["D2"], ws["E2"] = "Negative", "yes"
    wb["old_leads"]["C2"] = "no"
    wb.save(path)

    lab, old_lab = labeling.read_labels(path)
    assert lab.loc[0, "label"] == "negative" and lab.loc[0, "lead_ok"] == "yes"
    assert lab["label"].isna().sum() == len(lab) - 1
    assert old_lab.loc[0, "old_lead_ok"] == "no"


def test_unknown_label_is_rejected(interim, tmp_path):
    corpus = labeling.analysis_corpus(interim)
    sample = labeling.draw_sample(corpus, n_random=3, n_enriched=0, n_dev=1)
    path = tmp_path / "labels.xlsx"
    labeling.write_workbook(sample, labeling.draw_old_leads(interim, n=1), path)
    wb = load_workbook(path)
    wb["label"]["D2"] = "very positive"
    wb.save(path)
    with pytest.raises(ValueError, match="unexpected values"):
        labeling.read_labels(path)
