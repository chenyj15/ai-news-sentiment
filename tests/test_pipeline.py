import pandas as pd
from conftest import NAV, SYNDICATED_BODY

from ainews import clean, config, dedup, text


def test_site_furniture_is_found_and_syndicated_text_is_not(raw_file, monkeypatch):
    monkeypatch.setattr(config, "GLOBAL_MIN_TITLES", 5)
    bp = clean.find_boilerplate(raw_file)
    news = bp.host_ids["news.example.com"]
    cookie = text.line_hash(NAV[3])
    assert clean.host_line_key(cookie, news) in bp.host_keys
    assert cookie in bp.global_keys  # also on the syndicating stations, under other titles
    # The syndicated article sits on 6 hosts but under one title: never furniture.
    assert text.line_hash(SYNDICATED_BODY[0]) not in bp.global_keys


def test_clean_writes_leads_sources_and_relevance(raw_file, tmp_path):
    stats = clean.run(raw_file, tmp_path, workers=1)
    df = pd.read_parquet(tmp_path / "docs.parquet").set_index("url")
    assert stats["docs"] == len(df) == 21
    first = df.loc["https://news.example.com/a/0"]
    assert first["lead"].startswith("The Albany council met on Monday")
    assert "cookies" not in first["lead"] and first["n_boilerplate_lines"] >= 3
    assert (
        df.loc["https://www.prnewswire.com/news-releases/x.html", "source_type"] == "press_release"
    )
    assert df.loc["https://www.rawpixel.com/image/1/robot", "source_type"] == "non_news"
    flat = df.loc["https://flat.example.com/h"]
    assert flat["lead"].startswith("A hospital is testing")
    assert flat["old_lead"].startswith("Skip to contentWeather")
    assert df["ai_in_title_or_lead"].sum() >= 19


def test_parallel_matches_serial(raw_file, tmp_path):
    clean.run(raw_file, tmp_path / "a", workers=1)
    clean.run(raw_file, tmp_path / "b", workers=2)
    a = pd.read_parquet(tmp_path / "a" / "docs.parquet")
    b = pd.read_parquet(tmp_path / "b" / "docs.parquet")
    pd.testing.assert_frame_equal(a, b)


def test_pass1_is_cached(raw_file, tmp_path, caplog):
    clean.run(raw_file, tmp_path, workers=1, pass1_only=True)
    with caplog.at_level("INFO"):
        clean.run(raw_file, tmp_path, workers=1)
    assert "reusing" in caplog.text


def test_dedup_clusters_syndication_and_edits(raw_file, tmp_path):
    clean.run(raw_file, tmp_path, workers=1)
    stats = dedup.run(tmp_path / "docs.parquet", tmp_path)
    d = pd.read_parquet(tmp_path / "dedup.parquet").merge(
        pd.read_parquet(tmp_path / "docs.parquet", columns=["doc_id", "url", "date"]), on="doc_id"
    )
    synd = d[d["url"].str.contains("station|late")]
    assert synd["canonical_doc_id"].nunique() == 1 and len(synd) == 6
    assert set(synd["dup_kind"]) == {"", "exact", "near"}
    canonical = synd[synd["is_canonical"]].iloc[0]
    assert str(canonical["date"]) == "2026-02-01"
    assert stats["duplicates_removed"] == 5
    # The 12 distinct council articles stay distinct.
    assert d[d["url"].str.contains("news.example")]["is_canonical"].all()
