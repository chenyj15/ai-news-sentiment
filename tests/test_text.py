from ainews import relevance, sources, text


def test_sentences_split_glued_paragraphs():
    assert text.split_sentences("It rained.The match was cancelled. Fans left.") == [
        "It rained.",
        "The match was cancelled.",
        "Fans left.",
    ]


def test_title_suffix_is_dropped():
    assert text.normalize_title("OpenAI fires CEO | Eyewitness News") == "openai fires ceo"
    assert text.normalize_title("A Roadmap For AI - New Technology - UK") == "a roadmap for ai"


def test_navigation_vs_brand_names():
    nav = "Skip to contentWeatherWatch the NewsDigital News DeskContestsAdopt a Pet."
    brands = (
        "OpenAI said ChatGPT will reach the iPhone and YouTube, according to DeepMind and McKinsey."
    )
    assert text.looks_like_navigation(nav)
    assert text.looks_like_navigation("25 Jan 2023 | Email | Print | PDF By: Omar Fares.")
    assert not text.looks_like_navigation(brands)
    assert text.is_prose_sentence(brands)


def test_lead_starts_after_the_headline_and_skips_menus():
    title = "Hospital tests machine learning model to predict readmissions"
    page = (
        "Skip to contentWeatherWatch the NewsDigital News DeskContests "
        "Related: Five things to know about hospitals this week.\n"
        f"{title}\n"
        "Published: Mar. 3, 2026 at 9:05 AM EST |\n"
        "A hospital is testing a machine learning model that predicts which patients return. "
        "Doctors said early results were promising but more data is needed."
    )
    lead = text.make_lead(page, title)
    assert lead.startswith("A hospital is testing")
    assert "Published" not in lead and "Related" not in lead


def test_old_style_lead_keeps_the_menu():
    raw = "Resources\nBlog\nLog In\nSign Up\nAcme launches a tool. It drafts contracts. It is fast."
    assert text.old_style_lead(raw).startswith("Resources Blog Log In Sign Up")


def test_relevance_rules():
    assert relevance.is_about_ai("OpenAI releases a model", "")
    assert relevance.is_about_ai("", "The startup uses machine learning to sort parcels.")
    # Ambiguous names alone do not count; the old filter matched them, and lowercase "ai".
    assert not relevance.is_about_ai("The Venice palace painted by Claude Monet", "")
    assert relevance.old_filter_match("Aisea e Sili ai Saienisi komepiuta?")


def test_source_types():
    assert sources.host_of("https://www.mondaq.com:443/x") == "mondaq.com"
    assert sources.source_type("rawpixel.com", "https://www.rawpixel.com/image/1", "") == "non_news"
    assert sources.source_type("mexc.co", "https://www.mexc.co/price/X", "") == "non_news"
    assert sources.source_type("kwch.com", "https://kwch.com/x", "NEW YORK /PRNewswire/ --") == (
        "press_release"
    )
    assert (
        sources.source_type("cnn.com", "https://cnn.com/2026/ai", "Reporting by staff.") == "news"
    )
