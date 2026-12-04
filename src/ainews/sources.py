"""Source type from host, URL and text markers: news, press_release or non_news.

The lists cover the hosts that matter by volume; everything else defaults to news. The
labelled sample measures how well that works (the off_topic and lead_ok labels).
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit

PRESS_RELEASE_HOSTS = frozenset(
    {
        "prnewswire.com",
        "prnewswire.co.uk",
        "newswire.ca",
        "globenewswire.com",
        "einpresswire.com",
        "businesswire.com",
        "accesswire.com",
        "newswire.com",
        "prweb.com",
        "openpr.com",
        "issuewire.com",
        "newsfilecorp.com",
        "newsdirect.com",
        "prlog.org",
        "send2press.com",
        "24-7pressrelease.com",
        "pr.com",
        "marketersmedia.com",
    }
)
# Pages that are not journalism: stock images, exchange price pages, job and salary
# listings, product and app catalogue pages.
NON_NEWS_HOSTS = frozenset(
    {
        "rawpixel.com",
        "mexc.co",
        "mexc.com",
        "mexc.fm",
        "levels.fyi",
        "producthunt.com",
        "lg.com",
        "heygen.com",
        "webcatalog.io",
        "nativestew.com",
        "coinmarketcap.com",
        "coingecko.com",
        "glassdoor.com",
        "indeed.com",
        "linkedin.com",
        "apps.apple.com",
        "play.google.com",
        "github.com",
        "huggingface.co",
        "amazon.com",
        "ebay.com",
    }
)
# Conservative: path segments that are never an article.
NON_NEWS_URL = re.compile(
    r"/(price|prices|price-prediction|tokenomics|jobs|careers|stock-photo)(/|$|\?)",
    re.IGNORECASE,
)
PRESS_RELEASE_TEXT = re.compile(
    r"/PRNewswire/|\(BUSINESS WIRE\)|GLOBE NEWSWIRE|/EINPresswire\.com/|"
    r"EIN Presswire|ACCESSWIRE|-- \(Newsfile Corp\.|/CNW/",
    re.IGNORECASE,
)


def host_of(url: str | None) -> str:
    if not url:
        return ""
    netloc = urlsplit(url).netloc.lower().split("@")[-1].split(":")[0]
    for prefix in ("www.", "m.", "amp."):
        if netloc.startswith(prefix):
            netloc = netloc[len(prefix) :]
    return netloc


def _matches(host: str, hosts: frozenset[str]) -> bool:
    return host in hosts or any(host.endswith("." + h) for h in hosts)


def source_type(host: str, url: str | None, body: str) -> str:
    if _matches(host, NON_NEWS_HOSTS) or (url and NON_NEWS_URL.search(urlsplit(url).path)):
        return "non_news"
    if _matches(host, PRESS_RELEASE_HOSTS) or PRESS_RELEASE_TEXT.search(body[:5000]):
        return "press_release"
    return "news"
