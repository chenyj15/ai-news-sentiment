"""A tiny synthetic corpus in the raw file layout, with the problems the pipeline must handle."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

NAV = [
    "Skip to content",
    "Home News Sports Weather Contests",
    "Subscribe to our newsletter for the latest local headlines today",
    "We use cookies to improve your experience on our website and to show you ads.",
]
FOOTER = ["Copyright 2026 Example Media Group, Inc. All rights reserved worldwide."]

SYNDICATED_TITLE = "Chipmaker shares jump after record AI data center orders"
SYNDICATED_BODY = [
    "Shares of the chipmaker rose sharply on Tuesday after it reported record orders from data center customers building artificial intelligence systems.",
    "The company said demand for its accelerators would outstrip supply for at least another year.",
    "Analysts raised their price targets, citing the strength of the AI spending cycle.",
]


def page(title: str, body: list[str], nav: bool = True) -> str:
    parts = (NAV if nav else []) + [title] + body + (FOOTER if nav else [])
    return "\n".join(parts)


CITIES = [
    "Albany",
    "Boise",
    "Camden",
    "Dayton",
    "Erie",
    "Fresno",
    "Gary",
    "Helena",
    "Irvine",
    "Joliet",
    "Keene",
    "Laredo",
]
THINGS = [
    "traffic cameras",
    "school chatbots",
    "hiring software",
    "parking sensors",
    "library kiosks",
    "police drones",
    "permit portals",
    "bus scheduling",
    "water meters",
    "court translators",
    "tax audits",
    "noise monitors",
]


def article(i: int) -> tuple[str, list[str]]:
    city, thing = CITIES[i], THINGS[i]
    title = f"{city} council debates AI rules for {thing}"
    body = [
        f"The {city} council met on Monday to debate how artificial intelligence may be used in {thing}.",
        f"Residents in {city} raised concerns about {thing} during a long public comment period.",
        f"Members of the {city} council expect to vote on the {thing} proposal after another hearing.",
    ]
    return title, body


def rows() -> list[dict]:
    out = []
    # 12 ordinary articles on one host: its menu, newsletter box and cookie banner repeat.
    for i in range(12):
        title, body = article(i)
        out.append(
            dict(
                url=f"https://news.example.com/a/{i}",
                date=date(2026, 1, 1 + i),
                title=f"{title} | Example News",
                text=page(title, body),
            )
        )
    # One article syndicated to 5 hosts on the same day, and a lightly edited copy.
    for k in range(5):
        out.append(
            dict(
                url=f"https://station{k}.example.org/s",
                date=date(2026, 2, 1),
                title=SYNDICATED_TITLE,
                text=page(SYNDICATED_TITLE, SYNDICATED_BODY),
            )
        )
    edited = SYNDICATED_BODY[:2] + [
        "Analysts raised their price targets, citing the AI spending cycle."
    ]
    out.append(
        dict(
            url="https://late.example.net/s",
            date=date(2026, 2, 3),
            title=SYNDICATED_TITLE,
            text=page(SYNDICATED_TITLE, edited),
        )
    )
    # A press release, a stock-image page and a page scraped without line breaks.
    out.append(
        dict(
            url="https://www.prnewswire.com/news-releases/x.html",
            date=date(2026, 3, 1),
            title="Acme launches AI assistant for lawyers",
            text=page(
                "Acme launches AI assistant for lawyers",
                [
                    "NEW YORK, March 1, 2026 /PRNewswire/ -- Acme today launched an AI assistant that drafts contracts for law firms.",
                    "The product uses a large language model trained on public filings.",
                ],
            ),
        )
    )
    out.append(
        dict(
            url="https://www.rawpixel.com/image/1/robot",
            date=date(2026, 3, 2),
            title="Robot AI | Premium Photo - rawpixel",
            text="Robot AI premium photo download free for commercial use today.",
        )
    )
    flat_title = "Hospital tests machine learning model to predict readmissions"
    out.append(
        dict(
            url="https://flat.example.com/h",
            date=date(2026, 3, 3),
            title=flat_title,
            text="Skip to contentWeatherWatch the NewsDigital News DeskContestsAdopt a Pet "
            + flat_title
            + " A hospital is testing a machine learning model that predicts which patients will be readmitted. "
            "Doctors said early results were promising but cautioned that more data is needed. "
            "The pilot will run for six months across three wards before any wider rollout.",
        )
    )
    return out


@pytest.fixture
def raw_file(tmp_path: Path) -> Path:
    path = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist(rows()), path)
    return path
