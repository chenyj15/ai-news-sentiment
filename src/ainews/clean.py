"""Stage 1: from scraped pages to article leads.

Pass 1 counts, for every line of four or more words, how many *distinct article titles* it
appears under: within its host and across the corpus. Site furniture (menus, cookie banners,
paywall prompts, newsletter boxes, footers) repeats under many titles; an article's own
sentences do not, even when the article is syndicated, because the copies share a title.

Pass 2 drops those lines, finds the densest block of prose after the headline, and takes its
first sentences as the lead. It also records what the original notebooks would have used as
the lead, the source type, and both the old and the new AI-relevance test, so every
decision is countable. Both passes run batches in parallel processes.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

from ainews import config, relevance, sources, text

log = logging.getLogger(__name__)

MASK = (1 << 64) - 1
M_TITLE = 0x9E3779B97F4A7C15
M_HOST = 0xC2B2AE3D27D4EB4F
BATCH_ROWS = 2000

DOC_SCHEMA = pa.schema(
    [
        ("doc_id", pa.string()),
        ("url", pa.string()),
        ("host", pa.string()),
        ("date", pa.date32()),
        ("title", pa.string()),
        ("title_norm", pa.string()),
        ("source_type", pa.string()),
        ("raw_chars", pa.int32()),
        ("n_lines", pa.int32()),
        ("n_boilerplate_lines", pa.int32()),
        ("n_content_lines", pa.int32()),
        ("lead", pa.string()),
        ("body", pa.string()),
        ("old_lead", pa.string()),
        ("ai_in_title_or_lead", pa.bool_()),
        ("old_filter_match", pa.bool_()),
    ]
)


@dataclass
class Boilerplate:
    global_keys: set[int]
    host_keys: set[int]
    host_ids: dict[str, int]

    def is_furniture(self, line_h: int, host_id: int) -> bool:
        return line_h in self.global_keys or host_line_key(line_h, host_id) in self.host_keys


def host_line_key(line_h: int, host_id: int) -> int:
    return (line_h ^ (((host_id + 1) * M_HOST) & MASK)) & MASK


def iter_batches(path: Path, limit: int | None = None) -> Iterator[list[dict]]:
    pf = pq.ParquetFile(path)
    seen = 0
    for batch in pf.iter_batches(batch_size=BATCH_ROWS, columns=["url", "date", "title", "text"]):
        rows = batch.to_pylist()
        if limit is not None and seen + len(rows) > limit:
            rows = rows[: limit - seen]
        seen += len(rows)
        if rows:
            yield rows
        if limit is not None and seen >= limit:
            return


def _ordered_map(fn: Callable, items: Iterator, workers: int, initializer=None, initargs=()):
    """Like executor.map, but keeps only a few batches in flight so memory stays flat."""
    if workers <= 1:
        if initializer:
            initializer(*initargs)
        yield from map(fn, items)
        return
    with ProcessPoolExecutor(workers, initializer=initializer, initargs=initargs) as ex:
        pending: deque[Future] = deque()
        for item in items:
            pending.append(ex.submit(fn, item))
            if len(pending) >= workers * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


# ---- pass 1 -------------------------------------------------------------------------------


def _pass1_batch(rows: list[dict]):
    hosts, titles, counts, cands = [], [], [], []
    for row in rows:
        hosts.append(sources.host_of(row["url"]))
        titles.append(text.title_hash(row["title"]))
        c = {
            text.line_hash(ln)
            for ln in text.split_lines(row["text"] or "")
            if len(ln.split()) >= config.CANDIDATE_LINE_MIN_WORDS
        }
        counts.append(len(c))
        cands.extend(c)
    return (
        hosts,
        np.array(titles, dtype=np.uint64),
        np.array(counts, dtype=np.int64),
        np.array(cands, dtype=np.uint64),
    )


def find_boilerplate(path: Path, limit: int | None = None, workers: int = 1) -> Boilerplate:
    host_ids: dict[str, int] = {}
    doc_host, doc_title, lines, hosts, titles = [], [], [], [], []
    for b_hosts, b_titles, b_counts, b_cands in _ordered_map(
        _pass1_batch, iter_batches(path, limit), workers
    ):
        hid = np.array([host_ids.setdefault(h, len(host_ids)) for h in b_hosts], dtype=np.uint64)
        doc_host.append(hid)
        doc_title.append(b_titles)
        lines.append(b_cands)
        hosts.append(np.repeat(hid, b_counts))
        titles.append(np.repeat(b_titles, b_counts))
    line = np.concatenate(lines) if lines else np.zeros(0, np.uint64)
    if not len(line):
        return Boilerplate(set(), set(), host_ids)
    host, title = np.concatenate(hosts), np.concatenate(titles)
    del lines, hosts, titles
    with np.errstate(over="ignore"):
        title_mix = title * np.uint64(M_TITLE)
        host_mix = (host + np.uint64(1)) * np.uint64(M_HOST)

    # Corpus-wide: distinct titles per line.
    _, idx = np.unique(line ^ title_mix, return_index=True)
    uline, n_titles = np.unique(line[idx], return_counts=True)
    global_keys = set(uline[n_titles >= config.GLOBAL_MIN_TITLES].tolist())

    # Per host: distinct titles per (host, line), against the host's own number of titles.
    host_line = line ^ host_mix
    _, idx = np.unique(host_line ^ title_mix, return_index=True)
    uhl, first, n_hl = np.unique(host_line[idx], return_index=True, return_counts=True)
    hl_host = host[idx][first].astype(np.int64)

    dh, dt = np.concatenate(doc_host), np.concatenate(doc_title)
    with np.errstate(over="ignore"):
        _, didx = np.unique(dt ^ ((dh + np.uint64(1)) * np.uint64(M_HOST)), return_index=True)
    titles_per_host = np.bincount(dh[didx].astype(np.int64), minlength=len(host_ids))
    threshold = np.maximum(
        config.HOST_MIN_TITLES, np.ceil(config.HOST_MIN_TITLE_SHARE * titles_per_host[hl_host])
    )
    host_keys = set(uhl[n_hl >= threshold].tolist())
    log.info("boilerplate: %d corpus-wide lines, %d host lines", len(global_keys), len(host_keys))
    return Boilerplate(global_keys, host_keys, host_ids)


# ---- pass 2 -------------------------------------------------------------------------------

_BP: Boilerplate | None = None


def _init_worker(bp: Boilerplate) -> None:
    global _BP
    _BP = bp


def extract(row: dict, bp: Boilerplate) -> dict:
    page = row["text"] or ""
    host = sources.host_of(row["url"])
    hid = bp.host_ids.get(host, -1)
    title_norm = text.normalize_title(row["title"])
    all_lines = text.split_lines(page)
    kept, content, n_boiler = [], [], 0
    for ln in all_lines:
        n_words = len(ln.split())
        if n_words >= config.CANDIDATE_LINE_MIN_WORDS and bp.is_furniture(text.line_hash(ln), hid):
            n_boiler += 1
            continue
        kept.append(ln)
        if n_words >= config.CONTENT_LINE_MIN_WORDS and not text.is_title_line(ln, title_norm):
            content.append(ln)
    body = "\n".join(content)
    lead = text.make_lead("\n".join(kept), row["title"])
    title = (row["title"] or "").strip()
    return {
        "doc_id": xxhash.xxh3_64_hexdigest((row["url"] or "").encode()),
        "url": row["url"],
        "host": host,
        "date": row["date"],
        "title": title,
        "title_norm": title_norm,
        "source_type": sources.source_type(host, row["url"], body),
        "raw_chars": len(page),
        "n_lines": len(all_lines),
        "n_boilerplate_lines": n_boiler,
        "n_content_lines": len(content),
        "lead": lead,
        "body": body,
        "old_lead": text.old_style_lead(page),
        "ai_in_title_or_lead": relevance.is_about_ai(title, lead),
        "old_filter_match": relevance.old_filter_match(page),
    }


def _pass2_batch(rows: list[dict]) -> list[dict]:
    assert _BP is not None
    return [extract(row, _BP) for row in rows]


def _cache_key(raw: Path, limit: int | None) -> str:
    st = raw.stat()
    parts = [
        str(raw.resolve()),
        str(st.st_size),
        str(int(st.st_mtime)),
        str(limit),
        str(config.CANDIDATE_LINE_MIN_WORDS),
        str(config.HOST_MIN_TITLES),
        str(config.HOST_MIN_TITLE_SHARE),
        str(config.GLOBAL_MIN_TITLES),
    ]
    return xxhash.xxh3_64_hexdigest("|".join(parts).encode())


def boilerplate_cached(raw: Path, out_dir: Path, limit: int | None, workers: int) -> Boilerplate:
    """Pass 1, cached on disk: it is the slow half and only depends on the raw file."""
    path = out_dir / "boilerplate.pkl"
    key = _cache_key(raw, limit)
    if path.exists():
        with open(path, "rb") as fh:
            saved_key, bp = pickle.load(fh)
        if saved_key == key:
            log.info("boilerplate: reusing %s", path)
            return bp
    bp = find_boilerplate(raw, limit=limit, workers=workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump((key, bp), fh)
    return bp


def run(
    raw: Path,
    out_dir: Path,
    limit: int | None = None,
    workers: int | None = None,
    pass1_only: bool = False,
) -> dict:
    """Both passes; writes docs.parquet and clean_stats.json under out_dir."""
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    bp = boilerplate_cached(raw, out_dir, limit, workers)
    if pass1_only:
        return {
            "boilerplate_lines_corpus_wide": len(bp.global_keys),
            "boilerplate_lines_host_level": len(bp.host_keys),
            "hosts": len(bp.host_ids),
        }
    target = out_dir / "docs.parquet"
    tmp = out_dir / "docs.parquet.partial"
    counts = {"docs": 0, "with_lead": 0, "ai_in_title_or_lead": 0, "old_filter_match": 0}
    by_source: dict[str, int] = {}
    writer = pq.ParquetWriter(tmp, DOC_SCHEMA, compression="zstd")
    try:
        for docs in _ordered_map(
            _pass2_batch, iter_batches(raw, limit), workers, _init_worker, (bp,)
        ):
            for doc in docs:
                counts["docs"] += 1
                counts["with_lead"] += bool(doc["lead"])
                counts["ai_in_title_or_lead"] += doc["ai_in_title_or_lead"]
                counts["old_filter_match"] += doc["old_filter_match"]
                by_source[doc["source_type"]] = by_source.get(doc["source_type"], 0) + 1
            writer.write_table(pa.Table.from_pylist(docs, schema=DOC_SCHEMA))
    finally:
        writer.close()
    tmp.replace(target)
    stats = {
        **counts,
        "by_source_type": dict(sorted(by_source.items())),
        "boilerplate_lines_corpus_wide": len(bp.global_keys),
        "boilerplate_lines_host_level": len(bp.host_keys),
        "hosts": len(bp.host_ids),
        "thresholds": {
            "candidate_line_min_words": config.CANDIDATE_LINE_MIN_WORDS,
            "host_min_titles": config.HOST_MIN_TITLES,
            "host_min_title_share": config.HOST_MIN_TITLE_SHARE,
            "global_min_titles": config.GLOBAL_MIN_TITLES,
            "content_line_min_words": config.CONTENT_LINE_MIN_WORDS,
        },
    }
    (out_dir / "clean_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats
