"""Pure text helpers: line normalisation, sentence splitting, leads, titles, shingles."""

from __future__ import annotations

import re

import xxhash

from ainews import config

_WS = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+")
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+")
# Split after . ! ? or … (optionally followed by closing quotes/brackets) when the next
# token starts like a sentence. Good enough for news leads; the original project used NLTK.
_SENT_SPLIT = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9])")
_TITLE_SPLIT = re.compile(r"\s+[|–—]\s+|\s+-\s+")


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def word_count(text: str) -> int:
    return len(_WORD.findall(text))


def norm_line(line: str) -> str:
    """Key for boilerplate counting: case, spacing and numbers (dates, counts) ignored."""
    return _DIGITS.sub("0", _WS.sub(" ", line).strip().lower())


def line_hash(line: str) -> int:
    return xxhash.xxh3_64_intdigest(norm_line(line).encode("utf-8"))


def split_lines(text: str) -> list[str]:
    return [s for s in (ln.strip() for ln in text.replace("\r", "\n").split("\n")) if s]


_GLUED_STOP = re.compile(r"(?<=[a-z0-9%)\]][.!?])(?=[A-Z][a-z])")


def split_sentences(text: str) -> list[str]:
    # Scraped paragraphs are often joined without a space ("...schools.The study").
    text = _GLUED_STOP.sub(" ", _WS.sub(" ", text)).strip()
    if not text:
        return []
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def normalize_title(title: str | None) -> str:
    """Lower-case title without the site suffix ("Headline | Site", "Headline - Site")."""
    if not title:
        return ""
    title = _WS.sub(" ", title).strip()
    parts = [p for p in _TITLE_SPLIT.split(title) if p.strip()]
    head = max(parts, key=len) if parts else title
    return " ".join(w.lower() for w in words(head))


def title_hash(title: str | None) -> int:
    return xxhash.xxh3_64_intdigest(normalize_title(title).encode("utf-8"))


def is_title_line(line: str, title_norm: str) -> bool:
    ln = " ".join(w.lower() for w in words(line))
    return bool(title_norm) and (ln == title_norm or (len(ln) > 20 and ln in title_norm))


_GLUE = re.compile(r"[a-z)\]][A-Z]")
_CAPTION = re.compile(
    r"^(FILE\b|Photo\b|Image\b|Credit\b|\(AP Photo|Getty Images|Advertisement|Sponsored|"
    r"Read more|Read full article|Also read|Related:|Subscribe|Sign up|Click here)",
    re.IGNORECASE,
)
_NAV_PHRASES = re.compile(
    r"opens in (a )?new (window|tab)|share on (facebook|twitter|linkedin|email|whatsapp|x\b)|"
    r"skip to (main )?content|sign in|log in|subscribe now|all rights reserved|"
    r"accept (all )?cookies|cookie policy|privacy policy|terms of (use|service)",
    re.IGNORECASE,
)
_ENDS_LIKE_SENTENCE = re.compile(r"[.!?…][\"”’)\]]*$")


def _glued(token: str) -> bool:
    """Words run together by the scraper ("contentWeatherWatch"), as opposed to brand names
    with one inner capital (ChatGPT, OpenAI, iPhone, DeepMind)."""
    n = len(_GLUE.findall(token))
    return (n >= 2 and len(token) >= 12) or (n >= 1 and len(token) >= 16)


def looks_like_navigation(sentence: str) -> bool:
    tokens = sentence.split()
    glued = sum(_glued(t) for t in tokens)
    return (
        glued >= 2
        or any(len(_GLUE.findall(t)) >= 3 for t in tokens)
        or sentence.count("|") >= 2
        or bool(_NAV_PHRASES.search(sentence))
    )


def is_prose_sentence(sentence: str) -> bool:
    # Cheapest checks first: this runs on every sentence of every page.
    return (
        bool(_ENDS_LIKE_SENTENCE.search(sentence, max(0, len(sentence) - 8)))
        and len(sentence.split()) >= config.CONTENT_LINE_MIN_WORDS
        and not _CAPTION.search(sentence)
        and not looks_like_navigation(sentence)
    )


_DATELINE = re.compile(
    r"(Published|Updated|Posted|Last updated)\s*:?\s*[A-Z][a-z]{2,8}\.? \d{1,2},? \d{4}"
    r"(\s+at\s+\d{1,2}:\d{2}\s*[AP]M(\s+[A-Z]{2,4})?)?\s*\|?"
    r"|(Published|Updated|Posted)?:?\s*\d{1,2}\s+(minutes?|hours?|days?)\s+ago",
)


def _title_end(page: str, title: str | None) -> int:
    """Where the article starts: just after the last early occurrence of its headline.
    Tries the whole headline first, then its first eight words."""
    title_words = words(normalize_title(title))[:20]
    limit = int(len(page) * 0.6)
    tries = (title_words, title_words[:8]) if len(title_words) > 8 else (title_words,)
    for head_words in tries:
        head = " ".join(head_words)
        if len(head) < 15:
            return 0
        pattern = re.compile(r"\W+".join(re.escape(w) for w in head_words), re.IGNORECASE)
        end = 0
        for m in pattern.finditer(page):
            if m.start() > limit + len(head):
                break
            end = m.end()
        if end:
            return end
    return 0


NON_PROSE_PENALTY = 80
UNIT_CHARS = 12_000  # the article body starts well inside this window


def _units(text: str, title_norm: str) -> list[tuple[str, bool]]:
    """Sentences in page order, each marked as prose or not."""
    out = []
    for chunk in _DATELINE.sub(" ", text[:UNIT_CHARS]).split("\n"):
        for sent in split_sentences(chunk):
            out.append((sent, is_prose_sentence(sent) and not is_title_line(sent, title_norm)))
    return out


def _main_block(units: list[tuple[str, bool]]) -> tuple[int, int]:
    """Indices [i, j) of the densest run of prose: maximum-sum segment where a prose
    sentence scores its length (capped) and anything else costs a fixed penalty. Sidebars,
    related-story lists and menus are short and broken up; the article body is not."""
    best, best_span = 0.0, (0, 0)
    run, start = 0.0, 0
    for k, (sent, prose) in enumerate(units):
        score = min(len(sent), 400) if prose else -NON_PROSE_PENALTY
        if run <= 0:
            run, start = 0.0, k
        run += score
        if run > best:
            best, best_span = run, (start, k + 1)
    return best_span


def make_lead(kept_text: str, title: str | None) -> str:
    """First few prose sentences of the article body: the densest prose block after the
    headline (or anywhere, if the text after the headline has no real block)."""
    title_norm = normalize_title(title)
    start = _title_end(kept_text, title)
    units = _units(kept_text[start:], title_norm)
    i, j = _main_block(units)
    # Frozen for the labelled sample (extractor v1). Known weakness: a short but genuine
    # article after the headline (< 200 prose chars) falls back to the whole page, where a
    # menu glued to the first sentence can push the lead one sentence later.
    if sum(len(s) for s, p in units[i:j] if p) < 200 and start:
        units = _units(kept_text, title_norm)
        i, j = _main_block(units)
    picked = [s for s, prose in units[i:j] if prose][: config.LEAD_SENTENCES]
    lead = " ".join(picked)
    if len(lead) > config.LEAD_MAX_CHARS:
        lead = lead[: config.LEAD_MAX_CHARS].rsplit(" ", 1)[0] + " …"
    return lead


def old_style_lead(text: str | None, n: int = 3) -> str:
    """What the original notebooks fed to the sentiment model: tags and URLs stripped, all
    whitespace collapsed (so navigation menus run into the article), then the first n
    sentences. Re-implemented with the regex splitter above instead of NLTK punkt."""
    if not isinstance(text, str):
        return ""
    text = text[:8000]  # the first three sentences are always well inside this
    flat = _WS.sub(" ", _URL.sub(" ", _TAG.sub(" ", text))).strip()
    return " ".join(split_sentences(flat)[:n])


def shingles(text: str, k: int = config.SHINGLE_WORDS) -> set[int]:
    toks = [w.lower() for w in words(text)]
    if len(toks) < k:
        return {xxhash.xxh3_64_intdigest(" ".join(toks).encode())} if toks else set()
    return {
        xxhash.xxh3_64_intdigest(" ".join(toks[i : i + k]).encode())
        for i in range(len(toks) - k + 1)
    }
