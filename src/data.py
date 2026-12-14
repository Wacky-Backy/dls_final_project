"""Cleaning and corpus-selection helpers for the Goodreads dump.

The dump is JSON Lines. Identifiers and counts usually arrive as strings.
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

SEED = 42
TARGET_MIN = 500_000
TARGET_MAX = 550_000
TARGET_SAMPLE = 520_000

EN_CODES = {
    "en",
    "eng",
    "en-us",
    "en-gb",
    "en-ca",
    "en-au",
    "english",
}

# Goodreads uses a mix of ISO-ish codes. Anything that is present and not
# English is treated as a non-English record. Empty codes are decided from text.
STOPWORDS = {
    "the", "a", "an", "and", "of", "to", "in", "is", "that", "for", "with",
    "on", "as", "his", "her", "she", "he", "was", "were", "be", "this", "it",
    "from", "by", "at", "or", "not", "but", "you", "are", "have", "their",
}

STATUS_SHELVES = {
    "to-read", "currently-reading", "read", "owned", "favourites", "favorites",
    "favorite", "favourite", "books-i-own", "my-books", "wish-list", "wishlist",
    "default", "kindle", "ebook", "e-book", "ebooks", "audiobook", "audiobooks",
    "audio", "library", "abandoned", "dnf", "did-not-finish", "to-buy",
    "owned-books", "my-library", "i-own", "unfinished", "book-club", "bookclub",
    "books", "general", "misc", "other", "all-books", "my-shelf", "read-next",
    "maybe", "recommended", "recs", "on-hold", "gave-up", "tbr", "reread",
    "re-read", "borrowed", "paperback", "hardcover", "hardback", "arc",
    "netgalley", "nook", "kobo", "audible", "calibre", "goodreads", "series",
    "standalone", "signed", "first-edition", "mass-market-paperback",
}

_TAG_RE = re.compile(r"<[^>]+>")
_SCRIPT_RE = re.compile(r"(?is)<(script|style).*?>.*?</\1>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z']+")
_YEAR_IN_SHELF = re.compile(r"(19|20)\d{2}")
_STATUS_IN_SHELF = re.compile(r"read|owned|bought|tbr|challenge")


def clean_text(value) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = text.replace("\xa0", " ")
    text = _SCRIPT_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def _as_int(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    try:
        number = int(float(text))
    except ValueError:
        return None
    return number


def _as_float(value):
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def ascii_letter_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    ascii_letters = sum(1 for ch in letters if ord(ch) < 128)
    return ascii_letters / len(letters)


def looks_english(text: str) -> bool:
    if not text or len(text) < 20:
        return False
    sample = text[:800].lower()
    if ascii_letter_ratio(sample) < 0.95:
        return False
    words = _WORD_RE.findall(sample)
    if len(words) < 8:
        return False
    hits = sum(1 for word in words if word in STOPWORDS)
    return hits >= 3 and hits / len(words) >= 0.08


def language_bucket(code, description: str, title: str) -> tuple[str, str]:
    """Return (en|other|unknown, source)."""
    raw = (code or "").strip().lower().replace("_", "-")
    if raw in EN_CODES or raw.startswith("en-") or raw.startswith("eng"):
        return "en", "field"
    if raw:
        return "other", "field"
    if looks_english(description) or (len(description) < 40 and looks_english(title)):
        return "en", "text"
    if description and ascii_letter_ratio(description[:800]) < 0.8:
        return "other", "text"
    return "unknown", "empty"


def is_status_shelf(name: str) -> bool:
    shelf = name.strip().lower().replace("_", "-")
    if not shelf or shelf in STATUS_SHELVES:
        return True
    if re.fullmatch(r"\d+", shelf):
        return True
    if "to-read" in shelf or "currently-reading" in shelf:
        return True
    if shelf.startswith((
        "owned", "my-", "read-in-", "books-read", "kindle", "ebook",
        "audiobook", "dnf", "favourite", "favorite",
    )):
        return True
    if _YEAR_IN_SHELF.search(shelf) and _STATUS_IN_SHELF.search(shelf):
        return True
    if "favorite" in shelf or "favourite" in shelf:
        return True
    return False


def topical_shelves(shelves, limit: int = 8) -> list[str]:
    if not isinstance(shelves, list):
        return []
    ranked = []
    for shelf in shelves:
        if not isinstance(shelf, dict):
            continue
        name = str(shelf.get("name") or "").strip()
        if not name or is_status_shelf(name):
            continue
        count = _as_int(shelf.get("count")) or 0
        label = name.replace("-", " ")
        ranked.append((count, label))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    chosen = []
    seen = set()
    for _, label in ranked:
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(label)
        if len(chosen) >= limit:
            break
    return chosen


def author_ids(authors, limit: int = 4) -> list[str]:
    if not isinstance(authors, list):
        return []
    primary = []
    fallback = []
    for author in authors:
        if not isinstance(author, dict):
            continue
        author_id = str(author.get("author_id") or "").strip()
        if not author_id:
            continue
        role = str(author.get("role") or "").strip().lower()
        if role in {"", "author", "writer"}:
            primary.append(author_id)
        else:
            fallback.append(author_id)
    ordered = primary or fallback
    unique = []
    seen = set()
    for author_id in ordered:
        if author_id in seen:
            continue
        seen.add(author_id)
        unique.append(author_id)
        if len(unique) >= limit:
            break
    return unique


def edition_score(desc_len: int, ratings_count: int, n_topic: int) -> float:
    """Prefer an edition that actually has a blurb, then a better-known one.

    Popularity is a tie-break. An empty description should not win just
    because that edition collected more ratings.
    """
    text = min(max(int(desc_len), 0), 4000)
    if text >= 80:
        base = 10_000 + text
    elif text >= 20:
        base = 1_000 + text
    else:
        base = text
    popularity = math.log1p(max(int(ratings_count), 0))
    return base + 25.0 * popularity + 8.0 * min(max(int(n_topic), 0), 8)


def display_title(record: dict) -> str:
    title = clean_text(record.get("title_without_series")) or clean_text(record.get("title"))
    return title


def build_text(title: str, description: str, tags: list[str] | None = None, max_chars: int = 1600) -> str:
    """Put the title and tags in front so a 256-token window does not cut them."""
    title = (title or "").strip()
    description = (description or "").strip()
    tags = tags or []
    if tags:
        head = f"{title}. Topics: {', '.join(tags)}."
    else:
        head = title
    head = head.strip()
    if not description:
        return head[:max_chars]
    room = max_chars - len(head) - 1
    if room < 40:
        return head[:max_chars]
    if len(description) > room:
        cut = description[:room]
        if " " in cut:
            cut = cut.rsplit(" ", 1)[0]
        description = cut
    if head:
        return f"{head} {description}".strip()
    return description


def cover_is_usable(url) -> bool:
    if not url:
        return False
    text = str(url).strip().lower()
    if not text.startswith("http"):
        return False
    if "nophoto" in text or "no_photo" in text or "nocover" in text:
        return False
    return True


def parse_book(obj: dict) -> dict:
    book_id = str(obj.get("book_id") or "").strip()
    work_id = str(obj.get("work_id") or "").strip()
    title = display_title(obj)
    description = clean_text(obj.get("description"))
    tags = topical_shelves(obj.get("popular_shelves") or [])
    lang, lang_source = language_bucket(obj.get("language_code"), description, title)
    ratings = _as_int(obj.get("ratings_count")) or 0
    year = _as_int(obj.get("publication_year"))
    if year is not None and (year < 1000 or year > 2030):
        year = None
    pages = _as_int(obj.get("num_pages"))
    if pages is not None and (pages <= 0 or pages > 10000):
        pages = None
    similar = obj.get("similar_books") or []
    if not isinstance(similar, list):
        similar = []
    similar_ids = [str(item).strip() for item in similar if str(item).strip()]
    record = {
        "book_id": book_id,
        "work_id": work_id,
        "title": title,
        "description": description,
        "tags": tags,
        "author_ids": author_ids(obj.get("authors") or []),
        "language_code": str(obj.get("language_code") or "").strip(),
        "lang": lang,
        "lang_source": lang_source,
        "average_rating": _as_float(obj.get("average_rating")),
        "ratings_count": ratings,
        "publication_year": year,
        "num_pages": pages,
        "image_url": str(obj.get("image_url") or "").strip(),
        "url": str(obj.get("url") or obj.get("link") or "").strip(),
        "similar_ids": similar_ids,
        "desc_len": len(description),
        "n_topic": len(tags),
        "ascii_ratio": round(ascii_letter_ratio(description[:800] or title), 4),
        "score": edition_score(len(description), ratings, len(tags)),
    }
    return record


def usable_reason(record: dict) -> str | None:
    """None when the record may enter the edition table, otherwise a skip reason."""
    if not record["book_id"] or not record["work_id"]:
        return "missing_id"
    if not record["title"]:
        return "missing_title"
    if record["lang"] == "other":
        return "non_english"
    if record["lang"] == "unknown" and record["desc_len"] < 40:
        return "unknown_short"
    if record["desc_len"] == 0 and record["n_topic"] == 0:
        return "empty"
    return None


def desc_bucket(length: int) -> str:
    if length <= 0:
        return "0"
    if length <= 50:
        return "1-50"
    if length <= 100:
        return "51-100"
    if length <= 200:
        return "101-200"
    if length <= 500:
        return "201-500"
    if length <= 1000:
        return "501-1000"
    if length <= 2000:
        return "1001-2000"
    return "2000+"


def year_bin(year) -> str:
    if year is None or pd.isna(year):
        return "unknown"
    year = int(year)
    if year < 1950:
        return "pre-1950"
    if year > 2026:
        return "unknown"
    decade = (year // 10) * 10
    return f"{decade}s"


def pop_bin(ratings) -> str:
    ratings = 0 if ratings is None or pd.isna(ratings) else int(ratings)
    if ratings <= 0:
        return "0"
    if ratings < 10:
        return "1-9"
    if ratings < 100:
        return "10-99"
    if ratings < 1000:
        return "100-999"
    if ratings < 10000:
        return "1k-10k"
    return "10k+"


def _allocate(counts: pd.Series, n: int) -> pd.Series:
    total = int(counts.sum())
    if total <= n:
        return counts.astype(int)
    raw = counts / total * n
    base = np.minimum(np.floor(raw).astype(int), counts.astype(int))
    left = int(n - base.sum())
    order = (raw - np.floor(raw)).sort_values(ascending=False)
    for key in order.index:
        if left <= 0:
            break
        room = int(counts[key] - base[key])
        if room <= 0:
            continue
        base[key] += 1
        left -= 1
    if left > 0:
        room = (counts - base).sort_values(ascending=False)
        for key, slots in room.items():
            if left <= 0:
                break
            take = min(int(slots), left)
            base[key] += take
            left -= take
    return base.astype(int)


def select_corpus(frame: pd.DataFrame, seed: int = SEED, target_min: int = TARGET_MIN,
                  target_max: int = TARGET_MAX, target_sample: int = TARGET_SAMPLE) -> tuple[pd.DataFrame, dict]:
    """Pick 500-550k works. Sample only when the eligible pool is larger than that."""
    info = {"stages": []}
    english = frame[frame["lang"] == "en"].copy()
    tier1 = english[english["desc_len"] >= 80]
    info["stages"].append({"name": "english_desc_ge_80", "count": int(len(tier1))})
    pool = tier1
    rule = "english descriptions of at least 80 characters, one edition per work"
    if len(pool) < target_min:
        tier2 = english[(english["desc_len"] >= 20) & (english["n_topic"] >= 3) & (english["desc_len"] < 80)]
        if len(tier2):
            pool = pd.concat([tier1, tier2], ignore_index=True)
            rule = "added English books with a short blurb and at least 3 topical shelves"
            info["stages"].append({"name": "plus_short_with_tags", "count": int(len(pool))})
    if len(pool) < target_min:
        tier3 = english[(english["desc_len"] >= 40) & (english["desc_len"] < 80) & (english["n_topic"] < 3)]
        if len(tier3):
            pool = pd.concat([pool, tier3], ignore_index=True)
            rule = "added remaining English books with a description of at least 40 characters"
            info["stages"].append({"name": "plus_short_english", "count": int(len(pool))})
    if len(pool) < target_min:
        unknown = frame[(frame["lang"] == "unknown") & (frame["desc_len"] >= 80) & (frame["ascii_ratio"] >= 0.95)]
        if len(unknown):
            pool = pd.concat([pool, unknown], ignore_index=True)
            rule = "added language-unknown books whose description looks like Latin text"
            info["stages"].append({"name": "plus_unknown_latin", "count": int(len(pool))})

    pool = pool.drop_duplicates("work_id")
    info["eligible"] = int(len(pool))
    info["rule"] = rule
    if len(pool) > target_max:
        chosen = _stratified_sample(pool, target_sample, seed)
        info["sampled"] = True
        info["sample_size"] = int(len(chosen))
        info["sample_target"] = target_sample
    else:
        chosen = pool
        info["sampled"] = False
        info["sample_size"] = int(len(chosen))
    info["below_minimum"] = bool(len(chosen) < target_min)
    info["pool_year"] = _share(pool["publication_year"].map(year_bin))
    info["corpus_year"] = _share(chosen["publication_year"].map(year_bin))
    info["pool_popularity"] = _share(pool["ratings_count"].map(pop_bin))
    info["corpus_popularity"] = _share(chosen["ratings_count"].map(pop_bin))
    info["pool_desc"] = _quantiles(pool["desc_len"])
    info["corpus_desc"] = _quantiles(chosen["desc_len"])
    info["pool_rating"] = _quantiles(pool["average_rating"])
    info["corpus_rating"] = _quantiles(chosen["average_rating"])
    return chosen, info


def _share(series: pd.Series) -> dict:
    counts = series.value_counts(dropna=False)
    total = int(counts.sum()) or 1
    return {str(key): {"count": int(value), "share": round(value / total, 4)} for key, value in counts.items()}


def _quantiles(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {}
    qs = values.quantile([0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {str(k): round(float(v), 3) for k, v in qs.items()}


def _stratified_sample(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    work = pool.copy()
    work["year_bin"] = work["publication_year"].map(year_bin)
    work["pop_bin"] = work["ratings_count"].map(pop_bin)
    work["stratum"] = work["year_bin"] + "|" + work["pop_bin"]
    counts = work["stratum"].value_counts()
    quota = _allocate(counts, n)
    rng = np.random.default_rng(seed)
    parts = []
    for stratum, take in quota.items():
        take = int(take)
        if take <= 0:
            continue
        block = work[work["stratum"] == stratum]
        if len(block) <= take:
            parts.append(block)
            continue
        pick = rng.choice(len(block), size=take, replace=False)
        parts.append(block.iloc[np.sort(pick)])
    chosen = pd.concat(parts, ignore_index=True)
    if len(chosen) > n:
        chosen = chosen.iloc[rng.choice(len(chosen), size=n, replace=False)]
    order = rng.permutation(len(chosen))
    return chosen.iloc[order].reset_index(drop=True)


def resolve_similar(similar_ids, book_to_work: dict, corpus_works: set, self_work: str) -> list[str]:
    """Map similar book ids onto works that are actually in the corpus."""
    found = []
    seen = set()
    for book_id in similar_ids:
        work_id = book_to_work.get(str(book_id))
        if not work_id or work_id == self_work or work_id not in corpus_works or work_id in seen:
            continue
        seen.add(work_id)
        found.append(work_id)
    return found


def new_counter() -> Counter:
    return Counter()
