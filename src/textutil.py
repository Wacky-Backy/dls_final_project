import html
import re

ENG_CODES = {
    "en",
    "eng",
    "en-us",
    "en-gb",
    "en-ca",
    "en-au",
    "en-nz",
    "en-ie",
    "eng-us",
    "eng-gb",
    "english",
}

STATUS_EXACT = {
    "to-read",
    "currently-reading",
    "read",
    "owned",
    "favourites",
    "favorites",
    "favourite",
    "favorite",
    "books-i-own",
    "my-books",
    "owned-books",
    "my-library",
    "library",
    "borrowed",
    "wish-list",
    "wishlist",
    "to-buy",
    "kindle",
    "ebook",
    "e-book",
    "ebooks",
    "e-books",
    "audiobook",
    "audiobooks",
    "audio",
    "audio-book",
    "audio-books",
    "default",
    "maybe",
    "dnf",
    "did-not-finish",
    "abandoned",
    "shelfari-favorites",
    "i-own",
    "to-be-read",
    "tbr",
    "my-ebooks",
    "owned-ebooks",
    "have",
    "pending",
    "gave-up",
    "unfinished",
    "not-for-me",
    "meh",
    "on-hold",
    "paused",
    "recommended",
    "recs",
    "all-time-favorites",
    "reviewed",
    "calibre",
    "nook",
    "kobo",
    "audible",
    "purchased",
    "bought",
    "my-favorites",
    "my-favourites",
    "favorite-books",
    "favourite-books",
    "books",
    "general",
    "misc",
    "other",
    "random",
    "unsorted",
    "read-next",
    "next",
    "soon",
    "priority",
    "queue",
    "book-club",
    "bookclub",
    "paperback",
    "hardcover",
    "hardback",
    "arc",
    "netgalley",
    "signed",
    "on-my-shelf",
    "my-shelf",
    "shelf",
    "5-star",
    "4-star",
    "3-star",
    "2-star",
    "1-star",
    "5-stars",
    "4-stars",
    "3-stars",
    "2-stars",
    "1-stars",
}

STATUS_RES = (
    re.compile(r"^read-\d{4}$"),
    re.compile(r"^\d{4}-reads?$"),
    re.compile(r"^read-in-\d{4}$"),
    re.compile(r"^books-\d{4}$"),
    re.compile(r"^\d{4}$"),
    re.compile(r"^owned-"),
    re.compile(r"^tbr-"),
    re.compile(r"-tbr$"),
    re.compile(r"^my-"),
    re.compile(r"^i-"),
    re.compile(r"-stars?$"),
    re.compile(r"^stars?-"),
    re.compile(r"^to-read-"),
    re.compile(r"^currently-reading"),
)

_BR_RE = re.compile(r"<br\s*/?>", re.I)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[A-Za-z']+")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

EN_HINTS = {
    "the", "and", "of", "to", "a", "in", "that", "is", "for", "it", "with",
    "as", "his", "her", "on", "at", "by", "this", "from", "or", "an", "be",
    "was", "were", "are", "but", "not", "you", "he", "she", "they", "their",
    "have", "has", "had", "who", "which", "when", "what", "into", "about",
    "his", "one", "all", "can", "will", "them", "been", "more", "than",
}

EMPTY_DESC = {
    "",
    "none",
    "null",
    "n/a",
    "na",
    "no description",
    "...",
    "no description available",
}


def clean_html(text):
    if not text or not isinstance(text, str):
        return ""
    text = _BR_RE.sub("\n", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    return _WS_RE.sub(" ", text).strip()


def looks_english(text, min_words=12):
    words = _WORD_RE.findall((text or "").lower())
    if len(words) < min_words:
        return False
    window = words[:80]
    hits = sum(1 for word in window if word in EN_HINTS)
    return hits >= 4 and (hits / len(window)) >= 0.08


def is_status_shelf(name):
    if name in STATUS_EXACT:
        return True
    return any(pattern.search(name) for pattern in STATUS_RES)


def topical_shelves(raw, limit=8):
    if not isinstance(raw, list):
        return []
    items = []
    for shelf in raw:
        if not isinstance(shelf, dict):
            continue
        name = str(shelf.get("name") or "").strip().lower()
        if not name or is_status_shelf(name):
            continue
        try:
            count = int(shelf.get("count") or 0)
        except (TypeError, ValueError):
            count = 0
        items.append((count, name))
    items.sort(key=lambda item: (-item[0], item[1]))
    kept = []
    seen = set()
    for _, name in items:
        if name in seen:
            continue
        seen.add(name)
        kept.append(name)
        if len(kept) >= limit:
            break
    return kept


def usable_description(text):
    cleaned = clean_html(text)
    if cleaned.lower() in EMPTY_DESC:
        return ""
    return cleaned


def usable_title(text):
    title = clean_html(text)
    if not _ALNUM_RE.search(title):
        return ""
    return title[:300]


def build_text(title, description, tags=None, kind="a", max_chars=1000):
    title = (title or "").strip()
    description = (description or "").strip()
    if kind == "b" and tags:
        shown = [tag.replace("-", " ") for tag in list(tags)[:8]]
        tag_line = "Themes: " + ", ".join(shown)
        head = f"{title}\n{tag_line}" if title else tag_line
    else:
        head = title
    if len(head) >= max_chars:
        return head[:max_chars]
    budget = max_chars - len(head) - 2
    body = description[: max(0, budget)]
    if head and body:
        return f"{head}\n\n{body}"
    return head or body


def assign_tier(lang, desc_len, n_shelves, english_ok):
    known_en = lang in ENG_CODES
    unknown = lang == ""
    if not known_en and not unknown:
        return 0
    if unknown and not english_ok:
        return 0
    if desc_len >= 200:
        return 1 if known_en else 3
    if desc_len >= 80:
        return 2 if known_en else 4
    if desc_len >= 40 and n_shelves >= 3:
        return 5
    if desc_len >= 20:
        return 6
    return 0


def pop_bin(ratings):
    n = int(ratings or 0)
    if n <= 0:
        return "0"
    if n < 10:
        return "1-9"
    if n < 100:
        return "10-99"
    if n < 1000:
        return "100-999"
    if n < 10000:
        return "1k-10k"
    return "10k+"


def year_bin(year):
    y = int(year or 0)
    if y <= 0:
        return "unknown"
    if y < 1970:
        return "pre-1970"
    if y < 1990:
        return "1970-1989"
    if y < 2000:
        return "1990-1999"
    if y < 2010:
        return "2000-2009"
    if y < 2016:
        return "2010-2015"
    return "2016+"


def clean_user_query(text):
    return _WS_RE.sub(" ", (text or "").strip())


def cover_img_html(url, placeholder):
    ph = html.escape(placeholder, quote=True)
    if not url:
        return f'<img class="cover" src="{ph}" alt="">'
    src = html.escape(str(url), quote=True)
    return (
        f'<img class="cover" src="{src}" alt="" '
        f"onerror=\"this.onerror=null;this.src='{ph}'\">"
    )
