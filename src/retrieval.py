import math
import re
import sqlite3

import numpy as np

from src.data import STOPWORDS

_WORD = re.compile(r"[A-Za-z][A-Za-z']{2,}")


def fts_query(text, max_terms=24):
    if not text or not str(text).strip():
        return None
    seen = []
    for word in _WORD.findall(str(text).lower()):
        if word in STOPWORDS or word in seen:
            continue
        seen.append(word)
        if len(seen) >= max_terms:
            break
    if not seen:
        return None
    return " OR ".join('"{}"'.format(word.replace('"', "")) for word in seen)


def search_bm25(con, text, k=10, exclude_row=None):
    """У FTS5 bm25() меньше значит лучше. Знак переворачивается, чтобы больше было лучше."""
    query = fts_query(text)
    if not query or k <= 0:
        return []
    extra = k + (1 if exclude_row is not None else 0) + 5
    try:
        rows = con.execute(
            """
            SELECT rowid, bm25(books_fts) AS score
            FROM books_fts
            WHERE books_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (query, extra),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    found = []
    for rowid, score in rows:
        row_id = int(rowid) - 1
        if exclude_row is not None and row_id == int(exclude_row):
            continue
        found.append((row_id, float(-score)))
        if len(found) >= k:
            break
    return found


def l2_normalize(matrix, eps=1e-12):
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        norm = np.linalg.norm(arr)
        if norm < eps:
            return np.zeros_like(arr)
        return arr / norm
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = np.zeros_like(arr)
    np.divide(arr, norms, out=out, where=norms > eps)
    return out


def cosine_matrix(a, b):
    aa = l2_normalize(a)
    bb = l2_normalize(b)
    return aa @ bb.T


def exact_ip_topk(docs, query, k, exclude_rows=None):
    scores = docs @ query
    if exclude_rows:
        scores = np.array(scores, copy=True)
        for row in exclude_rows:
            if 0 <= row < scores.shape[0]:
                scores[row] = -np.inf
    k = min(int(k), int(np.isfinite(scores).sum()))
    if k <= 0:
        return []
    if k == scores.shape[0]:
        idx = np.argsort(-scores)
    else:
        part = np.argpartition(-scores, k - 1)[:k]
        idx = part[np.argsort(-scores[part])]
    return [(int(i), float(scores[i])) for i in idx if np.isfinite(scores[i])]


def filter_hits(hits, k, exclude_rows=None, work_of_row=None, exclude_works=None):
    banned_rows = set(exclude_rows or [])
    banned_works = set(exclude_works or [])
    kept = []
    seen_works = set()
    for row, score in hits:
        if row < 0 or row in banned_rows:
            continue
        if work_of_row is not None:
            work = str(work_of_row[row])
            if work in banned_works or work in seen_works:
                continue
            seen_works.add(work)
        kept.append((int(row), float(score)))
        if len(kept) >= k:
            break
    return kept


def blend_with_rating(
    hits, rating_of_row, beta=0.10, prior=3.9, prior_count=40.0, count_weight=0.012
):
    """Косинус остаётся основой. Оценка и число отзывов поднимают близкий матч."""
    scored = []
    for row, cosine in hits:
        rating, count = rating_of_row(int(row))
        n = max(float(count or 0), 0.0)
        if rating is None or n <= 0 or float(rating) <= 0:
            adjusted = prior
            n_eff = 0.0
        else:
            adjusted = (n * float(rating) + prior_count * prior) / (n + prior_count)
            n_eff = min(n, 5000.0)
        count_term = count_weight * math.log1p(n_eff)
        scored.append((int(row), float(cosine), float(cosine) + beta * (adjusted - prior) + count_term))
    scored.sort(key=lambda item: item[2], reverse=True)
    return [(row, cosine) for row, cosine, _ in scored]


def faiss_search(index, query, k):
    q = np.asarray(query, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    q = np.ascontiguousarray(q)
    scores, ids = index.search(q, int(k))
    hits = []
    for score, row in zip(scores[0], ids[0]):
        if int(row) < 0:
            continue
        hits.append((int(row), float(score)))
    return hits
