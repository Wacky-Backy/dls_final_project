#!/usr/bin/env python3
"""Добавляет новые пары Track B. Старый пул, ключ и оценки не перезаписывает.

Новые строки: поиск по индексу с тегами, BGE-small, RRF и PCA-320 HNSW.
Оценки остаются пустыми. Повторный запуск дописывает только отсутствующие пары.
"""

import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import fts_query
from scripts.hybrid_eval import rrf
from src.constants import MODEL_NAME
from src.embeddings import BGE_QUERY_PREFIX, encode_batch, format_query, load_encoder
from src.indexing import open_index, set_search_params
from src.optimization import load_pca, project
from src.paths import ART, EVAL, corpus_db
from src.retrieval import faiss_search, filter_hits


FIELDS = [
    "query_id",
    "query",
    "candidate_id",
    "title",
    "description",
    "thematic_tags",
    "relevance",
    "annotation_comment",
]
BGE_NAME = "BAAI/bge-small-en-v1.5"
DEPTH = 50
RRF_K = 100
TOP = 10


def load_mood():
    path = EVAL / "queries" / "mood_queries.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pair_key(query_id, candidate_id):
    return (str(query_id), str(candidate_id))


def meta_for(con, row_id):
    return con.execute(
        "SELECT book_id, work_id, title, description, tags FROM books WHERE row_id=?",
        (int(row_id),),
    ).fetchone()


def lexical(con, text, k, works):
    query = fts_query(text)
    if not query:
        return []
    try:
        rows = con.execute(
            "SELECT rowid - 1, bm25(books_fts) FROM books_fts WHERE books_fts MATCH ? ORDER BY bm25(books_fts) LIMIT ?",
            (query, k + 40),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    hits = [(int(row), -float(score)) for row, score in rows]
    return filter_hits(hits, k, work_of_row=works)


def dense(index, vector, k, works):
    return filter_hits(faiss_search(index, vector, k + 40), k, work_of_row=works)


def fuse(dense_hits, lex_hits, works):
    fused = rrf(
        [[row for row, _ in dense_hits], [row for row, _ in lex_hits]],
        RRF_K,
    )
    return filter_hits(fused, TOP, work_of_row=works)


def search_all(queries, works):
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    texts = [row["query"] for row in queries]
    mini = load_encoder(device, fp16=False, model_name=MODEL_NAME)
    mini_vectors = encode_batch(mini, texts, 16)
    del mini

    tags_index = open_index(ART / "indexes" / "flat_tags.faiss")
    flat = open_index(ART / "indexes" / "flat.faiss")
    pca_index_path = ART / "indexes" / "hnsw_m32_d320.faiss"
    pca_index = open_index(pca_index_path)
    set_search_params(pca_index, "efSearch", 128)
    pca = load_pca(ART / "pca_384.npz")
    components = pca["components"][:320]
    packed = []
    for query, vector in zip(queries, mini_vectors):
        reduced = project(vector.reshape(1, -1), pca["mean"], components)[0]
        packed.append({
            "query": query,
            "tags": dense(tags_index, vector, TOP, works),
            "exact": dense(flat, vector, DEPTH, works),
            "pca320": dense(pca_index, reduced, TOP, works),
        })
    del tags_index, flat, pca_index

    bge_dir = ROOT / "models" / "bge-small-en-v1.5"
    source = str(bge_dir) if bge_dir.exists() else BGE_NAME
    bge = load_encoder(device, fp16=False, model_name=source)
    if bge.bookmood_name != BGE_NAME:
        raise SystemExit(f"expected {BGE_NAME}, loaded {bge.bookmood_name}")
    bge_texts = [format_query(text, BGE_NAME) for text in texts]
    if not all(text.startswith(BGE_QUERY_PREFIX) for text in bge_texts):
        raise SystemExit("BGE queries were encoded without the retrieval prefix")
    bge_vectors = encode_batch(bge, bge_texts, 16)
    del bge
    bge_index = open_index(ART / "indexes" / "flat_bge.faiss")
    con = sqlite3.connect(corpus_db())
    for item, vector, text in zip(packed, bge_vectors, texts):
        item["bge"] = dense(bge_index, vector, DEPTH, works)
        item["lexical"] = lexical(con, text, DEPTH, works)
    del bge_index
    con.close()
    return packed


def main():
    pool_path = EVAL / "annotations" / "track_b_pool.csv"
    if not pool_path.exists():
        raise SystemExit("main Track B pool is missing; refusing to create a replacement")
    queries = load_mood()
    if len(queries) != 28:
        raise SystemExit(f"expected 28 mood queries, found {len(queries)}")
    works = np.load(ART / "work_ids.npy")
    packed = search_all(queries, works)
    con = sqlite3.connect(corpus_db())
    existing = read_csv(pool_path)
    extra_path = EVAL / "annotations" / "track_b_pool_extra.csv"
    extra_rows = read_csv(extra_path)
    seen = {pair_key(row["query_id"], row["candidate_id"]) for row in existing}
    seen.update(pair_key(row["query_id"], row["candidate_id"]) for row in extra_rows)
    key_path = EVAL / "annotations" / "track_b_pool_extra_key.json"
    key = json.loads(key_path.read_text(encoding="utf-8")) if key_path.exists() else []
    known_key = {(item["query_id"], item["method"], item["candidate_id"]) for item in key}
    new_rows = []
    added = 0
    skipped = 0
    methods = (
        ("tags", "tags", MODEL_NAME, "title_tags_description", "IndexFlatIP flat_tags"),
        ("bge", "bge", BGE_NAME, "title_description", "IndexFlatIP flat_bge; query prefix"),
        ("hybrid_minilm", None, MODEL_NAME, "title_description", f"RRF depth={DEPTH} rrf_k={RRF_K}; FTS 40 unquoted terms"),
        ("hybrid_bge", None, BGE_NAME, "title_description", f"RRF depth={DEPTH} rrf_k={RRF_K}; FTS 40 unquoted terms; query prefix"),
        ("pca320", "pca320", MODEL_NAME, "pca320", "HNSW M=32 efSearch=128 hnsw_m32_d320"),
    )
    for item in packed:
        query = item["query"]
        lists = {
            "tags": item["tags"],
            "bge": item["bge"][:TOP],
            "hybrid_minilm": fuse(item["exact"], item["lexical"], works),
            "hybrid_bge": fuse(item["bge"], item["lexical"], works),
            "pca320": item["pca320"],
        }
        for method, hits in lists.items():
            spec = next(row for row in methods if row[0] == method)
            for rank, (row_id, score) in enumerate(hits, start=1):
                book_id, work_id, title, description, tags = meta_for(con, row_id)
                stamp = (query["query_id"], method, book_id)
                if stamp not in known_key:
                    key.append({
                        "query_id": query["query_id"],
                        "split": query["split"],
                        "category": query["category"],
                        "method": method,
                        "rank": rank,
                        "row_id": int(row_id),
                        "candidate_id": book_id,
                        "work_id": work_id,
                        "score": float(score),
                        "model": spec[2],
                        "representation": spec[3],
                        "hyperparameters": spec[4],
                    })
                    known_key.add(stamp)
                if pair_key(query["query_id"], book_id) in seen:
                    skipped += 1
                    continue
                seen.add(pair_key(query["query_id"], book_id))
                new_rows.append({
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "candidate_id": book_id,
                    "title": title or "",
                    "description": (description or "")[:1200],
                    "thematic_tags": tags or "",
                    "relevance": "",
                    "annotation_comment": "",
                })
                added += 1
    con.close()
    if added == 0:
        print("no new pairs")
        print("EXTRA_POOL_DONE", extra_path)
        return
    rng = np.random.default_rng(42)
    order = rng.permutation(len(new_rows))
    shuffled = [new_rows[int(i)] for i in order]
    extra_path.parent.mkdir(parents=True, exist_ok=True)
    with extra_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in extra_rows:
            writer.writerow({field: row.get(field, "") for field in FIELDS})
        for row in shuffled:
            writer.writerow(row)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"new_rows {added} skipped_existing {skipped} extra_total {len(extra_rows) + added}")
    print("relevance left blank")
    print("EXTRA_POOL_DONE", extra_path)


if __name__ == "__main__":
    main()
