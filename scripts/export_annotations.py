#!/usr/bin/env python3
"""Пул кандидатов трека B для оценки. Оценки не заполняются."""

import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import MODEL_NAME, SEED
from src.embeddings import encode_batch, load_encoder
from src.indexing import open_index, set_search_params
from src.optimization import load_pca, project
from src.paths import ART, EVAL, corpus_db, ensure_dirs
from src.retrieval import faiss_search, filter_hits, search_bm25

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


def load_mood():
    path = EVAL / "queries" / "mood_queries.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def meta_for(con, row_id):
    return con.execute(
        "SELECT book_id, work_id, title, description, tags FROM books WHERE row_id=?",
        (int(row_id),),
    ).fetchone()


def add_hits(bucket, method, hits, works, k=10):
    filtered = filter_hits(hits, k, work_of_row=works)
    for rank, (row, score) in enumerate(filtered, start=1):
        bucket.append((method, rank, int(row), float(score)))


def main():
    ensure_dirs()
    queries = load_mood()
    if len(queries) != 28:
        raise SystemExit(f"expected 28 mood queries, found {len(queries)}")
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = load_encoder(device, fp16=False)
    vectors = encode_batch(model, [row["query"] for row in queries], 16)
    flat = open_index(ART / "indexes" / "flat.faiss")
    hnsw = open_index(ART / "indexes" / "hnsw_m32.faiss")
    set_search_params(hnsw, "efSearch", 128)
    pca = load_pca(ART / "pca_384.npz")
    flat128 = open_index(ART / "indexes" / "flat_d128.faiss")
    flat64 = open_index(ART / "indexes" / "flat_d64.faiss")
    works = np.load(ART / "work_ids.npy")
    con = sqlite3.connect(corpus_db())
    pool_path = EVAL / "annotations" / "track_b_pool.csv"
    key_path = EVAL / "annotations" / "track_b_pool_key.json"
    sample_path = EVAL / "annotations" / "track_b_human_sample.csv"
    key = []
    rng = np.random.default_rng(SEED)
    sample_rows = []
    with pool_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for query, vector in zip(queries, vectors):
            gathered = []
            add_hits(gathered, "bm25", search_bm25(con, query["query"], k=15), works)
            add_hits(gathered, "exact", faiss_search(flat, vector, 15), works)
            add_hits(gathered, "hnsw", faiss_search(hnsw, vector, 15), works)
            v128 = project(vector.reshape(1, -1), pca["mean"], pca["components"][:128])[0]
            v64 = project(vector.reshape(1, -1), pca["mean"], pca["components"][:64])[0]
            add_hits(gathered, "pca128", faiss_search(flat128, v128, 15), works)
            add_hits(gathered, "pca64", faiss_search(flat64, v64, 15), works)
            seen = set()
            candidates = []
            for method, rank, row, score in gathered:
                book_id, work_id, title, description, tags = meta_for(con, row)
                key.append({
                    "query_id": query["query_id"],
                    "split": query["split"],
                    "category": query["category"],
                    "method": method,
                    "rank": rank,
                    "row_id": row,
                    "candidate_id": book_id,
                    "work_id": work_id,
                    "score": score,
                    "model": MODEL_NAME,
                })
                if book_id in seen:
                    continue
                seen.add(book_id)
                candidates.append({
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "candidate_id": book_id,
                    "title": title or "",
                    "description": (description or "")[:1200],
                    "thematic_tags": tags or "",
                    "relevance": "",
                    "annotation_comment": "",
                })
            order = rng.permutation(len(candidates))
            shuffled = [candidates[int(i)] for i in order]
            for row in shuffled:
                writer.writerow(row)
            if shuffled:
                sample_rows.append(shuffled[int(rng.integers(0, len(shuffled)))])
    # Ещё несколько пар, чтобы человек мог сверить 20–30 карточек, не видя метод.
    extra = max(0, 25 - len(sample_rows))
    if extra and sample_rows:
        sample_rows = sample_rows[:25]
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    with sample_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in sample_rows[:25]:
            writer.writerow(row)
    print(f"pool {pool_path}")
    print(f"key {key_path}")
    print(f"human_sample {sample_path} rows {min(25, len(sample_rows))}")
    print("relevance left blank")


if __name__ == "__main__":
    main()
