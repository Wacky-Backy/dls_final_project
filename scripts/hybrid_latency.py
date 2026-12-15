#!/usr/bin/env python3
"""Задержка гибридного поиска на 150 запросах dev.

Плотный поиск идёт по уже посчитанному вектору. Кодирование запроса общее
с чистым dense и в эту задержку не входит. RSS — рабочий набор процесса.
"""

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import bm25_hits, load_queries, load_works, query_text
from scripts.hybrid_eval import rrf
from src.constants import SEED
from src.evaluation import summarize_times
from src.hardware import memory_report, rss_mb
from src.indexing import open_index
from src.paths import ART, corpus_db
from src.resultsio import append_result
from src.retrieval import faiss_search, filter_hits


def bench(tag, model_name, emb_path, index_path):
    queries = load_queries("dev")[:150]
    works = load_works()
    emb = np.load(emb_path, mmap_mode="r")
    index = open_index(index_path)
    con = sqlite3.connect(corpus_db())
    dense_t, lex_t, fuse_t = [], [], []
    for query in queries:
        row_id = int(query["row_id"])
        work_id = str(query["work_id"])
        vector = np.asarray(emb[row_id], dtype=np.float32)
        text = query_text(con, row_id)
        t0 = time.perf_counter()
        dense = [row for row, _ in filter_hits(
            faiss_search(index, vector, 80), 50,
            exclude_rows={row_id}, work_of_row=works, exclude_works={work_id},
        )]
        dense_t.append(time.perf_counter() - t0)
        t1 = time.perf_counter()
        lexical = [row for row, _ in bm25_hits(con, text, 50, row_id, work_id, works)]
        lex_t.append(time.perf_counter() - t1)
        t2 = time.perf_counter()
        rrf([dense, lexical], 100)
        fuse_t.append(time.perf_counter() - t2)
    total = [a + b + c for a, b, c in zip(dense_t, lex_t, fuse_t)]
    summary = summarize_times(total)
    record = {
        "experiment_id": f"hybrid_{tag}_latency",
        "dataset_version": "goodreads-work-v1",
        "corpus_size": int(emb.shape[0]),
        "query_split": "dev",
        "query_count": len(queries),
        "model": model_name,
        "representation": "title_description",
        "embedding_dimension": int(emb.shape[1]),
        "index_type": "RRF",
        "hyperparameters": "depth=50 rrf_k=100 exact flat plus BM25 40 terms",
        "track": "latency",
        "latency_p50_ms": summary["p50_ms"],
        "latency_p95_ms": summary["p95_ms"],
        "latency_mean_ms": summary["mean_ms"],
        "index_size_mb": round(Path(index_path).stat().st_size / 1e6, 1),
        "rss_mb": rss_mb(),
        "status": "ok",
        "seed": SEED,
        "note": "Без кодирования запроса. dense/bm25/rrf — отдельные части суммы.",
        "latency_detail": {
            "dense": summarize_times(dense_t),
            "bm25": summarize_times(lex_t),
            "rrf": summarize_times(fuse_t),
            "sum": summary,
            "memory": memory_report(),
        },
    }
    append_result(record)
    print(tag, "p50", round(summary["p50_ms"], 3), "p95", round(summary["p95_ms"], 3), "rss", round(record["rss_mb"], 1), flush=True)
    return record


def main():
    bench(
        "minilm",
        "sentence-transformers/all-MiniLM-L6-v2",
        ART / "emb_384.npy",
        ART / "indexes" / "flat.faiss",
    )
    bench(
        "bge",
        "BAAI/bge-small-en-v1.5",
        ART / "emb_bge_small_en_v15.npy",
        ART / "indexes" / "flat_bge.faiss",
    )
    print("HYBRID_LAT_DONE")


if __name__ == "__main__":
    main()
