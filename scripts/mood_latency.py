#!/usr/bin/env python3
"""Задержка на 28 коротких запросах Track B. Это не названия книг и не готовые векторы."""

import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import fts_query
from scripts.export_annotations import load_mood
from scripts.hybrid_eval import rrf
from src.constants import MODEL_NAME
from src.embeddings import encode_batch, format_query, load_encoder
from src.evaluation import summarize_times
from src.hardware import rss_mb
from src.indexing import open_index, set_search_params
from src.paths import ART, RESULTS, corpus_db
from src.retrieval import faiss_search, filter_hits


REPEATS = 5


def lexical(con, text, k, works):
    query = fts_query(text)
    if not query:
        return []
    rows = con.execute(
        "SELECT rowid - 1, bm25(books_fts) FROM books_fts WHERE books_fts MATCH ? ORDER BY bm25(books_fts) LIMIT ?",
        (query, k + 40),
    ).fetchall()
    hits = [(int(row), -float(score)) for row, score in rows]
    return filter_hits(hits, k, work_of_row=works)


def time_calls(fn, queries, repeats=REPEATS):
    for query in queries:
        fn(query)
    samples = []
    for _ in range(repeats):
        for query in queries:
            t0 = time.perf_counter()
            fn(query)
            samples.append((time.perf_counter() - t0) * 1000)
    return summarize_times([value / 1000 for value in samples]) | {"p50_ms": float(np.percentile(samples, 50)), "p95_ms": float(np.percentile(samples, 95)), "mean_ms": float(np.mean(samples))}


def main():
    queries = [row["query"] for row in load_mood()]
    if len(queries) != 28:
        raise SystemExit(len(queries))
    works = np.load(ART / "work_ids.npy")
    con = sqlite3.connect(corpus_db())
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    mini = load_encoder(device, fp16=False, model_name=MODEL_NAME)
    bge_dir = ROOT / "models" / "bge-small-en-v1.5"
    bge = load_encoder(device, fp16=False, model_name=str(bge_dir))
    hnsw = open_index(ART / "indexes" / "hnsw_m32.faiss")
    set_search_params(hnsw, "efSearch", 128)
    bge_index = open_index(ART / "indexes" / "flat_bge.faiss")
    import torch
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    def encode_search(model, index, text, prefix_model=None):
        if prefix_model:
            text = format_query(text, prefix_model)
        sync()
        t0 = time.perf_counter()
        vector = encode_batch(model, [text], 1)[0]
        sync()
        encode_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        filter_hits(faiss_search(index, vector, 20), 10, work_of_row=works)
        search_ms = (time.perf_counter() - t1) * 1000
        return encode_ms, search_ms, vector

    report = {"queries": 28, "repeats": REPEATS, "note": "Короткие формулировки Track B. Повтор каждого запроса 5 раз после прогрева."}
    cache = {"mini": {}, "bge": {}}

    def bench_pair(name, model, index, bucket, prefix=None):
        encode_samples, search_samples, total_samples = [], [], []
        for text in queries:
            encode_search(model, index, text, prefix)
        for _ in range(REPEATS):
            for text in queries:
                encode_ms, search_ms, vector = encode_search(model, index, text, prefix)
                encode_samples.append(encode_ms)
                search_samples.append(search_ms)
                total_samples.append(encode_ms + search_ms)
                cache[bucket][text] = vector
        report[name] = {
            "encode_p50_ms": float(np.percentile(encode_samples, 50)),
            "search_p50_ms": float(np.percentile(search_samples, 50)),
            "search_p95_ms": float(np.percentile(search_samples, 95)),
            "total_p50_ms": float(np.percentile(total_samples, 50)),
            "total_p95_ms": float(np.percentile(total_samples, 95)),
        }
        print(name, round(report[name]["total_p50_ms"], 2), flush=True)

    bench_pair("minilm_hnsw", mini, hnsw, "mini")
    bench_pair("bge_flat", bge, bge_index, "bge", "BAAI/bge-small-en-v1.5")

    lex_samples = []
    for text in queries:
        lexical(con, text, 50, works)
    for _ in range(REPEATS):
        for text in queries:
            t0 = time.perf_counter()
            lexical(con, text, 50, works)
            lex_samples.append((time.perf_counter() - t0) * 1000)
    report["bm25"] = {
        "p50_ms": float(np.percentile(lex_samples, 50)),
        "p95_ms": float(np.percentile(lex_samples, 95)),
    }
    print("bm25", round(report["bm25"]["p50_ms"], 2), flush=True)

    def hybrid_bench(name, bucket):
        samples = []
        index = hnsw if bucket == "mini" else bge_index
        model = mini if bucket == "mini" else bge
        prefix = None if bucket == "mini" else "BAAI/bge-small-en-v1.5"
        for text in queries:
            encode_search(model, index, text, prefix)
            lexical(con, text, 50, works)
        for _ in range(REPEATS):
            for text in queries:
                text_in = format_query(text, prefix) if prefix else text
                sync()
                t0 = time.perf_counter()
                vector = encode_batch(model, [text_in], 1)[0]
                sync()
                dense = [row for row, _ in filter_hits(faiss_search(index, vector, 80), 50, work_of_row=works)]
                lex = [row for row, _ in lexical(con, text, 50, works)]
                rrf([dense, lex], 100)
                samples.append((time.perf_counter() - t0) * 1000)
        report[name] = {
            "e2e_p50_ms": float(np.percentile(samples, 50)),
            "e2e_p95_ms": float(np.percentile(samples, 95)),
        }
        print(name, round(report[name]["e2e_p50_ms"], 2), flush=True)

    hybrid_bench("hybrid_minilm", "mini")
    hybrid_bench("hybrid_bge", "bge")
    focus = {"M07", "M13", "M16", "M18", "M25"}
    examples = []
    for row in load_mood():
        if row["query_id"] not in focus:
            continue
        text = row["query"]
        mini_v = encode_batch(mini, [text], 1)[0]
        bge_v = encode_batch(bge, [format_query(text, "BAAI/bge-small-en-v1.5")], 1)[0]
        dense_m = filter_hits(faiss_search(hnsw, mini_v, 30), 10, work_of_row=works)
        dense_b = filter_hits(faiss_search(bge_index, bge_v, 30), 10, work_of_row=works)
        lex_rows = lexical(con, text, 50, works)
        fused = filter_hits(rrf([[item for item, _ in dense_m], [item for item, _ in lex_rows]], 100), 5, work_of_row=works)

        def titles(hits):
            ids = [item for item, _ in hits[:5]]
            if not ids:
                return []
            marks = ",".join("?" for _ in ids)
            found = con.execute(
                f"SELECT row_id, title FROM books WHERE row_id IN ({marks})",
                ids,
            ).fetchall()
            by_id = {int(item[0]): item[1] for item in found}
            return [by_id.get(item, "") for item in ids]

        examples.append({
            "query_id": row["query_id"],
            "category": row["category"],
            "query": text,
            "bm25": titles(lex_rows),
            "minilm_hnsw": titles(dense_m),
            "bge": titles(dense_b),
            "hybrid_minilm": titles(fused),
            "note": "Названия выдачи, не оценки релевантности.",
        })
    report["multi_condition_examples"] = examples
    report["rss_mb"] = rss_mb()
    path = RESULTS / "mood_latency.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MOOD_LAT_DONE", path)


if __name__ == "__main__":
    main()
