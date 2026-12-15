#!/usr/bin/env python3
"""Парный bootstrap на test для сравнений, которые уже выбраны на dev. 5000 повторов, seed 42."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import bm25_hits, load_queries, load_works, query_text, search_filtered, work_list
from scripts.hybrid_eval import rrf
from scripts.per_query import bootstrap
from src.evaluation import ndcg_at_k, recall_at_k
from src.indexing import open_index, set_search_params
from src.paths import ART, RESULTS, corpus_db


def metric_pair(query, ranked, works):
    rel = [str(works[int(row)]) for row in query.get("relevant_row_ids") or []]
    return {
        "query_id": query["query_id"],
        "ndcg_10": ndcg_at_k(rel, ranked, 10),
        "recall_10": recall_at_k(rel, ranked, 10),
    }


def dense_ranked(index, emb, query, works):
    row_id = int(query["row_id"])
    vector = np.asarray(emb[row_id], dtype=np.float32)
    hits = search_filtered(index, vector, 50, row_id, query["work_id"], works)
    return [row for row, _ in hits], work_list(hits, works)


def main():
    queries = load_queries("test")
    works = load_works()
    con = sqlite3.connect(corpus_db())
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    emb_bge = np.load(ART / "emb_bge_small_en_v15.npy", mmap_mode="r")
    emb_tags = np.load(ART / "emb_384_tags.npy", mmap_mode="r")
    emb_256 = np.load(ART / "emb_256.npy", mmap_mode="r")
    flat = open_index(ART / "indexes" / "flat.faiss")
    flat_bge = open_index(ART / "indexes" / "flat_bge.faiss")
    flat_tags = open_index(ART / "indexes" / "flat_tags.faiss")
    flat_256 = open_index(ART / "indexes" / "flat_d256.faiss")
    hnsw = open_index(ART / "indexes" / "hnsw_m32.faiss")
    set_search_params(hnsw, "efSearch", 128)
    ivf = open_index(ART / "indexes" / "ivf_n1024.faiss")
    set_search_params(ivf, "nprobe", 64)
    pq = open_index(ART / "indexes" / "ivfpq_n1024_m48.faiss")
    set_search_params(pq, "nprobe", 64)
    names = (
        "minilm_exact", "bge_exact", "tags_exact", "bm25",
        "hybrid_minilm", "hybrid_bge", "hnsw_ef128", "ivf_p64", "ivfpq_p64", "pca256_exact",
    )
    columns = {name: [] for name in names}
    for i, query in enumerate(queries):
        row_id = int(query["row_id"])
        text = query_text(con, row_id)
        mini_rows, mini_works = dense_ranked(flat, emb, query, works)
        bge_rows, bge_works = dense_ranked(flat_bge, emb_bge, query, works)
        tag_rows, tag_works = dense_ranked(flat_tags, emb_tags, query, works)
        lex = [row for row, _ in bm25_hits(con, text, 50, row_id, str(query["work_id"]), works)]
        hy_mini = work_list(rrf([mini_rows[:50], lex[:50]], 100)[:50], works)
        hy_bge = work_list(rrf([bge_rows[:50], lex[:50]], 100)[:50], works)
        _, hnsw_works = dense_ranked(hnsw, emb, query, works)
        _, ivf_works = dense_ranked(ivf, emb, query, works)
        _, pq_works = dense_ranked(pq, emb, query, works)
        _, pca_works = dense_ranked(flat_256, emb_256, query, works)
        got = {
            "minilm_exact": mini_works,
            "bge_exact": bge_works,
            "tags_exact": tag_works,
            "bm25": work_list([(row, 0.0) for row in lex], works),
            "hybrid_minilm": hy_mini,
            "hybrid_bge": hy_bge,
            "hnsw_ef128": hnsw_works,
            "ivf_p64": ivf_works,
            "ivfpq_p64": pq_works,
            "pca256_exact": pca_works,
        }
        for name, ranked in got.items():
            columns[name].append(metric_pair(query, ranked, works))
        if (i + 1) % 200 == 0:
            print(f"queries {i + 1}/{len(queries)}", flush=True)
    out_dir = RESULTS / "per_query"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in columns.items():
        path = out_dir / f"{name}_test.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
    pairs = (
        ("bm25_minus_minilm", "bm25", "minilm_exact"),
        ("bge_minus_minilm", "bge_exact", "minilm_exact"),
        ("tags_minus_minilm", "tags_exact", "minilm_exact"),
        ("hybrid_minilm_minus_exact", "hybrid_minilm", "minilm_exact"),
        ("hybrid_bge_minus_exact", "hybrid_bge", "bge_exact"),
        ("hnsw_minus_exact", "hnsw_ef128", "minilm_exact"),
        ("ivf64_minus_exact", "ivf_p64", "minilm_exact"),
        ("ivfpq64_minus_exact", "ivfpq_p64", "minilm_exact"),
        ("pca256_minus_exact", "pca256_exact", "minilm_exact"),
    )
    report = {"split": "test", "boot": 5000, "seed": 42, "comparisons": []}
    for label, left, right in pairs:
        item = {"label": label, "metrics": [
            bootstrap(columns[left], columns[right], metric, 5000, 42)
            for metric in ("ndcg_10", "recall_10")
        ]}
        report["comparisons"].append(item)
        nd = item["metrics"][0]
        print(label, "ndcg", round(nd["delta"], 5), "ci", round(nd["ci95_low"], 5), round(nd["ci95_high"], 5), "excludes0", nd["ci_excludes_zero"], flush=True)
    dest = out_dir / "bootstrap_test.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("BOOTSTRAP_DONE", dest)


if __name__ == "__main__":
    main()
