#!/usr/bin/env python3
"""BM25 + плотный поиск, RRF. Сетка только на dev. Test — один раз для выбранной пары."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import bm25_hits, load_queries, load_works, query_text, score_ranking, work_list
from src.constants import SEED
from src.indexing import open_index, set_search_params
from src.paths import ART, RESULTS, corpus_db
from src.resultsio import append_result
from src.retrieval import faiss_search, filter_hits


def rrf(lists, k):
    scores = {}
    for ranked in lists:
        for rank, row in enumerate(ranked, start=1):
            scores[row] = scores.get(row, 0.0) + 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda row: (-scores[row], row))
    return [(row, scores[row]) for row in ordered]


def collect(split, emb_path, index_path, ef, depth):
    queries = load_queries(split)
    works = load_works()
    emb = np.load(emb_path, mmap_mode="r")
    index = open_index(index_path)
    if ef and hasattr(index, "hnsw"):
        set_search_params(index, "efSearch", ef)
    con = sqlite3.connect(corpus_db())
    packed = []
    for query in queries:
        row_id = int(query["row_id"])
        text = query_text(con, row_id)
        vector = np.asarray(emb[row_id], dtype=np.float32)
        dense = [row for row, _ in filter_hits(
            faiss_search(index, vector, depth + 30), depth,
            exclude_rows={row_id}, work_of_row=works, exclude_works={str(query["work_id"])},
        )]
        lexical = [row for row, _ in bm25_hits(
            con, text, depth, row_id, str(query["work_id"]), works,
        )]
        packed.append((query, dense, lexical))
    return packed, works


def score_fused(packed, works, depth, rrf_k):
    ranked = []
    for query, dense, lexical in packed:
        fused = rrf([dense[:depth], lexical[:depth]], rrf_k)
        ranked.append(work_list(fused[:50], works))
    return score_ranking([item[0] for item in packed], ranked, works)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--emb", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--ef", type=int, default=128)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--rrf-k", type=int, default=0)
    args = parser.parse_args()
    if args.test:
        if not args.depth or not args.rrf_k:
            raise SystemExit("test run needs --depth and --rrf-k chosen on dev")
        packed, works = collect("test", args.emb, args.index, args.ef, args.depth)
        metrics = score_fused(packed, works, args.depth, args.rrf_k)
        record = {
            "experiment_id": f"hybrid_{args.tag}_d{args.depth}_k{args.rrf_k}_test",
            "model": args.model_name,
            "representation": "title_description",
            "index_type": "RRF",
            "hyperparameters": f"depth={args.depth} rrf_k={args.rrf_k} efSearch={args.ef}",
            "query_split": "test",
            "query_count": len(packed),
            "corpus_size": 520000,
            "track": "A",
            "status": "ok",
            "seed": SEED,
        }
        record.update(metrics)
        append_result(record)
        print(json.dumps(record, indent=2))
        return
    packed, works = collect("dev", args.emb, args.index, args.ef, 100)
    best = None
    rows = []
    for depth in (10, 20, 50):
        for rrf_k in (20, 60, 100):
            metrics = score_fused(packed, works, depth, rrf_k)
            row = {"depth": depth, "rrf_k": rrf_k, **metrics}
            rows.append(row)
            print(depth, rrf_k, metrics["quality_ndcg_10"])
            if best is None or metrics["quality_ndcg_10"] > best[0]:
                best = (metrics["quality_ndcg_10"], depth, rrf_k, metrics)
    out = {"model": args.model_name, "tag": args.tag, "dev": rows, "best_dev": {
        "ndcg_10": best[0], "depth": best[1], "rrf_k": best[2],
    }}
    path = RESULTS / f"hybrid_{args.tag}_dev.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("best", best[1], best[2], best[0])
    print("HYBRID_DEV_DONE", path)


if __name__ == "__main__":
    main()
