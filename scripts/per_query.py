#!/usr/bin/env python3
"""Метрики по каждому запросу и парный bootstrap. Среднее без интервала не называется значимым."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import (
    bm25_hits,
    load_queries,
    load_works,
    query_text,
    raw_neighbors,
    search_filtered,
    work_list,
)
from src.evaluation import ann_recall_at_k, mrr_at_k, ndcg_at_k, recall_at_k
from src.indexing import open_index, set_search_params
from src.paths import ART, RESULTS, corpus_db


def one_query(query, ranked_works):
    rel = query.get("relevant_work_ids")
    if not rel:
        works = one_query.works
        rel = [str(works[int(row)]) for row in query.get("relevant_row_ids") or []]
    rel = [str(item) for item in rel]
    return {
        "query_id": query["query_id"],
        "recall_10": recall_at_k(rel, ranked_works, 10),
        "recall_50": recall_at_k(rel, ranked_works, 50),
        "mrr_10": mrr_at_k(rel, ranked_works, 10),
        "ndcg_10": ndcg_at_k(rel, ranked_works, 10),
    }


def dump_dense(args):
    queries = load_queries(args.split)
    works = load_works()
    one_query.works = works
    emb = np.load(args.emb, mmap_mode="r")
    index = open_index(args.index)
    if args.ef:
        set_search_params(index, "efSearch", args.ef)
    if args.nprobe:
        set_search_params(index, "nprobe", args.nprobe)
    exact = open_index(args.exact_index) if args.exact_index else None
    rows = []
    for query in queries:
        row_id = int(query["row_id"])
        vector = np.asarray(emb[row_id], dtype=np.float32)
        hits = search_filtered(index, vector, 50, row_id, query["work_id"], works)
        item = one_query(query, work_list(hits, works))
        if exact is not None:
            approx = raw_neighbors(index, vector, 100, row_id)
            gold = raw_neighbors(exact, vector, 100, row_id)
            item["ann_recall_10"] = ann_recall_at_k(gold, approx, 10)
            item["ann_recall_100"] = ann_recall_at_k(gold, approx, 100)
        rows.append(item)
    return rows


def dump_bm25(args):
    import sqlite3
    queries = load_queries(args.split)
    works = load_works()
    one_query.works = works
    con = sqlite3.connect(corpus_db())
    rows = []
    for query in queries:
        hits = bm25_hits(con, query_text(con, query["row_id"]), 50, int(query["row_id"]), query["work_id"], works)
        rows.append(one_query(query, work_list(hits, works)))
    return rows


def write_rows(name, rows):
    out = RESULTS / "per_query" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"WROTE {out} n={len(rows)}")
    return out


def load_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def aligned(left, right, metric):
    right_map = {row["query_id"]: row for row in right}
    a, b = [], []
    for row in left:
        other = right_map.get(row["query_id"])
        if other is None or row.get(metric) is None or other.get(metric) is None:
            continue
        a.append(float(row[metric]))
        b.append(float(other[metric]))
    return np.asarray(a), np.asarray(b)


def bootstrap(left, right, metric, n_boot, seed):
    a, b = aligned(left, right, metric)
    rng = np.random.default_rng(seed)
    if len(a) == 0:
        return {"metric": metric, "n": 0}
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    delta = a - b
    means = delta[idx].mean(axis=1)
    # Доля выборок, в которых знак среднего не совпадает со знаком наблюдаемой разницы.
    observed = float(delta.mean())
    if observed == 0:
        tail = 1.0
    elif observed > 0:
        tail = float(np.mean(means <= 0))
    else:
        tail = float(np.mean(means >= 0))
    return {
        "metric": metric,
        "n": int(len(a)),
        "mean_left": float(a.mean()),
        "mean_right": float(b.mean()),
        "delta": observed,
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "bootstrap_p_two_sided": min(1.0, 2 * tail),
        "ci_excludes_zero": bool(np.percentile(means, 2.5) > 0 or np.percentile(means, 97.5) < 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dense", "bm25", "compare"], required=True)
    parser.add_argument("--name", default="")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--index", default="")
    parser.add_argument("--emb", default=str(ART / "emb_384.npy"))
    parser.add_argument("--exact-index", default="")
    parser.add_argument("--ef", type=int, default=0)
    parser.add_argument("--nprobe", type=int, default=0)
    parser.add_argument("--left", default="")
    parser.add_argument("--right", default="")
    parser.add_argument("--label", default="")
    parser.add_argument("--boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.mode == "compare":
        left = load_rows(args.left)
        right = load_rows(args.right)
        report = {
            "label": args.label or f"{Path(args.left).stem} minus {Path(args.right).stem}",
            "boot": args.boot,
            "seed": args.seed,
            "metrics": [bootstrap(left, right, metric, args.boot, args.seed) for metric in ("ndcg_10", "recall_10", "mrr_10")],
        }
        out = RESULTS / "per_query" / f"boot_{args.label or Path(args.left).stem}.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return
    rows = dump_bm25(args) if args.mode == "bm25" else dump_dense(args)
    write_rows(args.name or f"{args.mode}_{args.split}", rows)


if __name__ == "__main__":
    main()
