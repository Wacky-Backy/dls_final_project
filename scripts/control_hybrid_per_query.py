#!/usr/bin/env python3
"""Позапросные метрики гибрида на control и доля релевантных, которые дал только BM25."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import work_list
from scripts.hybrid_eval import collect, rrf
from scripts.per_query import bootstrap
from src.evaluation import ndcg_at_k, recall_at_k
from src.paths import RESULTS


def rel_rows(query):
    return {int(row) for row in query.get("relevant_row_ids") or []}


def write_rows(name, queries, ranked):
    path = RESULTS / "per_query" / f"{name}_control.jsonl"
    rows = []
    with path.open("w", encoding="utf-8") as handle:
        for query, hits in zip(queries, ranked):
            rel = [str(item) for item in query.get("relevant_work_ids") or []]
            if not rel:
                from scripts.evaluate import load_works
                if not hasattr(write_rows, "works"):
                    write_rows.works = load_works()
                rel = [str(write_rows.works[int(row)]) for row in query.get("relevant_row_ids") or []]
            item = {
                "query_id": query["query_id"],
                "ndcg_10": ndcg_at_k(rel, hits, 10),
                "recall_10": recall_at_k(rel, hits, 10),
            }
            rows.append(item)
            handle.write(json.dumps(item) + "\n")
    return rows


def load_jsonl(name):
    path = RESULTS / "per_query" / f"{name}_control.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    report = {}
    for tag, model_emb, index in (
        ("hybrid_minilm", "emb_384.npy", "flat.faiss"),
        ("hybrid_bge", "emb_bge_small_en_v15.npy", "flat_bge.faiss"),
    ):
        from src.paths import ART
        packed, works = collect("control", ART / model_emb, ART / "indexes" / index, 0, 50)
        ranked = []
        only_lex = []
        for query, dense, lexical in packed:
            fused = rrf([dense, lexical], 100)
            ranked.append(work_list(fused[:50], works))
            gold = rel_rows(query)
            dense_set = set(dense)
            lexical_set = set(lexical)
            only_lex.append(len(gold & lexical_set - dense_set))
        rows = write_rows(tag, [item[0] for item in packed], ranked)
        exact_name = "minilm_exact" if tag.endswith("minilm") else "bge_exact"
        compared = bootstrap(rows, load_jsonl(exact_name), "ndcg_10", 5000, 42)
        report[tag] = {
            "ndcg_mean": sum(row["ndcg_10"] for row in rows) / len(rows),
            "relevant_only_in_bm25_top50_mean": sum(only_lex) / len(only_lex),
            "queries_with_lexical_only_relevant": sum(1 for value in only_lex if value),
            "paired_vs_exact_ndcg": compared,
        }
        print(tag, round(report[tag]["ndcg_mean"], 6), "lex_only", round(report[tag]["relevant_only_in_bm25_top50_mean"], 3), "ci", compared["ci95_low"], compared["ci95_high"], compared["ci_excludes_zero"], flush=True)
    path = RESULTS / "control_hybrid_bootstrap.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("HYBRID_QUERY_DONE", path)


if __name__ == "__main__":
    main()
