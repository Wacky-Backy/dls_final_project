#!/usr/bin/env python3
"""Парный bootstrap Track B на уже посчитанной общей выборке.

Оценки — LLM. Порог и состав методов не подбираются. experiments.jsonl не дописывается.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.import_annotations import read_pool
from scripts.per_query import bootstrap
from src.evaluation import ndcg_at_k
from src.paths import EVAL, RESULTS
from src.resultsio import write_json
from scripts.import_annotations import precision_at_k

CONTRASTS = (
    ("hnsw", "exact"),
    ("bge", "exact"),
    ("bm25", "exact"),
    ("tags", "exact"),
    ("hybrid_minilm", "exact"),
    ("hybrid_bge", "exact"),
    ("hybrid_bge", "bge"),
    ("pca320", "exact"),
    ("pca128", "exact"),
    ("pca64", "exact"),
)
N_BOOT = 5000
SEED = 42


def load_grades():
    grades = defaultdict(dict)
    non_numeric = defaultdict(dict)
    read_pool(EVAL / "annotations" / "track_b_pool.csv", grades, non_numeric)
    extra = EVAL / "annotations" / "track_b_pool_extra.csv"
    if extra.exists():
        read_pool(extra, grades, non_numeric)
    return grades


def load_key():
    by_method = defaultdict(lambda: defaultdict(list))
    for name in ("track_b_pool_key.json", "track_b_pool_extra_key.json"):
        path = EVAL / "annotations" / name
        if not path.exists():
            continue
        for item in json.loads(path.read_text(encoding="utf-8")):
            item = dict(item)
            item["query_id"] = str(item["query_id"])
            item["candidate_id"] = str(item["candidate_id"])
            by_method[item["method"]][item["query_id"]].append(item)
    return by_method


def scored(by_method, grades, method, query_id):
    hits = sorted(by_method[method][query_id], key=lambda item: item["rank"])
    ranked = [item["candidate_id"] for item in hits]
    grade = grades.get(query_id, {})
    if len(ranked) < 10 or any(item not in grade for item in ranked[:10]):
        return None
    return {
        "query_id": query_id,
        "quality_ndcg_10": ndcg_at_k(grade, ranked, 10),
        "quality_precision_5": precision_at_k(grade, ranked, 5, threshold=2),
    }


def main():
    summary = json.loads((RESULTS / "track_b_metrics.json").read_text(encoding="utf-8"))
    if summary.get("label_source") != "llm_gpt6":
        raise SystemExit("нет финальной LLM-таблицы")
    grades = load_grades()
    by_method = load_key()
    per_query = {}
    for split in ("dev", "test"):
        ids = summary["common"][split]["query_ids"]
        methods = summary["common"][split]["methods"]
        per_query[split] = {}
        for method in methods:
            rows = []
            for query_id in ids:
                row = scored(by_method, grades, method, query_id)
                if row is None:
                    raise SystemExit(f"{method} {query_id} выпал из общей выборки")
                rows.append(row)
            recorded = summary["common"][f"{method}_{split}"]["quality_ndcg_10"]
            fresh = sum(item["quality_ndcg_10"] for item in rows) / len(rows)
            if abs(fresh - recorded) > 1e-9:
                raise SystemExit(f"среднее не совпало: {method} {split} {fresh} {recorded}")
            per_query[split][method] = rows
    report = {
        "label_source": "llm_gpt6",
        "n_boot": N_BOOT,
        "seed": SEED,
        "note": "Левая система минус правая. Общие запросы из track_b_metrics.json. U нулём не заменялся.",
        "comparisons": [],
    }
    for split in ("dev", "test"):
        for left, right in CONTRASTS:
            if left not in per_query[split] or right not in per_query[split]:
                continue
            for metric in ("quality_ndcg_10", "quality_precision_5"):
                row = bootstrap(per_query[split][left], per_query[split][right], metric, N_BOOT, SEED)
                row["split"] = split
                row["left"] = left
                row["right"] = right
                report["comparisons"].append(row)
    write_json(RESULTS / "track_b_bootstrap.json", report)
    for row in report["comparisons"]:
        if row["metric"] != "quality_ndcg_10":
            continue
        print(
            f"{row['split']} {row['left']}-{row['right']} n={row['n']} "
            f"delta={row['delta']:.4f} ci=[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] "
            f"excludes0={row['ci_excludes_zero']}"
        )


if __name__ == "__main__":
    main()
