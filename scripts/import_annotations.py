import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import mean_metric, ndcg_at_k
from src.paths import EVAL, RESULTS
from src.resultsio import append_result, write_json


# Precision@5: релевантна оценка 2 или 3. 0 и 1 — промах. U в расчёт не берётся.
RELEVANCE_THRESHOLD = 2


def precision_at_k(grades, ranked, k, threshold=RELEVANCE_THRESHOLD):
    top = ranked[:k]
    if len(top) < k:
        return None
    if any(item not in grades for item in top):
        return None
    hit = sum(1 for item in top if grades[item] >= threshold)
    return hit / k


def parse_grade(raw):
    text = (raw or "").strip()
    if text == "" or text.lower() in {"u", "undetermined"}:
        return None
    value = int(text)
    if value not in (0, 1, 2, 3):
        raise ValueError(text)
    return value


def read_pool(path, grades, non_numeric):
    labeled = 0
    total = 0
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            total += 1
            query_id = str(row["query_id"])
            candidate_id = str(row["candidate_id"])
            raw = (row.get("relevance") or "").strip()
            grade = parse_grade(raw)
            if grade is None:
                if raw:
                    non_numeric[query_id][candidate_id] = "U"
                continue
            bucket = grades[query_id]
            previous = bucket.get(candidate_id)
            if previous is None:
                bucket[candidate_id] = grade
                labeled += 1
            elif previous != grade:
                raise SystemExit(f"разные числовые оценки у {query_id} {candidate_id}")
    return labeled, total


LABEL_SOURCE = "llm_gpt6"
LABEL_NOTE = "Оценки LLM (OpenAI GPT-6), не человека. U нулём не заменяется. "


def main():
    prior_path = RESULTS / "track_b_metrics.json"
    if prior_path.exists():
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        if prior.get("label_source") == LABEL_SOURCE:
            raise SystemExit(
                "LLM-метрики Track B уже записаны. Повторный запуск добавил бы вторую копию в experiments.jsonl."
            )
    pool = EVAL / "annotations" / "track_b_pool.csv"
    key_path = EVAL / "annotations" / "track_b_pool_key.json"
    if not pool.exists() or not key_path.exists():
        raise SystemExit("annotation pool is missing; export it after the indexes exist")
    grades = defaultdict(dict)
    non_numeric = defaultdict(dict)
    labeled, total = read_pool(pool, grades, non_numeric)
    extra_pool = EVAL / "annotations" / "track_b_pool_extra.csv"
    extra_rows = 0
    if extra_pool.exists():
        extra_labeled, extra_rows = read_pool(extra_pool, grades, non_numeric)
        labeled += extra_labeled
        total += extra_rows
    if labeled == 0:
        print("Track B is waiting for manual labels. No metrics were computed.")
        write_json(RESULTS / "track_b_status.json", {
            "status": "waiting_for_labels",
            "rows": total,
            "extra_rows": extra_rows,
        })
        return
    key = json.loads(key_path.read_text(encoding="utf-8"))
    extra_key_path = EVAL / "annotations" / "track_b_pool_extra_key.json"
    if extra_key_path.exists():
        key.extend(json.loads(extra_key_path.read_text(encoding="utf-8")))
    by_method = defaultdict(lambda: defaultdict(list))
    splits = {}
    for item in key:
        item = dict(item)
        item["query_id"] = str(item["query_id"])
        item["candidate_id"] = str(item["candidate_id"])
        splits[item["query_id"]] = item["split"]
        by_method[item["method"]][item["query_id"]].append(item)
    def ranked_for(method, query_id):
        hits = sorted(by_method[method][query_id], key=lambda item: item["rank"])
        return [item["candidate_id"] for item in hits]

    def gap_reason(method, query_id):
        ranked = ranked_for(method, query_id)
        if len(ranked) < 10:
            return "top10_short"
        missing = []
        grade = grades.get(query_id, {})
        marks = non_numeric.get(query_id, {})
        for item in ranked[:10]:
            if item in grade:
                continue
            missing.append(f"{item}:{marks.get(item, 'absent')}")
        if not missing:
            return None
        return "unlabeled:" + ",".join(missing)

    def scored(method, query_id):
        ranked = ranked_for(method, query_id)
        grade = grades.get(query_id, {})
        if len(ranked) < 10 or any(item not in grade for item in ranked[:10]):
            return None
        return ranked, grade

    summary = {
        "label_source": LABEL_SOURCE,
        "judge": "OpenAI GPT-6 (Codex), 2026-12-15",
        "human_grades_not_used": True,
        "labeled_rows": labeled,
        "pool_rows": total,
        "extra_rows": extra_rows,
        "u_cells": sum(len(items) for items in non_numeric.values()),
        "methods": {},
        "common": {},
        "excluded_from_common": [],
        "rule": "U и пустые не являются оценкой и нулём не заменяются. Сравнение методов — только на запросах, где у каждого метода размечены его top-10. Идеальный DCG берёт все числовые оценки запроса. Отдельные строки methods/* считаются по своему покрытию и могут быть на разных запросах. Это оценки LLM, не человека.",
    }
    for method, queries in by_method.items():
        for split in ("dev", "test"):
            nd5, nd10, p5 = [], [], []
            skipped = 0
            for query_id in queries:
                if splits.get(query_id) != split:
                    continue
                got = scored(method, query_id)
                if got is None:
                    skipped += 1
                    continue
                ranked, grade = got
                nd5.append(ndcg_at_k(grade, ranked, 5))
                nd10.append(ndcg_at_k(grade, ranked, 10))
                p5.append(precision_at_k(grade, ranked, 5, threshold=2))
            if not nd10:
                continue
            skipped_ids = []
            for query_id in queries:
                if splits.get(query_id) != split or scored(method, query_id) is not None:
                    continue
                skipped_ids.append({"query_id": query_id, "reason": gap_reason(method, query_id)})
            record = {
                "experiment_id": f"trackB_{method}_{split}",
                "query_split": split,
                "query_count": len(nd10),
                "index_type": method,
                "track": "B",
                "label_source": LABEL_SOURCE,
                "quality_ndcg_5": mean_metric(nd5),
                "quality_ndcg_10": mean_metric(nd10),
                "quality_precision_5": mean_metric(p5),
                "status": "partial_labels" if skipped else "ok",
                "skipped_queries": skipped_ids,
                "note": LABEL_NOTE + f"Своё покрытие метода. Пропущено запросов: {skipped}. Порог Precision@5 равен 2. Это не сравнение на общей выборке.",
            }
            append_result(record)
            summary["methods"][f"{method}_{split}"] = record
    eligible = []
    for method in by_method:
        complete = sum(1 for qid in by_method[method] if scored(method, qid) is not None)
        if complete:
            eligible.append(method)
        else:
            summary["excluded_from_common"].append(method)
    for split in ("dev", "test"):
        ids = [qid for qid, name in splits.items() if name == split]
        methods = eligible
        common_ids = [qid for qid in ids if all(scored(method, qid) is not None for method in methods)]
        dropped = []
        for qid in ids:
            if qid in common_ids:
                continue
            reasons = {}
            for method in methods:
                reason = gap_reason(method, qid)
                if reason:
                    reasons[method] = reason
            if reasons:
                dropped.append({"query_id": qid, "methods": reasons})
        summary["common"][split] = {
            "queries": len(common_ids),
            "query_ids": common_ids,
            "methods": methods,
            "dropped": dropped,
        }
        for method in methods:
            if not common_ids:
                continue
            nd5, nd10, p5 = [], [], []
            for qid in common_ids:
                ranked, grade = scored(method, qid)
                nd5.append(ndcg_at_k(grade, ranked, 5))
                nd10.append(ndcg_at_k(grade, ranked, 10))
                p5.append(precision_at_k(grade, ranked, 5, threshold=2))
            record = {
                "experiment_id": f"trackB_common_{method}_{split}",
                "query_split": split,
                "query_count": len(common_ids),
                "index_type": method,
                "track": "B-common",
                "label_source": LABEL_SOURCE,
                "quality_ndcg_5": mean_metric(nd5),
                "quality_ndcg_10": mean_metric(nd10),
                "quality_precision_5": mean_metric(p5),
                "status": "ok",
                "note": LABEL_NOTE + "Одна и та же выборка запросов для всех методов этого split. Идеальный DCG берёт все числовые оценки запроса.",
            }
            append_result(record)
            summary["common"][f"{method}_{split}"] = record
    write_json(RESULTS / "track_b_metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
