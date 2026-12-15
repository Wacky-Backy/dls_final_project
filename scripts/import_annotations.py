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


def main():
    pool = EVAL / "annotations" / "track_b_pool.csv"
    key_path = EVAL / "annotations" / "track_b_pool_key.json"
    if not pool.exists() or not key_path.exists():
        raise SystemExit("annotation pool is missing; export it after the indexes exist")
    grades = defaultdict(dict)
    labeled = 0
    total = 0
    with pool.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            total += 1
            grade = parse_grade(row.get("relevance"))
            if grade is None:
                continue
            grades[row["query_id"]][row["candidate_id"]] = grade
            labeled += 1
    if labeled == 0:
        print("Track B is waiting for manual labels. No metrics were computed.")
        write_json(RESULTS / "track_b_status.json", {"status": "waiting_for_labels", "rows": total})
        return
    key = json.loads(key_path.read_text(encoding="utf-8"))
    by_method = defaultdict(lambda: defaultdict(list))
    splits = {}
    for item in key:
        splits[item["query_id"]] = item["split"]
        by_method[item["method"]][item["query_id"]].append(item)
    summary = {"labeled_rows": labeled, "pool_rows": total, "methods": {}}
    for method, queries in by_method.items():
        for split in ("dev", "test"):
            nd5, nd10, p5 = [], [], []
            used = 0
            for query_id, hits in queries.items():
                if splits.get(query_id) != split:
                    continue
                hits = sorted(hits, key=lambda item: item["rank"])
                ranked = [item["candidate_id"] for item in hits]
                grade = grades.get(query_id, {})
                if any(item not in grade for item in ranked[:10]):
                    continue
                used += 1
                nd5.append(ndcg_at_k(grade, ranked, 5))
                nd10.append(ndcg_at_k(grade, ranked, 10))
                p5.append(precision_at_k(grade, ranked, 5, threshold=2))
            if used == 0:
                continue
            record = {
                "experiment_id": f"trackB_{method}_{split}",
                "query_split": split,
                "query_count": used,
                "index_type": method,
                "track": "B",
                "quality_ndcg_5": mean_metric(nd5),
                "quality_ndcg_10": mean_metric(nd10),
                "quality_precision_5": mean_metric(p5),
                "status": "ok" if labeled == total else "partial_labels",
                "note": "Precision@5: порог оценки 2. nDCG использует 0–3. U и пустые строки не считаются оценкой. Списки, где не размечены top-10, пропускаются. Пул — не весь корпус. Это не экспертная разметка, пока файл не заполнен человеком или отдельно помеченной моделью.",
            }
            append_result(record)
            summary["methods"][f"{method}_{split}"] = record
    write_json(RESULTS / "track_b_metrics.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
