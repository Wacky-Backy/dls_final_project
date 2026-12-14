import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from src.paths import RESULTS, ensure_dirs

COLUMNS = [
    "experiment_id",
    "dataset_version",
    "corpus_size",
    "query_split",
    "query_count",
    "model",
    "representation",
    "embedding_dimension",
    "index_type",
    "hyperparameters",
    "hardware",
    "track",
    "quality_recall_10",
    "quality_recall_50",
    "quality_mrr_10",
    "quality_ndcg_10",
    "quality_ndcg_5",
    "quality_precision_5",
    "ann_recall_10",
    "ann_recall_100",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_qps",
    "encode_mean_ms",
    "search_mean_ms",
    "e2e_mean_ms",
    "index_size_mb",
    "build_time_s",
    "rss_mb",
    "status",
    "timestamp",
]


def append_result(record):
    ensure_dirs()
    row = {key: record.get(key, "") for key in COLUMNS}
    if not row["timestamp"]:
        row["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    jsonl = RESULTS / "experiments.jsonl"
    with jsonl.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    csv_path = RESULTS / "experiments.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return csv_path


def read_results():
    csv_path = RESULTS / "experiments.csv"
    if not csv_path.exists():
        return []
    with csv_path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
