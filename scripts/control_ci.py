#!/usr/bin/env python3
"""Парный bootstrap control по уже сохранённым позапросным файлам."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.per_query import bootstrap
from src.paths import RESULTS


def load(name):
    path = RESULTS / "per_query" / f"{name}_control.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    base = load("minilm_exact")
    pairs = [
        ("bge_minus_minilm", "bge_exact", base),
        ("hnsw_minus_exact", "hnsw_ef128", base),
        ("pca320_minus_exact", "pca320_exact", base),
        ("pca256_minus_exact", "pca256_exact", base),
        ("ivf64_minus_exact", "ivf_p64", base),
        ("ivfpq64_minus_exact", "ivfpq_p64", base),
        ("int8_minus_exact", "int8_onnx", base),
        ("hybrid_minilm_minus_exact", "hybrid_minilm", base),
        ("hybrid_bge_minus_bge", "hybrid_bge", load("bge_exact")),
    ]
    report = {"split": "control", "boot": 5000, "seed": 42, "comparisons": []}
    for label, left_name, right in pairs:
        left = load(left_name)
        item = {"label": label, "metrics": [
            bootstrap(left, right, "ndcg_10", 5000, 42),
            bootstrap(left, right, "recall_10", 5000, 42),
        ]}
        report["comparisons"].append(item)
        nd = item["metrics"][0]
        print(label, round(nd["delta"], 6), round(nd["ci95_low"], 6), round(nd["ci95_high"], 6), nd["ci_excludes_zero"], flush=True)
    path = RESULTS / "per_query" / "bootstrap_control.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CONTROL_CI_DONE", path)


if __name__ == "__main__":
    main()
