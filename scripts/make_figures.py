#!/usr/bin/env python3
"""Рисует графики из уже записанных json и csv. Новых прогонов нет."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import DATA, RESULTS
from src.plotting import render_all
from src.resultsio import read_results


def load(path):
    if not path.exists():
        print(f"нет файла {path}")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    stats = load(DATA / "corpus" / "stats.json")
    analysis = load(RESULTS / "embedding_analysis.json")
    quant = load(RESULTS / "quantization_onnx.json")
    if not quant or quant.get("status") != "ok":
        quant = None
    records = read_results()
    if not records:
        print(f"нет {RESULTS / 'experiments.csv'}")
    made = render_all(stats=stats, analysis=analysis, records=records, quant=quant)
    if not made:
        print("ни одного графика")
        return
    for path in made:
        print(path)


if __name__ == "__main__":
    main()
