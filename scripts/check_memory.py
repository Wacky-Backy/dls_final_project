#!/usr/bin/env python3
"""Сравнивает RSS процесса с размером файла индекса. Это разные величины."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hardware import memory_report
from src.indexing import open_index
from src.paths import ART, RESULTS


def main():
    before = memory_report()
    path = ART / "indexes" / "flat.faiss"
    index = open_index(path)
    after = memory_report()
    report = {
        "file_bytes": path.stat().st_size,
        "file_mb_decimal": path.stat().st_size / 1e6,
        "ntotal": int(index.ntotal),
        "dim": int(index.d),
        "before": before,
        "after": after,
        "rss_delta_mb": after["rss_mb"] - before["rss_mb"],
        "note": "file_mb_decimal = байты/1e6. rss_mb = рабочий набор процесса, включая Python. Разница RSS не равна размеру файла, если индекс уже был в кэше страниц или делит память с матрицей.",
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "memory_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
