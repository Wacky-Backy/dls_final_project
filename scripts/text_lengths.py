#!/usr/bin/env python3
"""Длины text_a и text_b. Нужны, чтобы сравнить представления, а не корпуса."""

import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import RESULTS, corpus_db
from src.resultsio import write_json


def main():
    con = sqlite3.connect(corpus_db())
    a_lens = []
    b_lens = []
    for text_a, text_b in con.execute("SELECT text_a, text_b FROM books"):
        a_lens.append(len(text_a or ""))
        b_lens.append(len(text_b or ""))
    a = np.asarray(a_lens)
    b = np.asarray(b_lens)

    def pack(arr):
        return {
            "mean": float(arr.mean()),
            "p50": float(np.percentile(arr, 50)),
            "p90": float(np.percentile(arr, 90)),
            "max": int(arr.max()),
        }

    report = {"rows": int(a.size), "text_a_chars": pack(a), "text_b_chars": pack(b),
              "text_b_longer": int((b > a).sum())}
    write_json(RESULTS / "text_lengths.json", report)
    print(report)


if __name__ == "__main__":
    main()
