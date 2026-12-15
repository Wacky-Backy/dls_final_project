#!/usr/bin/env python3
"""Замораживает контрольный Track A: 800 книг с соседями вне dev и test, seed 42."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.constants import SEED
from src.paths import EVAL, corpus_db


def load_ids(name):
    path = EVAL / "queries" / f"track_a_{name}.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main():
    dest = EVAL / "queries" / "track_a_control.jsonl"
    if dest.exists():
        print(f"control split already frozen: {dest}")
        return
    used = {int(item["row_id"]) for item in load_ids("dev") + load_ids("test")}
    con = sqlite3.connect(corpus_db())
    groups = con.execute(
        "SELECT src_row, GROUP_CONCAT(dst_row) FROM similar GROUP BY src_row"
    ).fetchall()
    ident = {
        int(row_id): (book_id, work_id)
        for row_id, book_id, work_id in con.execute("SELECT row_id, book_id, work_id FROM books")
    }
    candidates = sorted(
        (int(src), dests) for src, dests in groups if int(src) not in used and dests
    )
    rng = np.random.default_rng(SEED)
    take = min(800, len(candidates))
    picked = [candidates[i] for i in rng.permutation(len(candidates))[:take]]
    picked.sort(key=lambda item: item[0])
    with dest.open("w", encoding="utf-8") as handle:
        for index, (src_row, dests) in enumerate(picked):
            book_id, work_id = ident[src_row]
            relevant = [int(item) for item in dests.split(",") if item]
            handle.write(json.dumps({
                "query_id": f"A-control-{index:04d}",
                "row_id": int(src_row),
                "book_id": book_id,
                "work_id": work_id,
                "relevant_row_ids": relevant,
                "n_relevant": len(relevant),
            }) + "\n")
    control_ids = {src for src, _ in picked}
    overlap = control_ids & used
    if overlap:
        dest.unlink()
        raise SystemExit(f"control overlaps dev/test: {len(overlap)}")
    print(f"CONTROL_DONE {take} overlap=0 pool={len(candidates)}")


if __name__ == "__main__":
    main()
