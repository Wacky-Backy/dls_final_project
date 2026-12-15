#!/usr/bin/env python3
"""Ищет запросы трека A, у которых ближайший вектор индекса — не сама книга."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexing import open_index
from src.paths import ART, EVAL
from src.retrieval import faiss_search


def main():
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    index = open_index(ART / "indexes" / "flat.faiss")
    misses = []
    for split in ("dev", "test"):
        path = EVAL / "queries" / f"track_a_{split}.jsonl"
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                query = json.loads(line)
                row = int(query["row_id"])
                hits = faiss_search(index, np.asarray(emb[row], dtype=np.float32), 3)
                if not hits or hits[0][0] != row:
                    misses.append({
                        "split": split,
                        "query_id": query["query_id"],
                        "row_id": row,
                        "hits": hits,
                    })
    print(json.dumps(misses, ensure_ascii=False, indent=2))
    print("SELF_MISS", len(misses))


if __name__ == "__main__":
    main()
