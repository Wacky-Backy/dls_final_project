#!/usr/bin/env python3
"""Сверяет каждый faiss-файл с матрицей, из которой он собран."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexing import open_index, set_search_params
from src.paths import ART, RESULTS
from src.retrieval import faiss_search


PAIRS = {
    "flat.faiss": "emb_384.npy",
    "flat_tags.faiss": "emb_384_tags.npy",
    "flat_d128.faiss": "emb_128.npy",
    "flat_d64.faiss": "emb_64.npy",
    "hnsw_m32.faiss": "emb_384.npy",
}


def main():
    rng = np.random.default_rng(42)
    report = []
    folder = ART / "indexes"
    for name, emb_name in PAIRS.items():
        path = folder / name
        emb_path = ART / emb_name
        row = {"index": name, "emb": emb_name, "exists": path.exists() and emb_path.exists()}
        if not row["exists"]:
            report.append(row)
            continue
        index = open_index(path)
        if hasattr(index, "hnsw"):
            set_search_params(index, "efSearch", 256)
        emb = np.load(emb_path, mmap_mode="r")
        row["ntotal"] = int(index.ntotal)
        row["dim"] = int(index.d)
        row["emb_shape"] = [int(emb.shape[0]), int(emb.shape[1])]
        row["bytes"] = path.stat().st_size
        sample = [int(i) for i in rng.choice(index.ntotal, size=8, replace=False)]
        errs = []
        self_miss = 0
        for i in sample:
            if hasattr(index, "reconstruct"):
                rec = np.asarray(index.reconstruct(i), dtype=np.float32)
                errs.append(float(np.max(np.abs(rec - emb[i]))))
            hits = faiss_search(index, np.asarray(emb[i], dtype=np.float32), 1)
            if not hits or hits[0][0] != i:
                self_miss += 1
        row["reconstruct_max_abs"] = float(max(errs)) if errs else None
        row["self_miss_of_8"] = self_miss
        report.append(row)
        print(name, row["ntotal"], row["dim"], "recon", row["reconstruct_max_abs"], "self_miss", self_miss)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "index_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("INDEX_CHECK_DONE")


if __name__ == "__main__":
    main()
