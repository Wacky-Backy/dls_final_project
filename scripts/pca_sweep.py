#!/usr/bin/env python3
"""Точный поиск на промежуточных размерностях PCA. Сетка смотрит только dev."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.indexing import build_flat
from src.optimization import load_pca, project
from src.paths import ART, RESULTS


DIMS = (320, 256, 192, 96)
BASELINE_DEV = 0.012735584153638952


def project_all(emb, bundle, k, dest):
    if dest.exists():
        return
    n = emb.shape[0]
    out = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32, shape=(n, k))
    piece_mean = bundle["mean"]
    piece = bundle["components"][:k]
    for begin in range(0, n, 20000):
        block = np.asarray(emb[begin:begin + 20000], dtype=np.float32)
        out[begin:begin + block.shape[0]] = project(block, piece_mean, piece)
    out.flush()
    del out


def main():
    bundle = load_pca(ART / "pca_384.npz")
    print("components", bundle["components"].shape)
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    for k in DIMS:
        if bundle["components"].shape[0] < k:
            print("skip", k)
            continue
        dest = ART / f"emb_{k}.npy"
        print("project", k, flush=True)
        project_all(emb, bundle, k, dest)
        index_path = ART / "indexes" / f"flat_d{k}.faiss"
        if not index_path.exists():
            info = build_flat(dest, index_path)
            print("built", k, info["seconds"], info["bytes"], flush=True)
    print("PCA_PROJECT_DONE", "bar", 0.98 * BASELINE_DEV)


if __name__ == "__main__":
    main()
