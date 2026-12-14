import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import SEED
from src.optimization import fit_pca, project, save_pca
from src.paths import ART, RESULTS, corpus_db, ensure_dirs
from src.resultsio import write_json
from src.retrieval import l2_normalize


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def pair_dots(emb, left, right):
    a = np.asarray(emb[left], dtype=np.float32)
    b = np.asarray(emb[right], dtype=np.float32)
    return np.sum(a * b, axis=1)


def main():
    ensure_dirs()
    emb_path = ART / "emb_384.npy"
    if not emb_path.exists():
        raise SystemExit("missing embeddings")
    emb = np.load(emb_path, mmap_mode="r")
    n, dim = emb.shape
    rng = np.random.default_rng(SEED)
    sample_n = min(20000, n)
    sample_idx = np.sort(rng.choice(n, size=sample_n, replace=False))
    sample = np.asarray(emb[sample_idx], dtype=np.float32)
    norms = np.linalg.norm(sample, axis=1)
    pair_n = 5000
    left = rng.integers(0, n, size=pair_n)
    right = rng.integers(0, n - 1, size=pair_n)
    right = np.where(right >= left, right + 1, right)
    random_cos = pair_dots(emb, left, right)

    con = sqlite3.connect(corpus_db())
    work_to_row = {str(work): int(row) for row, work in con.execute("SELECT row_id, work_id FROM books")}
    rel_rows = con.execute("SELECT src, dst FROM rel").fetchall()
    rel_idx = []
    for src, dst in rel_rows:
        a = work_to_row.get(src)
        b = work_to_row.get(dst)
        if a is None or b is None or a == b:
            continue
        rel_idx.append((a, b))
    if len(rel_idx) > pair_n:
        pick = rng.choice(len(rel_idx), size=pair_n, replace=False)
        rel_idx = [rel_idx[int(i)] for i in pick]
    if rel_idx:
        rel_left = np.array([a for a, _ in rel_idx])
        rel_right = np.array([b for _, b in rel_idx])
        rel_cos = pair_dots(emb, rel_left, rel_right)
    else:
        rel_cos = np.array([])

    fit_n = min(40000, n)
    fit_idx = np.sort(rng.choice(n, size=fit_n, replace=False))
    fit_x = np.asarray(emb[fit_idx], dtype=np.float32)
    log(f"fitting PCA on {fit_n} vectors")
    bundle = fit_pca(fit_x, n_components=min(dim, fit_n - 1), seed=SEED)
    ratio = bundle["explained_variance_ratio"]
    cumulative = np.cumsum(ratio)
    save_pca(ART / "pca_384.npz", bundle)

    def cut(k):
        return {
            "mean": bundle["mean"],
            "components": bundle["components"][:k],
        }

    for k in (128, 64):
        log(f"projecting corpus to {k}")
        out = np.lib.format.open_memmap(ART / f"emb_{k}.npy", mode="w+", dtype=np.float32, shape=(n, k))
        piece = cut(k)
        for begin in range(0, n, 20000):
            block = np.asarray(emb[begin:begin + 20000], dtype=np.float32)
            out[begin:begin + block.shape[0]] = project(block, piece["mean"], piece["components"])
        out.flush()
        del out

    comp = sample.std(axis=0)
    report = {
        "rows": int(n),
        "dim": int(dim),
        "norm_mean": float(norms.mean()),
        "norm_std": float(norms.std()),
        "norm_min": float(norms.min()),
        "norm_max": float(norms.max()),
        "random_pair_cosine": {
            "n": int(random_cos.size),
            "mean": float(random_cos.mean()),
            "p50": float(np.percentile(random_cos, 50)),
            "p90": float(np.percentile(random_cos, 90)),
        },
        "relevant_pair_cosine": {
            "n": int(rel_cos.size),
            "mean": float(rel_cos.mean()) if rel_cos.size else None,
            "p50": float(np.percentile(rel_cos, 50)) if rel_cos.size else None,
            "p90": float(np.percentile(rel_cos, 90)) if rel_cos.size else None,
        },
        "component_std_mean": float(comp.mean()),
        "pca_cumulative": {
            "64": float(cumulative[63]) if cumulative.size >= 64 else None,
            "128": float(cumulative[127]) if cumulative.size >= 128 else None,
            "384": float(cumulative[-1]) if cumulative.size else None,
        },
        "pca_curve": [float(x) for x in cumulative[::4]],
        "random_cosine_sample": [float(x) for x in random_cos[:2000]],
        "relevant_cosine_sample": [float(x) for x in rel_cos[:2000]],
        "seed": SEED,
    }
    write_json(RESULTS / "embedding_analysis.json", report)
    log("DONE embedding analysis")


if __name__ == "__main__":
    main()
