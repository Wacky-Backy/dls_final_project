#!/usr/bin/env python3
"""Exact и HNSW на вложенных подвыборках эмбеддингов. Нейросеть заново не считается.

Подвыборки вложены: 50k внутри 100k внутри 250k внутри 520k, seed 42.
Это измерение, а не доказательство асимптотики.
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import load_queries
from src.constants import SEED
from src.evaluation import ann_recall_at_k, mean_metric, summarize_times
from src.hardware import memory_report, rss_mb
from src.paths import ART, RESULTS
from src.resultsio import append_result
from src.retrieval import faiss_search


SIZES = (50_000, 100_000, 250_000, 520_000)


def gather(emb, ids, step=20_000):
    chunks = []
    for begin in range(0, len(ids), step):
        part = ids[begin:begin + step]
        chunks.append(np.asarray(emb[part], dtype=np.float32))
    return np.ascontiguousarray(np.vstack(chunks))


def build_flat(vectors):
    import faiss
    index = faiss.IndexFlatIP(vectors.shape[1])
    started = time.perf_counter()
    index.add(vectors)
    return index, time.perf_counter() - started


def build_hnsw(vectors):
    import faiss
    index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 80
    index.hnsw.efSearch = 128
    started = time.perf_counter()
    step = 50_000
    for begin in range(0, len(vectors), step):
        index.add(vectors[begin:begin + step])
    return index, time.perf_counter() - started


def search_ids(index, vector, k, banned):
    hits = faiss_search(index, vector, k + 5)
    return [row for row, _ in hits if row not in banned][:k]


def bench(index, vectors, query_pos, n=150):
    import faiss
    faiss.omp_set_num_threads(6)
    positions = query_pos[:n]
    for pos in positions[:20]:
        faiss_search(index, vectors[pos], 10)
    times = []
    for pos in positions:
        t0 = time.perf_counter()
        faiss_search(index, vectors[pos], 10)
        times.append(time.perf_counter() - t0)
    summary = summarize_times(times)
    return summary


def ann_of(exact, approx, vectors, query_pos):
    scores = []
    for pos in query_pos:
        banned = {int(pos)}
        gold = search_ids(exact, vectors[pos], 10, banned)
        pred = search_ids(approx, vectors[pos], 10, banned)
        scores.append(ann_recall_at_k(gold, pred, 10))
    return mean_metric(scores)


def main():
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    n_all = int(emb.shape[0])
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_all)
    queries = load_queries("dev")
    report = {"seed": SEED, "note": "Вложенные префиксы перестановки seed 42. Полный корпус — последний размер. Цифры не доказывают асимптотику HNSW.", "sizes": []}
    out_dir = ART / "indexes"
    id_path = RESULTS / "scale_ids_seed42.json"
    id_path.write_text(json.dumps({"seed": SEED, "order_head": [int(x) for x in order[:1000]]}), encoding="utf-8")
    for size in SIZES:
        ids = np.sort(order[:size])
        pos = {int(row): i for i, row in enumerate(ids)}
        vectors = gather(emb, ids)
        query_pos = [pos[int(q["row_id"])] for q in queries if int(q["row_id"]) in pos][:150]
        if len(query_pos) < 30:
            raise SystemExit(f"too few dev queries inside subset {size}")
        flat, flat_s = build_flat(vectors)
        flat_path = out_dir / f"scale_{size}_flat.faiss"
        import faiss
        faiss.write_index(flat, str(flat_path))
        hnsw, hnsw_s = build_hnsw(vectors)
        hnsw_path = out_dir / f"scale_{size}_hnsw.faiss"
        faiss.write_index(hnsw, str(hnsw_path))
        gc.collect()
        flat_lat = bench(flat, vectors, query_pos)
        hnsw_lat = bench(hnsw, vectors, query_pos)
        recall = ann_of(flat, hnsw, vectors, query_pos)
        row = {
            "n": size,
            "queries": len(query_pos),
            "flat_build_s": flat_s,
            "hnsw_build_s": hnsw_s,
            "flat_bytes": flat_path.stat().st_size,
            "hnsw_bytes": hnsw_path.stat().st_size,
            "flat_p50_ms": flat_lat["p50_ms"],
            "flat_p95_ms": flat_lat["p95_ms"],
            "hnsw_p50_ms": hnsw_lat["p50_ms"],
            "hnsw_p95_ms": hnsw_lat["p95_ms"],
            "ann_recall_10": recall,
            "rss_mb": rss_mb(),
            "memory": memory_report(),
        }
        report["sizes"].append(row)
        for kind, build_s, path, lat in (
            ("scale-flat", flat_s, flat_path, flat_lat),
            ("scale-hnsw", hnsw_s, hnsw_path, hnsw_lat),
        ):
            append_result({
                "experiment_id": f"{kind}_{size}",
                "corpus_size": size,
                "query_split": "dev",
                "query_count": len(query_pos),
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "representation": "title_description",
                "embedding_dimension": 384,
                "index_type": "IndexFlatIP" if kind.endswith("flat") else "HNSW",
                "hyperparameters": "subset seed 42" if kind.endswith("flat") else "M=32 efConstruction=80 efSearch=128 subset seed 42",
                "track": "scale",
                "ann_recall_10": recall if kind.endswith("hnsw") else 1.0,
                "latency_p50_ms": lat["p50_ms"],
                "latency_p95_ms": lat["p95_ms"],
                "index_size_mb": round(path.stat().st_size / 1e6, 1),
                "build_time_s": build_s,
                "rss_mb": row["rss_mb"],
                "status": "ok",
                "seed": SEED,
                "note": "Вложенная подвыборка. RSS — процесс после построения этого размера, не чистый размер индекса.",
            })
        print(size, "flat_p50", round(flat_lat["p50_ms"], 3), "hnsw_p50", round(hnsw_lat["p50_ms"], 3), "ann", round(recall, 4), "hnsw_mb", round(hnsw_path.stat().st_size / 1e6, 1), flush=True)
        del flat, hnsw, vectors
        gc.collect()
    dest = RESULTS / "scalability.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SCALE_DONE", dest)


if __name__ == "__main__":
    main()
