#!/usr/bin/env python3
"""Один проход по замороженному control. Гиперпараметры здесь не выбираются.

Control не пересекается с dev и test. Если пересечение есть, скрипт останавливается
и ничего не записывает.
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import load_queries, load_works, query_text, score_ranking, search_filtered, work_list
from scripts.hybrid_eval import collect, score_fused
from scripts.quantize_onnx import OnnxEncoder
from src.constants import MODEL_NAME, SEED
from src.embeddings import load_encoder
from src.evaluation import ann_recall_at_k, mean_metric
from src.indexing import open_index, set_search_params
from src.optimization import load_pca, project
from src.paths import ART, RESULTS
from src.resultsio import append_result
def ids_of(split):
    return {int(row["row_id"]) for row in load_queries(split)}


def rows_of(index, vector, query, works, k=50):
    return search_filtered(index, vector, k, int(query["row_id"]), str(query["work_id"]), works)


def dump(name, queries, ranked_rows, works):
    path = RESULTS / "per_query" / f"{name}_control.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for query, hits in zip(queries, ranked_rows):
            rel = [str(works[int(row)]) for row in query.get("relevant_row_ids") or []]
            ranked = work_list(hits, works)
            from src.evaluation import ndcg_at_k, recall_at_k
            handle.write(json.dumps({
                "query_id": query["query_id"],
                "ndcg_10": ndcg_at_k(rel, ranked, 10),
                "recall_10": recall_at_k(rel, ranked, 10),
            }) + "\n")


def store(experiment_id, model, index_type, hyperparameters, metrics, ann=None, dim=384):
    record = {
        "experiment_id": experiment_id,
        "dataset_version": "goodreads-work-v1",
        "corpus_size": 520000,
        "query_split": "control",
        "query_count": 800,
        "model": model,
        "representation": "title_description",
        "embedding_dimension": dim,
        "index_type": index_type,
        "hyperparameters": hyperparameters,
        "track": "A-control",
        "status": "ok",
        "seed": SEED,
        "note": "Контроль заморожен до этой проверки. Параметры взяты с dev, заново не подбирались.",
    }
    if ann is not None:
        record["ann_recall_10"] = ann
    record.update(metrics)
    append_result(record)
    print(experiment_id, round(metrics["quality_ndcg_10"], 6), flush=True)


def ranked_from(index, vectors, queries, works):
    packed = []
    ann_scores = []
    for query, vector in zip(queries, vectors):
        hits = rows_of(index, vector, query, works, 50)
        packed.append(hits)
    return packed


def ann_against(exact_rows, approx_rows):
    scores = []
    for gold, pred in zip(exact_rows, approx_rows):
        scores.append(ann_recall_at_k(
            [row for row, _ in gold[:10]],
            [row for row, _ in pred[:10]],
            10,
        ))
    return mean_metric(scores)


def main():
    control = load_queries("control")
    if len(control) != 800:
        raise SystemExit(f"expected 800 control queries, found {len(control)}")
    overlap = ids_of("control") & (ids_of("dev") | ids_of("test"))
    if overlap:
        raise SystemExit(f"control overlaps dev/test: {len(overlap)}")
    works = load_works()
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    queries = control
    flat = open_index(ART / "indexes" / "flat.faiss")
    exact = ranked_from(flat, [np.asarray(emb[int(q["row_id"])], dtype=np.float32) for q in queries], queries, works)
    metrics = score_ranking(queries, [work_list(hits, works) for hits in exact], works)
    dump("minilm_exact", queries, exact, works)
    store("minilm_exact_control", MODEL_NAME, "IndexFlatIP", "exact", metrics)
    del flat

    hnsw = open_index(ART / "indexes" / "hnsw_m32.faiss")
    set_search_params(hnsw, "efSearch", 128)
    approx = ranked_from(hnsw, [np.asarray(emb[int(q["row_id"])], dtype=np.float32) for q in queries], queries, works)
    metrics = score_ranking(queries, [work_list(hits, works) for hits in approx], works)
    dump("hnsw_ef128", queries, approx, works)
    store("hnsw_ef128_control", MODEL_NAME, "HNSW", "M=32 efConstruction=80 efSearch=128", metrics, ann_against(exact, approx))
    del hnsw

    bge_emb = np.load(ART / "emb_bge_small_en_v15.npy", mmap_mode="r")
    bge_index = open_index(ART / "indexes" / "flat_bge.faiss")
    bge_rows = ranked_from(
        bge_index,
        [np.asarray(bge_emb[int(q["row_id"])], dtype=np.float32) for q in queries],
        queries,
        works,
    )
    metrics = score_ranking(queries, [work_list(hits, works) for hits in bge_rows], works)
    dump("bge_exact", queries, bge_rows, works)
    store("bge_exact_control", "BAAI/bge-small-en-v1.5", "IndexFlatIP", "exact stored document vectors", metrics)
    del bge_index, bge_rows

    pca = load_pca(ART / "pca_384.npz")
    for dim in (320, 256):
        vectors = [
            project(np.asarray(emb[int(q["row_id"])], dtype=np.float32).reshape(1, -1), pca["mean"], pca["components"][:dim])[0]
            for q in queries
        ]
        index = open_index(ART / "indexes" / f"flat_d{dim}.faiss")
        rows = ranked_from(index, vectors, queries, works)
        metrics = score_ranking(queries, [work_list(hits, works) for hits in rows], works)
        dump(f"pca{dim}_exact", queries, rows, works)
        store(f"pca{dim}_exact_control", MODEL_NAME, "IndexFlatIP", f"pca {dim}", metrics, dim=dim)
        del index

    for name, path, kind in (
        ("ivf_p64", ART / "indexes" / "ivf_n1024.faiss", "IVFFlat"),
        ("ivfpq_p64", ART / "indexes" / "ivfpq_n1024_m48.faiss", "IVFPQ"),
    ):
        index = open_index(path)
        set_search_params(index, "nprobe", 64)
        rows = ranked_from(index, [np.asarray(emb[int(q["row_id"])], dtype=np.float32) for q in queries], queries, works)
        metrics = score_ranking(queries, [work_list(hits, works) for hits in rows], works)
        dump(name, queries, rows, works)
        store(f"{name}_control", MODEL_NAME, kind, "nlist=1024 nprobe=64" + (" m=48 nbits=8" if "pq" in name else ""), metrics, ann_against(exact, rows))
        del index

    for tag, model_name, emb_path, index_path in (
        ("minilm", MODEL_NAME, ART / "emb_384.npy", ART / "indexes" / "flat.faiss"),
        ("bge", "BAAI/bge-small-en-v1.5", ART / "emb_bge_small_en_v15.npy", ART / "indexes" / "flat_bge.faiss"),
    ):
        packed, works_h = collect("control", emb_path, index_path, 0, 50)
        metrics = score_fused(packed, works_h, 50, 100)
        store(f"hybrid_{tag}_d50_k100_control", model_name, "RRF", "depth=50 rrf_k=100 chosen on dev", metrics)

    con = sqlite3.connect(__import__("src.paths", fromlist=["corpus_db"]).corpus_db())
    fresh = load_encoder("cpu", fp16=False)
    onnx = OnnxEncoder(ART / "onnx" / "minilm_int8.onnx", fresh.tokenizer)
    index = open_index(ART / "indexes" / "flat.faiss")
    rows = []
    for query in queries:
        vector = onnx.encode([query_text(con, query["row_id"])])[0]
        rows.append(rows_of(index, vector, query, works, 50))
    metrics = score_ranking(queries, [work_list(hits, works) for hits in rows], works)
    dump("int8_onnx", queries, rows, works)
    store("query_int8_onnx_control", MODEL_NAME, "IndexFlatIP", "onnx per-channel int8 query, fp32 corpus", metrics)
    print("CONTROL_DONE")


if __name__ == "__main__":
    main()
