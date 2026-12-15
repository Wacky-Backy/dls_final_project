import json
import sqlite3
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import MODEL_NAME, SEED
from src.embeddings import encode_batch, load_encoder
from src.evaluation import mean_metric, mrr_at_k, ndcg_at_k, recall_at_k, summarize_times
from src.hardware import rss_mb, short_hardware, snapshot
from src.indexing import open_index
from src.paths import ART, EVAL, RESULTS, corpus_db, ensure_dirs
from src.resultsio import append_result
from src.retrieval import faiss_search, filter_hits


def module_bytes(module):
    total = 0
    for tensor in list(module.parameters()) + list(module.buffers()):
        total += tensor.numel() * tensor.element_size()
    return total


def query_text(con, row_id):
    row = con.execute("SELECT text_a FROM books WHERE row_id=?", (int(row_id),)).fetchone()
    return row[0] if row and row[0] else ""


def relevant_works(query, works):
    if query.get("relevant_work_ids"):
        return [str(item) for item in query["relevant_work_ids"]]
    return [str(works[int(row)]) for row in query.get("relevant_row_ids") or []]


def score(queries, ranked, works):
    pairs = [(relevant_works(query, works), ranked) for query, ranked in zip(queries, ranked)]
    return {
        "quality_recall_10": mean_metric(recall_at_k(rel, ranked, 10) for rel, ranked in pairs),
        "quality_recall_50": mean_metric(recall_at_k(rel, ranked, 50) for rel, ranked in pairs),
        "quality_mrr_10": mean_metric(mrr_at_k(rel, ranked, 10) for rel, ranked in pairs),
        "quality_ndcg_10": mean_metric(ndcg_at_k(rel, ranked, 10) for rel, ranked in pairs),
    }


def main():
    ensure_dirs()
    report = {"status": "blocked", "model": MODEL_NAME, "seed": SEED, "hardware": snapshot()}
    try:
        import torch
        from src.optimization import quantize_transformer

        torch.set_num_threads(int(report["hardware"].get("cpu_physical") or 4))
        queries = []
        with (EVAL / "queries" / "track_a_test.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    queries.append(json.loads(line))
        if len(queries) > 1000:
            queries = queries[:1000]
        con = sqlite3.connect(corpus_db())
        texts = [query_text(con, q["row_id"]) for q in queries]
        works = np.load(ART / "work_ids.npy")
        index = open_index(ART / "indexes" / "flat.faiss")
        fp32 = load_encoder("cpu", fp16=False)
        before = module_bytes(fp32)
        t0 = time.perf_counter()
        fp32_emb = encode_batch(fp32, texts, 16)
        fp32_time = time.perf_counter() - t0
        quantize_transformer(fp32)
        after = module_bytes(fp32)
        report["quant_engine"] = getattr(fp32, "bookmood_quant_engine", None)
        report["quantized_modules"] = int(getattr(fp32, "bookmood_quant_modules", 0))
        t1 = time.perf_counter()
        int8_emb = encode_batch(fp32, texts, 16)
        int8_time = time.perf_counter() - t1
        cos = np.sum(fp32_emb * int8_emb, axis=1)
        stored = np.load(ART / "emb_384.npy", mmap_mode="r")
        stored_rows = np.asarray([stored[int(q["row_id"])] for q in queries], dtype=np.float32)
        stored_rows = stored_rows / np.maximum(np.linalg.norm(stored_rows, axis=1, keepdims=True), 1e-12)
        drift = np.sum(fp32_emb * stored_rows, axis=1)

        def rank(emb):
            ranked = []
            for query, vector in zip(queries, emb):
                hits = filter_hits(
                    faiss_search(index, vector, 80),
                    50,
                    exclude_rows={int(query["row_id"])},
                    work_of_row=works,
                    exclude_works={query["work_id"]},
                )
                ranked.append([str(works[row]) for row, _ in hits])
            return ranked

        single = texts[0][:180]
        fp32_lat = []
        int8_lat = []
        for _ in range(30):
            s = time.perf_counter()
            encode_batch(fp32, [single], 1)
            int8_lat.append(time.perf_counter() - s)
        # модель уже INT8, для второй серии заново грузим FP32
        fresh = load_encoder("cpu", fp16=False)
        for _ in range(30):
            s = time.perf_counter()
            encode_batch(fresh, [single], 1)
            fp32_lat.append(time.perf_counter() - s)
        fp32_metrics = score(queries, rank(fp32_emb), works)
        int8_metrics = score(queries, rank(int8_emb), works)
        report.update({
            "status": "ok",
            "queries": len(queries),
            "note": "Квантуется только кодировщик запроса. Корпус и индекс остаются FP32.",
            "fp32_param_bytes": before,
            "int8_param_bytes": after,
            "cosine_fp32_vs_int8_mean": float(cos.mean()),
            "cosine_fp32_vs_int8_min": float(cos.min()),
            "cosine_cpu_fp32_vs_stored_mean": float(drift.mean()),
            "fp32_batch_s": fp32_time,
            "int8_batch_s": int8_time,
            "fp32_single_ms": summarize_times(fp32_lat),
            "int8_single_ms": summarize_times(int8_lat),
            "fp32_metrics": fp32_metrics,
            "int8_metrics": int8_metrics,
            "rss_mb": rss_mb(),
        })
        for name, metrics, lat in (
            ("query_fp32_cpu", fp32_metrics, summarize_times(fp32_lat)),
            ("query_int8_cpu", int8_metrics, summarize_times(int8_lat)),
        ):
            record = {
                "experiment_id": name + "_v2_trackA_test",
                "dataset_version": "goodreads-work-v1",
                "corpus_size": int(stored.shape[0]),
                "query_split": "test",
                "query_count": len(queries),
                "model": MODEL_NAME,
                "representation": "title_description",
                "embedding_dimension": 384,
                "index_type": "IndexFlatIP",
                "hyperparameters": name,
                "hardware": short_hardware(report["hardware"]),
                "track": "A-quant",
                "encode_mean_ms": lat.get("mean_ms"),
                "rss_mb": rss_mb(),
                "status": "ok",
                "seed": SEED,
            }
            record.update(metrics)
            append_result(record)
    except Exception:
        report["traceback"] = traceback.format_exc()
        print(report["traceback"])
    # Исторический quantization.json не перезаписывается: тот прогон не заменил Linear.
    (RESULTS / "quantization_rerun.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(report["status"])


if __name__ == "__main__":
    main()
