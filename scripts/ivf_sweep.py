#!/usr/bin/env python3
"""Сетка nprobe на dev для IVF-Flat и IVF-PQ. Для PQ отдельно считается exact rescore top-100."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import load_queries, load_works, raw_neighbors, score_ranking, work_list
from src.constants import MODEL_NAME, SEED
from src.evaluation import ann_recall_at_k, mean_metric
from src.hardware import rss_mb, short_hardware, snapshot
from src.indexing import open_index, set_search_params
from src.paths import ART
from src.resultsio import append_result
from src.retrieval import faiss_search, filter_hits


NPROBES = (8, 16, 32, 64)


def rescore(vector, hits, emb, k):
    if not hits:
        return []
    ids = np.asarray([row for row, _ in hits], dtype=np.int64)
    scores = np.asarray(emb[ids], dtype=np.float32) @ np.asarray(vector, dtype=np.float32)
    order = np.argsort(-scores)
    return [(int(ids[i]), float(scores[i])) for i in order[:k]]


def evaluate_one(index, emb, queries, works, gold_rows, nprobe, do_rescore):
    set_search_params(index, "nprobe", nprobe)
    ranked = []
    ann_rows = []
    rescored_ranked = []
    rescored_ann = []
    for query, gold in zip(queries, gold_rows):
        row_id = int(query["row_id"])
        vector = np.asarray(emb[row_id], dtype=np.float32)
        hits = faiss_search(index, vector, 140)
        filtered = filter_hits(hits, 50, exclude_rows={row_id}, work_of_row=works, exclude_works={str(query["work_id"])})
        ranked.append(work_list(filtered, works))
        approx = [row for row, _ in hits if row != row_id][:100]
        ann_rows.append(approx)
        if do_rescore:
            ordered = rescore(vector, [(row, score) for row, score in hits if row != row_id][:100], emb, 100)
            kept = filter_hits(ordered, 50, exclude_rows={row_id}, work_of_row=works, exclude_works={str(query["work_id"])})
            rescored_ranked.append(work_list(kept, works))
            rescored_ann.append([row for row, _ in ordered])
    exact_rows = gold_rows
    metrics = score_ranking(queries, ranked, works)
    metrics["ann_recall_10"] = mean_metric(ann_recall_at_k(e, a, 10) for e, a in zip(exact_rows, ann_rows))
    metrics["ann_recall_100"] = mean_metric(ann_recall_at_k(e, a, 100) for e, a in zip(exact_rows, ann_rows))
    extra = None
    if do_rescore:
        extra = score_ranking(queries, rescored_ranked, works)
        extra["ann_recall_10"] = mean_metric(ann_recall_at_k(e, a, 10) for e, a in zip(exact_rows, rescored_ann))
        extra["ann_recall_100"] = mean_metric(ann_recall_at_k(e, a, 100) for e, a in zip(exact_rows, rescored_ann))
    return metrics, extra


def write_record(index_type, path, nprobe, metrics, note, split, query_count):
    hw = snapshot()
    record = {
        "experiment_id": f"{index_type.lower()}_n1024_p{nprobe}_{split}",
        "dataset_version": "goodreads-work-v1",
        "corpus_size": 520000,
        "query_split": split,
        "query_count": query_count,
        "model": MODEL_NAME,
        "representation": "title_description",
        "embedding_dimension": 384,
        "index_type": index_type,
        "hyperparameters": f"nlist=1024 nprobe={nprobe}" + (" m=48 nbits=8" if "PQ" in index_type else ""),
        "hardware": short_hardware(hw),
        "track": "A",
        "index_size_mb": round(Path(path).stat().st_size / 1e6, 1),
        "rss_mb": rss_mb(),
        "status": "ok",
        "seed": SEED,
        "note": note,
    }
    record.update(metrics)
    append_result(record)
    print(index_type, nprobe, metrics.get("quality_ndcg_10"), metrics.get("ann_recall_10"), flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="dev")
    parser.add_argument("--nprobe", type=int, default=0)
    args = parser.parse_args()
    if args.split == "test" and not args.nprobe:
        raise SystemExit("test needs one nprobe chosen on dev")
    nprobes = (args.nprobe,) if args.nprobe else NPROBES
    queries = load_queries(args.split)
    works = load_works()
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    exact = open_index(ART / "indexes" / "flat.faiss")
    gold_rows = []
    for query in queries:
        row_id = int(query["row_id"])
        vector = np.asarray(emb[row_id], dtype=np.float32)
        gold_rows.append(raw_neighbors(exact, vector, 100, row_id))
    specs = (
        ("IVFFlat", ART / "indexes" / "ivf_n1024.faiss", False, "IVF-Flat, без rescore"),
        ("IVFPQ", ART / "indexes" / "ivfpq_n1024_m48.faiss", True, "IVF-PQ m=48 nbits=8"),
    )
    for index_type, path, do_rescore, note in specs:
        if not path.exists():
            raise SystemExit(f"missing {path}")
        index = open_index(path)
        for nprobe in nprobes:
            metrics, extra = evaluate_one(index, emb, queries, works, gold_rows, nprobe, do_rescore)
            write_record(index_type, path, nprobe, metrics, note, args.split, len(queries))
            if extra is not None:
                write_record("IVFPQ-rescore", path, nprobe, extra, "exact IP rescore top-100, полные векторы остаются в памяти", args.split, len(queries))
    print("IVF_SWEEP_DONE")


if __name__ == "__main__":
    main()
