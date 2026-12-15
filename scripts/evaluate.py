import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import MODEL_NAME, SEED
from src.embeddings import encode_batch, format_query, load_encoder
from src.optimization import load_pca, project
from src.evaluation import ann_recall_at_k, mean_metric, mrr_at_k, ndcg_at_k, recall_at_k, summarize_times
from src.hardware import rss_mb, short_hardware, snapshot
from src.indexing import open_index, set_search_params
from src.paths import ART, EVAL, RESULTS, corpus_db, ensure_dirs
from src.resultsio import append_result
from src.retrieval import faiss_search, filter_hits
from src.textutil import clean_user_query

FTS_STOP = {
    "the", "and", "of", "to", "a", "in", "that", "is", "for", "it", "with",
    "as", "on", "at", "by", "this", "from", "or", "an", "be", "was", "were",
    "are", "but", "not", "his", "her", "their", "she", "he", "they", "you",
    "have", "has", "had", "who", "which", "when", "what", "into", "about",
}


def load_queries(split):
    path = EVAL / "queries" / f"track_a_{split}.jsonl"
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_works():
    return np.load(ART / "work_ids.npy")


def search_filtered(index, vector, k, row_id, work_id, works, extra=40):
    hits = faiss_search(index, vector, k + extra)
    return filter_hits(hits, k, exclude_rows={row_id}, work_of_row=works, exclude_works={work_id})


def raw_neighbors(index, vector, k, row_id, extra=20):
    hits = faiss_search(index, vector, k + extra)
    return [row for row, _ in hits if row != row_id][:k]


def fts_query(text):
    words = re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
    kept = []
    seen = set()
    for word in words:
        if len(word) < 3 or word in FTS_STOP or word in seen:
            continue
        seen.add(word)
        kept.append(word)
        if len(kept) >= 40:
            break
    if not kept:
        return None
    return " OR ".join(kept)


def bm25_hits(con, text, k, row_id, work_id, works):
    query = fts_query(text)
    if not query:
        return []
    try:
        rows = con.execute(
            "SELECT rowid - 1, bm25(books_fts) FROM books_fts WHERE books_fts MATCH ? ORDER BY bm25(books_fts) LIMIT ?",
            (query, k + 40),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    hits = [(int(row), -float(score)) for row, score in rows]
    return filter_hits(hits, k, exclude_rows={row_id}, work_of_row=works, exclude_works={work_id})


def query_text(con, row_id):
    row = con.execute("SELECT text_a FROM books WHERE row_id=?", (int(row_id),)).fetchone()
    if row and row[0]:
        return row[0]
    return ""


def relevant_works(query, works):
    if query.get("relevant_work_ids"):
        return [str(item) for item in query["relevant_work_ids"]]
    return [str(works[int(row)]) for row in query.get("relevant_row_ids") or []]


def score_ranking(queries, ranked_works, works):
    recalls10, recalls50, mrrs, ndcgs = [], [], [], []
    for query, ranked in zip(queries, ranked_works):
        rel = relevant_works(query, works)
        recalls10.append(recall_at_k(rel, ranked, 10))
        recalls50.append(recall_at_k(rel, ranked, 50))
        mrrs.append(mrr_at_k(rel, ranked, 10))
        ndcgs.append(ndcg_at_k(rel, ranked, 10))
    return {
        "quality_recall_10": mean_metric(recalls10),
        "quality_recall_50": mean_metric(recalls50),
        "quality_mrr_10": mean_metric(mrrs),
        "quality_ndcg_10": mean_metric(ndcgs),
    }


def work_list(hits, works):
    return [str(works[row]) for row, _ in hits]


def evaluate_dense(args):
    queries = load_queries(args.split)
    if args.limit:
        queries = queries[: args.limit]
    works = load_works()
    emb = np.load(args.emb, mmap_mode="r")
    index = open_index(args.index)
    if args.ef:
        set_search_params(index, "efSearch", args.ef)
    if args.nprobe:
        set_search_params(index, "nprobe", args.nprobe)
    import faiss
    threads = snapshot().get("cpu_physical") or 4
    faiss.omp_set_num_threads(int(threads))
    ranked = []
    exact_ranked_rows = []
    ann_ranked_rows = []
    exact_index = open_index(args.exact_index) if args.exact_index else None
    k_sem = 50
    k_ann = 100
    for query in queries:
        row_id = int(query["row_id"])
        vector = np.asarray(emb[row_id], dtype=np.float32)
        hits = search_filtered(index, vector, k_sem, row_id, query["work_id"], works)
        ranked.append(work_list(hits, works))
        if exact_index is not None:
            ann_ranked_rows.append(raw_neighbors(index, vector, k_ann, row_id))
            exact_ranked_rows.append(raw_neighbors(exact_index, vector, k_ann, row_id))
    metrics = score_ranking(queries, ranked, works)
    ann10 = ann100 = None
    if exact_ranked_rows:
        ann10 = mean_metric(ann_recall_at_k(e, a, 10) for e, a in zip(exact_ranked_rows, ann_ranked_rows))
        ann100 = mean_metric(ann_recall_at_k(e, a, 100) for e, a in zip(exact_ranked_rows, ann_ranked_rows))
    hw = snapshot()
    record = {
        "experiment_id": args.experiment_id,
        "dataset_version": "goodreads-work-v1",
        "corpus_size": int(emb.shape[0]),
        "query_split": args.split,
        "query_count": len(queries),
        "model": args.model,
        "representation": args.representation,
        "embedding_dimension": int(emb.shape[1]),
        "index_type": args.index_type,
        "hyperparameters": args.hyperparameters,
        "hardware": short_hardware(hw),
        "track": "A",
        "ann_recall_10": ann10,
        "ann_recall_100": ann100,
        "rss_mb": rss_mb(),
        "index_size_mb": round(Path(args.index).stat().st_size / 1e6, 1) if Path(args.index).exists() else "",
        "status": "ok",
        "seed": SEED,
        "threads": threads,
    }
    record.update(metrics)
    append_result(record)
    out = RESULTS / "runs" / f"{args.experiment_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


def evaluate_bm25(args):
    queries = load_queries(args.split)
    if args.limit:
        queries = queries[: args.limit]
    works = load_works()
    con = sqlite3.connect(corpus_db())
    ranked = []
    for query in queries:
        text = query_text(con, query["row_id"])
        hits = bm25_hits(con, text, 50, int(query["row_id"]), query["work_id"], works)
        ranked.append(work_list(hits, works))
    metrics = score_ranking(queries, ranked, works)
    n = con.execute("SELECT count(*) FROM books").fetchone()[0]
    hw = snapshot()
    record = {
        "experiment_id": args.experiment_id or f"bm25_{args.split}",
        "dataset_version": "goodreads-work-v1",
        "corpus_size": int(n),
        "query_split": args.split,
        "query_count": len(queries),
        "model": "sqlite-fts5-bm25",
        "representation": args.representation,
        "embedding_dimension": 0,
        "index_type": "BM25",
        "hyperparameters": "porter unicode61, OR of 40 content words",
        "hardware": short_hardware(hw),
        "track": "A",
        "rss_mb": rss_mb(),
        "status": "ok",
        "seed": SEED,
    }
    record.update(metrics)
    append_result(record)
    print(json.dumps(record, indent=2))


_PCA_BUNDLE = None


def fit_index(vector, index):
    global _PCA_BUNDLE
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    dim = int(index.d)
    if vector.shape[-1] == dim:
        return vector, 0.0
    if _PCA_BUNDLE is None:
        _PCA_BUNDLE = load_pca(ART / "pca_384.npz")
    if _PCA_BUNDLE["components"].shape[0] < dim:
        raise SystemExit(f"PCA has {_PCA_BUNDLE['components'].shape[0]} components, index wants {dim}")
    started = time.perf_counter()
    projected = project(vector.reshape(1, -1), _PCA_BUNDLE["mean"], _PCA_BUNDLE["components"][:dim])[0]
    return projected, time.perf_counter() - started


def measure_latency(args):
    queries = load_queries("dev")[: args.latency_n]
    emb = np.load(args.emb, mmap_mode="r")
    index = open_index(args.index)
    if args.ef:
        set_search_params(index, "efSearch", args.ef)
    if args.nprobe:
        set_search_params(index, "nprobe", args.nprobe)
    import faiss
    faiss.omp_set_num_threads(int(snapshot().get("cpu_physical") or 4))
    con = sqlite3.connect(corpus_db())
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = load_encoder(device, fp16=False, model_name=args.model)
    import torch
    warmup = min(20, len(queries))
    for query in queries[:warmup]:
        vector, _ = fit_index(np.asarray(emb[int(query["row_id"])], dtype=np.float32), index)
        faiss_search(index, vector, 10)
        encode_batch(model, [format_query(query_text(con, query["row_id"])[:180], args.model)], 1)
    search_times = []
    encode_times = []
    project_times = []
    e2e_times = []
    for query in queries:
        stored, project_stored = fit_index(np.asarray(emb[int(query["row_id"])], dtype=np.float32), index)
        t0 = time.perf_counter()
        faiss_search(index, stored, 10)
        search_times.append(time.perf_counter() - t0)
        title = con.execute("SELECT title FROM books WHERE row_id=?", (int(query["row_id"]),)).fetchone()[0]
        short = format_query(clean_user_query(title)[:180], args.model)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        encoded = encode_batch(model, [short], 1)
        if device == "cuda":
            torch.cuda.synchronize()
        encode_times.append(time.perf_counter() - t1)
        projected, project_s = fit_index(encoded[0], index)
        project_times.append(project_s)
        t2 = time.perf_counter()
        hits = faiss_search(index, projected, 10)
        if hits:
            ids = [row for row, _ in hits[:10]]
            con.execute(
                f"SELECT title FROM books WHERE row_id IN ({','.join('?' for _ in ids)})",
                ids,
            ).fetchall()
        e2e_times.append((time.perf_counter() - t2) + encode_times[-1] + project_s)
    search = summarize_times(search_times)
    encode = summarize_times(encode_times)
    project_ms = summarize_times(project_times)
    e2e = summarize_times(e2e_times)
    record = {
        "experiment_id": args.experiment_id if str(args.experiment_id).endswith("_latency") else (args.experiment_id or args.index_type) + "_latency",
        "dataset_version": "goodreads-work-v1",
        "corpus_size": int(emb.shape[0]),
        "query_split": "dev",
        "query_count": len(queries),
        "model": args.model,
        "representation": args.representation,
        "embedding_dimension": int(emb.shape[1]),
        "index_type": args.index_type,
        "hyperparameters": args.hyperparameters,
        "hardware": short_hardware(snapshot()),
        "track": "latency",
        "latency_mean_ms": search["mean_ms"],
        "latency_p50_ms": search["p50_ms"],
        "latency_p95_ms": search["p95_ms"],
        "latency_qps": search["qps"],
        "encode_mean_ms": encode["mean_ms"],
        "search_mean_ms": search["mean_ms"],
        "e2e_mean_ms": e2e["mean_ms"],
        "index_size_mb": round(Path(args.index).stat().st_size / 1e6, 1) if Path(args.index).exists() else "",
        "rss_mb": rss_mb(),
        "status": "ok",
        "seed": SEED,
        "latency_detail": {"search": search, "encode_short": encode, "project": project_ms, "e2e": e2e},
    }
    append_result(record)
    print(json.dumps(record, indent=2, default=str))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dense", "bm25", "latency"], default="dense")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", default=str(ART / "indexes" / "flat.faiss"))
    parser.add_argument("--exact-index", default="")
    parser.add_argument("--emb", default=str(ART / "emb_384.npy"))
    parser.add_argument("--index-type", default="IndexFlatIP")
    parser.add_argument("--experiment-id", default="")
    parser.add_argument("--hyperparameters", default="")
    parser.add_argument("--representation", default="title_description")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--ef", type=int, default=0)
    parser.add_argument("--nprobe", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--latency-n", type=int, default=150)
    args = parser.parse_args()
    ensure_dirs()
    if not args.experiment_id:
        args.experiment_id = f"{args.index_type}_{args.split}"
    if args.mode == "bm25":
        evaluate_bm25(args)
    elif args.mode == "latency":
        measure_latency(args)
    else:
        evaluate_dense(args)


if __name__ == "__main__":
    main()
