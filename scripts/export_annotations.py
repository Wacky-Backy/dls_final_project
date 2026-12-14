import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import MODEL_NAME, SEED
from src.embeddings import encode_batch, load_encoder
from src.indexing import open_index, set_search_params
from src.paths import ART, EVAL, corpus_db, ensure_dirs
from src.retrieval import faiss_search, filter_hits


def load_mood():
    path = EVAL / "queries" / "mood_queries.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def meta_for(con, row_id):
    return con.execute(
        "SELECT book_id, work_id, title, description FROM books WHERE row_id=?",
        (int(row_id),),
    ).fetchone()


def main():
    ensure_dirs()
    flat_path = ART / "indexes" / "flat.faiss"
    hnsw_path = ART / "indexes" / "hnsw_m32.faiss"
    if not flat_path.exists():
        raise SystemExit("flat index is required before exporting the annotation pool")
    queries = load_mood()
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = load_encoder(device, fp16=False)
    texts = [row["query"] for row in queries]
    vectors = encode_batch(model, texts, 16)
    flat = open_index(flat_path)
    hnsw = open_index(hnsw_path) if hnsw_path.exists() else None
    if hnsw is not None:
        set_search_params(hnsw, "efSearch", 128)
    con = sqlite3.connect(corpus_db())
    works = np.load(ART / "work_ids.npy") if (ART / "work_ids.npy").exists() else None
    pool_path = EVAL / "annotations" / "track_b_pool.csv"
    key_path = EVAL / "annotations" / "track_b_pool_key.json"
    key = []
    rng = np.random.default_rng(SEED)
    with pool_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["query_id", "query", "candidate_id", "title", "description", "relevance", "annotation_comment"],
        )
        writer.writeheader()
        for query, vector in zip(queries, vectors):
            methods = {"flat": faiss_search(flat, vector, 10)}
            if hnsw is not None:
                methods["hnsw"] = faiss_search(hnsw, vector, 10)
            seen = set()
            candidates = []
            for method, hits in methods.items():
                filtered = filter_hits(hits, 10, work_of_row=works)
                for rank, (row, score) in enumerate(filtered, start=1):
                    book_id, work_id, title, description = meta_for(con, row)
                    key.append({
                        "query_id": query["query_id"],
                        "split": query["split"],
                        "method": method,
                        "rank": rank,
                        "row_id": int(row),
                        "candidate_id": book_id,
                        "work_id": work_id,
                        "score": score,
                        "model": MODEL_NAME,
                    })
                    if book_id in seen:
                        continue
                    seen.add(book_id)
                    candidates.append((book_id, title, description or ""))
            order = rng.permutation(len(candidates))
            for idx in order:
                book_id, title, description = candidates[int(idx)]
                writer.writerow({
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "candidate_id": book_id,
                    "title": title,
                    "description": description[:700],
                    "relevance": "",
                    "annotation_comment": "",
                })
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"wrote {pool_path}")
    print("Do not fill relevance automatically. Leave track_b_pool_key.json unread until labeling is finished.")


if __name__ == "__main__":
    main()
