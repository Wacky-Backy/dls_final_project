#!/usr/bin/env python3
"""Проверка поисковых функций приложения на полном корпусе.

Клики в браузере этот скрипт не делает. Он вызывает те же функции,
что вкладки «Подбор» и «Похожие книги».
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.streamlit_app import available_indexes, lookup, placeholder_ok, title_hits
from src.constants import MODEL_NAME
from src.embeddings import encode_batch, format_query, load_encoder
from src.indexing import open_index, set_search_params
from src.optimization import load_pca, project
from src.paths import ART, RESULTS, corpus_db
from src.retrieval import filter_hits, faiss_search
from src.textutil import clean_user_query


QUERY = "A quiet melancholic novel about grief and winter light."


def prepare(path):
    index = open_index(path)
    if hasattr(index, "hnsw"):
        set_search_params(index, "efSearch", 128)
    if "IVF" in type(index).__name__:
        set_search_params(index, "nprobe", 64)
    return index


def query_vector(name, mini, bge, pca):
    if "bge" in name:
        text = format_query(clean_user_query(QUERY), "BAAI/bge-small-en-v1.5")
        vector = encode_batch(bge, [text], 1)[0]
        prefixed = text.startswith("Represent this sentence")
    else:
        vector = encode_batch(mini, [clean_user_query(QUERY)], 1)[0]
        prefixed = False
    return vector, prefixed


def main():
    report = {"corpus": 0, "placeholder": placeholder_ok(), "empty_query": clean_user_query("   ") == "", "indexes": []}
    con = sqlite3.connect(corpus_db())
    con.row_factory = sqlite3.Row
    report["corpus"] = int(con.execute("SELECT COUNT(*) FROM books").fetchone()[0])
    if report["corpus"] < 520000:
        raise SystemExit(f"corpus {report['corpus']} is below 520000")
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    mini = load_encoder(device, fp16=False, model_name=MODEL_NAME)
    bge_dir = ROOT / "models" / "bge-small-en-v1.5"
    bge = load_encoder(device, fp16=False, model_name=str(bge_dir) if bge_dir.exists() else "BAAI/bge-small-en-v1.5")
    pca = load_pca(ART / "pca_384.npz")
    works = np.load(ART / "work_ids.npy")
    sample = con.execute(
        "SELECT row_id, title, work_id FROM books WHERE length(title) > 12 ORDER BY row_id LIMIT 1"
    ).fetchone()
    words = [part for part in sample["title"].split() if part.isalnum()][:2]
    title_query = " ".join(words)
    for path in available_indexes():
        row = {"name": path.name, "bytes": path.stat().st_size}
        index = None
        try:
            index = prepare(path)
            row["ntotal"] = int(index.ntotal)
            row["dim"] = int(index.d)
            vector, prefixed = query_vector(path.name, mini, bge, pca)
            row["bge_prefix"] = prefixed
            if vector.shape[-1] != index.d:
                if pca["components"].shape[0] < index.d:
                    raise RuntimeError(f"no pca for dim {index.d}")
                vector = project(vector.reshape(1, -1), pca["mean"], pca["components"][:index.d])[0]
                row["projected"] = True
            hits = filter_hits(faiss_search(index, vector, 20), 10, work_of_row=works)
            books = lookup(con, [item for item, _ in hits])
            row["hits"] = len(books)
            row["titles"] = [book["title"] for book in books[:3]]
            row["blank_title"] = any(not (book["title"] or "").strip() for book in books)
            try:
                restored = np.asarray(index.reconstruct(int(sample["row_id"])), dtype=np.float32)
                near = filter_hits(
                    faiss_search(index, restored, 15),
                    10,
                    exclude_rows={int(sample["row_id"])},
                    work_of_row=works,
                    exclude_works={str(sample["work_id"])},
                )
                row["similar_hits"] = len(near)
                row["similar_kept_self"] = int(sample["row_id"]) in {item for item, _ in near}
            except Exception as exc:
                row["similar_error"] = type(exc).__name__
            found = title_hits(con, title_query)
            row["title_lookup"] = len(found)
            row["status"] = "ok" if row["ntotal"] == report["corpus"] and row["hits"] == 10 and not row["blank_title"] else "check"
            if "bge" in path.name and not prefixed:
                row["status"] = "check"
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {exc}"
        report["indexes"].append(row)
        print(row["name"], row.get("status"), row.get("ntotal"), row.get("hits"), row.get("error", ""), flush=True)
        if index is not None:
            del index
    missing = con.execute("SELECT image_url FROM books WHERE image_url IS NULL OR image_url = '' LIMIT 1").fetchone()
    report["missing_cover_row"] = missing is not None
    dest = RESULTS / "app_smoke.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    bad = [row for row in report["indexes"] if row.get("status") != "ok" or row.get("similar_kept_self")]
    print("SMOKE_APP_DONE", dest, "bad", len(bad))
    if bad or not report["placeholder"] or not report["empty_query"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
