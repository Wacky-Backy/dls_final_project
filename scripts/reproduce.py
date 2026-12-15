#!/usr/bin/env python3
"""Повторный запуск. Уже посчитанные файлы не переписывает."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.paths import ART, DATA, RESULTS, corpus_db


def run(cmd):
    print(" ", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def have(path):
    path = Path(path)
    return path.exists() and path.stat().st_size > 0


def smoke():
    run([sys.executable, "-m", "pytest", "-q"])
    db = corpus_db()
    if not db.exists():
        print(f"smoke: корпуса нет ({db}). Поиск по 520000 книгам здесь не проверялся.")
        return
    import sqlite3
    con = sqlite3.connect(db)
    n = con.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    print(f"smoke: books={n}")
    flat = ART / "indexes" / "flat.faiss"
    if not flat.exists():
        print("smoke: плоского индекса нет, поиск не запускался.")
        return
    import faiss
    import numpy as np
    index = faiss.read_index(str(flat))
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    if index.ntotal != n or emb.shape[0] != n:
        raise SystemExit(f"размер не сходится: books={n} index={index.ntotal} emb={emb.shape[0]}")
    row = int(con.execute("SELECT row_id FROM books ORDER BY row_id LIMIT 1").fetchone()[0])
    hits = index.search(np.asarray(emb[row], dtype=np.float32).reshape(1, -1), 1)
    top = int(hits[1][0][0])
    print(f"smoke: index={index.ntotal} dim={index.d} self_row={row} top={top} score={float(hits[0][0][0]):.4f}")
    if top != row:
        print("smoke: ближайший вектор не эта строка. Смотрите scripts/find_self_miss.py, у двух книг может совпасть текст.")


def evaluate():
    flat = ART / "indexes" / "flat.faiss"
    hnsw = ART / "indexes" / "hnsw_m32.faiss"
    if not flat.exists() or not hnsw.exists():
        raise SystemExit("нет готовых индексов, evaluate нечего пересчитывать")
    py = sys.executable
    common = [py, "scripts/evaluate.py", "--mode", "dense"]
    run(common + ["--split", "test", "--index", str(flat), "--index-type", "IndexFlatIP",
                  "--experiment-id", "flat_trackA_test_rerun", "--hyperparameters", "exact"])
    run(common + ["--split", "dev", "--index", str(hnsw), "--exact-index", str(flat),
                  "--index-type", "HNSW", "--ef", "128",
                  "--experiment-id", "hnsw_m32_ef128_dev_rerun",
                  "--hyperparameters", "M=32 efConstruction=80 efSearch=128"])
    if (ART / "indexes" / "flat_tags.faiss").exists():
        run(common + ["--split", "test", "--emb", str(ART / "emb_384_tags.npy"),
                      "--index", str(ART / "indexes" / "flat_tags.faiss"),
                      "--index-type", "IndexFlatIP", "--representation", "title_description_tags",
                      "--experiment-id", "tags_flat_trackA_test_rerun",
                      "--hyperparameters", "text_b exact"])
    run([py, "scripts/make_figures.py"])


def full():
    raw = DATA / "raw" / "goodreads_books.json.gz"
    if not have(raw):
        run([sys.executable, "scripts/download_data.py"])
    else:
        print("full: дамп уже на месте, скачивание пропущено")
    if not corpus_db().exists():
        run([sys.executable, "scripts/prepare_corpus.py"])
    else:
        print("full: books.sqlite уже есть, подготовка пропущена")
    if not have(ART / "emb_384.npy"):
        run([sys.executable, "scripts/encode_corpus.py", "--kind", "a", "--batch-size", "64", "--fp16"])
    else:
        print("full: emb_384.npy уже есть")
    if not have(ART / "indexes" / "flat.faiss"):
        run([sys.executable, "scripts/build_indexes.py", "--kind", "flat"])
    if not have(ART / "indexes" / "hnsw_m32.faiss"):
        run([sys.executable, "scripts/build_indexes.py", "--kind", "hnsw", "--M", "32", "--ef-construction", "80"])
    evaluate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["smoke", "full", "evaluate"])
    args = parser.parse_args()
    if args.mode == "smoke":
        smoke()
    elif args.mode == "evaluate":
        evaluate()
    else:
        full()


if __name__ == "__main__":
    main()
