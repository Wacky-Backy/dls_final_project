import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.hardware import rss_mb, snapshot
from src.indexing import IVFIndex, build_flat, build_fts, build_hnsw, build_ivf, build_ivfpq
from src.paths import ART, ensure_dirs, corpus_db
from src.resultsio import write_json


def save_work_ids(con):
    names = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    table = "books" if "books" in names else "corpus"
    n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    works = np.empty(n, dtype="U24")
    for row_id, work_id in con.execute(f"SELECT row_id, work_id FROM {table} ORDER BY row_id"):
        works[int(row_id)] = str(work_id)
    path = ART / "work_ids.npy"
    np.save(path, works)
    return path, n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", required=True, choices=["flat", "hnsw", "fts", "ivf", "ivfpq", "numpy-ivf", "meta"])
    parser.add_argument("--emb", default="")
    parser.add_argument("--M", type=int, default=32)
    parser.add_argument("--ef-construction", type=int, default=80)
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--pq-m", type=int, default=48)
    parser.add_argument("--nbits", type=int, default=8)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    ensure_dirs()
    con = sqlite3.connect(corpus_db())
    save_work_ids(con)
    emb = Path(args.emb) if args.emb else ART / "emb_384.npy"
    suffix = f"_{args.tag}" if args.tag else ""
    out_dir = ART / "indexes"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.kind == "meta":
        print("work ids saved")
        return
    if args.kind == "fts":
        info = build_fts(corpus_db())
        info["hardware"] = snapshot()
        info["rss_mb"] = rss_mb()
        write_json(out_dir / "bm25.json", info)
        print(json.dumps(info))
        return
    if not emb.exists():
        raise SystemExit(f"missing embeddings {emb}")
    if args.kind == "numpy-ivf":
        mm = np.load(emb, mmap_mode="r")
        index = IVFIndex(nlist=args.nlist, seed=42)
        index.fit(mm, train_size=40_000)
        out = out_dir / f"ivf_nlist{args.nlist}{suffix}.npz"
        index.save(out)
        info = {
            "n": int(mm.shape[0]),
            "dim": int(mm.shape[1]),
            "index_type": "numpy-ivf",
            "nlist": int(index.nlist),
        }
    elif args.kind == "flat":
        out = out_dir / f"flat{suffix}.faiss"
        info = build_flat(emb, out)
    elif args.kind == "hnsw":
        out = out_dir / f"hnsw_m{args.M}{suffix}.faiss"
        info = build_hnsw(emb, out, M=args.M, ef_construction=args.ef_construction)
    elif args.kind == "ivfpq":
        out = out_dir / f"ivfpq_n{args.nlist}_m{args.pq_m}{suffix}.faiss"
        info = build_ivfpq(emb, out, nlist=args.nlist, m=args.pq_m, nbits=args.nbits)
    else:
        out = out_dir / f"ivf_n{args.nlist}{suffix}.faiss"
        info = build_ivf(emb, out, nlist=args.nlist)
    info["path"] = str(out)
    info["emb"] = str(emb)
    info["hardware"] = snapshot()
    info["rss_mb"] = rss_mb()
    write_json(out.with_suffix(".json"), info)
    print(json.dumps({k: info[k] for k in info if k != "hardware"}))


if __name__ == "__main__":
    main()
