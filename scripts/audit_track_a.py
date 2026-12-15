#!/usr/bin/env python3
"""Сверка идентификаторов, qrels и метрик трека A. Выборку запросов не меняет."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import mean_metric, mrr_at_k, ndcg_at_k, recall_at_k
from src.indexing import open_index
from src.optimization import load_pca, project
from src.paths import ART, EVAL, RESULTS, corpus_db
from src.retrieval import faiss_search, filter_hits


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def tag_set(text):
    if not text:
        return set()
    return {part.strip().lower() for part in str(text).split(",") if part.strip()}


def jaccard(a, b):
    if not a and not b:
        return None
    union = a | b
    if not union:
        return None
    return len(a & b) / len(union)


def main():
    con = sqlite3.connect(corpus_db())
    con.row_factory = sqlite3.Row
    emb = np.load(ART / "emb_384.npy", mmap_mode="r")
    works = np.load(ART / "work_ids.npy")
    n, dim = emb.shape
    report = {
        "emb_shape": [int(n), int(dim)],
        "work_ids": int(works.shape[0]),
    }
    n_books = con.execute("SELECT COUNT(*) FROM books").fetchone()[0]
    span = con.execute("SELECT MIN(row_id), MAX(row_id) FROM books").fetchone()
    report["books"] = int(n_books)
    report["row_id_min"] = int(span[0])
    report["row_id_max"] = int(span[1])

    mismatch = 0
    gap = 0
    book_ids = [None] * n
    authors = [None] * n
    tags = [None] * n
    titles = [None] * n
    for row in con.execute("SELECT row_id, book_id, work_id, title, author_names, tags FROM books"):
        i = int(row["row_id"])
        if i < 0 or i >= n:
            gap += 1
            continue
        if str(works[i]) != str(row["work_id"]):
            mismatch += 1
        book_ids[i] = row["book_id"]
        authors[i] = (row["author_names"] or "").strip().lower()
        tags[i] = tag_set(row["tags"])
        titles[i] = row["title"] or ""
    report["work_id_mismatches"] = mismatch
    report["row_id_out_of_range"] = gap
    report["missing_title_slots"] = sum(1 for t in titles if t is None)

    index = open_index(ART / "indexes" / "flat.faiss")
    report["flat_ntotal"] = int(index.ntotal)
    report["flat_dim"] = int(index.d)
    rng = np.random.default_rng(42)
    sample = rng.choice(n, size=32, replace=False)
    recon_err = []
    for i in sample:
        rec = np.asarray(index.reconstruct(int(i)), dtype=np.float32)
        recon_err.append(float(np.max(np.abs(rec - emb[int(i)]))))
    report["flat_reconstruct_max_abs"] = float(max(recon_err))

    pca_path = ART / "pca_384.npz"
    if pca_path.exists() and (ART / "emb_128.npy").exists():
        bundle = load_pca(pca_path)
        emb128 = np.load(ART / "emb_128.npy", mmap_mode="r")
        errs = []
        for i in sample[:8]:
            got = project(emb[int(i):int(i) + 1], bundle["mean"], bundle["components"][:128])
            errs.append(float(np.max(np.abs(got[0] - emb128[int(i)]))))
        report["pca128_vs_stored_max_abs"] = float(max(errs))
        flat128 = open_index(ART / "indexes" / "flat_d128.faiss")
        report["flat128_ntotal"] = int(flat128.ntotal)
        report["flat128_dim"] = int(flat128.d)
        rec = np.asarray(flat128.reconstruct(int(sample[0])), dtype=np.float32)
        report["flat128_reconstruct_max_abs"] = float(np.max(np.abs(rec - emb128[int(sample[0])])))

    dev = load_jsonl(EVAL / "queries" / "track_a_dev.jsonl")
    test = load_jsonl(EVAL / "queries" / "track_a_test.jsonl")
    dev_ids = {int(q["row_id"]) for q in dev}
    test_ids = {int(q["row_id"]) for q in test}
    report["dev_n"] = len(dev)
    report["test_n"] = len(test)
    report["dev_test_overlap"] = len(dev_ids & test_ids)

    same_work_edges = con.execute(
        """
        SELECT COUNT(*) FROM similar s
        JOIN books a ON a.row_id = s.src_row
        JOIN books b ON b.row_id = s.dst_row
        WHERE a.work_id = b.work_id
        """
    ).fetchone()[0]
    report["similar_same_work"] = int(same_work_edges)
    report["similar_edges"] = int(con.execute("SELECT COUNT(*) FROM similar").fetchone()[0])

    def pack(queries, split_name, search_all):
        id_bad = 0
        self_bad = 0
        qrel_missing = 0
        qrel_same_work = 0
        recalls, mrrs, ndcgs = [], [], []
        hit10 = 0
        n_rel = []
        rel_cos_max = []
        top_cos = []
        same_author_rel = []
        examples = []
        picked = set(int(i) for i in rng.choice(len(queries), size=min(20, len(queries)), replace=False))
        for qi, query in enumerate(queries):
            row_id = int(query["row_id"])
            if str(works[row_id]) != str(query["work_id"]) or book_ids[row_id] != query["book_id"]:
                id_bad += 1
            vector = np.asarray(emb[row_id], dtype=np.float32)
            raw = faiss_search(index, vector, 80)
            if not raw or raw[0][0] != row_id or raw[0][1] < 0.999:
                self_bad += 1
            rel_rows = [int(r) for r in query.get("relevant_row_ids") or []]
            rel_works = []
            rel_scored = []
            author_hits = 0
            for rel in rel_rows:
                if rel < 0 or rel >= n or titles[rel] is None:
                    qrel_missing += 1
                    continue
                if str(works[rel]) == str(query["work_id"]):
                    qrel_same_work += 1
                rel_works.append(str(works[rel]))
                cosine = float(np.dot(vector, np.asarray(emb[rel], dtype=np.float32)))
                rel_scored.append((rel, cosine))
                if authors[rel] and authors[rel] == authors[row_id]:
                    author_hits += 1
            n_rel.append(len(rel_works))
            if rel_scored:
                rel_cos_max.append(max(cos for _, cos in rel_scored))
            if author_hits or rel_rows:
                same_author_rel.append(author_hits / max(len(rel_rows), 1))
            if search_all or qi in picked:
                hits = filter_hits(
                    raw, 50,
                    exclude_rows={row_id},
                    work_of_row=works,
                    exclude_works={str(query["work_id"])},
                )
                ranked = [str(works[row]) for row, _ in hits]
                recalls.append(recall_at_k(rel_works, ranked, 10))
                mrrs.append(mrr_at_k(rel_works, ranked, 10))
                ndcgs.append(ndcg_at_k(rel_works, ranked, 10))
                rel_set = set(rel_works)
                top_ids = [row for row, _ in hits[:10]]
                if any(str(works[row]) in rel_set for row in top_ids):
                    hit10 += 1
                if hits:
                    top_cos.append(hits[0][1])
                if qi in picked:
                    rank_of = {}
                    for pos, (row, _) in enumerate(hits, start=1):
                        rank_of[row] = pos
                    examples.append({
                        "split": split_name,
                        "query_id": query["query_id"],
                        "row_id": row_id,
                        "title": titles[row_id],
                        "author": authors[row_id],
                        "self_cosine": float(raw[0][1]) if raw else None,
                        "n_relevant": len(rel_works),
                        "relevant": [
                            {
                                "row_id": rel,
                                "title": titles[rel],
                                "cosine": round(cos, 4),
                                "same_author": bool(authors[rel] and authors[rel] == authors[row_id]),
                                "rank": rank_of.get(rel),
                            }
                            for rel, cos in sorted(rel_scored, key=lambda item: -item[1])[:8]
                        ],
                        "top": [
                            {
                                "row_id": row,
                                "title": titles[row],
                                "cosine": round(score, 4),
                                "same_author": bool(authors[row] and authors[row] == authors[row_id]),
                                "in_qrel": str(works[row]) in rel_set,
                            }
                            for row, score in hits[:8]
                        ],
                    })
        out = {
            "id_mismatches": id_bad,
            "self_not_first": self_bad,
            "qrel_missing_rows": qrel_missing,
            "qrel_same_work": qrel_same_work,
            "mean_n_relevant": float(np.mean(n_rel)) if n_rel else None,
            "queries_with_hit_at_10": hit10,
            "queries_scored": len(recalls),
            "recall_10": mean_metric(recalls),
            "mrr_10": mean_metric(mrrs),
            "ndcg_10": mean_metric(ndcgs),
            "mean_max_relevant_cosine": float(np.mean(rel_cos_max)) if rel_cos_max else None,
            "p50_max_relevant_cosine": float(np.percentile(rel_cos_max, 50)) if rel_cos_max else None,
            "mean_top1_cosine": float(np.mean(top_cos)) if top_cos else None,
            "same_author_share_in_qrel": float(np.mean(same_author_rel)) if same_author_rel else None,
        }
        return out, examples

    # Полный test нужен, чтобы сверить число с уже записанным прогоном. Dev — та же проверка.
    test_stats, test_examples = pack(test, "test", True)
    dev_stats, dev_examples = pack(dev, "dev", True)
    report["test"] = test_stats
    report["dev"] = dev_stats

    pair_n = 4000
    left = rng.integers(0, n, size=pair_n)
    right = rng.integers(0, n - 1, size=pair_n)
    right = np.where(right >= left, right + 1, right)
    rand_author = 0
    rand_j = []
    for a, b in zip(left, right):
        if authors[int(a)] and authors[int(a)] == authors[int(b)]:
            rand_author += 1
        jac = jaccard(tags[int(a)], tags[int(b)])
        if jac is not None:
            rand_j.append(jac)
    rel_pairs = con.execute(
        "SELECT src_row, dst_row FROM similar ORDER BY src_row LIMIT 200000"
    ).fetchall()
    take = rng.choice(len(rel_pairs), size=pair_n, replace=False)
    rel_author = 0
    rel_j = []
    for i in take:
        a, b = int(rel_pairs[int(i)][0]), int(rel_pairs[int(i)][1])
        if authors[a] and authors[a] == authors[b]:
            rel_author += 1
        jac = jaccard(tags[a], tags[b])
        if jac is not None:
            rel_j.append(jac)
    report["pairs"] = {
        "n": pair_n,
        "random_same_author": rand_author / pair_n,
        "similar_same_author": rel_author / pair_n,
        "random_tag_jaccard_mean": float(np.mean(rand_j)) if rand_j else None,
        "similar_tag_jaccard_mean": float(np.mean(rel_j)) if rel_j else None,
    }

    # Текст запроса в оценке — сохранённый text_a, тот же, из которого считался эмбеддинг.
    sample_q = test[int(picked_first(test))]
    text = con.execute("SELECT title, text_a, text_b FROM books WHERE row_id=?", (int(sample_q["row_id"]),)).fetchone()
    report["text_check"] = {
        "row_id": int(sample_q["row_id"]),
        "text_a_startswith_title": bool(text["text_a"] and text["text_a"].startswith(text["title"][:40])),
        "text_b_has_topics": "Topics:" in (text["text_b"] or ""),
        "text_a_len": len(text["text_a"] or ""),
        "text_b_len": len(text["text_b"] or ""),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "track_a_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    examples = test_examples + dev_examples[:5]
    (RESULTS / "track_a_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "books": report["books"],
        "work_id_mismatches": mismatch,
        "flat_reconstruct_max_abs": report["flat_reconstruct_max_abs"],
        "pca128_vs_stored_max_abs": report.get("pca128_vs_stored_max_abs"),
        "dev_test_overlap": report["dev_test_overlap"],
        "similar_same_work": report["similar_same_work"],
        "test_ndcg_10": test_stats["ndcg_10"],
        "test_recall_10": test_stats["recall_10"],
        "test_hit10": test_stats["queries_with_hit_at_10"],
        "test_self_not_first": test_stats["self_not_first"],
        "test_id_mismatches": test_stats["id_mismatches"],
        "test_mean_n_relevant": test_stats["mean_n_relevant"],
        "test_mean_max_rel_cos": test_stats["mean_max_relevant_cosine"],
        "test_mean_top1_cos": test_stats["mean_top1_cosine"],
        "test_same_author_qrel": test_stats["same_author_share_in_qrel"],
        "pairs": report["pairs"],
    }, ensure_ascii=False, indent=2))
    print("AUDIT_DONE")


def picked_first(queries):
    return 0


if __name__ == "__main__":
    main()
