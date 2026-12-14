#!/usr/bin/env python3
"""Stream the Goodreads dump into one row per work.

The chosen edition is the one with the higher edition score: a real
description beats a more popular empty one. similar_books is stored for
evaluation and is not copied into the embedded text.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (  # noqa: E402
    SEED,
    build_text,
    desc_bucket,
    new_counter,
    parse_book,
    pop_bin,
    select_corpus,
    usable_reason,
    year_bin,
)

BOOKS_BYTES = 2_083_197_934

EDITION_SQL = """
INSERT INTO edition (
    work_id, book_id, title, description, tags_json, similar_json, author_ids,
    language_code, lang, lang_source, average_rating, ratings_count,
    publication_year, num_pages, image_url, url, desc_len, n_topic, ascii_ratio, score
) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
ON CONFLICT(work_id) DO UPDATE SET
    book_id=excluded.book_id,
    title=excluded.title,
    description=excluded.description,
    tags_json=excluded.tags_json,
    similar_json=excluded.similar_json,
    author_ids=excluded.author_ids,
    language_code=excluded.language_code,
    lang=excluded.lang,
    lang_source=excluded.lang_source,
    average_rating=excluded.average_rating,
    ratings_count=excluded.ratings_count,
    publication_year=excluded.publication_year,
    num_pages=excluded.num_pages,
    image_url=excluded.image_url,
    url=excluded.url,
    desc_len=excluded.desc_len,
    n_topic=excluded.n_topic,
    ascii_ratio=excluded.ascii_ratio,
    score=excluded.score
WHERE excluded.score > edition.score
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-200000")
    return con


def init_catalog(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS book_map (
            book_id TEXT PRIMARY KEY,
            work_id TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS edition (
            work_id TEXT PRIMARY KEY,
            book_id TEXT NOT NULL,
            title TEXT,
            description TEXT,
            tags_json TEXT,
            similar_json TEXT,
            author_ids TEXT,
            language_code TEXT,
            lang TEXT,
            lang_source TEXT,
            average_rating REAL,
            ratings_count INTEGER,
            publication_year INTEGER,
            num_pages INTEGER,
            image_url TEXT,
            url TEXT,
            desc_len INTEGER,
            n_topic INTEGER,
            ascii_ratio REAL,
            score REAL
        );
        """
    )


def meta_get(con: sqlite3.Connection, key: str):
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return None if row is None else row[0]


def meta_set(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def ingest(books_path: Path, catalog_path: Path, limit_lines: int | None, rebuild: bool) -> dict:
    source_size = books_path.stat().st_size
    if limit_lines is None and source_size != BOOKS_BYTES:
        raise SystemExit(
            f"{books_path} is {source_size} bytes, expected {BOOKS_BYTES}. "
            "Wait for the download to finish."
        )
    if catalog_path.exists() and rebuild:
        catalog_path.unlink()
        for suffix in ("-wal", "-shm"):
            side = Path(str(catalog_path) + suffix)
            if side.exists():
                side.unlink()
    con = connect(catalog_path)
    init_catalog(con)
    done_size = meta_get(con, "source_bytes")
    done_limit = meta_get(con, "limit_lines")
    if (
        meta_get(con, "ingest_complete") == "1"
        and done_size == str(source_size)
        and done_limit == str(limit_lines or "")
        and not rebuild
    ):
        print("ingest already complete, reusing", catalog_path)
        stats = json.loads(meta_get(con, "ingest_stats"))
        con.close()
        return stats

    con.close()
    catalog_path.unlink(missing_ok=True)
    for suffix in ("-wal", "-shm"):
        Path(str(catalog_path) + suffix).unlink(missing_ok=True)
    con = connect(catalog_path)
    init_catalog(con)

    stats = {
        "lines": 0,
        "json_errors": 0,
        "parsed": 0,
        "empty_description": 0,
        "empty_language": 0,
        "english_field": 0,
        "english_text": 0,
        "unknown_language": 0,
        "non_english": 0,
        "editions_considered": 0,
        "similar_lists": 0,
        "similar_links": 0,
    }
    desc_hist = new_counter()
    year_hist = new_counter()
    pop_hist = new_counter()
    map_batch = []
    edition_batch = []
    started = time.time()

    def flush():
        if map_batch:
            con.executemany(
                "INSERT OR IGNORE INTO book_map(book_id, work_id) VALUES (?, ?)",
                map_batch,
            )
            map_batch.clear()
        if edition_batch:
            con.executemany(EDITION_SQL, edition_batch)
            edition_batch.clear()
        con.commit()

    with gzip.open(books_path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            stats["lines"] += 1
            if limit_lines is not None and stats["lines"] > limit_lines:
                stats["lines"] -= 1
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                stats["json_errors"] += 1
                continue
            stats["parsed"] += 1
            record = parse_book(obj)
            if record["desc_len"] == 0:
                stats["empty_description"] += 1
            if not record["language_code"]:
                stats["empty_language"] += 1
            if record["lang"] == "en" and record["lang_source"] == "field":
                stats["english_field"] += 1
            elif record["lang"] == "en":
                stats["english_text"] += 1
            elif record["lang"] == "unknown":
                stats["unknown_language"] += 1
            else:
                stats["non_english"] += 1
            desc_hist[desc_bucket(record["desc_len"])] += 1
            year_hist[year_bin(record["publication_year"])] += 1
            pop_hist[pop_bin(record["ratings_count"])] += 1
            if record["similar_ids"]:
                stats["similar_lists"] += 1
                stats["similar_links"] += len(record["similar_ids"])
            if record["book_id"] and record["work_id"]:
                map_batch.append((record["book_id"], record["work_id"]))
            reason = usable_reason(record)
            if reason:
                key = "skipped_" + reason
                stats[key] = stats.get(key, 0) + 1
            else:
                stats["editions_considered"] += 1
                edition_batch.append((
                    record["work_id"],
                    record["book_id"],
                    record["title"],
                    record["description"],
                    json.dumps(record["tags"], ensure_ascii=False),
                    json.dumps(record["similar_ids"]),
                    ",".join(record["author_ids"]),
                    record["language_code"],
                    record["lang"],
                    record["lang_source"],
                    record["average_rating"],
                    record["ratings_count"],
                    record["publication_year"],
                    record["num_pages"],
                    record["image_url"],
                    record["url"],
                    record["desc_len"],
                    record["n_topic"],
                    record["ascii_ratio"],
                    record["score"],
                ))
            if len(map_batch) >= 4000:
                flush()
            if stats["lines"] % 100000 == 0:
                elapsed = time.time() - started
                rate = stats["lines"] / elapsed
                print(
                    f"ingest {stats['lines']:,} lines  {rate:,.0f}/s  "
                    f"editions {stats['editions_considered']:,}  "
                    f"non-en {stats['non_english']:,}",
                    flush=True,
                )
    flush()
    stats["desc_hist"] = dict(desc_hist)
    stats["year_hist"] = dict(year_hist)
    stats["pop_hist"] = dict(pop_hist)
    stats["book_ids"] = con.execute("SELECT COUNT(*) FROM book_map").fetchone()[0]
    stats["work_ids"] = con.execute("SELECT COUNT(DISTINCT work_id) FROM book_map").fetchone()[0]
    stats["works_in_edition_table"] = con.execute("SELECT COUNT(*) FROM edition").fetchone()[0]
    meta_set(con, "ingest_complete", "1")
    meta_set(con, "source_bytes", str(source_size))
    meta_set(con, "limit_lines", str(limit_lines or ""))
    meta_set(con, "ingest_stats", json.dumps(stats))
    con.commit()
    con.close()
    print(
        f"ingest done: parsed {stats['parsed']:,}, book_ids {stats['book_ids']:,}, "
        f"work_ids {stats['work_ids']:,}, edition rows {stats['works_in_edition_table']:,}",
        flush=True,
    )
    return stats


def load_author_names(path: Path, needed: set[str]) -> dict[str, str]:
    names = {}
    if not path.exists() or not needed:
        return names
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            author_id = str(obj.get("author_id") or "").strip()
            if author_id in needed:
                names[author_id] = str(obj.get("name") or "").strip()
            if len(names) == len(needed):
                break
    return names


def write_corpus(catalog_path: Path, out_dir: Path, authors_path: Path, seed: int) -> dict:
    import pandas as pd

    catalog = connect(catalog_path)
    frame = pd.read_sql_query(
        """
        SELECT work_id, publication_year, ratings_count, average_rating,
               desc_len, n_topic, lang, ascii_ratio
        FROM edition
        """,
        catalog,
    )
    chosen, info = select_corpus(frame, seed=seed)
    if info["below_minimum"]:
        print(
            f"WARNING: only {info['sample_size']} works after filtering. "
            "500,000 was not reached. See stats for the stage counts.",
            flush=True,
        )
    chosen = chosen.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    print(f"selected {len(chosen):,} works ({info['rule']})", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    books_path = out_dir / "books.sqlite"
    if books_path.exists():
        books_path.unlink()
    books = connect(books_path)
    books.executescript(
        """
        CREATE TABLE books (
            row_id INTEGER PRIMARY KEY,
            book_id TEXT UNIQUE,
            work_id TEXT,
            title TEXT,
            description TEXT,
            tags TEXT,
            author_ids TEXT,
            author_names TEXT,
            language_code TEXT,
            lang_source TEXT,
            average_rating REAL,
            ratings_count INTEGER,
            publication_year INTEGER,
            num_pages INTEGER,
            image_url TEXT,
            url TEXT,
            text_a TEXT,
            text_b TEXT,
            similar_json TEXT
        );
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE INDEX idx_books_work ON books(work_id);
        CREATE TABLE similar (
            src_row INTEGER NOT NULL,
            dst_row INTEGER NOT NULL
        );
        """
    )

    work_ids = chosen["work_id"].tolist()
    author_by_work = {}
    needed_authors = set()
    step = 800
    for start in range(0, len(work_ids), step):
        chunk = work_ids[start:start + step]
        marks = ",".join("?" for _ in chunk)
        for work_id, author_ids in catalog.execute(
            f"SELECT work_id, author_ids FROM edition WHERE work_id IN ({marks})",
            chunk,
        ):
            ids = [item for item in (author_ids or "").split(",") if item]
            author_by_work[work_id] = ids
            needed_authors.update(ids)
    names = load_author_names(authors_path, needed_authors)
    print(f"author names {len(names):,} / {len(needed_authors):,}", flush=True)

    insert_sql = """
        INSERT INTO books (
            row_id, book_id, work_id, title, description, tags, author_ids, author_names,
            language_code, lang_source, average_rating, ratings_count, publication_year,
            num_pages, image_url, url, text_a, text_b, similar_json
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """
    for start in range(0, len(work_ids), step):
        chunk = work_ids[start:start + step]
        marks = ",".join("?" for _ in chunk)
        rows = catalog.execute(
            f"""
            SELECT work_id, book_id, title, description, tags_json, similar_json, language_code,
                   lang_source, average_rating, ratings_count, publication_year, num_pages,
                   image_url, url
            FROM edition WHERE work_id IN ({marks})
            """,
            chunk,
        ).fetchall()
        by_work = {row[0]: row for row in rows}
        payload = []
        for offset, work_id in enumerate(chunk):
            (
                work_id, book_id, title, description, tags_json, similar_json, language_code,
                lang_source, average_rating, ratings_count, publication_year, num_pages,
                image_url, url,
            ) = by_work[work_id]
            tags = json.loads(tags_json or "[]")
            author_ids = author_by_work.get(work_id, [])
            author_names = ", ".join(
                names.get(author_id, "") for author_id in author_ids if names.get(author_id)
            )
            payload.append((
                start + offset, book_id, work_id, title, description, ", ".join(tags),
                ",".join(author_ids), author_names, language_code, lang_source,
                average_rating, ratings_count, publication_year, num_pages, image_url, url,
                build_text(title, description, None),
                build_text(title, description, tags),
                similar_json or "[]",
            ))
        books.executemany(insert_sql, payload)
        books.commit()
        if start and start % 40000 == 0:
            print(f"wrote {start:,} books", flush=True)

    attached = str(catalog_path).replace("'", "''")
    books.execute(f"ATTACH DATABASE '{attached}' AS catalog")
    books.execute(
        """
        INSERT INTO similar(src_row, dst_row)
        SELECT DISTINCT b.row_id, o.row_id
        FROM books b, json_each(b.similar_json) j
        JOIN catalog.book_map m ON m.book_id = j.value
        JOIN books o ON o.work_id = m.work_id
        WHERE o.row_id != b.row_id
        """
    )
    books.execute("CREATE INDEX idx_similar_src ON similar(src_row)")
    books.commit()
    link_stats = {
        "final_books": books.execute("SELECT COUNT(*) FROM books").fetchone()[0],
        "similar_links_on_final": books.execute(
            "SELECT COUNT(*) FROM books b, json_each(b.similar_json)"
        ).fetchone()[0],
        "links_found_in_catalog": books.execute(
            """
            SELECT COUNT(*) FROM books b, json_each(b.similar_json) j
            JOIN catalog.book_map m ON m.book_id = j.value
            """
        ).fetchone()[0],
        "links_in_corpus": books.execute("SELECT COUNT(*) FROM similar").fetchone()[0],
        "books_with_a_corpus_neighbour": books.execute(
            "SELECT COUNT(DISTINCT src_row) FROM similar"
        ).fetchone()[0],
    }
    write_track_a(books, seed)
    try:
        build_fts(books)
        link_stats["fts"] = True
    except sqlite3.OperationalError as exc:
        link_stats["fts"] = False
        link_stats["fts_error"] = str(exc)
    books.execute(
        "INSERT INTO meta(key, value) VALUES('corpus_size', ?)",
        (str(link_stats["final_books"]),),
    )
    books.commit()
    catalog.close()
    books.close()
    return {"selection": info, "links": link_stats, "books_path": str(books_path)}


def write_track_a(books: sqlite3.Connection, seed: int) -> None:
    import numpy as np

    rows = books.execute(
        """
        SELECT src_row, GROUP_CONCAT(dst_row)
        FROM similar
        GROUP BY src_row
        """
    ).fetchall()
    if not rows:
        print("no similar_books edges survived inside the corpus", flush=True)
        return
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    n = len(rows)
    if n >= 1800:
        dev_n, test_n = 800, 1000
    elif n >= 1500:
        dev_n, test_n = n - 1000, 1000
    else:
        test_n = n // 2
        dev_n = n - test_n
    chosen = [rows[i] for i in order[: dev_n + test_n]]
    ident = {
        row_id: (book_id, work_id)
        for row_id, book_id, work_id in books.execute("SELECT row_id, book_id, work_id FROM books")
    }
    out = ROOT / "evaluation" / "queries"
    out.mkdir(parents=True, exist_ok=True)
    splits = {"dev": chosen[:dev_n], "test": chosen[dev_n:dev_n + test_n]}
    for name, part in splits.items():
        path = out / f"track_a_{name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for index, (src_row, dests) in enumerate(part):
                book_id, work_id = ident[src_row]
                relevant = [int(item) for item in dests.split(",") if item]
                handle.write(json.dumps({
                    "query_id": f"A-{name}-{index:04d}",
                    "row_id": int(src_row),
                    "book_id": book_id,
                    "work_id": work_id,
                    "relevant_row_ids": relevant,
                    "n_relevant": len(relevant),
                }) + "\n")
        print(f"track A {name}: {len(part)} queries -> {path}", flush=True)


def build_fts(books: sqlite3.Connection) -> None:
    books.execute(
        """
        CREATE VIRTUAL TABLE books_fts USING fts5(
            title, body, tags, tokenize="porter unicode61"
        )
        """
    )
    books.execute(
        """
        INSERT INTO books_fts(rowid, title, body, tags)
        SELECT row_id + 1, title, description, tags FROM books
        """
    )
    books.commit()
    print("fts5 index built", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--books", type=Path, default=ROOT / "data" / "raw" / "goodreads_books.json.gz")
    parser.add_argument("--authors", type=Path, default=ROOT / "data" / "raw" / "goodreads_book_authors.json.gz")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "corpus")
    parser.add_argument("--catalog", type=Path, default=ROOT / "data" / "interim" / "catalog.sqlite")
    parser.add_argument("--limit-lines", type=int, default=None)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if not args.books.exists():
        raise SystemExit(f"missing {args.books}. Run scripts/download_data.py first.")
    started = time.time()
    ingest_stats = ingest(args.books, args.catalog, args.limit_lines, args.rebuild)
    written = write_corpus(args.catalog, args.out, args.authors, args.seed)
    payload = {
        "seed": args.seed,
        "books_file_bytes": args.books.stat().st_size,
        "authors_file_bytes": args.authors.stat().st_size if args.authors.exists() else None,
        "limit_lines": args.limit_lines,
        "ingest": ingest_stats,
        "selection": written["selection"],
        "links": written["links"],
        "seconds": round(time.time() - started, 1),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stats_path = args.out / "stats.json"
    stats_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {stats_path}", flush=True)


if __name__ == "__main__":
    main()
