#!/usr/bin/env python3
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import corpus_db

con = sqlite3.connect(corpus_db())
ids = [int(item) for item in sys.argv[1:]]
for row in con.execute(
    f"SELECT row_id, book_id, work_id, title FROM books WHERE row_id IN ({','.join('?' for _ in ids)})",
    ids,
):
    print(row)
