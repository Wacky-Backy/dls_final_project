#!/usr/bin/env python3
"""Скачивает граф книг UCSD Goodreads. Недокачанный файл продолжает."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

FILES = {
    "goodreads_books.json.gz": (
        "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz",
        2_083_197_934,
    ),
    "goodreads_book_authors.json.gz": (
        "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_authors.json.gz",
        17_988_861,
    ),
}


def download(name: str, url: str, expected: int) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / name
    if path.exists() and path.stat().st_size == expected:
        print(f"{name} already complete ({expected} bytes)")
        return
    cmd = [
        "curl", "--http1.1", "-L", "--fail", "--retry", "8", "--retry-all-errors",
        "-C", "-", "-o", str(path), url,
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=False)
    size = path.stat().st_size if path.exists() else 0
    if size != expected:
        raise SystemExit(f"{name} is {size} bytes, expected {expected}")
    print(f"{name} ok")


def main() -> None:
    for name, (url, expected) in FILES.items():
        download(name, url, expected)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
