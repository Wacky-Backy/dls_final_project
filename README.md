# BookMood

Find your next book by vibe, not just by title.

BookMood is a semantic search app over a large English slice of the UCSD Goodreads book graph. A reader describes a mood, plot, or trope, or picks a book they already like. The system returns real books from the corpus.

The course setting is Deep Learning for Search, Fall 2026. The research question is how to search more than 500,000 books without spending much memory or latency, and without giving up much of the quality of exact cosine search.

## What is in the repository

Code, configuration, tests, and (once experiments finish) compact metrics and figures. The raw dump, embedding matrices, and search indexes stay on disk and are gitignored. They are large and the Goodreads dump is not ours to redistribute.

## Data

UCSD Book Graph, books and authors:

- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_books.json.gz
- https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/goodreads_book_authors.json.gz
- Documentation: https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html

The books file used here is 2,083,197,934 bytes. Authors are 17,988,861 bytes. Please cite the McAuley lab papers listed on that page if you use the data.

## Layout

```
scripts/download_data.py     fetch the two gzip files
scripts/prepare_corpus.py    stream, clean, deduplicate by work_id
scripts/encode_corpus.py     MiniLM embeddings, resumable
scripts/build_indexes.py     exact flat index, one HNSW index, optional IVF
scripts/evaluate.py          Track A metrics
app/                         Streamlit UI, added once search runs
```

Exact search is inner product on L2-normalised vectors (cosine). The main approximate index is HNSW; IVF is optional and comes after that comparison. SQLite FTS5 provides a BM25 baseline.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python scripts/prepare_corpus.py
pytest
```

Encoding and evaluation commands are in the scripts above. They need the corpus that `prepare_corpus.py` writes to `data/corpus/books.sqlite`.

Seed is 42.

## Results

Quality, latency, and memory numbers are written to `results/experiments.jsonl` by the evaluation script. This README does not quote them until that file exists. See `docs/project_status.md` for what has actually been run.

## Team

Fill in who did what before the defense. This section is intentionally empty.
