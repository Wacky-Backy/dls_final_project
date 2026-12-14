# Experiment log

Only runs that actually finished belong here. No planned numbers.

## 2026-12-14

Environment on this machine: Ubuntu, Intel i5-8600 (6 cores), 15 GiB RAM, GTX 1060 6GB, driver 580.196.07. Python 3.12.3. PyTorch was not installed at the start of the night.

Dataset check: both Goodreads URLs returned `application/gzip`. Books file 2,083,197,934 bytes, authors 17,988,861 bytes. A 200-line peek confirmed JSON Lines and the fields used later (`book_id`, `work_id`, `title`, `description`, `language_code`, `popular_shelves`, `similar_books`, `authors`). Many rows have an empty `language_code`. That peek is not a corpus statistic.

Download of the books file completed after one resume (`curl` exit 18 on the first attempt, then a full file).

Corpus preparation finished in 743.6 seconds. Counts are from `data/corpus/stats.json` and a SQLite check of `books` (520,000 rows) and `books_fts` (520,000 rows).

Parsed records: 2,360,655. Distinct `book_id`: 2,360,131. Distinct `work_id`: 1,521,962. Empty description: 412,238. Empty `language_code`: 1,060,153. English from the language field: 866,146. English inferred from text: 800,445. Unknown language: 259,545. Non-English: 434,519.

After cleaning and keeping one edition per work, 1,105,374 works remained. Of those, 988,725 have an English description of at least 80 characters. That pool is above 550,000, so a stratified sample of 520,000 was drawn (seed 42) by decade and popularity. Year and popularity shares of the sample match the eligible pool at the recorded precision. Median description length is 796 characters in the sample and 797 in the pool. Median average rating is 3.93 in both.

`similar_books` on the 520,000 books: 2,746,859 raw links, 2,746,848 of those book ids exist in the full catalog, 1,335,749 point at a different work that is also in the sample. 176,605 books have at least one such neighbour. Track A uses 800 dev queries and 1,000 test queries drawn from those books (seed 42). These links are not used as embedding features.

Unit tests in `tests/test_core.py` cover L2 normalisation, exact top-k, self and same-work exclusion, Recall / MRR / nDCG / ANN recall, tag placement inside the text budget, the cover placeholder, a PCA round trip, and FAISS against a NumPy inner product. 8 passed.
