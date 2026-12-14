# BookMood status

Updated as stages actually finish. A stage is not complete until it has been run and its outputs are on disk.

## Account

Pushes go to https://github.com/Wacky-Backy/dls_final_project as GitHub user ELLIL12. On pc36 the existing git author is `ELLIL <alyonasolomatina2007@gmail.com>`. Leave that identity as it is. Do not commit as Wacky-Backy.

## Hardware

The corpus was built on the Linux host from the full books dump (2,083,197,934 bytes, 2,360,655 JSON lines, 0 parse errors). Embeddings and indexes run on pc36: Windows, NVIDIA GeForce RTX 5060 Ti 16 GB, Python 3.10, the CUDA torch already installed there. Do not replace that torch with a default pip wheel.

## Components

| Component | State | Note |
| --- | --- | --- |
| Dataset download | COMPLETED | Books 2083197934 bytes, authors 17988861 bytes, from mcauleylab.ucsd.edu. |
| Corpus preparation | COMPLETED | 520,000 works in `data/corpus/books.sqlite`. Eligible English pool 988,725, stratified sample, seed 42. Stats in `data/corpus/stats.json`. 743.6 s. |
| similar_books retention | COMPLETED | 1,335,749 in-corpus links. 176,605 books have a neighbour. Links are not used as features. |
| BM25 index | COMPLETED | FTS5 is inside `books.sqlite`. Not scored yet. |
| Embeddings | NOT STARTED | Representation A is the stored `text_a` column (title and description, tags excluded). |
| Exact search | NOT STARTED | |
| ANN index | NOT STARTED | One HNSW index, then efSearch 32/64/128/256. |
| Track A metrics | NOT STARTED | Dev 800 and test 1000 are written. No metric has been computed. |
| Track B | NOT STARTED | Mood queries are already split. Labels stay blank. |
| PCA / compression | NOT STARTED | |
| Encoder quantization | NOT STARTED | |
| Streamlit app | NOT STARTED | `app/streamlit_app.py` is written. It needs the index. |
| Full documentation | NOT STARTED | |

## Needs a person

- Track B relevance labels (0–3) after the candidate CSV is exported. Do not invent them.
- Each student writes their own contribution before the defense.
