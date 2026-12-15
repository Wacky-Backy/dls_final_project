import sqlite3
import time
from pathlib import Path

import numpy as np


def _faiss():
    import faiss
    return faiss


def load_memmap(path):
    return np.load(path, mmap_mode="r")


def build_flat(emb_path, out_path, step=100_000):
    faiss = _faiss()
    mm = load_memmap(emb_path)
    n, dim = mm.shape
    index = faiss.IndexFlatIP(dim)
    started = time.perf_counter()
    for begin in range(0, n, step):
        block = np.ascontiguousarray(mm[begin:begin + step])
        index.add(block)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    return {
        "n": int(n),
        "dim": int(dim),
        "seconds": time.perf_counter() - started,
        "bytes": out_path.stat().st_size,
        "index_type": "IndexFlatIP",
    }


def build_hnsw(emb_path, out_path, M=32, ef_construction=80, ef_search=64, step=50_000):
    faiss = _faiss()
    mm = load_memmap(emb_path)
    n, dim = mm.shape
    index = faiss.IndexHNSWFlat(dim, int(M), faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = int(ef_construction)
    index.hnsw.efSearch = int(ef_search)
    started = time.perf_counter()
    for begin in range(0, n, step):
        block = np.ascontiguousarray(mm[begin:begin + step])
        index.add(block)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    return {
        "n": int(n),
        "dim": int(dim),
        "seconds": time.perf_counter() - started,
        "bytes": out_path.stat().st_size,
        "index_type": "HNSW",
        "M": int(M),
        "ef_construction": int(ef_construction),
        "ef_search": int(ef_search),
    }


def build_ivf(emb_path, out_path, nlist=1024, nprobe=16, train_size=100_000, seed=42, step=100_000):
    faiss = _faiss()
    mm = load_memmap(emb_path)
    n, dim = mm.shape
    rng = np.random.default_rng(seed)
    take = min(int(train_size), n)
    chosen = np.sort(rng.choice(n, size=take, replace=False))
    train = np.ascontiguousarray(mm[chosen])
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFFlat(quantizer, dim, int(nlist), faiss.METRIC_INNER_PRODUCT)
    started = time.perf_counter()
    index.train(train)
    for begin in range(0, n, step):
        block = np.ascontiguousarray(mm[begin:begin + step])
        index.add(block)
    index.nprobe = int(nprobe)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    return {
        "n": int(n),
        "dim": int(dim),
        "seconds": time.perf_counter() - started,
        "bytes": out_path.stat().st_size,
        "index_type": "IVFFlat",
        "nlist": int(nlist),
        "nprobe": int(nprobe),
    }


def build_ivfpq(emb_path, out_path, nlist=1024, m=48, nbits=8, nprobe=16, train_size=100_000, seed=42, step=100_000):
    faiss = _faiss()
    mm = load_memmap(emb_path)
    n, dim = mm.shape
    if int(dim) % int(m) != 0:
        raise ValueError(f"dim {dim} is not divisible by m {m}")
    rng = np.random.default_rng(seed)
    take = min(int(train_size), n)
    chosen = np.sort(rng.choice(n, size=take, replace=False))
    train = np.ascontiguousarray(mm[chosen])
    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, int(nlist), int(m), int(nbits), faiss.METRIC_INNER_PRODUCT)
    started = time.perf_counter()
    index.train(train)
    for begin in range(0, n, step):
        block = np.ascontiguousarray(mm[begin:begin + step])
        index.add(block)
    index.nprobe = int(nprobe)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    return {
        "n": int(n),
        "dim": int(dim),
        "seconds": time.perf_counter() - started,
        "bytes": out_path.stat().st_size,
        "index_type": "IVFPQ",
        "nlist": int(nlist),
        "m": int(m),
        "nbits": int(nbits),
        "nprobe": int(nprobe),
    }


def set_search_params(index, kind, value):
    if kind == "efSearch":
        index.hnsw.efSearch = int(value)
    elif kind == "nprobe":
        index.nprobe = int(value)
    else:
        raise ValueError(kind)
    return index


def open_index(path):
    faiss = _faiss()
    return faiss.read_index(str(path))


def build_fts(db_path):
    """Лексический индекс. Готовый корпус лежит в таблице `books`, теги — в столбце `tags`."""
    con = sqlite3.connect(db_path)
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    started = time.perf_counter()
    con.execute("DROP TABLE IF EXISTS books_fts")
    if "books" in tables:
        con.execute(
            """
            CREATE VIRTUAL TABLE books_fts USING fts5(
                title, body, tags, tokenize='porter unicode61'
            )
            """
        )
        con.execute(
            """
            INSERT INTO books_fts(rowid, title, body, tags)
            SELECT row_id + 1, title, description, tags FROM books
            """
        )
    else:
        con.execute(
            """
            CREATE VIRTUAL TABLE books_fts USING fts5(
                title, description, shelves, tokenize='porter unicode61'
            )
            """
        )
        con.execute(
            """
            INSERT INTO books_fts(rowid, title, description, shelves)
            SELECT row_id + 1, title, description, replace(shelves, '|', ' ')
            FROM corpus
            """
        )
    con.commit()
    count = con.execute("SELECT count(*) FROM books_fts").fetchone()[0]
    con.close()
    return {"n": int(count), "seconds": time.perf_counter() - started, "index_type": "BM25-FTS5"}


from src.retrieval import l2_normalize  # noqa: E402


def cosine(a, b):
    aa = np.ravel(l2_normalize(a))
    bb = np.ravel(l2_normalize(b))
    return float(np.dot(aa, bb))


def topk_ip(queries, corpus, k, exclude=None):
    """Точный поиск скалярным произведением пачками. Возвращает id и оценки, форма (nq, k)."""
    queries = np.asarray(queries, dtype=np.float32)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)
    n = corpus.shape[0]
    k = min(int(k), int(n))
    ids = np.empty((len(queries), k), dtype=np.int64)
    scores = np.empty((len(queries), k), dtype=np.float32)
    for start in range(0, len(queries), 64):
        block = queries[start:start + 64]
        sims = block @ corpus.T
        if exclude is not None:
            for row, doc_id in enumerate(exclude[start:start + 64]):
                if doc_id is not None and int(doc_id) >= 0:
                    sims[row, int(doc_id)] = -np.inf
        if k < n:
            pick = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        else:
            pick = np.broadcast_to(np.arange(n), (len(block), n)).copy()
        part = np.take_along_axis(sims, pick, axis=1)
        order = np.argsort(-part, axis=1)
        chosen = np.take_along_axis(pick, order, axis=1)
        chosen_scores = np.take_along_axis(part, order, axis=1)
        ids[start:start + len(block)] = chosen
        scores[start:start + len(block)] = chosen_scores
    return ids, scores


class IVFIndex:
    """Инвертированный файл по L2-нормированным векторам. Скалярное произведение — это косинус."""

    def __init__(self, nlist=1024, seed=42):
        self.nlist = int(nlist)
        self.seed = int(seed)
        self.centroids = None
        self.offsets = None
        self.ids = None

    def fit(self, vectors, train_size=40_000):
        from sklearn.cluster import MiniBatchKMeans

        rng = np.random.default_rng(self.seed)
        n = vectors.shape[0]
        nlist = min(self.nlist, n)
        self.nlist = nlist
        take = min(int(train_size), n)
        sample_ix = np.sort(rng.choice(n, size=take, replace=False))
        sample = np.asarray(vectors[sample_ix], dtype=np.float32)
        kmeans = MiniBatchKMeans(
            n_clusters=nlist,
            random_state=self.seed,
            batch_size=min(4096, take),
            n_init=1,
            max_iter=40,
        )
        kmeans.fit(sample)
        centroids = l2_normalize(kmeans.cluster_centers_.astype(np.float32))
        labels = np.empty(n, dtype=np.int32)
        for begin in range(0, n, 20_000):
            block = np.asarray(vectors[begin:begin + 20_000], dtype=np.float32)
            labels[begin:begin + len(block)] = (block @ centroids.T).argmax(axis=1)
        order = np.argsort(labels, kind="mergesort")
        counts = np.bincount(labels, minlength=nlist)
        offsets = np.zeros(nlist + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        self.centroids = centroids
        self.offsets = offsets
        self.ids = order.astype(np.int32)

    def search(self, queries, vectors, k, nprobe, exclude=None):
        queries = np.asarray(queries, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        nprobe = min(int(nprobe), self.nlist)
        k = min(int(k), vectors.shape[0])
        out_ids = np.full((len(queries), k), -1, dtype=np.int64)
        out_scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        centroid_sims = queries @ self.centroids.T
        for i, qc in enumerate(centroid_sims):
            probes = np.argpartition(-qc, kth=nprobe - 1)[:nprobe]
            parts = [self.ids[self.offsets[c]:self.offsets[c + 1]] for c in probes]
            parts = [part for part in parts if len(part)]
            if not parts:
                continue
            cand = np.concatenate(parts)
            if exclude is not None and int(exclude[i]) >= 0:
                cand = cand[cand != int(exclude[i])]
            if len(cand) == 0:
                continue
            sims = np.asarray(vectors[cand], dtype=np.float32) @ queries[i]
            take = min(k, len(cand))
            if take < len(cand):
                pick = np.argpartition(-sims, kth=take - 1)[:take]
            else:
                pick = np.arange(len(cand))
            order = np.argsort(-sims[pick])
            pick = pick[order]
            out_ids[i, :take] = cand[pick]
            out_scores[i, :take] = sims[pick]
        return out_ids, out_scores

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            centroids=self.centroids,
            offsets=self.offsets,
            ids=self.ids,
            nlist=np.array([self.nlist], dtype=np.int32),
            seed=np.array([self.seed], dtype=np.int32),
        )

    @classmethod
    def load(cls, path):
        data = np.load(path)
        index = cls(nlist=int(data["nlist"][0]), seed=int(data["seed"][0]))
        index.centroids = data["centroids"]
        index.offsets = data["offsets"]
        index.ids = data["ids"]
        return index
