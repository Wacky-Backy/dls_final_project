import hashlib
import json
from pathlib import Path

import numpy as np

from src.constants import EMBED_DIM, MAX_SEQ_LENGTH, MODEL_NAME


def corpus_fingerprint_rows(rows):
    digest = hashlib.sha256()
    for book_id, work_id in rows:
        digest.update(str(book_id).encode("utf-8"))
        digest.update(b"\t")
        digest.update(str(work_id).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def corpus_fingerprint(ids_path):
    digest = hashlib.sha256()
    with open(ids_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_key(representation, fp16, ids_digest, model_name=None):
    payload = {
        "model": model_name or MODEL_NAME,
        "dim": EMBED_DIM,
        "max_seq_length": MAX_SEQ_LENGTH,
        "representation": representation,
        "normalize": True,
        "fp16": bool(fp16),
        "ids": ids_digest,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16], payload


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
KNOWN_MODELS = {
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "all-MiniLM-L6-v2": MODEL_NAME,
}


def canonical_model_name(model_name=None):
    text = str(model_name or MODEL_NAME).replace("\\", "/").rstrip("/")
    leaf = text.rsplit("/", 1)[-1]
    return KNOWN_MODELS.get(leaf, model_name or MODEL_NAME)


def load_encoder(device, fp16=False, model_name=None):
    from sentence_transformers import SentenceTransformer

    source = model_name or MODEL_NAME
    name = canonical_model_name(source)
    model = SentenceTransformer(source, device=device)
    model.max_seq_length = MAX_SEQ_LENGTH
    model.bookmood_name = name
    if fp16 and str(device).startswith("cuda"):
        model.half()
    return model


def format_query(text, model_name=None):
    name = canonical_model_name(model_name).lower()
    if "bge-" in name and not text.startswith(BGE_QUERY_PREFIX):
        return BGE_QUERY_PREFIX + text
    return text


def encode_batch(model, texts, batch_size):
    emb = model.encode(
        list(texts),
        batch_size=int(batch_size),
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
        precision="float32",
    )
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)
    if not np.isfinite(emb).all():
        raise RuntimeError("encoder returned a non-finite value")
    return emb


def open_store(path, n_rows, dim, mode="r+"):
    path = Path(path)
    if mode == "w+" or not path.exists():
        return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_rows, dim))
    return np.load(path, mmap_mode=mode)
