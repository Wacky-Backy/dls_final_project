import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import EMBED_DIM, MODEL_NAME, SEED
from src.embeddings import (
    canonical_model_name,
    config_key,
    corpus_fingerprint_rows,
    encode_batch,
    load_encoder,
    open_store,
)
from src.hardware import rss_mb, snapshot
from src.paths import ART, RESULTS, corpus_db, ensure_dirs
from src.resultsio import write_json


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def fetch_texts(con, kind, limit=None, offset=0):
    column = "text_b" if kind == "b" else "text_a"
    sql = f"SELECT row_id, {column} FROM books WHERE row_id >= ? ORDER BY row_id"
    params = [int(offset)]
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    out_ids = []
    out_text = []
    for row_id, text in con.execute(sql, params):
        out_ids.append(int(row_id))
        out_text.append(text or "")
    return out_ids, out_text


def pick_device():
    import torch
    torch.set_num_threads(6)
    if not torch.cuda.is_available():
        return "cpu"
    try:
        probe = torch.randn(8, 8, device="cuda")
        value = float((probe @ probe).sum())
        torch.cuda.synchronize()
        if value == value:
            return "cuda"
    except Exception as exc:
        log(f"cuda present but unusable ({exc}); using cpu")
    return "cpu"


def bench(con, device):
    _, texts = fetch_texts(con, "a", limit=8000)
    if len(texts) < 1000:
        raise SystemExit("need at least 1000 corpus rows to benchmark the encoder")
    sample = texts[: min(6000, len(texts))]
    report = {"device": device, "model": MODEL_NAME, "n": len(sample), "batches": []}
    fp32 = load_encoder(device, fp16=False)
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    base = encode_batch(fp32, sample[:256], 32)
    if device == "cuda":
        torch.cuda.synchronize()
    report["fp32_256_s"] = time.perf_counter() - t0
    fp16_ok = False
    if device == "cuda":
        fp16 = load_encoder(device, fp16=True)
        alt = encode_batch(fp16, sample[:256], 32)
        if device == "cuda":
            torch.cuda.synchronize()
        cos = np.sum(base * alt, axis=1)
        report["fp16_cosine_mean"] = float(cos.mean())
        report["fp16_cosine_min"] = float(cos.min())
        fp16_ok = float(cos.min()) >= 0.995
        del fp16
    report["fp16_accepted"] = fp16_ok
    model = load_encoder(device, fp16=fp16_ok)
    best = None
    for batch in (32, 64, 128, 256):
        try:
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            encode_batch(model, sample, batch)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
        except RuntimeError as exc:
            report["batches"].append({"batch": batch, "error": str(exc)})
            continue
        rec = {"batch": batch, "seconds": elapsed, "docs_per_s": len(sample) / elapsed}
        report["batches"].append(rec)
        log(f"bench batch={batch} docs/s={rec['docs_per_s']:.1f}")
        if best is None or rec["docs_per_s"] > best["docs_per_s"]:
            best = rec
    if best is None:
        raise SystemExit("encoder benchmark failed for every batch size")
    report["chosen_batch"] = best["batch"]
    report["chosen_fp16"] = fp16_ok
    n_corpus = con.execute("SELECT count(*) FROM books").fetchone()[0]
    report["projected_full_minutes"] = (n_corpus / best["docs_per_s"]) / 60.0
    report["hardware"] = snapshot()
    write_json(RESULTS / "encode_bench.json", report)
    log(f"chosen batch={best['batch']} fp16={fp16_ok} projected_min={report['projected_full_minutes']:.1f}")
    return report


def output_stem(model_name, kind):
    name = canonical_model_name(model_name)
    if name == MODEL_NAME:
        return "emb_384_tags" if kind == "b" else "emb_384"
    slug = name.rsplit("/", 1)[-1].replace(".", "").replace("-", "_")
    return f"emb_{slug}_tags" if kind == "b" else f"emb_{slug}"


def encode_full(con, device, batch_size, fp16, force=False, kind="a", model_name=MODEL_NAME):
    digest = corpus_fingerprint_rows(
        con.execute("SELECT book_id, work_id FROM books ORDER BY row_id")
    )
    recorded_name = canonical_model_name(model_name)
    key, payload = config_key(kind, fp16, digest, model_name=recorded_name)
    n = con.execute("SELECT count(*) FROM books").fetchone()[0]
    stem = output_stem(model_name, kind)
    emb_path = ART / f"{stem}.npy"
    meta_path = ART / f"{stem}.meta.json"
    progress_path = ART / f"{stem}.progress.json"
    if meta_path.exists() and not force:
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old.get("key") != key:
            raise SystemExit("embedding cache key changed; pass --force to rebuild")
    if force and emb_path.exists():
        emb_path.unlink()
        if progress_path.exists():
            progress_path.unlink()
    done = 0
    if progress_path.exists() and emb_path.exists():
        done = int(json.loads(progress_path.read_text(encoding="utf-8")).get("next", 0))
        if done > n:
            done = 0
    if done >= n and meta_path.exists():
        log("embeddings already complete")
        return
    model = load_encoder(device, fp16=fp16, model_name=model_name)
    dim = int(model.get_sentence_embedding_dimension())
    prompts = getattr(model, "prompts", None)
    log(f"dim={dim} prompts={prompts}")
    payload["prompts"] = prompts if isinstance(prompts, dict) else None
    payload["document_prefix"] = None
    payload["model"] = recorded_name
    payload["model_source"] = model_name
    payload["query_prefix"] = (
        "Represent this sentence for searching relevant passages: " if "bge-" in recorded_name.lower() else None
    )
    if fp16 and done == 0:
        fp32_model = load_encoder(device, fp16=False, model_name=model_name)
        sample_ids, sample_texts = fetch_texts(con, kind, limit=64, offset=0)
        base = encode_batch(fp32_model, sample_texts, 32)
        alt = encode_batch(model, sample_texts, 32)
        cos = np.sum(base * alt, axis=1)
        log(f"fp16 cosine mean={float(cos.mean()):.6f} min={float(cos.min()):.6f}")
        if float(cos.min()) < 0.995:
            raise SystemExit("fp16 cosine below 0.995; rerun with --fp32")
        del fp32_model
        payload["fp16_cosine_min"] = float(cos.min())
    store = open_store(emb_path, n, dim, mode="w+" if done == 0 else "r+")
    import torch
    chunk = 8192
    started = time.perf_counter()
    encoded = 0
    while done < n:
        ids, texts = fetch_texts(con, kind, limit=chunk, offset=done)
        if not ids:
            break
        if ids[0] != done:
            raise SystemExit(f"row_id gap: expected {done}, got {ids[0]}")
        emb = encode_batch(model, texts, batch_size)
        if emb.shape != (len(ids), dim):
            raise SystemExit(f"unexpected embedding shape {emb.shape}")
        store[done:done + len(ids)] = emb
        store.flush()
        done += len(ids)
        encoded += len(ids)
        progress_path.write_text(json.dumps({"next": done, "key": key}), encoding="utf-8")
        elapsed = time.perf_counter() - started
        rate = encoded / max(elapsed, 1e-6)
        left = (n - done) / max(rate, 1e-6)
        log(f"encoded {done}/{n} docs/s={rate:.1f} eta_min={left / 60:.1f} rss_mb={rss_mb():.0f}")
    del store
    if device == "cuda":
        torch.cuda.synchronize()
    payload.update({
        "key": key,
        "rows": n,
        "batch_size": batch_size,
        "device": device,
        "fp16": fp16,
        "seed": SEED,
        "hardware": snapshot(),
        "seconds": time.perf_counter() - started,
    })
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log(f"DONE embeddings {emb_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--kind", choices=["a", "b"], default="a")
    parser.add_argument("--model", default=MODEL_NAME)
    args = parser.parse_args()
    ensure_dirs()
    db = corpus_db()
    if not db.exists():
        raise SystemExit(f"missing corpus database, looked for {db}")
    con = sqlite3.connect(db)
    device = pick_device()
    if args.bench:
        bench(con, device)
        return
    batch = args.batch_size
    fp16 = False
    bench_path = RESULTS / "encode_bench.json"
    if args.model == MODEL_NAME and bench_path.exists():
        saved = json.loads(bench_path.read_text(encoding="utf-8"))
        batch = batch or int(saved["chosen_batch"])
        fp16 = bool(saved.get("fp16_accepted"))
    batch = batch or 64
    if args.fp16:
        fp16 = True
    if args.fp32:
        fp16 = False
    if device != "cuda":
        fp16 = False
    log(f"device={device} batch={batch} fp16={fp16} kind={args.kind} model={args.model}")
    encode_full(con, device, batch, fp16, force=args.force, kind=args.kind, model_name=args.model)


if __name__ == "__main__":
    main()
