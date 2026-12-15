#!/usr/bin/env python3
"""INT8 кодировщика запроса через ONNX Runtime. Корпус и индекс остаются FP32.

PyTorch 2.12 на этой машине больше не заменяет Linear в quantize_dynamic,
поэтому прошлый прогон не был INT8. Этот скрипт экспортирует модель и
квантует веса MatMul. Исторический results/quantization.json не перезаписывается.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import load_queries, load_works, query_text, score_ranking, search_filtered, work_list
from src.constants import MODEL_NAME, SEED
from src.embeddings import encode_batch, load_encoder
from src.hardware import rss_mb, short_hardware, snapshot
from src.indexing import open_index
from src.paths import ART, RESULTS, corpus_db, ensure_dirs
from src.resultsio import append_result


def pooling_mode(pool):
    mode = getattr(pool, "pooling_mode", None)
    if mode:
        return str(mode)
    if getattr(pool, "pooling_mode_cls_token", False):
        return "cls"
    if getattr(pool, "pooling_mode_mean_tokens", False):
        return "mean"
    return ""


class PooledEncoder(object):
    def __new__(cls, auto_model, mode):
        import torch
        from torch import nn

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.auto_model = auto_model

            def forward(self, input_ids, attention_mask):
                hidden = self.auto_model(input_ids=input_ids, attention_mask=attention_mask)[0]
                if mode == "cls":
                    emb = hidden[:, 0]
                elif mode == "mean":
                    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
                    emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    raise RuntimeError(f"unsupported pooling: {mode}")
                return torch.nn.functional.normalize(emb, p=2, dim=1)

        return _Net()


def export_and_quantize(model, out_dir):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    pool = model[1]
    mode = pooling_mode(pool)
    auto = model[0].auto_model
    if hasattr(auto, "set_attn_implementation"):
        try:
            auto.set_attn_implementation("eager")
        except Exception:
            pass
    net = PooledEncoder(auto, mode)
    net.eval()
    tok = model.tokenizer
    sample = tok(["a short query"], padding=True, truncation=True, max_length=32, return_tensors="pt")
    ids = sample["input_ids"]
    mask = sample["attention_mask"]
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / "minilm_fp32.onnx"
    int8_path = out_dir / "minilm_int8.onnx"
    torch.onnx.export(
        net,
        (ids, mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "embedding": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, per_channel=True)
    return int8_path, fp32_path


class OnnxEncoder:
    def __init__(self, path, tokenizer):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizer

    def encode(self, texts):
        batch = self.tokenizer(
            list(texts), padding=True, truncation=True, max_length=256, return_tensors="np",
        )
        emb = self.session.run(None, {
            "input_ids": np.asarray(batch["input_ids"], dtype=np.int64),
            "attention_mask": np.asarray(batch["attention_mask"], dtype=np.int64),
        })[0]
        return np.asarray(emb, dtype=np.float32)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency-only", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    report = {
        "status": "blocked",
        "model": MODEL_NAME,
        "seed": SEED,
        "hardware": snapshot(),
        "note": "Квантуется только кодировщик запроса через ONNX Runtime. Корпус и индекс остаются FP32. Прошлый torch.quantize_dynamic на этой сборке не заменял Linear.",
    }
    try:
        fresh = load_encoder("cpu", fp16=False)
        out_dir = ART / "onnx"
        int8_path, fp32_path = export_and_quantize(fresh, out_dir)
        report["fp32_onnx_bytes"] = fp32_path.stat().st_size
        report["int8_onnx_bytes"] = int8_path.stat().st_size
        onnx_model = OnnxEncoder(int8_path, fresh.tokenizer)
        texts = [
            "A quiet novel about grief and a house by the sea.",
            "Gothic mansion, family secrets, winter.",
            "Space opera, small crew, found family.",
            "Detective in a rainy city looking for a missing sister.",
        ]
        fp32 = encode_batch(fresh, texts, 4)
        int8 = onnx_model.encode(texts)
        cos = np.sum(fp32 * int8, axis=1)
        report["cosine_fp32_vs_int8_mean"] = float(cos.mean())
        report["cosine_fp32_vs_int8_min"] = float(cos.min())
        extra = {
            "one_token": "x",
            "long": "A quiet novel about grief and a house by the sea. " * 40,
        }
        for label, text in extra.items():
            a = encode_batch(fresh, [text], 1)[0]
            b = onnx_model.encode([text])[0]
            report[f"cosine_{label}"] = float(np.dot(a, b))
        if float(cos.min()) < 0.98:
            report["status"] = "cosine_too_low"
            raise RuntimeError(f"INT8 cosine min {float(cos.min()):.4f}")
        single = texts[0]
        for _ in range(8):
            onnx_model.encode([single])
            encode_batch(fresh, [single], 1)
        int8_lat, fp32_lat = [], []
        for _ in range(30):
            t0 = time.perf_counter()
            onnx_model.encode([single])
            int8_lat.append((time.perf_counter() - t0) * 1000)
        for _ in range(30):
            t0 = time.perf_counter()
            encode_batch(fresh, [single], 1)
            fp32_lat.append((time.perf_counter() - t0) * 1000)
        report["int8_single_ms_p50"] = float(np.percentile(int8_lat, 50))
        report["fp32_single_ms_p50"] = float(np.percentile(fp32_lat, 50))
        report["int8_single_ms_mean"] = float(np.mean(int8_lat))
        report["fp32_single_ms_mean"] = float(np.mean(fp32_lat))
        if not args.latency_only:
            import sqlite3
            con = sqlite3.connect(corpus_db())
            works = load_works()
            index = open_index(ART / "indexes" / "flat.faiss")
        for split in (() if args.latency_only else ("dev", "test")):
            queries = load_queries(split)
            ranked = []
            for query in queries:
                vector = onnx_model.encode([query_text(con, query["row_id"])])[0]
                hits = search_filtered(index, vector, 50, int(query["row_id"]), query["work_id"], works)
                ranked.append(work_list(hits, works))
            metrics = score_ranking(queries, ranked, works)
            report[split] = metrics
            record = {
                "experiment_id": f"query_int8_onnx_trackA_{split}",
                "dataset_version": "goodreads-work-v1",
                "corpus_size": int(works.shape[0]),
                "query_split": split,
                "query_count": len(queries),
                "model": MODEL_NAME,
                "representation": "title_description",
                "embedding_dimension": 384,
                "index_type": "IndexFlatIP",
                "hyperparameters": "onnx dynamic int8 query encoder, corpus fp32",
                "hardware": short_hardware(report["hardware"]),
                "track": "A-quant",
                "encode_mean_ms": report["int8_single_ms_mean"],
                "rss_mb": rss_mb(),
                "status": "ok",
                "seed": SEED,
                "note": "Запрос кодируется INT8 ONNX. Индекс flat FP32. Предыдущий torch INT8 был холостым.",
            }
            record.update(metrics)
            append_result(record)
        report["status"] = "ok"
        report["rss_mb"] = rss_mb()
    except Exception:
        import traceback
        report["traceback"] = traceback.format_exc()
        print(report["traceback"])
    (RESULTS / "quantization_onnx.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(report.get("status"), report.get("cosine_fp32_vs_int8_min"), report.get("cosine_one_token"), report.get("int8_single_ms_p50"))
    print("ONNX_QUANT_DONE")
    if report.get("status") != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
