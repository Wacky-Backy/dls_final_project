#!/usr/bin/env python3
"""Проверяет, что динамический INT8 реально меняет модуль и выход."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.embeddings import load_encoder
from src.optimization import quantize_transformer
from src.paths import RESULTS


def type_names(module):
    names = {}
    for _, child in module.named_modules():
        key = type(child).__name__
        names[key] = names.get(key, 0) + 1
    return names


def raw_encode(model, texts):
    emb = model.encode(list(texts), batch_size=8, show_progress_bar=False,
                       convert_to_numpy=True, normalize_embeddings=False)
    return np.asarray(emb, dtype=np.float32)


def main():
    import torch
    torch.set_num_threads(int(torch.get_num_threads() or 4))
    texts = [
        "A quiet novel about grief and a house by the sea.",
        "Gothic mansion, family secrets, winter.",
        "Space opera, small crew, found family.",
    ]
    report = {"threads": torch.get_num_threads()}
    fresh = load_encoder("cpu", fp16=False)
    module = fresh._first_module().auto_model
    report["types_before"] = type_names(module)
    before = raw_encode(fresh, texts)
    quantize_transformer(fresh)
    module = fresh._first_module().auto_model
    report["types_after"] = type_names(module)
    after = raw_encode(fresh, texts)
    # Отдельная FP32-копия, чтобы сравнить не с уже изменённым объектом.
    other = load_encoder("cpu", fp16=False)
    fp32 = raw_encode(other, texts)
    bn = before / np.maximum(np.linalg.norm(before, axis=1, keepdims=True), 1e-12)
    an = after / np.maximum(np.linalg.norm(after, axis=1, keepdims=True), 1e-12)
    fn = fp32 / np.maximum(np.linalg.norm(fp32, axis=1, keepdims=True), 1e-12)
    report["max_abs_raw_same_object"] = float(np.max(np.abs(before - after)))
    report["cosine_norm_same_object"] = [float(x) for x in np.sum(bn * an, axis=1)]
    report["max_abs_raw_vs_fresh_fp32"] = float(np.max(np.abs(fp32 - after)))
    report["cosine_vs_fresh_fp32"] = [float(x) for x in np.sum(fn * an, axis=1)]
    qtypes = {name: count for name, count in report["types_after"].items()
              if "Quant" in name or "Dynamic" in name}
    report["quantized_types"] = qtypes
    report["quantized_modules"] = int(sum(qtypes.values()))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "quant_probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("PROBE_DONE")


if __name__ == "__main__":
    main()
