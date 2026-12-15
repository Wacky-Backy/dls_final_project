#!/usr/bin/env python3
"""Почему динамический INT8 не заменил Linear. Печатает движки и тип одного слоя."""

import json
import warnings

import torch


def main():
    report = {
        "torch": torch.__version__,
        "engines": list(getattr(torch.backends.quantized, "supported_engines", []) or []),
        "engine": str(getattr(torch.backends.quantized, "engine", "")),
    }
    try:
        from torch.ao.quantization import quantize_dynamic
        report["api"] = "torch.ao.quantization.quantize_dynamic"
    except ImportError:
        from torch.quantization import quantize_dynamic
        report["api"] = "torch.quantization.quantize_dynamic"
    trials = []
    engines = report["engines"] or [report["engine"]]
    for eng in engines:
        item = {"engine": eng}
        try:
            torch.backends.quantized.engine = eng
        except Exception as exc:
            item["set_error"] = str(exc)
            trials.append(item)
            continue
        layer = torch.nn.Sequential(torch.nn.Linear(32, 16))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                quantized = quantize_dynamic(layer, {torch.nn.Linear}, dtype=torch.qint8)
                item["out_type"] = type(quantized[0]).__name__
            except Exception as exc:
                item["error"] = str(exc)
            item["warnings"] = [str(w.message)[:240] for w in caught]
        trials.append(item)
    report["trials"] = trials
    try:
        import onnxruntime
        report["onnxruntime"] = onnxruntime.__version__
        report["onnx_providers"] = onnxruntime.get_available_providers()
    except Exception as exc:
        report["onnxruntime_error"] = str(exc)
    try:
        import sentence_transformers
        report["sentence_transformers"] = sentence_transformers.__version__
        report["st_file"] = sentence_transformers.__file__
    except Exception as exc:
        report["sentence_transformers_error"] = str(exc)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("QUANT_DIAG_DONE")


if __name__ == "__main__":
    main()
