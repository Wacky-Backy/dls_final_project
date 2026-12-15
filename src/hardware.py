import platform

import psutil


def snapshot():
    vm = psutil.virtual_memory()
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "processor": platform.processor(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "cpu_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(vm.total / (1024 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024 ** 3), 2),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception as exc:
        info["torch_error"] = str(exc)
    try:
        import numpy
        import faiss
        info["numpy"] = numpy.__version__
        info["faiss"] = faiss.__version__
    except Exception:
        pass
    return info


def rss_mb():
    # RSS процесса в мегабайтах (1024**2). Это рабочий набор, не размер файла индекса.
    return psutil.Process().memory_info().rss / (1024 ** 2)


def memory_report():
    info = psutil.Process().memory_info()
    out = {"rss_mb": info.rss / (1024 ** 2)}
    peak = getattr(info, "peak_wset", None)
    if peak:
        out["peak_wset_mb"] = peak / (1024 ** 2)
    try:
        import torch
        if torch.cuda.is_available():
            out["vram_allocated_mb"] = torch.cuda.memory_allocated() / (1024 ** 2)
            out["vram_reserved_mb"] = torch.cuda.memory_reserved() / (1024 ** 2)
    except Exception:
        pass
    return out


def short_hardware(info):
    gpu = info.get("gpu") or "cpu"
    return f"{gpu}; RAM {info.get('ram_gb')} GB; py {info.get('python')}"
