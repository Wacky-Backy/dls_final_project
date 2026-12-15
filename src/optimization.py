import numpy as np

from src.retrieval import l2_normalize


def fit_pca(vectors, n_components, seed=42):
    from sklearn.decomposition import PCA

    pca = PCA(n_components=n_components, svd_solver="randomized", random_state=seed)
    pca.fit(np.asarray(vectors, dtype=np.float32))
    return {
        "mean": pca.mean_.astype(np.float32),
        "components": pca.components_.astype(np.float32),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(np.float64),
    }


def project(vectors, mean, components):
    x = np.asarray(vectors, dtype=np.float32)
    y = (x - mean) @ components.T
    return l2_normalize(y)


def save_pca(path, bundle):
    np.savez(
        path,
        mean=bundle["mean"],
        components=bundle["components"],
        explained_variance_ratio=bundle["explained_variance_ratio"],
    )


def load_pca(path):
    data = np.load(path)
    return {
        "mean": data["mean"],
        "components": data["components"],
        "explained_variance_ratio": data["explained_variance_ratio"],
    }


def quantize_transformer(model):
    """Динамический INT8 только для Linear. Если слои не заменились, это не INT8."""
    import torch

    linear = torch.nn.Linear
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError:
        from torch.quantization import quantize_dynamic
    engines = list(getattr(torch.backends.quantized, "supported_engines", []) or [])
    chosen = None
    for name in ("fbgemm", "qnnpack", "onednn"):
        if name in engines:
            try:
                torch.backends.quantized.engine = name
                chosen = name
                break
            except Exception:
                continue
    module = model._first_module().auto_model
    quantized = quantize_dynamic(module, {linear}, dtype=torch.qint8)
    names = [type(child).__name__ for child in quantized.modules()]
    replaced = sum(1 for name in names if "Quant" in name or "Dynamic" in name)
    if replaced == 0:
        raise RuntimeError(
            "quantize_dynamic не заменил ни одного Linear. "
            f"engine={chosen or getattr(torch.backends.quantized, 'engine', None)} "
            f"supported={engines}"
        )
    model._first_module().auto_model = quantized
    model.bookmood_quant_engine = chosen
    model.bookmood_quant_modules = replaced
    return model
