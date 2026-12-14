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
    import torch

    linear = torch.nn.Linear
    try:
        from torch.ao.quantization import quantize_dynamic
    except ImportError:
        from torch.quantization import quantize_dynamic
    module = model._first_module().auto_model
    quantized = quantize_dynamic(module, {linear}, dtype=torch.qint8)
    model._first_module().auto_model = quantized
    return model
