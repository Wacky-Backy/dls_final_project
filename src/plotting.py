import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.paths import ART, FIGURES, RESULTS

plt.rcParams["font.family"] = "DejaVu Sans"


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _float(row, key):
    try:
        value = float(row.get(key) or "")
    except (TypeError, ValueError):
        return None
    if np.isnan(value):
        return None
    return value


def plot_year_share(stats):
    selection = (stats or {}).get("selection") or {}
    pool = selection.get("pool_year") or {}
    corpus = selection.get("corpus_year") or {}
    order = ["pre-1950", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s", "unknown"]
    labels = [name for name in order if name in pool or name in corpus]
    if len(labels) < 2:
        return None
    pool_share = [float((pool.get(name) or {}).get("share") or 0) for name in labels]
    corpus_share = [float((corpus.get(name) or {}).get("share") or 0) for name in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    ax.bar(x - 0.18, pool_share, width=0.36, label="пул", color="#6e625c")
    ax.bar(x + 0.18, corpus_share, width=0.36, label="выборка 520 тыс.", color="#c4a574")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40)
    ax.set_ylabel("доля")
    ax.set_title("Десятилетие: пул и выборка")
    ax.legend()
    return _save(fig, "year_share.png")


def plot_pair_cosine(analysis):
    random_vals = analysis.get("random_cosine_sample") or []
    relevant_vals = analysis.get("relevant_cosine_sample") or []
    if not random_vals or not relevant_vals:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(random_vals, bins=40, alpha=0.75, label="случайные пары", color="#6e625c", density=True)
    ax.hist(relevant_vals, bins=40, alpha=0.75, label="пары similar_books", color="#c4a574", density=True)
    ax.set_title("Косинус пар")
    ax.set_xlabel("косинус")
    ax.legend()
    return _save(fig, "cosine_pairs.png")


def plot_pca(analysis):
    curve = analysis.get("pca_curve") or []
    if len(curve) < 4:
        return None
    xs = np.arange(1, len(curve) * 4, 4)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(xs[: len(curve)], curve, color="#8c5a4a")
    ax.set_ylim(0, 1.02)
    ax.set_title("PCA, накопленная доля дисперсии")
    ax.set_xlabel("компоненты")
    ax.set_ylabel("доля дисперсии")
    return _save(fig, "pca_variance.png")


def _ef_key(row):
    hyper = (row.get("hyperparameters") or "").strip()
    match = re.search(r"efSearch=(\d+)", hyper)
    if match:
        return int(match.group(1))
    dim = _float(row, "embedding_dimension")
    if hyper == "exact" and row.get("index_type") == "IndexFlatIP" and dim == 384:
        return 0
    return None


def _dev_maps(records):
    quality = {}
    latency = {}
    for row in records:
        if row.get("status") not in ("ok", ""):
            continue
        if row.get("query_split") not in ("dev", ""):
            continue
        key = _ef_key(row)
        if key is None:
            continue
        if row.get("track") == "A" and row.get("index_type") in ("HNSW", "IndexFlatIP"):
            quality[key] = row
        elif row.get("track") == "latency":
            latency[key] = row
    return quality, latency


def plot_quality_vs_dim(records):
    points = []
    for row in records:
        if row.get("status") not in ("ok", ""):
            continue
        if row.get("track") != "A" or row.get("query_split") != "test":
            continue
        if row.get("index_type") != "IndexFlatIP":
            continue
        hyper = row.get("hyperparameters") or ""
        if hyper not in ("exact", "pca128 exact", "pca64 exact"):
            continue
        dim = _float(row, "embedding_dimension")
        ndcg = _float(row, "quality_ndcg_10")
        if dim and ndcg is not None:
            points.append((dim, ndcg))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#8c5a4a")
    for dim, ndcg in points:
        ax.annotate(str(int(dim)), (dim, ndcg))
    ax.set_title("nDCG@10 и размерность, test")
    ax.set_xlabel("размерность")
    ax.set_ylabel("nDCG@10")
    return _save(fig, "quality_vs_dim.png")


def plot_ann_latency(records):
    quality, latency = _dev_maps(records)
    points = []
    for key, lat_row in sorted(latency.items()):
        lat = _float(lat_row, "latency_p50_ms")
        if lat is None:
            continue
        if key == 0:
            recall = 1.0
            name = "точный"
        else:
            q = quality.get(key)
            if not q:
                continue
            recall = _float(q, "ann_recall_10")
            if recall is None:
                continue
            name = f"ef{key}"
        points.append((lat, recall, name))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#8c5a4a")
    for lat, recall, name in points:
        ax.annotate(name, (lat, recall), textcoords="offset points", xytext=(6, 4))
    ax.set_xscale("log")
    ax.set_title("ANN Recall@10 и задержка поиска, dev")
    ax.set_xlabel("поиск, медиана, мс")
    ax.set_ylabel("ANN Recall@10")
    return _save(fig, "ann_recall_latency.png")


def plot_ndcg_latency(records):
    quality, latency = _dev_maps(records)
    points = []
    for key, lat_row in latency.items():
        lat = _float(lat_row, "latency_p50_ms")
        q = quality.get(key)
        if lat is None or not q:
            continue
        ndcg = _float(q, "quality_ndcg_10")
        if ndcg is None:
            continue
        points.append((lat, ndcg, "точный" if key == 0 else f"ef{key}"))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    hnsw = [p for p in points if p[2] != "точный"]
    exact = [p for p in points if p[2] == "точный"]
    if hnsw:
        ax.scatter([p[0] for p in hnsw], [p[1] for p in hnsw], color="#c4a574", label="HNSW")
    if exact:
        ax.scatter([p[0] for p in exact], [p[1] for p in exact], color="#8c5a4a", label="точный")
    ax.set_xscale("log")
    ax.set_ylim(0, 0.02)
    ax.legend()
    ax.set_title("nDCG@10 и задержка поиска, dev")
    ax.set_xlabel("поиск, медиана, мс")
    ax.set_ylabel("nDCG@10")
    return _save(fig, "ndcg_latency.png")


def plot_index_files():
    folder = ART / "indexes"
    if not folder.exists():
        return None
    rows = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("dim") and data.get("bytes"):
            rows.append(data)
    if len(rows) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for data in rows:
        mb = data["bytes"] / 1e6
        ax.scatter([data["dim"]], [mb], color="#8c5a4a")
        label = "HNSW" if data.get("index_type") == "HNSW" else "точный"
        ax.annotate(f"{label} {int(data['dim'])}", (data["dim"], mb))
    ax.set_title("Размер файла индекса")
    ax.set_xlabel("размерность")
    ax.set_ylabel("МБ")
    return _save(fig, "index_size.png")


def plot_quant_latency(quant):
    if not quant or quant.get("status") not in (None, "ok"):
        return None
    fp32 = quant.get("fp32_single_ms_mean")
    int8 = quant.get("int8_single_ms_mean")
    if fp32 is None or int8 is None:
        fp32 = (quant.get("fp32_single_ms") or {}).get("mean_ms")
        int8 = (quant.get("int8_single_ms") or {}).get("mean_ms")
    if fp32 is None or int8 is None:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.bar(["FP32 CPU", "INT8 CPU"], [fp32, int8], color=["#6e625c", "#c4a574"])
    ax.set_ylabel("среднее, мс")
    ax.set_title("Кодирование одного запроса, ONNX")
    return _save(fig, "quant_latency.png")


def plot_pareto():
    path = RESULTS / "pareto_points.json"
    if not path.exists():
        return None
    points = json.loads(path.read_text(encoding="utf-8"))
    if len(points) < 3:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for ax, key, xlabel in (
        (axes[0], "p50_ms", "поиск по индексу, медиана, мс"),
        (axes[1], "mb", "файл индекса, МБ"),
    ):
        ax.scatter([row[key] for row in points], [row["ndcg"] for row in points], color="#8c5a4a")
        for row in points:
            ax.annotate(row["name"], (row[key], row["ndcg"]), textcoords="offset points", xytext=(4, 3), fontsize=8)
        if key == "p50_ms":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("nDCG@10, test")
    axes[0].set_title("Качество и задержка")
    axes[1].set_title("Качество и память")
    return _save(fig, "pareto.png")


def plot_scalability():
    path = RESULTS / "scalability.json"
    if not path.exists():
        return None
    sizes = json.loads(path.read_text(encoding="utf-8")).get("sizes") or []
    if len(sizes) < 2:
        return None
    ns = [row["n"] / 1000 for row in sizes]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.8))
    axes[0].plot(ns, [row["flat_p50_ms"] for row in sizes], marker="o", color="#8c5a4a", label="точный")
    axes[0].plot(ns, [row["hnsw_p50_ms"] for row in sizes], marker="o", color="#c4a574", label="HNSW")
    axes[0].set_title("Медиана поиска")
    axes[0].set_xlabel("тысяч книг")
    axes[0].set_ylabel("мс")
    axes[0].legend()
    axes[1].plot(ns, [row["flat_bytes"] / 1e6 for row in sizes], marker="o", color="#8c5a4a", label="точный")
    axes[1].plot(ns, [row["hnsw_bytes"] / 1e6 for row in sizes], marker="o", color="#c4a574", label="HNSW")
    axes[1].set_title("Файл индекса")
    axes[1].set_xlabel("тысяч книг")
    axes[1].set_ylabel("МБ")
    axes[1].legend()
    axes[2].plot(ns, [row["ann_recall_10"] for row in sizes], marker="o", color="#8c5a4a")
    axes[2].set_ylim(0.94, 1.0)
    axes[2].set_title("ANN Recall@10 относительно точного")
    axes[2].set_xlabel("тысяч книг")
    return _save(fig, "scalability.png")


def plot_track_b():
    path = RESULTS / "track_b_metrics.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("label_source") != "llm_gpt6":
        return None
    order = [
        "bm25", "exact", "hnsw", "pca64", "pca128", "pca320",
        "tags", "bge", "hybrid_minilm", "hybrid_bge",
    ]
    labels = {
        "bm25": "BM25",
        "exact": "MiniLM",
        "hnsw": "HNSW",
        "pca64": "PCA-64",
        "pca128": "PCA-128",
        "pca320": "PCA-320",
        "tags": "теги",
        "bge": "BGE",
        "hybrid_minilm": "гибрид MiniLM",
        "hybrid_bge": "гибрид BGE",
    }
    common = summary.get("common") or {}
    def metric(name, split, key):
        row = common.get(f"{name}_{split}") or {}
        value = row.get(key)
        if value is None or value == "":
            return None
        return float(value)

    methods = [
        name for name in order
        if metric(name, "test", "quality_ndcg_10") is not None
        and metric(name, "dev", "quality_ndcg_10") is not None
    ]
    if not methods:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    x = np.arange(len(methods))
    width = 0.36
    for ax, key, title in (
        (axes[0], "quality_ndcg_10", "nDCG@10, оценки LLM"),
        (axes[1], "quality_precision_5", "Precision@5, порог 2, оценки LLM"),
    ):
        dev = [metric(name, "dev", key) for name in methods]
        test = [metric(name, "test", key) for name in methods]
        ax.bar(x - width / 2, dev, width=width, label="dev", color="#6e625c")
        ax.bar(x + width / 2, test, width=width, label="test", color="#c4a574")
        ax.set_xticks(x)
        ax.set_xticklabels([labels[name] for name in methods], rotation=40, ha="right")
        ax.set_title(title)
        ax.legend()
    return _save(fig, "track_b_llm.png")


def plot_agreement():
    path = RESULTS / "human_llm_agreement.json"
    if not path.exists():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    matrix = report.get("confusion")
    if not matrix or len(matrix) != 4:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    values = np.array(matrix, dtype=float)
    image = ax.imshow(values, cmap="YlOrBr")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(["0", "1", "2", "3"])
    ax.set_yticklabels(["0", "1", "2", "3"])
    ax.set_xlabel("LLM")
    ax.set_ylabel("человек")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(int(values[i, j])), ha="center", va="center")
    n = report.get("n_numeric")
    ax.set_title(f"Расхождения, числовые пары: {n}")
    return _save(fig, "human_llm_agreement.png")


def render_all(stats=None, analysis=None, records=None, quant=None):
    made = []
    if stats:
        made.append(plot_year_share(stats))
    if analysis:
        made.append(plot_pair_cosine(analysis))
        made.append(plot_pca(analysis))
    records = records or []
    made.extend([
        plot_quality_vs_dim(records),
        plot_ann_latency(records),
        plot_ndcg_latency(records),
        plot_index_files(),
        plot_scalability(),
        plot_pareto(),
        plot_track_b(),
        plot_agreement(),
    ])
    if quant:
        made.append(plot_quant_latency(quant))
    return [path for path in made if path]
