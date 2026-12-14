from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.paths import FIGURES


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_length_hist(stats):
    hist = stats.get("description_length_hist_corpus") or []
    if not hist:
        return None
    labels = [f"{item['from']}-{item['to']}" for item in hist]
    values = [item["count"] for item in hist]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(labels, values, color="#8c5a4a")
    ax.set_title("Description length in the search corpus")
    ax.set_ylabel("books")
    ax.tick_params(axis="x", rotation=40)
    return _save(fig, "description_lengths.png")


def plot_pair_cosine(analysis):
    random_vals = analysis.get("random_cosine_sample") or []
    relevant_vals = analysis.get("relevant_cosine_sample") or []
    if not random_vals or not relevant_vals:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.hist(random_vals, bins=40, alpha=0.75, label="random pairs", color="#6e625c", density=True)
    ax.hist(relevant_vals, bins=40, alpha=0.75, label="similar_books pairs", color="#c4a574", density=True)
    ax.set_title("Cosine similarity")
    ax.set_xlabel("cosine")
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
    ax.set_title("PCA cumulative explained variance")
    ax.set_xlabel("components")
    ax.set_ylabel("cumulative variance")
    return _save(fig, "pca_variance.png")


def _rows(records, track=None):
    out = []
    for row in records:
        if row.get("status") not in ("ok", ""):
            continue
        if track and row.get("track") != track:
            continue
        out.append(row)
    return out


def _float(row, key):
    try:
        value = float(row.get(key) or "")
    except ValueError:
        return None
    if np.isnan(value):
        return None
    return value


def plot_quality_vs_dim(records):
    points = []
    for row in _rows(records, "A"):
        dim = _float(row, "embedding_dimension")
        ndcg = _float(row, "quality_ndcg_10")
        if dim and ndcg is not None and row.get("index_type") == "IndexFlatIP":
            points.append((dim, ndcg, row.get("experiment_id")))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#8c5a4a")
    for dim, ndcg, name in points:
        ax.annotate(str(int(dim)), (dim, ndcg))
    ax.set_title("nDCG@10 against embedding dimension")
    ax.set_xlabel("dimension")
    ax.set_ylabel("nDCG@10")
    return _save(fig, "quality_vs_dim.png")


def plot_ann_latency(records):
    points = []
    for row in _rows(records, "A"):
        recall = _float(row, "ann_recall_10")
        lat = _float(row, "latency_p50_ms")
        if recall is None or lat is None:
            continue
        points.append((lat, recall, row.get("experiment_id")))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#8c5a4a")
    ax.set_title("ANN recall@10 against search latency")
    ax.set_xlabel("p50 search latency, ms")
    ax.set_ylabel("ANN recall@10")
    return _save(fig, "ann_recall_latency.png")


def plot_ndcg_latency(records):
    points = []
    for row in records:
        if row.get("status") not in ("ok", ""):
            continue
        ndcg = _float(row, "quality_ndcg_10")
        lat = _float(row, "latency_p50_ms") or _float(row, "search_mean_ms")
        if ndcg is None or lat is None:
            continue
        points.append((lat, ndcg))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#c4a574")
    ax.set_title("nDCG@10 against latency")
    ax.set_xlabel("latency, ms")
    ax.set_ylabel("nDCG@10")
    return _save(fig, "ndcg_latency.png")


def plot_size_vs_dim(records):
    points = []
    for row in _rows(records):
        dim = _float(row, "embedding_dimension")
        size = _float(row, "index_size_mb")
        if dim and size:
            points.append((dim, size))
    if len(points) < 2:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#6e625c")
    ax.set_title("Index size against dimension")
    ax.set_xlabel("dimension")
    ax.set_ylabel("index size, MB")
    return _save(fig, "index_size_dim.png")


def plot_quant_latency(quant):
    fp32 = (quant.get("fp32_single_ms") or {}).get("mean_ms")
    int8 = (quant.get("int8_single_ms") or {}).get("mean_ms")
    if fp32 is None or int8 is None:
        return None
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.bar(["FP32 CPU", "INT8 CPU"], [fp32, int8], color=["#6e625c", "#c4a574"])
    ax.set_ylabel("mean encode latency, ms")
    ax.set_title("Query encoder latency")
    return _save(fig, "quant_latency.png")


def plot_pareto(records):
    points = []
    for row in records:
        if row.get("status") not in ("ok", ""):
            continue
        ndcg = _float(row, "quality_ndcg_10")
        lat = _float(row, "latency_p50_ms") or _float(row, "search_mean_ms")
        if ndcg is None or lat is None:
            continue
        points.append((lat, ndcg, row.get("experiment_id") or ""))
    if len(points) < 2:
        return None
    frontier = []
    for lat, ndcg, name in points:
        dominated = False
        for other_lat, other_ndcg, _ in points:
            if other_lat <= lat and other_ndcg >= ndcg and (other_lat < lat or other_ndcg > ndcg):
                dominated = True
                break
        if not dominated:
            frontier.append((lat, ndcg, name))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter([p[0] for p in points], [p[1] for p in points], color="#6e625c", label="runs")
    frontier = sorted(frontier)
    ax.plot([p[0] for p in frontier], [p[1] for p in frontier], color="#c4a574", label="pareto")
    ax.set_title("Quality against latency")
    ax.set_xlabel("latency, ms")
    ax.set_ylabel("nDCG@10")
    ax.legend()
    return _save(fig, "pareto.png")


def render_all(stats=None, analysis=None, records=None, quant=None):
    made = []
    if stats:
        made.append(plot_length_hist(stats))
    if analysis:
        made.append(plot_pair_cosine(analysis))
        made.append(plot_pca(analysis))
    records = records or []
    made.extend([
        plot_quality_vs_dim(records),
        plot_ann_latency(records),
        plot_ndcg_latency(records),
        plot_size_vs_dim(records),
        plot_pareto(records),
    ])
    if quant:
        made.append(plot_quant_latency(quant))
    return [path for path in made if path]
