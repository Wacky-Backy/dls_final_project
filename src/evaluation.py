import math

import numpy as np


def recall_at_k(relevant, ranked, k):
    rel = set(relevant)
    if not rel:
        return None
    hit = sum(1 for item in ranked[:k] if item in rel)
    return hit / len(rel)


def mrr_at_k(relevant, ranked, k):
    rel = set(relevant)
    for rank, item in enumerate(ranked[:k], start=1):
        if item in rel:
            return 1.0 / rank
    return 0.0


def _gains(ranked, grades, k):
    out = []
    for item in ranked[:k]:
        grade = grades.get(item, 0)
        out.append((2 ** grade) - 1 if grade else 0.0)
    return out


def ndcg_at_k(grades, ranked, k):
    if isinstance(grades, (set, list, tuple)):
        grades = {item: 1 for item in grades}
    gains = _gains(ranked, grades, k)
    ideal_src = sorted(( (2 ** g) - 1 for g in grades.values() if g > 0), reverse=True)
    ideal = ideal_src[:k]
    if not ideal or sum(ideal) == 0:
        return 0.0
    dcg = 0.0
    for i, gain in enumerate(gains):
        dcg += gain / math.log2(i + 2)
    idcg = 0.0
    for i, gain in enumerate(ideal):
        idcg += gain / math.log2(i + 2)
    if idcg == 0:
        return 0.0
    return dcg / idcg


def precision_at_k(relevant, ranked, k):
    if isinstance(relevant, dict):
        good = {item for item, grade in relevant.items() if grade}
    else:
        good = set(relevant)
    if k <= 0:
        return 0.0
    hit = sum(1 for item in list(ranked)[:k] if item in good)
    return hit / k


def ann_recall_at_k(exact_ids, approx_ids, k):
    exact = list(exact_ids)[:k]
    approx = list(approx_ids)[:k]
    if k <= 0 or not exact:
        return None
    return len(set(exact) & set(approx)) / float(k)


def percentile(values, q):
    nums = sorted(float(v) for v in values)
    if not nums:
        return None
    if len(nums) == 1:
        return nums[0]
    pos = (len(nums) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return nums[lo]
    weight = pos - lo
    return nums[lo] * (1 - weight) + nums[hi] * weight


def mean_metric(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def summarize_times(seconds):
    arr = np.asarray(list(seconds), dtype=np.float64)
    if arr.size == 0:
        return {}
    total = float(arr.sum())
    return {
        "mean_ms": float(arr.mean() * 1000.0),
        "p50_ms": float(np.percentile(arr, 50) * 1000.0),
        "p95_ms": float(np.percentile(arr, 95) * 1000.0),
        "qps": float(arr.size / total) if total > 0 else None,
        "n": int(arr.size),
    }


def dedupe_works(ranked_rows, work_of_row):
    seen = set()
    out = []
    for row in ranked_rows:
        work = work_of_row[row]
        if work in seen:
            continue
        seen.add(work)
        out.append(work)
    return out
