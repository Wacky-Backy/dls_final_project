#!/usr/bin/env python3
"""Согласие человека и LLM на парах Track B.

Числовые метрики — только пары, где обе стороны в {0, 1, 2, 3}.
U не приравнивается к нулю и пишется отдельным списком.

Ячейка M01 в CSV пустая. Комментарий предлагает 0 и просит исключить пару.
По явной инструкции эта пара входит в числовое согласие как человеческая 0.
В CSV ноль не записывается.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import EVAL, RESULTS
from src.resultsio import write_json

CLASSES = (0, 1, 2, 3)


def quadratic_weighted_kappa(human, llm, classes=CLASSES):
    """Квадратичные веса ((i - j) / (k - 1))^2. None, если знаменатель нулевой."""
    k = len(classes)
    index = {grade: pos for pos, grade in enumerate(classes)}
    observed = [[0] * k for _ in range(k)]
    for left, right in zip(human, llm):
        observed[index[left]][index[right]] += 1
    n = sum(sum(row) for row in observed)
    if n == 0:
        return None
    row_sum = [sum(observed[i]) for i in range(k)]
    col_sum = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    scale = (k - 1) ** 2
    weights = [[((i - j) ** 2) / scale for j in range(k)] for i in range(k)]
    numerator = sum(weights[i][j] * observed[i][j] for i in range(k) for j in range(k))
    denominator = sum(
        weights[i][j] * row_sum[i] * col_sum[j] / n
        for i in range(k)
        for j in range(k)
    )
    if denominator == 0:
        return None
    return 1.0 - numerator / denominator


def human_grade_for_agreement(row):
    raw = (row.get("relevance") or "").strip()
    query_id = row["query_id"]
    if raw == "" and query_id == "M01":
        return {
            "used": 0,
            "stored": "",
            "numeric": True,
            "m01_included_by_instruction": True,
        }
    if raw.lower() in {"u", "undetermined"}:
        return {
            "used": "U",
            "stored": raw,
            "numeric": False,
            "m01_included_by_instruction": False,
        }
    if raw == "":
        raise ValueError(f"пустая оценка не у M01: {query_id} {row.get('candidate_id')}")
    value = int(raw)
    if value not in CLASSES:
        raise ValueError(raw)
    return {
        "used": value,
        "stored": raw,
        "numeric": True,
        "m01_included_by_instruction": False,
    }


def llm_grade(raw):
    text = (raw or "").strip()
    if text.lower() in {"u", "undetermined"}:
        return "U"
    if text == "":
        raise ValueError("у LLM пустая оценка")
    value = int(text)
    if value not in CLASSES:
        raise ValueError(text)
    return value


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_llm_grades(paths):
    grades = {}
    comments = {}
    for path in paths:
        for row in read_csv(path):
            key = (row["query_id"], row["candidate_id"])
            grade = llm_grade(row.get("relevance"))
            comment = (row.get("annotation_comment") or "").strip()
            if key in grades and grades[key] != grade:
                raise SystemExit(f"разные оценки LLM у {key[0]} {key[1]}")
            grades[key] = grade
            comments[key] = comment
    return grades, comments


def build_report(human_rows, llm_grades, llm_comments):
    numeric_pairs = []
    u_pairs = []
    m01 = None
    for row in human_rows:
        key = (row["query_id"], row["candidate_id"])
        if key not in llm_grades:
            raise SystemExit(f"в пуле LLM нет пары {key[0]} {key[1]}")
        human = human_grade_for_agreement(row)
        model = llm_grades[key]
        item = {
            "query_id": key[0],
            "candidate_id": key[1],
            "human_stored": human["stored"],
            "human_used": human["used"],
            "llm": model,
            "human_comment": (row.get("annotation_comment") or "").strip(),
            "llm_comment": llm_comments.get(key, ""),
            "m01_included_by_instruction": human["m01_included_by_instruction"],
        }
        if human["m01_included_by_instruction"]:
            m01 = {
                "query_id": key[0],
                "candidate_id": key[1],
                "stored_relevance": "",
                "used_as": 0,
                "llm": model,
                "reason": "Ячейка пустая. Комментарий предлагает 0 и просит исключить пару. Инструкция расчёта включает её как 0. В CSV ноль не записан.",
            }
        human_numeric = human["numeric"]
        model_numeric = model in CLASSES
        if human_numeric and model_numeric:
            item["abs_diff"] = abs(human["used"] - model)
            numeric_pairs.append(item)
        else:
            item["abs_diff"] = None
            u_pairs.append(item)
    human_scores = [item["human_used"] for item in numeric_pairs]
    llm_scores = [item["llm"] for item in numeric_pairs]
    n = len(numeric_pairs)
    matrix = [[0, 0, 0, 0] for _ in range(4)]
    for left, right in zip(human_scores, llm_scores):
        matrix[left][right] += 1
    exact = None if n == 0 else sum(left == right for left, right in zip(human_scores, llm_scores)) / n
    mae = None if n == 0 else sum(abs(left - right) for left, right in zip(human_scores, llm_scores)) / n
    within = None if n == 0 else sum(abs(left - right) <= 1 for left, right in zip(human_scores, llm_scores)) / n
    return {
        "label_source_llm": "llm_gpt6",
        "llm_judge": "OpenAI GPT-6 (Codex), 2026-12-15. Ревизия, seed и температура не указаны.",
        "human_instruction": "Человек сам выбирал оценку по переведённым и сокращённым с помощью ИИ метаданным книг. Поля title, description и thematic_tags в CSV не переписывались.",
        "n_listed": len(human_rows),
        "n_numeric": n,
        "n_u_separate": len(u_pairs),
        "m01": m01,
        "weights": "quadratic, ((i-j)/(k-1))^2, classes 0,1,2,3",
        "exact_agreement": exact,
        "weighted_kappa": quadratic_weighted_kappa(human_scores, llm_scores),
        "mae": mae,
        "within_one": within,
        "within_one_includes_exact": True,
        "confusion_rows": "human",
        "confusion_columns": "llm",
        "confusion_labels": list(CLASSES),
        "confusion": matrix,
        "u_pairs": u_pairs,
        "numeric_pairs": numeric_pairs,
        "u_not_imputed_as_zero": True,
    }


def write_pairs(path, report):
    fields = [
        "query_id", "candidate_id", "human_stored", "human_used", "llm",
        "abs_diff", "group", "human_comment", "llm_comment",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for group, rows in (("numeric", report["numeric_pairs"]), ("u", report["u_pairs"])):
            for row in rows:
                writer.writerow({
                    "query_id": row["query_id"],
                    "candidate_id": row["candidate_id"],
                    "human_stored": row["human_stored"],
                    "human_used": row["human_used"],
                    "llm": row["llm"],
                    "abs_diff": "" if row["abs_diff"] is None else row["abs_diff"],
                    "group": group,
                    "human_comment": row["human_comment"],
                    "llm_comment": row["llm_comment"],
                })


def main():
    human_path = EVAL / "annotations" / "track_b_human_sample.csv"
    pools = [
        EVAL / "annotations" / "track_b_pool.csv",
        EVAL / "annotations" / "track_b_pool_extra.csv",
    ]
    for path in [human_path, *pools]:
        if not path.exists():
            raise SystemExit(f"нет файла {path}")
    human_rows = read_csv(human_path)
    if len(human_rows) != 25:
        raise SystemExit(f"в человеческой выборке {len(human_rows)} строк, ожидалось 25")
    stored_m01 = next(row for row in human_rows if row["query_id"] == "M01")
    if (stored_m01.get("relevance") or "").strip() != "":
        raise SystemExit("ячейка M01 уже заполнена; скрипт не должен был записывать туда 0")
    grades, comments = load_llm_grades(pools)
    report = build_report(human_rows, grades, comments)
    if report["n_listed"] != report["n_numeric"] + report["n_u_separate"]:
        raise SystemExit("сумма числовых и U-пар не равна 25")
    out = RESULTS / "human_llm_agreement.json"
    write_json(out, report)
    write_pairs(RESULTS / "human_llm_pairs.csv", report)
    printable = {key: report[key] for key in report if key not in {"numeric_pairs", "u_pairs"}}
    printable["u_pairs"] = [
        {key: row[key] for key in ("query_id", "candidate_id", "human_used", "llm")}
        for row in report["u_pairs"]
    ]
    print(json.dumps(printable, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
