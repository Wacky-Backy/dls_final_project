#!/usr/bin/env python3
"""Кладёт финальную разметку Track B в пулы, не меняя пары и тексты.

Шесть исходных полей и порядок строк должны совпасть с уже выгруженным пулом.
Меняются только relevance и annotation_comment, и только значениями из проверенного файла.
Пустую ячейку M01 скрипт не заполняет.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paths import EVAL, ROOT

IDENTITY = ("query_id", "query", "candidate_id", "title", "description", "thematic_tags")
FIELDS = IDENTITY + ("relevance", "annotation_comment")
LEGAL = {"0", "1", "2", "3", "U", "u"}


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        header = list(reader.fieldnames or [])
    return header, rows


def same_identity(current, incoming):
    if len(current) != len(incoming):
        return False
    for left, right in zip(current, incoming):
        for field in IDENTITY:
            if (left.get(field) or "") != (right.get(field) or ""):
                return False
    return True


def check_grades(rows, allow_blank_m01=False):
    seen = set()
    for row in rows:
        key = (row["query_id"], row["candidate_id"])
        if key in seen:
            raise SystemExit(f"повтор пары {key[0]} {key[1]}")
        seen.add(key)
        grade = (row.get("relevance") or "").strip()
        comment = (row.get("annotation_comment") or "").strip()
        if grade == "" and allow_blank_m01 and row["query_id"] == "M01":
            continue
        if grade not in LEGAL:
            raise SystemExit(f"недопустимая оценка {row['query_id']} {row['candidate_id']}: {grade!r}")
        if not comment:
            raise SystemExit(f"пустой комментарий {row['query_id']} {row['candidate_id']}")


def grades_compatible(current, incoming):
    for left, right in zip(current, incoming):
        old = (left.get("relevance") or "").strip()
        new = (right.get("relevance") or "").strip()
        if old and old != new:
            return False
        old_comment = (left.get("annotation_comment") or "").strip()
        new_comment = (right.get("annotation_comment") or "").strip()
        if old_comment and old_comment != new_comment:
            return False
    return True


def install_table(source, destination, allow_blank_m01=False):
    source = Path(source)
    destination = Path(destination)
    if not destination.exists():
        raise SystemExit(f"нет текущего пула {destination}; новый файл вместо выгрузки не создаётся")
    current_header, current = read_rows(destination)
    incoming_header, incoming = read_rows(source)
    if current_header != list(FIELDS) or incoming_header != list(FIELDS):
        raise SystemExit(f"колонки {source} или {destination} не совпадают с выгрузкой")
    if not same_identity(current, incoming):
        raise SystemExit(f"пары или тексты разошлись: {source}")
    if not grades_compatible(current, incoming):
        raise SystemExit(f"в {destination} уже есть другие оценки, файл не перезаписан")
    check_grades(incoming, allow_blank_m01=allow_blank_m01)
    if allow_blank_m01:
        m01 = [row for row in incoming if row["query_id"] == "M01"]
        if len(m01) != 1 or (m01[0].get("relevance") or "").strip() != "":
            raise SystemExit("M01 в человеческом файле должна остаться пустой")
    filled = sum(1 for row in current if (row.get("relevance") or "").strip())
    shutil.copyfile(source, destination)
    print(f"checked {destination.name} rows {len(incoming)} previously_filled {filled}")
    return len(incoming)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True)
    parser.add_argument("--extra", required=True)
    parser.add_argument("--human", required=True)
    parser.add_argument("--methodology", required=True)
    args = parser.parse_args()
    ann = EVAL / "annotations"
    pool_n = install_table(args.pool, ann / "track_b_pool.csv")
    extra_n = install_table(args.extra, ann / "track_b_pool_extra.csv")
    human_n = install_table(args.human, ann / "track_b_human_sample.csv", allow_blank_m01=True)
    method_path = ROOT / "docs" / "BookMood_methodology.md"
    shutil.copyfile(args.methodology, method_path)
    print(f"pool {pool_n}")
    print(f"extra {extra_n}")
    print(f"human {human_n}")
    print(f"methodology {method_path}")


if __name__ == "__main__":
    main()
