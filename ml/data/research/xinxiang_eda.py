"""Exploratory Data Analysis for Xinxiang Medical University psychological dataset.

Uses Python standard library only so it executes reliably in restricted environments.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

RAW_DIR = Path(__file__).resolve().parents[1] / "raw" / "xinxiang"
FILES = ("gad7.csv", "phq9.csv", "pss.csv", "isi.csv")


def _detect_id_column(columns: list[str]) -> str | None:
    for candidate in ("export_id", "id", "participant_id", "user_id", "uid"):
        if candidate in columns:
            return candidate
    return None


def _parse_number(val: str) -> float | None:
    s = val.strip()
    if s == "" or s.lower() in {"na", "nan", "null", "none"}:
        return None
    try:
        num = float(s)
        return None if math.isnan(num) else num
    except ValueError:
        return None


def _infer_dtype(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v.strip() != ""]
    if not non_empty:
        return "empty"
    all_int = True
    all_float = True
    for v in non_empty[:500]:
        try:
            f = float(v)
            if not f.is_integer():
                all_int = False
        except ValueError:
            all_int = False
            all_float = False
            break
    if all_int:
        return "int64"
    if all_float:
        return "float64"
    return "string"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * pct
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def analyze_csv(path: Path) -> dict[str, Any]:
    """Compute structural, quality, and range summaries for a single CSV."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        columns = next(reader)
        rows = list(reader)

    n_rows = len(rows)
    n_cols = len(columns)
    id_col = _detect_id_column(columns)

    col_values: dict[str, list[str]] = {c: [] for c in columns}
    row_tuples: list[tuple[str, ...]] = []
    for r in rows:
        row_tuples.append(tuple(r))
        for idx, c in enumerate(columns):
            col_values[c].append(r[idx] if idx < len(r) else "")

    duplicate_rows = n_rows - len(set(row_tuples))
    missing_by_col: dict[str, int] = {}
    dtypes: dict[str, str] = {}
    for c in columns:
        miss = sum(1 for v in col_values[c] if v.strip() == "" or v.strip().lower() in {"na", "nan", "null", "none"})
        if miss > 0:
            missing_by_col[c] = miss
        dtypes[c] = _infer_dtype(col_values[c])

    id_summary: dict[str, Any] = {"id_column": id_col}
    if id_col is not None:
        id_vals = [v.strip() for v in col_values[id_col] if v.strip() != ""]
        id_summary["unique_ids"] = len(set(id_vals))
        id_summary["duplicate_ids"] = len(id_vals) - len(set(id_vals))
        id_summary["sample_ids"] = id_vals[:5]

    rt_cols = [c for c in columns if "rt" in c.lower() or "time" in c.lower()]
    item_cols = [
        c
        for c in columns
        if c != id_col
        and c not in rt_cols
        and dtypes[c] in {"int64", "float64"}
    ]

    item_ranges: dict[str, dict[str, Any]] = {}
    for c in item_cols:
        nums = [n for v in col_values[c] if (n := _parse_number(v)) is not None]
        counts = Counter(nums)
        unique_sorted = sorted(counts.keys())
        item_ranges[c] = {
            "min": min(nums) if nums else None,
            "max": max(nums) if nums else None,
            "unique_count": len(unique_sorted),
            "unique_values": unique_sorted[:15],
        }

    rt_stats: dict[str, dict[str, Any]] = {}
    for c in rt_cols:
        nums = sorted(
            n for v in col_values[c] if (n := _parse_number(v)) is not None
        )
        rt_stats[c] = {
            "min": nums[0] if nums else None,
            "p50": round(_percentile(nums, 0.50), 2) if nums else None,
            "mean": round(statistics.fmean(nums), 2) if nums else None,
            "p95": round(_percentile(nums, 0.95), 2) if nums else None,
            "max": nums[-1] if nums else None,
            "negative_count": sum(1 for n in nums if n < 0),
            "zero_count": sum(1 for n in nums if n == 0),
        }

    head_rows = [
        dict(zip(columns, r, strict=False)) for r in rows[:2]
    ]

    return {
        "file": path.name,
        "rows": n_rows,
        "columns": n_cols,
        "column_names": columns,
        "dtypes": dtypes,
        "missing_values_total": sum(missing_by_col.values()),
        "missing_by_column": missing_by_col,
        "duplicate_rows": duplicate_rows,
        "id_summary": id_summary,
        "item_columns": item_cols,
        "item_ranges": item_ranges,
        "rt_columns": rt_cols,
        "rt_stats": rt_stats,
        "head_rows": head_rows,
    }


def check_cross_file_linkage(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Check whether participant identifiers exist and overlap across scale CSVs."""
    id_sets: dict[str, set[str]] = {}
    id_lists: dict[str, list[str]] = {}
    id_cols: dict[str, str | None] = {}

    for fname in FILES:
        with (raw_dir / fname).open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            cols = next(reader)
            id_col = _detect_id_column(cols)
            id_cols[fname] = id_col
            if id_col is not None:
                idx = cols.index(id_col)
                vals = [r[idx].strip() for r in reader]
                id_lists[fname] = vals
                id_sets[fname] = set(vals)

    if len(id_sets) != len(FILES):
        return {
            "linkable_by_id": False,
            "id_columns": id_cols,
            "reason": "Not all files contain a detectable participant ID column.",
        }

    base_file = FILES[0]
    base_set = id_sets[base_file]
    overlap = {
        fname: {
            "exact_id_set_match": id_sets[fname] == base_set,
            "exact_row_order_match": id_lists[fname] == id_lists[base_file],
            "intersection_count": len(base_set & id_sets[fname]),
            "only_in_base": len(base_set - id_sets[fname]),
            "only_in_other": len(id_sets[fname] - base_set),
        }
        for fname in FILES[1:]
    }
    return {
        "linkable_by_id": True,
        "id_columns": id_cols,
        "base_file": base_file,
        "overlap": overlap,
    }


def run_eda(raw_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Run full EDA across all Xinxiang raw CSV files."""
    per_file = {fname: analyze_csv(raw_dir / fname) for fname in FILES}
    linkage = check_cross_file_linkage(raw_dir)
    return {"files": per_file, "cross_file_linkage": linkage}


if __name__ == "__main__":
    summary = run_eda()
    print(json.dumps(summary, indent=2))
