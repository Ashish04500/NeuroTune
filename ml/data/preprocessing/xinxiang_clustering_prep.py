"""Reproducible preprocessing and feature engineering for Xinxiang clustering.

Uses Python csv, NumPy, and Scikit-learn (no Pandas).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RAW_DIR = DATA_DIR / "raw" / "xinxiang"
DEFAULT_PROCESSED_DIR = DATA_DIR / "processed" / "xinxiang_clustering"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
DEFAULT_SPLIT_METADATA_PATH = DATA_DIR / "research" / "split_metadata.json"
DEFAULT_SCORING_CONFIG_PATH = (
    DATA_DIR.parent / "questionnaires" / "scoring_config.json"
)


def load_prep_config(path: Path | str | None = None) -> dict[str, Any]:
    """Load preprocessing and feature engineering configuration."""
    with Path(path or DEFAULT_CONFIG_PATH).open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_scoring_config(path: Path | str | None = None) -> dict[str, Any]:
    with Path(path or DEFAULT_SCORING_CONFIG_PATH).open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_scale_csv(
    csv_path: Path,
    n_items: int,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Read a scale CSV keyed by export_id and validate integer item ranges."""
    records: dict[str, dict[str, Any]] = {}
    score_discrepancies = 0

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            export_id = row["export_id"].strip()
            if export_id in records:
                raise ValueError(
                    f"Duplicate export_id '{export_id}' in {csv_path.name}."
                )

            items: list[int] = []
            for idx in range(1, n_items + 1):
                raw_val = row[f"question{idx}"].strip()
                try:
                    val = int(raw_val)
                except ValueError as exc:
                    raise ValueError(
                        f"Non-integer value {raw_val!r} for {export_id} "
                        f"question{idx} in {csv_path.name}."
                    ) from exc
                if not (0 <= val <= 3):
                    raise ValueError(
                        f"Out-of-range value {val} for {export_id} "
                        f"question{idx} in {csv_path.name}; expected [0, 3]."
                    )
                items.append(val)

            supplied_score = int(row["score"].strip())
            recomputed_score = sum(items)
            if supplied_score != recomputed_score:
                score_discrepancies += 1

            records[export_id] = {
                "items": items,
                "supplied_score": supplied_score,
                "recomputed_score": recomputed_score,
            }

    return records, score_discrepancies


def _resolve_band(score: int, bands: list[dict[str, Any]]) -> str:
    for band in bands:
        if band["min"] <= score <= band["max"]:
            return band["label"]
    raise ValueError(f"Score {score} outside configured severity bands.")


def load_and_validate_joined_records(
    raw_dir: Path | str | None = None,
    scoring_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Load gad7.csv and phq9.csv, join 1:1 on export_id, and validate scores."""
    base_dir = Path(raw_dir or DEFAULT_RAW_DIR)
    scoring_cfg = _load_scoring_config(scoring_config_path)

    gad_records, gad_discrepancies = _read_scale_csv(base_dir / "gad7.csv", 7)
    phq_records, phq_discrepancies = _read_scale_csv(base_dir / "phq9.csv", 9)

    gad_ids = set(gad_records)
    phq_ids = set(phq_records)
    if gad_ids != phq_ids:
        raise ValueError(
            "One-to-one export_id linkage failed: "
            f"only_in_gad7={len(gad_ids - phq_ids)}, "
            f"only_in_phq9={len(phq_ids - gad_ids)}."
        )

    # Sort deterministically by integer export_id (or lexicographically if non-numeric)
    sorted_ids = sorted(
        gad_ids,
        key=lambda x: (0, int(x)) if x.isdigit() else (1, x),
    )

    gad_bands = scoring_cfg["instruments"]["GAD-7"]["severity_bands"]
    phq_bands = scoring_cfg["instruments"]["PHQ-9"]["severity_bands"]
    gad_max = scoring_cfg["instruments"]["GAD-7"]["total_range"][1]
    phq_max = scoring_cfg["instruments"]["PHQ-9"]["total_range"][1]

    f1_rows: list[list[int]] = []
    gad7_totals: list[int] = []
    phq9_totals: list[int] = []
    gad7_band_labels: list[str] = []
    phq9_band_labels: list[str] = []
    dep09_values: list[int] = []

    for eid in sorted_ids:
        g = gad_records[eid]
        p = phq_records[eid]
        f1_rows.append(g["items"] + p["items"])
        g_tot = g["recomputed_score"]
        p_tot = p["recomputed_score"]
        gad7_totals.append(g_tot)
        phq9_totals.append(p_tot)
        gad7_band_labels.append(_resolve_band(g_tot, gad_bands))
        phq9_band_labels.append(_resolve_band(p_tot, phq_bands))
        dep09_values.append(p["items"][8])

    f1_matrix = np.asarray(f1_rows, dtype=np.int64)
    f2_matrix = f1_matrix[:, :15]
    gad7_arr = np.asarray(gad7_totals, dtype=np.int64)
    phq9_arr = np.asarray(phq9_totals, dtype=np.int64)
    f3_matrix = np.column_stack(
        [
            (gad7_arr.astype(np.float64) / float(gad_max)) * 100.0,
            (phq9_arr.astype(np.float64) / float(phq_max)) * 100.0,
        ]
    )

    return {
        "export_ids": np.asarray(sorted_ids, dtype=str),
        "F1_raw": f1_matrix,
        "F2_raw": f2_matrix,
        "F3_norm": f3_matrix,
        "gad7_totals": gad7_arr,
        "phq9_totals": phq9_arr,
        "gad7_bands": np.asarray(gad7_band_labels, dtype=str),
        "phq9_bands": np.asarray(phq9_band_labels, dtype=str),
        "dep_09_raw": np.asarray(dep09_values, dtype=np.int64),
        "validation": {
            "total_participants": len(sorted_ids),
            "gad7_score_discrepancies": gad_discrepancies,
            "phq9_score_discrepancies": phq_discrepancies,
            "gad7_max": gad_max,
            "phq9_max": phq_max,
        },
    }


def _all_zero_stats(matrix: np.ndarray) -> dict[str, Any]:
    zero_count = int(np.sum(np.all(matrix == 0, axis=1)))
    total = int(matrix.shape[0])
    pct = round((zero_count / total) * 100.0, 2) if total > 0 else 0.0
    return {"count": zero_count, "total": total, "percentage": pct}


def _pattern_overlap_stats(
    f1_raw: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> dict[str, Any]:
    def _to_set(indices: np.ndarray) -> set[tuple[int, ...]]:
        return {tuple(int(x) for x in row) for row in f1_raw[indices]}

    train_patterns = _to_set(train_idx)
    val_patterns = _to_set(val_idx)
    test_patterns = _to_set(test_idx)

    val_rows_in_train = sum(
        1 for row in f1_raw[val_idx] if tuple(int(x) for x in row) in train_patterns
    )
    test_rows_in_train = sum(
        1 for row in f1_raw[test_idx] if tuple(int(x) for x in row) in train_patterns
    )

    return {
        "unique_patterns_total": len(train_patterns | val_patterns | test_patterns),
        "unique_patterns_train": len(train_patterns),
        "unique_patterns_val": len(val_patterns),
        "unique_patterns_test": len(test_patterns),
        "val_rows_matching_train_pattern": val_rows_in_train,
        "val_rows_matching_train_pct": round(
            (val_rows_in_train / len(val_idx)) * 100.0, 2
        ),
        "test_rows_matching_train_pattern": test_rows_in_train,
        "test_rows_matching_train_pct": round(
            (test_rows_in_train / len(test_idx)) * 100.0, 2
        ),
    }


def run_preprocessing_pipeline(
    raw_dir: Path | str | None = None,
    processed_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    split_metadata_path: Path | str | None = None,
    scoring_config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run full deterministic preprocessing, scaling, splitting, and artifact export."""
    cfg = load_prep_config(config_path)
    out_dir = Path(processed_dir or DEFAULT_PROCESSED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = Path(split_metadata_path or DEFAULT_SPLIT_METADATA_PATH)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = load_and_validate_joined_records(raw_dir, scoring_config_path)
    n_total = bundle["validation"]["total_participants"]
    seed = int(cfg["random_seed"])
    train_ratio = float(cfg["split_ratios"]["train"])

    all_indices = np.arange(n_total, dtype=np.int64)
    train_idx, temp_idx = train_test_split(
        all_indices,
        train_size=train_ratio,
        random_state=seed,
        shuffle=True,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        random_state=seed,
        shuffle=True,
    )

    # Verify strict participant-level disjointness
    export_ids = bundle["export_ids"]
    train_ids = set(export_ids[train_idx].tolist())
    val_ids = set(export_ids[val_idx].tolist())
    test_ids = set(export_ids[test_idx].tolist())
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise AssertionError("Participant overlap detected across splits.")

    split_indices = {"train": train_idx, "val": val_idx, "test": test_idx}

    # Save raw/norm & standardized representations (scalers fit on train only)
    scaler_artifacts: dict[str, Any] = {
        "config_version": cfg["config_version"],
        "random_seed": seed,
        "scalers": {},
    }
    dimensions: dict[str, dict[str, list[int]]] = {}

    base_configs = (
        ("F1_raw", "F1_std", bundle["F1_raw"], cfg["feature_configurations"]["F1"]["features"]),
        ("F2_raw", "F2_std", bundle["F2_raw"], cfg["feature_configurations"]["F2"]["features"]),
        ("F3_norm", "F3_std", bundle["F3_norm"], cfg["feature_configurations"]["F3"]["features"]),
    )

    for raw_name, std_name, matrix, feature_names in base_configs:
        scaler = StandardScaler()
        train_raw = matrix[train_idx]
        val_raw = matrix[val_idx]
        test_raw = matrix[test_idx]

        train_std = scaler.fit_transform(train_raw.astype(np.float64))
        val_std = scaler.transform(val_raw.astype(np.float64))
        test_std = scaler.transform(test_raw.astype(np.float64))

        dimensions[raw_name] = {
            "train": list(train_raw.shape),
            "val": list(val_raw.shape),
            "test": list(test_raw.shape),
        }
        dimensions[std_name] = {
            "train": list(train_std.shape),
            "val": list(val_std.shape),
            "test": list(test_std.shape),
        }

        for split_name, arr_raw, arr_std in (
            ("train", train_raw, train_std),
            ("val", val_raw, val_std),
            ("test", test_raw, test_std),
        ):
            np.save(out_dir / f"{raw_name}_{split_name}.npy", arr_raw)
            np.save(out_dir / f"{std_name}_{split_name}.npy", arr_std)

        scaler_artifacts["scalers"][std_name] = {
            "feature_names": feature_names,
            "mean": [round(float(m), 6) for m in scaler.mean_],
            "std": [round(float(s), 6) for s in scaler.scale_],
            "var": [round(float(v), 6) for v in scaler.var_],
        }

    # Save scaler parameters & feature ordering for reproducible future inference
    with (out_dir / "scaler_artifacts.json").open("w", encoding="utf-8") as f:
        json.dump(scaler_artifacts, f, indent=2)

    # Save separate post-hoc metadata aligned row-for-row per split
    split_labels = np.empty(n_total, dtype="<U5")
    split_labels[train_idx] = "train"
    split_labels[val_idx] = "val"
    split_labels[test_idx] = "test"

    np.savez(
        out_dir / "posthoc_metadata.npz",
        export_ids=export_ids,
        split_labels=split_labels,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        gad7_totals=bundle["gad7_totals"],
        phq9_totals=bundle["phq9_totals"],
        gad7_bands=bundle["gad7_bands"],
        phq9_bands=bundle["phq9_bands"],
        dep_09_raw=bundle["dep_09_raw"],
    )

    all_zero_dist = {
        split_name: _all_zero_stats(bundle["F1_raw"][idx])
        for split_name, idx in split_indices.items()
    }
    all_zero_dist["overall"] = _all_zero_stats(bundle["F1_raw"])

    overlap_stats = _pattern_overlap_stats(
        bundle["F1_raw"], train_idx, val_idx, test_idx
    )

    split_metadata = {
        "config_version": cfg["config_version"],
        "dataset_id": cfg["dataset_id"],
        "random_seed": seed,
        "rounding_convention": cfg["rounding_convention"],
        "split_counts": {
            "total": n_total,
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
        },
        "disjoint_participant_ids_verified": True,
        "validation": bundle["validation"],
        "dimensions": dimensions,
        "all_zero_distribution": all_zero_dist,
        "identical_pattern_overlap": overlap_stats,
        "scaler_parameters": scaler_artifacts["scalers"],
    }

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(split_metadata, f, indent=2)

    return split_metadata


if __name__ == "__main__":
    summary = run_preprocessing_pipeline()
    print(json.dumps(summary, indent=2))
