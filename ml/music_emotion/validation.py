"""Validation utilities for DEAM acoustic features, static annotations, and joins."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


class DeamValidationError(ValueError):
    """Raised when DEAM input data fails schema, numeric, or integrity validation."""


def normalize_column_names(columns: Iterable[object]) -> list[str]:
    """Strip leading/trailing whitespace from column names."""
    return [str(col).strip() for col in columns]


def validate_acoustic_dataframe(
    df: pd.DataFrame,
    *,
    song_id: int,
    file_path: Path,
    frame_time_column: str = "frameTime",
    expected_feature_count: int = 260,
    expected_feature_columns: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, int]]:
    """Validate an acoustic feature DataFrame for a single song.

    Checks that ``frameTime`` is present, at least one frame exists, the remaining
    feature columns match the expected count and schema, and all feature values
    are numeric and finite.

    Returns:
        A tuple of ``(acoustic_feature_columns, counts_dict)``.
    """
    if df.empty:
        raise DeamValidationError(
            f"Acoustic feature file for song_id={song_id} ({file_path}) contains 0 frames."
        )

    if frame_time_column not in df.columns:
        raise DeamValidationError(
            f"Missing required '{frame_time_column}' column in {file_path}."
        )

    feature_cols = [col for col in df.columns if col != frame_time_column]
    if len(feature_cols) != expected_feature_count:
        raise DeamValidationError(
            f"Expected {expected_feature_count} acoustic features in {file_path}, "
            f"found {len(feature_cols)}."
        )

    if expected_feature_columns is not None and list(feature_cols) != list(expected_feature_columns):
        raise DeamValidationError(
            f"Acoustic feature column schema mismatch in {file_path} for song_id={song_id}."
        )

    feature_df = df[feature_cols]
    numeric_df = feature_df.apply(pd.to_numeric, errors="coerce")

    missing_count = int(numeric_df.isna().sum().sum())
    if missing_count > 0:
        raise DeamValidationError(
            f"Found {missing_count} missing or non-numeric acoustic values in {file_path} "
            f"(song_id={song_id})."
        )

    values = numeric_df.to_numpy(dtype=np.float64)
    non_finite_count = int((~np.isfinite(values)).sum())
    if non_finite_count > 0:
        raise DeamValidationError(
            f"Found {non_finite_count} non-finite (inf/-inf) acoustic values in {file_path} "
            f"(song_id={song_id})."
        )

    return feature_cols, {
        "frame_count": int(len(df)),
        "missing_values": missing_count,
        "invalid_numeric_values": non_finite_count,
    }


def validate_annotations_dataframe(
    df: pd.DataFrame,
    *,
    required_columns: Sequence[str],
    source_label: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Normalize, type-convert, and validate a static annotation DataFrame.

    Returns:
        A tuple of ``(validated_df, diagnostics_dict)``.
    """
    normalized = df.copy()
    normalized.columns = normalize_column_names(normalized.columns)

    missing_cols = [col for col in required_columns if col not in normalized.columns]
    if missing_cols:
        raise DeamValidationError(
            f"Annotation source '{source_label}' is missing required columns: {missing_cols}"
        )

    selected = normalized[list(required_columns)].copy()

    raw_missing = int(selected.isna().sum().sum())
    if raw_missing > 0:
        raise DeamValidationError(
            f"Annotation source '{source_label}' contains {raw_missing} missing value(s)."
        )

    song_id_num = pd.to_numeric(selected["song_id"], errors="coerce")
    if song_id_num.isna().any() or not np.all(np.isfinite(song_id_num)) or not np.all(song_id_num % 1 == 0):
        raise DeamValidationError(
            f"Annotation source '{source_label}' contains invalid non-integer song_id values."
        )
    selected["song_id"] = song_id_num.astype(np.int64)

    numeric_cols = [col for col in required_columns if col != "song_id"]
    invalid_numeric_count = 0
    for col in numeric_cols:
        converted = pd.to_numeric(selected[col], errors="coerce")
        bad_mask = converted.isna() | (~np.isfinite(converted))
        bad_count = int(bad_mask.sum())
        if bad_count > 0:
            invalid_numeric_count += bad_count
            raise DeamValidationError(
                f"Annotation source '{source_label}' has {bad_count} invalid numeric value(s) in '{col}'."
            )
        selected[col] = converted.astype(np.float64)

    for scale_col in ("valence_mean", "arousal_mean"):
        if scale_col in selected.columns:
            out_of_range = (selected[scale_col] < 1.0) | (selected[scale_col] > 9.0)
            if out_of_range.any():
                raise DeamValidationError(
                    f"Annotation source '{source_label}' has values outside [1, 9] in '{scale_col}'."
                )

    duplicate_count = int(selected["song_id"].duplicated().sum())
    if duplicate_count > 0:
        dup_ids = sorted(selected.loc[selected["song_id"].duplicated(), "song_id"].unique().tolist())
        raise DeamValidationError(
            f"Annotation source '{source_label}' contains {duplicate_count} duplicate song_id(s): {dup_ids}"
        )

    return selected, {
        "missing_values": raw_missing,
        "invalid_numeric_values": invalid_numeric_count,
        "duplicate_song_ids": duplicate_count,
    }


def validate_join_integrity(
    feature_song_ids: Sequence[int],
    annotation_song_ids: Sequence[int],
) -> dict[str, object]:
    """Validate one-to-one join integrity between feature and annotation song IDs."""
    feat_series = pd.Series(list(feature_song_ids), dtype="int64")
    ann_series = pd.Series(list(annotation_song_ids), dtype="int64")

    feat_dups = sorted(feat_series[feat_series.duplicated()].unique().tolist())
    ann_dups = sorted(ann_series[ann_series.duplicated()].unique().tolist())

    feat_set = set(feat_series.tolist())
    ann_set = set(ann_series.tolist())

    unmatched_feature_ids = sorted(feat_set - ann_set)
    unmatched_annotation_ids = sorted(ann_set - feat_set)
    matched_ids = sorted(feat_set & ann_set)

    diagnostics: dict[str, object] = {
        "feature_duplicate_ids": feat_dups,
        "annotation_duplicate_ids": ann_dups,
        "feature_duplicate_count": int(feat_series.duplicated().sum()),
        "annotation_duplicate_count": int(ann_series.duplicated().sum()),
        "unmatched_feature_ids": unmatched_feature_ids,
        "unmatched_annotation_ids": unmatched_annotation_ids,
        "unmatched_feature_count": len(unmatched_feature_ids),
        "unmatched_annotation_count": len(unmatched_annotation_ids),
        "matched_count": len(matched_ids),
    }

    if feat_dups or ann_dups:
        raise DeamValidationError(
            f"Duplicate song_id values detected before joining: "
            f"features={feat_dups}, annotations={ann_dups}"
        )

    if unmatched_feature_ids or unmatched_annotation_ids:
        raise DeamValidationError(
            "One-to-one join validation failed: "
            f"{len(unmatched_feature_ids)} unmatched feature ID(s) {unmatched_feature_ids[:10]}, "
            f"{len(unmatched_annotation_ids)} unmatched annotation ID(s) {unmatched_annotation_ids[:10]}."
        )

    return diagnostics
