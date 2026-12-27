"""DEAM dataset preprocessing pipeline for NeuroTune Phase 5."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ml.music_emotion.config import (
    DEAM_ANNOTATIONS_DIR_ENV_VAR,
    DEAM_FEATURES_DIR_ENV_VAR,
    DeamPreprocessingConfig,
)
from ml.music_emotion.validation import (
    DeamValidationError,
    validate_acoustic_dataframe,
    validate_annotations_dataframe,
    validate_join_integrity,
)

LOGGER = logging.getLogger(__name__)


def parse_song_id_from_filename(file_path: Path) -> int:
    """Extract integer song_id from a DEAM acoustic feature CSV filename."""
    try:
        return int(file_path.stem)
    except ValueError as exc:
        raise DeamValidationError(
            f"Feature filename '{file_path.name}' does not have an integer song_id stem."
        ) from exc


def load_and_aggregate_song_features(
    csv_path: Path,
    *,
    delimiter: str = ";",
    frame_time_column: str = "frameTime",
    expected_feature_count: int = 260,
    expected_feature_columns: Sequence[str] | None = None,
    std_ddof: int = 0,
) -> tuple[dict[str, float | int], list[str], dict[str, int]]:
    """Read one song's acoustic CSV and aggregate each feature by mean and std.

    Uses ``ddof=0`` by default so single-frame files yield ``0.0`` standard
    deviation rather than ``NaN``.
    """
    song_id = parse_song_id_from_filename(csv_path)
    df = pd.read_csv(csv_path, sep=delimiter)

    feature_cols, file_counts = validate_acoustic_dataframe(
        df,
        song_id=song_id,
        file_path=csv_path,
        frame_time_column=frame_time_column,
        expected_feature_count=expected_feature_count,
        expected_feature_columns=expected_feature_columns,
    )

    numeric_values = df[feature_cols].to_numpy(dtype=np.float64)
    means = np.mean(numeric_values, axis=0)
    stds = np.std(numeric_values, axis=0, ddof=std_ddof)

    row: dict[str, float | int] = {"song_id": song_id}
    for idx, col in enumerate(feature_cols):
        row[f"{col}_mean"] = float(means[idx])
        row[f"{col}_std"] = float(stds[idx])

    return row, feature_cols, file_counts


def build_song_level_features(
    features_dir: Path,
    *,
    delimiter: str = ";",
    frame_time_column: str = "frameTime",
    expected_feature_count: int = 260,
    std_ddof: int = 0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Discover and aggregate all song-level acoustic CSV files in ``features_dir``."""
    if not features_dir.exists() or not features_dir.is_dir():
        raise FileNotFoundError(f"Acoustic features directory does not exist: {features_dir}")

    csv_files = sorted(features_dir.glob("*.csv"), key=lambda p: p.name)
    if not csv_files:
        raise DeamValidationError(f"No CSV feature files found in {features_dir}")

    LOGGER.info("Discovered %d acoustic feature files in %s", len(csv_files), features_dir)

    rows: list[dict[str, float | int]] = []
    expected_cols: list[str] | None = None
    seen_song_ids: set[int] = set()
    duplicate_song_ids: list[int] = []
    total_missing = 0
    total_invalid_numeric = 0
    single_frame_songs: list[int] = []
    warnings: list[str] = []

    for csv_path in csv_files:
        song_id = parse_song_id_from_filename(csv_path)
        if song_id in seen_song_ids:
            duplicate_song_ids.append(song_id)
            continue
        seen_song_ids.add(song_id)

        row, feature_cols, file_counts = load_and_aggregate_song_features(
            csv_path,
            delimiter=delimiter,
            frame_time_column=frame_time_column,
            expected_feature_count=expected_feature_count,
            expected_feature_columns=expected_cols,
            std_ddof=std_ddof,
        )
        if expected_cols is None:
            expected_cols = feature_cols

        total_missing += file_counts["missing_values"]
        total_invalid_numeric += file_counts["invalid_numeric_values"]
        if file_counts["frame_count"] == 1:
            single_frame_songs.append(song_id)
            warnings.append(
                f"song_id={song_id} has a single frame; std set to 0.0 (ddof={std_ddof})."
            )

        rows.append(row)

    if duplicate_song_ids:
        raise DeamValidationError(
            f"Duplicate song_id values discovered in feature filenames: {sorted(duplicate_song_ids)}"
        )

    features_df = pd.DataFrame(rows).sort_values("song_id", kind="mergesort").reset_index(drop=True)
    features_df["song_id"] = features_df["song_id"].astype(np.int64)

    diagnostics: dict[str, Any] = {
        "feature_files_discovered": len(csv_files),
        "songs_processed": int(len(features_df)),
        "duplicate_feature_id_count": len(duplicate_song_ids),
        "feature_missing_value_count": total_missing,
        "feature_invalid_numeric_count": total_invalid_numeric,
        "aggregated_feature_column_count": int(len(features_df.columns) - 1),
        "single_frame_song_ids": sorted(single_frame_songs),
        "warnings": warnings,
    }
    return features_df, diagnostics


def load_and_process_annotations(
    annotations_dir: Path,
    *,
    annotation_files: Sequence[str],
    common_columns: Sequence[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, normalize, validate, combine, and scale DEAM static annotations."""
    if not annotations_dir.exists() or not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotations directory does not exist: {annotations_dir}")

    parts: list[pd.DataFrame] = []
    total_missing = 0
    total_invalid_numeric = 0

    for filename in annotation_files:
        file_path = annotations_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Required annotation file not found: {file_path}")

        raw_df = pd.read_csv(file_path)
        validated_df, file_diag = validate_annotations_dataframe(
            raw_df,
            required_columns=common_columns,
            source_label=filename,
        )
        total_missing += file_diag["missing_values"]
        total_invalid_numeric += file_diag["invalid_numeric_values"]
        parts.append(validated_df)

    combined = pd.concat(parts, ignore_index=True)
    combined_dup_count = int(combined["song_id"].duplicated().sum())
    if combined_dup_count > 0:
        dup_ids = sorted(combined.loc[combined["song_id"].duplicated(), "song_id"].unique().tolist())
        raise DeamValidationError(
            f"Duplicate song_id(s) found after combining annotation files: {dup_ids}"
        )

    combined["valence_normalized"] = (combined["valence_mean"] - 5.0) / 4.0
    combined["arousal_normalized"] = (combined["arousal_mean"] - 5.0) / 4.0

    for norm_col in ("valence_normalized", "arousal_normalized"):
        if ((combined[norm_col] < -1.0) | (combined[norm_col] > 1.0)).any():
            raise DeamValidationError(
                f"Normalized target '{norm_col}' contains values outside [-1.0, 1.0]."
            )

    combined = combined.sort_values("song_id", kind="mergesort").reset_index(drop=True)

    diagnostics: dict[str, Any] = {
        "annotation_records": int(len(combined)),
        "duplicate_annotation_id_count": combined_dup_count,
        "annotation_missing_value_count": total_missing,
        "annotation_invalid_numeric_count": total_invalid_numeric,
        "target_column_count": int(len(combined.columns) - 1),
        "normalized_target_ranges": {
            "valence_normalized": {
                "min": float(combined["valence_normalized"].min()),
                "max": float(combined["valence_normalized"].max()),
            },
            "arousal_normalized": {
                "min": float(combined["arousal_normalized"].min()),
                "max": float(combined["arousal_normalized"].max()),
            },
        },
    }
    return combined, diagnostics


def join_features_and_annotations(
    features_df: pd.DataFrame,
    annotations_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate one-to-one key integrity and join aggregated features with targets."""
    join_diag = validate_join_integrity(
        features_df["song_id"].tolist(),
        annotations_df["song_id"].tolist(),
    )

    modeling_df = (
        pd.merge(
            features_df,
            annotations_df,
            on="song_id",
            how="inner",
            validate="one_to_one",
        )
        .sort_values("song_id", kind="mergesort")
        .reset_index(drop=True)
    )
    return modeling_df, join_diag


def _resolve_deam_dir(explicit: Path | None, env_var: str, label: str) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_val = os.environ.get(env_var)
    if env_val and env_val.strip():
        return Path(env_val.strip()).expanduser()
    raise ValueError(
        f"DEAM {label} directory is not configured. Provide it explicitly or set {env_var}."
    )


def run_deam_preprocessing(
    config: DeamPreprocessingConfig | None = None,
) -> dict[str, Any]:
    """Execute the complete DEAM preprocessing pipeline and persist outputs."""
    cfg = config or DeamPreprocessingConfig()
    features_dir = _resolve_deam_dir(cfg.features_dir, DEAM_FEATURES_DIR_ENV_VAR, "features")
    annotations_dir = _resolve_deam_dir(
        cfg.annotations_dir, DEAM_ANNOTATIONS_DIR_ENV_VAR, "annotations"
    )

    features_df, feature_diag = build_song_level_features(
        features_dir,
        delimiter=cfg.feature_delimiter,
        frame_time_column=cfg.frame_time_column,
        expected_feature_count=cfg.expected_acoustic_feature_count,
        std_ddof=cfg.std_ddof,
    )

    annotations_df, annotation_diag = load_and_process_annotations(
        annotations_dir,
        annotation_files=cfg.annotation_files,
        common_columns=cfg.common_annotation_columns,
    )

    modeling_df, join_diag = join_features_and_annotations(features_df, annotations_df)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    features_out = cfg.output_dir / "deam_song_level_features.csv"
    targets_out = cfg.output_dir / "deam_static_targets.csv"
    modeling_out = cfg.output_dir / "deam_modeling_dataset.csv"
    summary_out = cfg.output_dir / "preprocessing_summary.json"

    features_df.to_csv(features_out, index=False)
    annotations_df.to_csv(targets_out, index=False)
    modeling_df.to_csv(modeling_out, index=False)

    summary: dict[str, Any] = {
        "feature_files_discovered": feature_diag["feature_files_discovered"],
        "songs_processed": feature_diag["songs_processed"],
        "annotation_records": annotation_diag["annotation_records"],
        "matched_songs": join_diag["matched_count"],
        "unmatched_feature_id_count": join_diag["unmatched_feature_count"],
        "unmatched_annotation_id_count": join_diag["unmatched_annotation_count"],
        "unmatched_feature_ids": join_diag["unmatched_feature_ids"],
        "unmatched_annotation_ids": join_diag["unmatched_annotation_ids"],
        "duplicate_id_counts": {
            "features": feature_diag["duplicate_feature_id_count"],
            "annotations": annotation_diag["duplicate_annotation_id_count"],
        },
        "missing_value_counts": {
            "features": feature_diag["feature_missing_value_count"],
            "annotations": annotation_diag["annotation_missing_value_count"],
        },
        "invalid_numeric_value_counts": {
            "features": feature_diag["feature_invalid_numeric_count"],
            "annotations": annotation_diag["annotation_invalid_numeric_count"],
        },
        "feature_column_count": feature_diag["aggregated_feature_column_count"],
        "target_column_count": annotation_diag["target_column_count"],
        "normalized_target_ranges": annotation_diag["normalized_target_ranges"],
        "final_dataset_dimensions": {
            "deam_song_level_features": list(features_df.shape),
            "deam_static_targets": list(annotations_df.shape),
            "deam_modeling_dataset": list(modeling_df.shape),
        },
        "warnings": feature_diag["warnings"],
        "excluded_records": [],
    }

    with summary_out.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    LOGGER.info(
        "DEAM preprocessing complete: %d songs matched, modeling shape=%s",
        summary["matched_songs"],
        summary["final_dataset_dimensions"]["deam_modeling_dataset"],
    )
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess DEAM acoustic features and static annotations for NeuroTune."
    )
    parser.add_argument("--features-dir", type=Path, default=None)
    parser.add_argument("--annotations-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    default_cfg = DeamPreprocessingConfig()
    cfg = DeamPreprocessingConfig(
        features_dir=args.features_dir or default_cfg.features_dir,
        annotations_dir=args.annotations_dir or default_cfg.annotations_dir,
        output_dir=args.output_dir or default_cfg.output_dir,
    )
    summary = run_deam_preprocessing(cfg)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
