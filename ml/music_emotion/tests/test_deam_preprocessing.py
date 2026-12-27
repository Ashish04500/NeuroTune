"""Synthetic unit tests for the DEAM dataset preprocessing pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.music_emotion.config import DeamPreprocessingConfig
from ml.music_emotion.preprocessing import (
    build_song_level_features,
    join_features_and_annotations,
    load_and_aggregate_song_features,
    load_and_process_annotations,
    run_deam_preprocessing,
)
from ml.music_emotion.validation import DeamValidationError, normalize_column_names


def _write_acoustic_csv(
    path: Path,
    rows: list[dict[str, float]],
    *,
    sep: str = ";",
    include_frame_time: bool = True,
) -> None:
    df = pd.DataFrame(rows)
    if not include_frame_time and "frameTime" in df.columns:
        df = df.drop(columns=["frameTime"])
    df.to_csv(path, sep=sep, index=False)


def _make_feature_rows(n_frames: int, n_features: int, base: float = 1.0) -> list[dict[str, float]]:
    rows = []
    for t in range(n_frames):
        row: dict[str, float] = {"frameTime": 0.5 * t}
        for f_idx in range(n_features):
            row[f"feat_{f_idx}"] = base + t + 0.1 * f_idx
        rows.append(row)
    return rows


def test_semicolon_csv_loading_and_frametime_exclusion(tmp_path: Path) -> None:
    csv_path = tmp_path / "101.csv"
    _write_acoustic_csv(csv_path, _make_feature_rows(3, 4, base=2.0), sep=";")

    row, feature_cols, counts = load_and_aggregate_song_features(
        csv_path,
        expected_feature_count=4,
    )
    assert counts["frame_count"] == 3
    assert feature_cols == ["feat_0", "feat_1", "feat_2", "feat_3"]
    assert "frameTime_mean" not in row
    assert "frameTime_std" not in row
    assert row["song_id"] == 101

    # Missing frameTime must raise DeamValidationError
    bad_path = tmp_path / "102.csv"
    _write_acoustic_csv(bad_path, _make_feature_rows(2, 4), include_frame_time=False)
    with pytest.raises(DeamValidationError, match="frameTime"):
        load_and_aggregate_song_features(bad_path, expected_feature_count=4)


def test_mean_and_std_aggregation(tmp_path: Path) -> None:
    csv_path = tmp_path / "201.csv"
    rows = [
        {"frameTime": 0.0, "f1": 2.0, "f2": 10.0},
        {"frameTime": 0.5, "f1": 4.0, "f2": 20.0},
    ]
    _write_acoustic_csv(csv_path, rows)

    agg_row, _, _ = load_and_aggregate_song_features(csv_path, expected_feature_count=2)
    assert agg_row["f1_mean"] == pytest.approx(3.0)
    assert agg_row["f1_std"] == pytest.approx(1.0)
    assert agg_row["f2_mean"] == pytest.approx(15.0)
    assert agg_row["f2_std"] == pytest.approx(5.0)


def test_single_frame_file_handling(tmp_path: Path) -> None:
    features_dir = tmp_path / "features"
    features_dir.mkdir()
    _write_acoustic_csv(features_dir / "301.csv", _make_feature_rows(1, 3, base=5.0))

    features_df, diag = build_song_level_features(features_dir, expected_feature_count=3)
    assert len(features_df) == 1
    assert diag["single_frame_song_ids"] == [301]
    assert len(diag["warnings"]) == 1
    assert features_df.loc[0, "feat_0_mean"] == pytest.approx(5.0)
    assert features_df.loc[0, "feat_0_std"] == pytest.approx(0.0)
    assert not features_df.isna().any().any()


def test_annotation_schema_normalization_combining_and_scaling(tmp_path: Path) -> None:
    assert normalize_column_names(["song_id", " valence_mean ", " arousal_mean"]) == [
        "song_id",
        "valence_mean",
        "arousal_mean",
    ]

    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    df1 = pd.DataFrame(
        {
            "song_id": [2, 1],
            " valence_mean": [9.0, 1.0],
            " valence_std": [0.5, 0.4],
            " arousal_mean": [5.0, 7.0],
            " arousal_std": [0.3, 0.2],
        }
    )
    df2 = pd.DataFrame(
        {
            "song_id": [3],
            " valence_mean": [3.0],
            " valence_std": [0.6],
            " valence_ max_mean": [4.0],
            " arousal_mean": [1.0],
            " arousal_std": [0.5],
        }
    )
    df1.to_csv(ann_dir / "a1.csv", index=False)
    df2.to_csv(ann_dir / "a2.csv", index=False)

    ann_df, diag = load_and_process_annotations(
        ann_dir,
        annotation_files=("a1.csv", "a2.csv"),
        common_columns=("song_id", "valence_mean", "valence_std", "arousal_mean", "arousal_std"),
    )
    assert list(ann_df["song_id"]) == [1, 2, 3]
    assert diag["annotation_records"] == 3
    assert ann_df.loc[ann_df["song_id"] == 1, "valence_normalized"].item() == pytest.approx(-1.0)
    assert ann_df.loc[ann_df["song_id"] == 2, "valence_normalized"].item() == pytest.approx(1.0)
    assert ann_df.loc[ann_df["song_id"] == 2, "arousal_normalized"].item() == pytest.approx(0.0)
    assert ann_df.loc[ann_df["song_id"] == 3, "arousal_normalized"].item() == pytest.approx(-1.0)


def test_duplicate_song_id_detection(tmp_path: Path) -> None:
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    df1 = pd.DataFrame(
        {
            "song_id": [10, 10],
            "valence_mean": [5.0, 6.0],
            "valence_std": [0.2, 0.3],
            "arousal_mean": [5.0, 6.0],
            "arousal_std": [0.2, 0.3],
        }
    )
    df2 = pd.DataFrame(
        {
            "song_id": [11],
            "valence_mean": [5.0],
            "valence_std": [0.2],
            "arousal_mean": [5.0],
            "arousal_std": [0.2],
        }
    )
    df1.to_csv(ann_dir / "a1.csv", index=False)
    df2.to_csv(ann_dir / "a2.csv", index=False)

    with pytest.raises(DeamValidationError, match="duplicate song_id"):
        load_and_process_annotations(
            ann_dir,
            annotation_files=("a1.csv", "a2.csv"),
            common_columns=("song_id", "valence_mean", "valence_std", "arousal_mean", "arousal_std"),
        )


def test_missing_target_detection(tmp_path: Path) -> None:
    ann_dir = tmp_path / "annotations"
    ann_dir.mkdir()

    df1 = pd.DataFrame(
        {
            "song_id": [10],
            "valence_mean": [np.nan],
            "valence_std": [0.2],
            "arousal_mean": [5.0],
            "arousal_std": [0.2],
        }
    )
    df2 = pd.DataFrame(
        {
            "song_id": [11],
            "valence_mean": [5.0],
            "valence_std": [0.2],
            "arousal_mean": [5.0],
            "arousal_std": [0.2],
        }
    )
    df1.to_csv(ann_dir / "a1.csv", index=False)
    df2.to_csv(ann_dir / "a2.csv", index=False)

    with pytest.raises(DeamValidationError, match="missing value"):
        load_and_process_annotations(
            ann_dir,
            annotation_files=("a1.csv", "a2.csv"),
            common_columns=("song_id", "valence_mean", "valence_std", "arousal_mean", "arousal_std"),
        )


def test_unmatched_song_id_detection() -> None:
    features_df = pd.DataFrame({"song_id": [1, 2], "f0_mean": [0.1, 0.2]})
    annotations_df = pd.DataFrame(
        {
            "song_id": [1, 3],
            "valence_mean": [5.0, 6.0],
            "valence_std": [0.1, 0.2],
            "arousal_mean": [5.0, 6.0],
            "arousal_std": [0.1, 0.2],
            "valence_normalized": [0.0, 0.25],
            "arousal_normalized": [0.0, 0.25],
        }
    )

    with pytest.raises(DeamValidationError, match="unmatched"):
        join_features_and_annotations(features_df, annotations_df)


def test_end_to_end_pipeline_schema_and_dimensions(tmp_path: Path) -> None:
    features_dir = tmp_path / "features"
    ann_dir = tmp_path / "annotations"
    output_dir = tmp_path / "processed"
    features_dir.mkdir()
    ann_dir.mkdir()

    n_raw_features = 5
    for sid in (20, 10, 30):
        _write_acoustic_csv(
            features_dir / f"{sid}.csv",
            _make_feature_rows(4, n_raw_features, base=float(sid)),
        )

    pd.DataFrame(
        {
            "song_id": [20, 10],
            " valence_mean": [7.0, 3.0],
            " valence_std": [0.5, 0.4],
            " arousal_mean": [6.0, 2.0],
            " arousal_std": [0.3, 0.2],
        }
    ).to_csv(ann_dir / "a1.csv", index=False)

    pd.DataFrame(
        {
            "song_id": [30],
            " valence_mean": [5.0],
            " valence_std": [0.2],
            " extra_col": [9.9],
            " arousal_mean": [8.0],
            " arousal_std": [0.4],
        }
    ).to_csv(ann_dir / "a2.csv", index=False)

    cfg = DeamPreprocessingConfig(
        features_dir=features_dir,
        annotations_dir=ann_dir,
        output_dir=output_dir,
        annotation_files=("a1.csv", "a2.csv"),
        expected_acoustic_feature_count=n_raw_features,
    )
    summary = run_deam_preprocessing(cfg)

    assert summary["songs_processed"] == 3
    assert summary["matched_songs"] == 3
    assert summary["feature_column_count"] == 10
    assert summary["target_column_count"] == 6
    assert summary["final_dataset_dimensions"]["deam_song_level_features"] == [3, 11]
    assert summary["final_dataset_dimensions"]["deam_static_targets"] == [3, 7]
    assert summary["final_dataset_dimensions"]["deam_modeling_dataset"] == [3, 17]

    modeling_df = pd.read_csv(output_dir / "deam_modeling_dataset.csv")
    assert list(modeling_df["song_id"]) == [10, 20, 30]
    assert (output_dir / "deam_song_level_features.csv").exists()
    assert (output_dir / "deam_static_targets.csv").exists()

    loaded_summary = json.loads((output_dir / "preprocessing_summary.json").read_text(encoding="utf-8"))
    assert loaded_summary["matched_songs"] == 3
