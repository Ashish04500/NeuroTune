"""Configuration for DEAM dataset preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEAM_FEATURES_DIR_ENV_VAR = "NEUROTUNE_DEAM_FEATURES_DIR"
DEAM_ANNOTATIONS_DIR_ENV_VAR = "NEUROTUNE_DEAM_ANNOTATIONS_DIR"
DEFAULT_FEATURES_DIR: Path | None = None
DEFAULT_ANNOTATIONS_DIR: Path | None = None
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "deam"

DEFAULT_ANNOTATION_FILES: tuple[str, ...] = (
    "static_annotations_averaged_songs_1_2000.csv",
    "static_annotations_averaged_songs_2000_2058.csv",
)

COMMON_ANNOTATION_COLUMNS: tuple[str, ...] = (
    "song_id",
    "valence_mean",
    "valence_std",
    "arousal_mean",
    "arousal_std",
)


@dataclass(frozen=True)
class DeamPreprocessingConfig:
    """Immutable configuration for the DEAM preprocessing pipeline."""

    features_dir: Path | None = DEFAULT_FEATURES_DIR
    annotations_dir: Path | None = DEFAULT_ANNOTATIONS_DIR
    output_dir: Path = DEFAULT_OUTPUT_DIR
    annotation_files: tuple[str, ...] = DEFAULT_ANNOTATION_FILES
    common_annotation_columns: tuple[str, ...] = COMMON_ANNOTATION_COLUMNS
    feature_delimiter: str = ";"
    frame_time_column: str = "frameTime"
    expected_acoustic_feature_count: int = 260
    std_ddof: int = 0
