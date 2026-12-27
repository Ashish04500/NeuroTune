"""Configuration for Phase 5 Step 2 Music Emotion Prediction models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELING_DATASET_PATH = (
    PROJECT_ROOT / "ml" / "data" / "processed" / "deam" / "deam_modeling_dataset.csv"
)
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ml" / "models" / "music_emotion"

TARGET_COLUMNS: tuple[str, ...] = (
    "valence_normalized",
    "arousal_normalized",
)

NON_FEATURE_COLUMNS: tuple[str, ...] = (
    "song_id",
    "valence_mean",
    "valence_std",
    "arousal_mean",
    "arousal_std",
    "valence_normalized",
    "arousal_normalized",
)


@dataclass(frozen=True)
class MusicEmotionTrainingConfig:
    """Immutable configuration for training and evaluating DEAM emotion models."""

    dataset_path: Path = DEFAULT_MODELING_DATASET_PATH
    models_dir: Path = DEFAULT_MODELS_DIR
    target_columns: tuple[str, ...] = TARGET_COLUMNS
    non_feature_columns: tuple[str, ...] = NON_FEATURE_COLUMNS
    expected_feature_count: int = 520
    expected_row_count: int | None = 1802
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    ridge_alphas: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0, 1000.0)
    rf_n_estimators: int = 200
    rf_max_depth: int | None = 16
    rf_min_samples_leaf: int = 3
    et_n_estimators: int = 200
    et_max_depth: int | None = 16
    et_min_samples_leaf: int = 3
