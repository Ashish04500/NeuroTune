"""Configuration for the Phase 5 Step 4 DEAM-based music recommendation engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROCESSED_DEAM_DIR = PROJECT_ROOT / "ml" / "data" / "processed" / "deam"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "ml" / "models" / "music_emotion"


@dataclass(frozen=True)
class MusicRecommendationConfig:
    """Immutable configuration for DEAM catalogue generation, ranking, and feedback."""

    modeling_dataset_path: Path = DEFAULT_PROCESSED_DEAM_DIR / "deam_modeling_dataset.csv"
    models_dir: Path = DEFAULT_MODELS_DIR
    catalog_path: Path = DEFAULT_PROCESSED_DEAM_DIR / "deam_music_catalog.csv"
    feedback_path: Path = DEFAULT_PROCESSED_DEAM_DIR / "deam_music_feedback.jsonl"
    valence_model_filename: str = "valence_best_model.joblib"
    arousal_model_filename: str = "arousal_best_model.joblib"
    feature_columns_filename: str = "feature_columns.json"
    training_metadata_filename: str = "training_metadata.json"
    default_valence_weight: float = 0.5
    default_arousal_weight: float = 0.5
    default_top_n: int = 5
    default_diversity_strength: float = 0.0
    supported_modes: tuple[str, ...] = ("match", "shift")
