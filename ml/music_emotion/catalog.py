"""DEAM music emotion prediction catalogue generation and loading."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from ml.music_emotion.recommendation_config import MusicRecommendationConfig
from ml.music_emotion.validation import DeamValidationError

LOGGER = logging.getLogger(__name__)

CATALOG_VERSION = "1.0.0"
GROUND_TRUTH_TARGET_COLUMNS: tuple[str, ...] = (
    "valence_mean",
    "valence_std",
    "arousal_mean",
    "arousal_std",
    "valence_normalized",
    "arousal_normalized",
)


def generate_deam_music_catalog(
    config: MusicRecommendationConfig | None = None,
) -> pd.DataFrame:
    """Predict valence/arousal for all DEAM songs using saved models and write catalogue."""
    cfg = config or MusicRecommendationConfig()

    feature_cols_path = cfg.models_dir / cfg.feature_columns_filename
    valence_model_path = cfg.models_dir / cfg.valence_model_filename
    arousal_model_path = cfg.models_dir / cfg.arousal_model_filename
    metadata_path = cfg.models_dir / cfg.training_metadata_filename

    for required_path in (
        cfg.modeling_dataset_path,
        feature_cols_path,
        valence_model_path,
        arousal_model_path,
    ):
        if not required_path.exists():
            raise FileNotFoundError(f"Required artifact not found: {required_path}")

    feature_cols: list[str] = json.loads(feature_cols_path.read_text(encoding="utf-8"))
    if any(col in GROUND_TRUTH_TARGET_COLUMNS or col == "song_id" for col in feature_cols):
        raise DeamValidationError("Feature column list contains non-feature target/ID columns.")

    valence_model_name = "extra_trees"
    arousal_model_name = "random_forest"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        best = metadata.get("best_models", {})
        valence_model_name = str(
            best.get("valence_normalized", {}).get("best_model_name", valence_model_name)
        )
        arousal_model_name = str(
            best.get("arousal_normalized", {}).get("best_model_name", arousal_model_name)
        )

    df = pd.read_csv(cfg.modeling_dataset_path)
    missing_cols = [c for c in ["song_id", *feature_cols] if c not in df.columns]
    if missing_cols:
        raise DeamValidationError(
            f"Modeling dataset missing required columns for catalogue prediction: {missing_cols[:10]}"
        )

    if df["song_id"].duplicated().any():
        raise DeamValidationError("Modeling dataset contains duplicate song_id values.")

    # Use strictly song_id and the 520 acoustic feature columns in exact saved order.
    X = df[feature_cols]
    if X.isna().any().any() or not np.all(np.isfinite(X.to_numpy(dtype=np.float64))):
        raise DeamValidationError("Acoustic features contain missing or non-finite values.")

    valence_model = joblib.load(valence_model_path)
    arousal_model = joblib.load(arousal_model_path)

    pred_valence = np.asarray(valence_model.predict(X), dtype=np.float64)
    pred_arousal = np.asarray(arousal_model.predict(X), dtype=np.float64)

    for label, preds in (("predicted_valence", pred_valence), ("predicted_arousal", pred_arousal)):
        if not np.all(np.isfinite(preds)):
            raise DeamValidationError(f"Model produced non-finite values for {label}.")
        if np.any((preds < -1.0) | (preds > 1.0)):
            raise DeamValidationError(f"Model produced out-of-range [-1, 1] values for {label}.")

    catalog_df = (
        pd.DataFrame(
            {
                "song_id": df["song_id"].astype(np.int64),
                "predicted_valence": pred_valence,
                "predicted_arousal": pred_arousal,
                "valence_model": valence_model_name,
                "arousal_model": arousal_model_name,
                "catalog_version": CATALOG_VERSION,
            }
        )
        .sort_values("song_id", kind="mergesort")
        .reset_index(drop=True)
    )

    cfg.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    catalog_df.to_csv(cfg.catalog_path, index=False)
    LOGGER.info(
        "Generated DEAM music catalogue with %d songs at %s",
        len(catalog_df),
        cfg.catalog_path,
    )
    return catalog_df


def load_music_catalog(catalog_path: Path | None = None) -> pd.DataFrame:
    """Load and validate the predicted DEAM music catalogue (no ground-truth labels)."""
    path = catalog_path or MusicRecommendationConfig().catalog_path
    if not path.exists():
        raise FileNotFoundError(f"DEAM music catalogue not found: {path}")

    df = pd.read_csv(path)
    required = ("song_id", "predicted_valence", "predicted_arousal")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DeamValidationError(f"Catalogue missing required columns: {missing}")

    leaked_truth = [c for c in GROUND_TRUTH_TARGET_COLUMNS if c in df.columns]
    if leaked_truth:
        raise DeamValidationError(
            f"Catalogue must not contain ground-truth annotation columns: {leaked_truth}"
        )

    if df.empty:
        raise DeamValidationError("DEAM music catalogue is empty.")

    if df["song_id"].duplicated().any():
        raise DeamValidationError("DEAM music catalogue contains duplicate song_id values.")

    for col in ("predicted_valence", "predicted_arousal"):
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().any() or not np.all(np.isfinite(vals)):
            raise DeamValidationError(f"Catalogue column '{col}' contains invalid values.")
        if ((vals < -1.0) | (vals > 1.0)).any():
            raise DeamValidationError(f"Catalogue column '{col}' has values outside [-1, 1].")
        df[col] = vals.astype(np.float64)

    df["song_id"] = pd.to_numeric(df["song_id"], errors="raise").astype(np.int64)
    return df.sort_values("song_id", kind="mergesort").reset_index(drop=True)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate DEAM predicted music emotion catalogue from saved models."
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    default_cfg = MusicRecommendationConfig()
    cfg = MusicRecommendationConfig(
        modeling_dataset_path=args.dataset_path or default_cfg.modeling_dataset_path,
        models_dir=args.models_dir or default_cfg.models_dir,
        catalog_path=args.catalog_path or default_cfg.catalog_path,
    )
    df = generate_deam_music_catalog(cfg)
    print(
        json.dumps(
            {
                "catalog_path": str(cfg.catalog_path),
                "n_songs": int(len(df)),
                "columns": list(df.columns),
                "predicted_valence_range": [
                    float(df["predicted_valence"].min()),
                    float(df["predicted_valence"].max()),
                ],
                "predicted_arousal_range": [
                    float(df["predicted_arousal"].min()),
                    float(df["predicted_arousal"].max()),
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
