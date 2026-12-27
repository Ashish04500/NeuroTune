"""Training pipeline for DEAM valence and arousal regression models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.music_emotion.model_config import MusicEmotionTrainingConfig
from ml.music_emotion.validation import DeamValidationError

LOGGER = logging.getLogger(__name__)


def assert_no_target_leakage(
    feature_columns: Sequence[str],
    non_feature_columns: Sequence[str],
) -> None:
    """Ensure no target, annotation, or ID column appears in model inputs."""
    leaked = sorted(set(feature_columns) & set(non_feature_columns))
    if leaked:
        raise DeamValidationError(
            f"Target/metadata leakage detected in feature columns: {leaked}"
        )


def load_and_validate_modeling_dataset(
    dataset_path: Path,
    *,
    non_feature_columns: Sequence[str],
    expected_feature_count: int = 520,
    expected_row_count: int | None = 1802,
) -> tuple[pd.DataFrame, list[str]]:
    """Load and validate the preprocessed DEAM modeling dataset."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Modeling dataset not found: {dataset_path}")

    df = pd.read_csv(dataset_path)
    if expected_row_count is not None and len(df) != expected_row_count:
        raise DeamValidationError(
            f"Expected {expected_row_count} rows in {dataset_path}, found {len(df)}."
        )

    missing_required = [col for col in non_feature_columns if col not in df.columns]
    if missing_required:
        raise DeamValidationError(
            f"Modeling dataset is missing required columns: {missing_required}"
        )

    feature_cols = [col for col in df.columns if col not in non_feature_columns]
    assert_no_target_leakage(feature_cols, non_feature_columns)

    if len(feature_cols) != expected_feature_count:
        raise DeamValidationError(
            f"Expected {expected_feature_count} acoustic features, found {len(feature_cols)}."
        )

    if df["song_id"].duplicated().any():
        raise DeamValidationError("Modeling dataset contains duplicate song_id values.")

    if df.isna().any().any():
        raise DeamValidationError("Modeling dataset contains missing values.")

    numeric_cols = feature_cols + [col for col in non_feature_columns if col != "song_id"]
    numeric_values = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    if numeric_values.isna().any().any():
        raise DeamValidationError("Modeling dataset contains non-numeric values.")

    if not np.all(np.isfinite(numeric_values.to_numpy(dtype=np.float64))):
        raise DeamValidationError("Modeling dataset contains non-finite values.")

    for target_col in ("valence_normalized", "arousal_normalized"):
        out_of_bounds = (df[target_col] < -1.0) | (df[target_col] > 1.0)
        if out_of_bounds.any():
            raise DeamValidationError(
                f"Target column '{target_col}' has values outside [-1.0, 1.0]."
            )

    return df, feature_cols


def create_reproducible_splits(
    df: pd.DataFrame,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Create deterministic 70/15/15 train/val/test splits shared across targets."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-9:
        raise ValueError("Split ratios must sum to 1.0.")

    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        random_state=random_state,
        shuffle=True,
    )
    relative_test_ratio = test_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=random_state,
        shuffle=True,
    )

    train_ids = set(train_df["song_id"].tolist())
    val_ids = set(val_df["song_id"].tolist())
    test_ids = set(test_df["song_id"].tolist())
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise DeamValidationError("Overlap detected across train/val/test song_ids.")

    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


def build_candidate_models(config: MusicEmotionTrainingConfig) -> dict[str, BaseEstimator]:
    """Instantiate the four candidate regression models."""
    return {
        "dummy_mean": DummyRegressor(strategy="mean"),
        "ridge": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", RidgeCV(alphas=config.ridge_alphas)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=config.rf_n_estimators,
            max_depth=config.rf_max_depth,
            min_samples_leaf=config.rf_min_samples_leaf,
            random_state=config.random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=config.et_n_estimators,
            max_depth=config.et_max_depth,
            min_samples_leaf=config.et_min_samples_leaf,
            random_state=config.random_state,
            n_jobs=-1,
        ),
    }


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R^2 for regression predictions."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_music_emotion_models(
    config: MusicEmotionTrainingConfig | None = None,
) -> dict[str, Any]:
    """Train candidate models on train split, select best on val split, and save artifacts."""
    cfg = config or MusicEmotionTrainingConfig()
    df, feature_cols = load_and_validate_modeling_dataset(
        cfg.dataset_path,
        non_feature_columns=cfg.non_feature_columns,
        expected_feature_count=cfg.expected_feature_count,
        expected_row_count=cfg.expected_row_count,
    )

    splits = create_reproducible_splits(
        df,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        random_state=cfg.random_state,
    )

    X_train = splits["train"][feature_cols]
    X_val = splits["val"][feature_cols]

    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    comparison_rows: list[dict[str, Any]] = []
    best_models_info: dict[str, dict[str, Any]] = {}

    for target_col in cfg.target_columns:
        y_train = splits["train"][target_col].to_numpy(dtype=np.float64)
        y_val = splits["val"][target_col].to_numpy(dtype=np.float64)

        candidates = build_candidate_models(cfg)
        best_name: str | None = None
        best_estimator: BaseEstimator | None = None
        best_val_rmse = float("inf")
        best_row: dict[str, Any] | None = None

        for model_name, estimator in candidates.items():
            LOGGER.info("Training %s for target=%s", model_name, target_col)
            estimator.fit(X_train, y_train)

            train_pred = estimator.predict(X_train)
            val_pred = estimator.predict(X_val)

            train_metrics = compute_regression_metrics(y_train, train_pred)
            val_metrics = compute_regression_metrics(y_val, val_pred)

            row: dict[str, Any] = {
                "target": target_col,
                "model_name": model_name,
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "r2_train_val_gap": train_metrics["r2"] - val_metrics["r2"],
            }
            if model_name == "ridge" and isinstance(estimator, Pipeline):
                row["selected_ridge_alpha"] = float(estimator.named_steps["model"].alpha_)
            else:
                row["selected_ridge_alpha"] = None

            comparison_rows.append(row)

            if val_metrics["rmse"] < best_val_rmse:
                best_val_rmse = val_metrics["rmse"]
                best_name = model_name
                best_estimator = estimator
                best_row = row

        assert best_name is not None and best_estimator is not None and best_row is not None
        short_target = target_col.replace("_normalized", "")
        model_path = cfg.models_dir / f"{short_target}_best_model.joblib"
        joblib.dump(best_estimator, model_path)

        best_models_info[target_col] = {
            "best_model_name": best_name,
            "model_path": str(model_path),
            "validation_metrics": {
                "mae": best_row["val_mae"],
                "rmse": best_row["val_rmse"],
                "r2": best_row["val_r2"],
            },
            "train_metrics": {
                "mae": best_row["train_mae"],
                "rmse": best_row["train_rmse"],
                "r2": best_row["train_r2"],
            },
            "r2_train_val_gap": best_row["r2_train_val_gap"],
        }

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = cfg.models_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    feature_cols_path = cfg.models_dir / "feature_columns.json"
    feature_cols_path.write_text(json.dumps(feature_cols, indent=2), encoding="utf-8")

    split_ids = {
        split_name: [int(x) for x in split_df["song_id"].tolist()]
        for split_name, split_df in splits.items()
    }
    split_ids_path = cfg.models_dir / "split_song_ids.json"
    split_ids_path.write_text(json.dumps(split_ids, indent=2), encoding="utf-8")

    metadata: dict[str, Any] = {
        "dataset_path": str(cfg.dataset_path),
        "n_samples_total": int(len(df)),
        "split_counts": {k: len(v) for k, v in split_ids.items()},
        "feature_count": len(feature_cols),
        "random_state": cfg.random_state,
        "selection_criterion": "lowest_validation_rmse",
        "training_config": {
            "train_ratio": cfg.train_ratio,
            "val_ratio": cfg.val_ratio,
            "test_ratio": cfg.test_ratio,
            "ridge_alphas": list(cfg.ridge_alphas),
            "rf_n_estimators": cfg.rf_n_estimators,
            "rf_max_depth": cfg.rf_max_depth,
            "rf_min_samples_leaf": cfg.rf_min_samples_leaf,
            "et_n_estimators": cfg.et_n_estimators,
            "et_max_depth": cfg.et_max_depth,
            "et_min_samples_leaf": cfg.et_min_samples_leaf,
        },
        "best_models": best_models_info,
        "artifacts": {
            "model_comparison_csv": str(comparison_path),
            "feature_columns_json": str(feature_cols_path),
            "split_song_ids_json": str(split_ids_path),
        },
    }
    metadata_path = cfg.models_dir / "training_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info("Training complete. Metadata written to %s", metadata_path)
    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and compare DEAM music emotion regression models."
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    default_cfg = MusicEmotionTrainingConfig()
    cfg = MusicEmotionTrainingConfig(
        dataset_path=args.dataset_path or default_cfg.dataset_path,
        models_dir=args.models_dir or default_cfg.models_dir,
    )
    metadata = train_music_emotion_models(cfg)
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
