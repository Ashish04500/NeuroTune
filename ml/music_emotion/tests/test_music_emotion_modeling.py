"""Synthetic unit tests for Phase 5 Step 2 music emotion training and evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.music_emotion.evaluate import (
    compute_residual_summary,
    evaluate_music_emotion_models,
)
from ml.music_emotion.model_config import NON_FEATURE_COLUMNS, MusicEmotionTrainingConfig
from ml.music_emotion.train import (
    assert_no_target_leakage,
    build_candidate_models,
    compute_regression_metrics,
    create_reproducible_splits,
    load_and_validate_modeling_dataset,
    train_music_emotion_models,
)
from ml.music_emotion.validation import DeamValidationError


def _make_synthetic_modeling_df(n_rows: int = 40, n_features: int = 8, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {
        "song_id": np.arange(1, n_rows + 1, dtype=np.int64),
    }
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    for i in range(n_features):
        data[f"feat_{i}_mean"] = X[:, i]

    valence_norm = np.clip(0.5 * X[:, 0] - 0.25 * X[:, 1] + rng.normal(0.0, 0.05, n_rows), -1.0, 1.0)
    arousal_norm = np.clip(0.6 * X[:, 2] + 0.2 * X[:, 3] + rng.normal(0.0, 0.05, n_rows), -1.0, 1.0)

    data["valence_mean"] = valence_norm * 4.0 + 5.0
    data["valence_std"] = np.full(n_rows, 0.5)
    data["arousal_mean"] = arousal_norm * 4.0 + 5.0
    data["arousal_std"] = np.full(n_rows, 0.5)
    data["valence_normalized"] = valence_norm
    data["arousal_normalized"] = arousal_norm
    return pd.DataFrame(data)


def test_input_schema_validation(tmp_path: Path) -> None:
    df = _make_synthetic_modeling_df(n_rows=20, n_features=6)
    csv_path = tmp_path / "modeling.csv"
    df.to_csv(csv_path, index=False)

    loaded_df, feat_cols = load_and_validate_modeling_dataset(
        csv_path,
        non_feature_columns=NON_FEATURE_COLUMNS,
        expected_feature_count=6,
        expected_row_count=20,
    )
    assert len(loaded_df) == 20
    assert len(feat_cols) == 6

    bad_df = df.drop(columns=["valence_normalized"])
    bad_path = tmp_path / "bad_modeling.csv"
    bad_df.to_csv(bad_path, index=False)
    with pytest.raises(DeamValidationError, match="missing required columns"):
        load_and_validate_modeling_dataset(
            bad_path,
            non_feature_columns=NON_FEATURE_COLUMNS,
            expected_feature_count=6,
            expected_row_count=20,
        )


def test_target_leakage_prevention() -> None:
    with pytest.raises(DeamValidationError, match="leakage"):
        assert_no_target_leakage(["feat_0_mean", "valence_std"], NON_FEATURE_COLUMNS)

    with pytest.raises(DeamValidationError, match="leakage"):
        assert_no_target_leakage(["feat_0_mean", "arousal_mean"], NON_FEATURE_COLUMNS)


def test_reproducible_splitting_shared_song_ids() -> None:
    df = _make_synthetic_modeling_df(n_rows=40, n_features=6)
    s1 = create_reproducible_splits(df, random_state=42)
    s2 = create_reproducible_splits(df, random_state=42)

    assert list(s1["train"]["song_id"]) == list(s2["train"]["song_id"])
    assert list(s1["val"]["song_id"]) == list(s2["val"]["song_id"])
    assert list(s1["test"]["song_id"]) == list(s2["test"]["song_id"])

    train_ids = set(s1["train"]["song_id"])
    val_ids = set(s1["val"]["song_id"])
    test_ids = set(s1["test"]["song_id"])
    assert len(train_ids) + len(val_ids) + len(test_ids) == 40
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)


def test_train_only_fitting_of_scaler_pipeline() -> None:
    df = _make_synthetic_modeling_df(n_rows=40, n_features=4)
    # Shift val/test features dramatically so full-dataset scaling would differ from train-only scaling
    splits = create_reproducible_splits(df, random_state=42)
    feat_cols = [f"feat_{i}_mean" for i in range(4)]

    X_train = splits["train"][feat_cols].copy()
    X_val = splits["val"][feat_cols].copy() + 1000.0
    y_train = splits["train"]["valence_normalized"].to_numpy()

    cfg = MusicEmotionTrainingConfig(expected_feature_count=4, expected_row_count=40)
    ridge_pipe = build_candidate_models(cfg)["ridge"]
    ridge_pipe.fit(X_train, y_train)
    _ = ridge_pipe.predict(X_val)

    fitted_mean = ridge_pipe.named_steps["scaler"].mean_
    expected_train_mean = X_train.to_numpy().mean(axis=0)
    np.testing.assert_allclose(fitted_mean, expected_train_mean, atol=1e-12)


def test_evaluation_metrics_and_residuals() -> None:
    y_true = np.array([0.0, 0.5, -0.5, 1.0])
    y_pred = np.array([0.0, 0.25, -0.25, 0.5])
    metrics = compute_regression_metrics(y_true, y_pred)

    assert metrics["mae"] == pytest.approx(0.25)
    assert metrics["rmse"] == pytest.approx(np.sqrt(0.375 / 4))
    assert metrics["r2"] < 1.0

    res_summary = compute_residual_summary(y_true - y_pred)
    assert res_summary["mean"] == pytest.approx(0.125)
    assert res_summary["abs_max"] == pytest.approx(0.5)


def test_end_to_end_training_saving_loading_and_evaluation(tmp_path: Path) -> None:
    df = _make_synthetic_modeling_df(n_rows=60, n_features=6)
    dataset_path = tmp_path / "deam_modeling_dataset.csv"
    models_dir = tmp_path / "models"
    df.to_csv(dataset_path, index=False)

    cfg = MusicEmotionTrainingConfig(
        dataset_path=dataset_path,
        models_dir=models_dir,
        expected_feature_count=6,
        expected_row_count=60,
        rf_n_estimators=20,
        et_n_estimators=20,
    )
    metadata = train_music_emotion_models(cfg)

    assert (models_dir / "valence_best_model.joblib").exists()
    assert (models_dir / "arousal_best_model.joblib").exists()
    assert (models_dir / "model_comparison.csv").exists()
    assert (models_dir / "feature_columns.json").exists()
    assert (models_dir / "split_song_ids.json").exists()
    assert (models_dir / "training_metadata.json").exists()
    assert metadata["feature_count"] == 6

    # Verify loaded model predicts cleanly
    loaded_valence = joblib.load(models_dir / "valence_best_model.joblib")
    feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
    preds = loaded_valence.predict(df[feat_cols].iloc[:5])
    assert preds.shape == (5,)

    # Run independent evaluation on untouched test split
    eval_report = evaluate_music_emotion_models(cfg)
    eval_dir = models_dir / "evaluation"
    assert (eval_dir / "final_evaluation.json").exists()
    assert (eval_dir / "test_predictions_and_residuals.csv").exists()
    assert (eval_dir / "residual_summary.json").exists()
    assert (eval_dir / "valence_actual_vs_predicted.png").exists()
    assert (eval_dir / "arousal_actual_vs_predicted.png").exists()
    assert (eval_dir / "valence_residuals_hist.png").exists()
    assert (eval_dir / "arousal_residuals_hist.png").exists()
    assert eval_report["n_test_samples"] == metadata["split_counts"]["test"]
