"""Synthetic unit tests for Phase 5 Step 3 improvement and feature importance."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from ml.music_emotion.evaluate import evaluate_music_emotion_models
from ml.music_emotion.improve import (
    ImprovementConfig,
    build_improvement_candidates,
    compute_tree_feature_importance_table,
    compute_validation_permutation_importance,
    evaluate_candidate_with_cv,
    run_improvement_experiments,
)
from ml.music_emotion.model_config import MusicEmotionTrainingConfig
from ml.music_emotion.train import train_music_emotion_models


def _make_synthetic_df(n_rows: int = 60, n_features: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    data: dict[str, np.ndarray] = {"song_id": np.arange(1, n_rows + 1, dtype=np.int64)}
    for i in range(n_features):
        data[f"feat_{i}_mean"] = X[:, i]

    v = np.clip(0.5 * X[:, 0] - 0.3 * X[:, 1] + rng.normal(0.0, 0.05, n_rows), -1.0, 1.0)
    a = np.clip(0.6 * X[:, 2] + 0.25 * X[:, 3] + rng.normal(0.0, 0.05, n_rows), -1.0, 1.0)
    data["valence_mean"] = v * 4.0 + 5.0
    data["valence_std"] = np.full(n_rows, 0.4)
    data["arousal_mean"] = a * 4.0 + 5.0
    data["arousal_std"] = np.full(n_rows, 0.4)
    data["valence_normalized"] = v
    data["arousal_normalized"] = a
    return pd.DataFrame(data)


def test_reproducible_cv_and_hyperparameter_config() -> None:
    df = _make_synthetic_df(n_rows=50, n_features=10)
    feat_cols = [f"feat_{i}_mean" for i in range(10)]
    X_train = df[feat_cols].iloc[:35]
    y_train = df["valence_normalized"].iloc[:35].to_numpy()
    X_val = df[feat_cols].iloc[35:45]
    y_val = df["valence_normalized"].iloc[35:45].to_numpy()

    candidates = build_improvement_candidates(
        n_features=10,
        n_train_samples=35,
        random_state=42,
    )
    assert "rf_reg_d10_leaf8_feat03" in candidates
    assert "et_reg_d12_leaf5_sqrt" in candidates
    assert "pca_50_ridge" in candidates
    assert "select_k100_ridge" in candidates

    _, m1, folds1 = evaluate_candidate_with_cv(
        candidates["ridge_alpha_200"][1],
        X_train,
        y_train,
        X_val,
        y_val,
        cv_folds=3,
        random_state=42,
    )
    _, m2, folds2 = evaluate_candidate_with_cv(
        candidates["ridge_alpha_200"][1],
        X_train,
        y_train,
        X_val,
        y_val,
        cv_folds=3,
        random_state=42,
    )
    assert folds1 == pytest.approx(folds2)
    assert m1["val_rmse"] == pytest.approx(m2["val_rmse"])


def test_pipeline_no_data_leakage() -> None:
    df = _make_synthetic_df(n_rows=50, n_features=8)
    feat_cols = [f"feat_{i}_mean" for i in range(8)]
    X_train = df[feat_cols].iloc[:35].copy()
    X_val = df[feat_cols].iloc[35:].copy() + 500.0
    y_train = df["valence_normalized"].iloc[:35].to_numpy()

    candidates = build_improvement_candidates(n_features=8, n_train_samples=35, random_state=42)
    pca_pipe = candidates["pca_50_ridge"][1]()
    pca_pipe.fit(X_train, y_train)
    _ = pca_pipe.predict(X_val)

    np.testing.assert_allclose(
        pca_pipe.named_steps["scaler"].mean_,
        X_train.to_numpy().mean(axis=0),
        atol=1e-12,
    )


def test_feature_importance_and_end_to_end_improvement(tmp_path: Path) -> None:
    df = _make_synthetic_df(n_rows=60, n_features=8)
    dataset_path = tmp_path / "deam_modeling_dataset.csv"
    models_dir = tmp_path / "models"
    imp_dir = models_dir / "improvement"
    df.to_csv(dataset_path, index=False)

    base_cfg = MusicEmotionTrainingConfig(
        dataset_path=dataset_path,
        models_dir=models_dir,
        expected_feature_count=8,
        expected_row_count=60,
        rf_n_estimators=15,
        et_n_estimators=15,
    )
    train_music_emotion_models(base_cfg)
    evaluate_music_emotion_models(base_cfg)

    imp_cfg = ImprovementConfig(
        dataset_path=dataset_path,
        baseline_models_dir=models_dir,
        improvement_dir=imp_dir,
        expected_feature_count=8,
        expected_row_count=60,
        cv_folds=3,
        permutation_repeats=3,
    )
    report = run_improvement_experiments(imp_cfg)

    assert (imp_dir / "candidate_comparison.csv").exists()
    assert (imp_dir / "cv_results.json").exists()
    assert (imp_dir / "valence_tree_feature_importance.csv").exists()
    assert (imp_dir / "arousal_tree_feature_importance.csv").exists()
    assert (imp_dir / "valence_permutation_importance_val.csv").exists()
    assert (imp_dir / "arousal_permutation_importance_val.csv").exists()
    assert (imp_dir / "valence_improved_model.joblib").exists()
    assert (imp_dir / "arousal_improved_model.joblib").exists()
    assert (imp_dir / "final_improvement_evaluation.json").exists()

    # Check reload + prediction consistency
    feat_cols = json.loads((models_dir / "feature_columns.json").read_text(encoding="utf-8"))
    reloaded = joblib.load(imp_dir / "valence_improved_model.joblib")
    p1 = reloaded.predict(df[feat_cols].iloc[:5])
    p2 = reloaded.predict(df[feat_cols].iloc[:5])
    np.testing.assert_allclose(p1, p2)

    # Check feature importance helper directly
    tree_imp = compute_tree_feature_importance_table(
        build_improvement_candidates(n_features=8, n_train_samples=42)["rf_reg_d10_leaf8_feat03"][1]().fit(
            df[feat_cols].iloc[:42], df["valence_normalized"].iloc[:42]
        ),
        feat_cols,
    )
    assert list(tree_imp.columns) == ["rank", "feature", "tree_importance"]
    assert len(tree_imp) == 8

    perm_imp = compute_validation_permutation_importance(
        reloaded,
        df[feat_cols].iloc[42:52],
        df["valence_normalized"].iloc[42:52].to_numpy(),
        feat_cols,
        n_repeats=3,
        random_state=42,
    )
    assert list(perm_imp.columns) == ["rank", "feature", "importance_mean", "importance_std"]
    assert report["n_test_samples"] == 9
