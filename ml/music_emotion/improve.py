"""Phase 5 Step 3: Regularization, pipeline experiments, CV, and feature importance."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.music_emotion.evaluate import _plot_actual_vs_predicted, compute_residual_summary
from ml.music_emotion.model_config import (
    DEFAULT_MODELING_DATASET_PATH,
    DEFAULT_MODELS_DIR,
    NON_FEATURE_COLUMNS,
    TARGET_COLUMNS,
)
from ml.music_emotion.train import (
    compute_regression_metrics,
    load_and_validate_modeling_dataset,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImprovementConfig:
    """Configuration for Phase 5 Step 3 model improvement and generalization."""

    dataset_path: Path = DEFAULT_MODELING_DATASET_PATH
    baseline_models_dir: Path = DEFAULT_MODELS_DIR
    improvement_dir: Path = DEFAULT_MODELS_DIR / "improvement"
    target_columns: tuple[str, ...] = TARGET_COLUMNS
    non_feature_columns: tuple[str, ...] = NON_FEATURE_COLUMNS
    expected_feature_count: int = 520
    expected_row_count: int | None = 1802
    cv_folds: int = 5
    random_state: int = 42
    permutation_repeats: int = 10


def build_improvement_candidates(
    *,
    n_features: int,
    n_train_samples: int,
    random_state: int = 42,
) -> dict[str, tuple[str, Callable[[], BaseEstimator]]]:
    """Return candidate model factories grouped by experiment family."""
    max_pca_50 = max(1, min(50, n_features, n_train_samples - 1))
    max_pca_100 = max(1, min(100, n_features, n_train_samples - 1))
    k_100 = max(1, min(100, n_features))
    k_150 = max(1, min(150, n_features))

    return {
        # A. Baseline references
        "baseline_dummy_mean": (
            "baseline",
            lambda: DummyRegressor(strategy="mean"),
        ),
        "baseline_rf": (
            "baseline",
            lambda: RandomForestRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "baseline_et": (
            "baseline",
            lambda: ExtraTreesRegressor(
                n_estimators=200,
                max_depth=16,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        # B. Regularized tree ensembles
        "rf_reg_d10_leaf8_feat03": (
            "regularized_tree",
            lambda: RandomForestRegressor(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=8,
                min_samples_split=16,
                max_features=0.3,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "rf_reg_d12_leaf5_sqrt": (
            "regularized_tree",
            lambda: RandomForestRegressor(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                min_samples_split=10,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "et_reg_d10_leaf8_feat03": (
            "regularized_tree",
            lambda: ExtraTreesRegressor(
                n_estimators=250,
                max_depth=10,
                min_samples_leaf=8,
                min_samples_split=16,
                max_features=0.3,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "et_reg_d12_leaf5_sqrt": (
            "regularized_tree",
            lambda: ExtraTreesRegressor(
                n_estimators=250,
                max_depth=12,
                min_samples_leaf=5,
                min_samples_split=10,
                max_features="sqrt",
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        "et_reg_d14_leaf4_feat05": (
            "regularized_tree",
            lambda: ExtraTreesRegressor(
                n_estimators=250,
                max_depth=14,
                min_samples_leaf=4,
                min_samples_split=8,
                max_features=0.5,
                random_state=random_state,
                n_jobs=-1,
            ),
        ),
        # C. Ridge regression sweep (train-only StandardScaler in Pipeline)
        "ridge_alpha_50": (
            "ridge",
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=50.0))]),
        ),
        "ridge_alpha_200": (
            "ridge",
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=200.0))]),
        ),
        "ridge_alpha_500": (
            "ridge",
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=500.0))]),
        ),
        "ridge_alpha_1000": (
            "ridge",
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1000.0))]),
        ),
        "ridge_alpha_2000": (
            "ridge",
            lambda: Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=2000.0))]),
        ),
        # D. Train-only PCA & Feature Selection Pipelines
        "pca_50_ridge": (
            "pca_pipeline",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=max_pca_50, random_state=random_state)),
                    ("model", Ridge(alpha=50.0)),
                ]
            ),
        ),
        "pca_100_ridge": (
            "pca_pipeline",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("pca", PCA(n_components=max_pca_100, random_state=random_state)),
                    ("model", Ridge(alpha=100.0)),
                ]
            ),
        ),
        "select_k100_ridge": (
            "feature_selection_pipeline",
            lambda: Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("select", SelectKBest(score_func=f_regression, k=k_100)),
                    ("model", Ridge(alpha=100.0)),
                ]
            ),
        ),
        "select_k150_et_reg": (
            "feature_selection_pipeline",
            lambda: Pipeline(
                [
                    ("select", SelectKBest(score_func=f_regression, k=k_150)),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=250,
                            max_depth=12,
                            min_samples_leaf=5,
                            min_samples_split=10,
                            max_features=0.5,
                            random_state=random_state,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    }


def evaluate_candidate_with_cv(
    estimator_factory: Callable[[], BaseEstimator],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    cv_folds: int = 5,
    random_state: int = 42,
) -> tuple[BaseEstimator, dict[str, Any], list[float]]:
    """Run K-fold CV strictly within X_train, fit on full X_train, and score on X_val."""
    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    cv_scores = cross_val_score(
        estimator_factory(),
        X_train,
        y_train,
        cv=kf,
        scoring="r2",
        n_jobs=-1,
    )

    fitted_model = estimator_factory()
    fitted_model.fit(X_train, y_train)

    train_pred = fitted_model.predict(X_train)
    val_pred = fitted_model.predict(X_val)

    train_metrics = compute_regression_metrics(y_train, train_pred)
    val_metrics = compute_regression_metrics(y_val, val_pred)

    metrics = {
        "train_mae": train_metrics["mae"],
        "train_rmse": train_metrics["rmse"],
        "train_r2": train_metrics["r2"],
        "cv_r2_mean": float(np.mean(cv_scores)),
        "cv_r2_std": float(np.std(cv_scores, ddof=0)),
        "val_mae": val_metrics["mae"],
        "val_rmse": val_metrics["rmse"],
        "val_r2": val_metrics["r2"],
        "r2_train_val_gap": train_metrics["r2"] - val_metrics["r2"],
    }
    return fitted_model, metrics, [float(s) for s in cv_scores]


def compute_tree_feature_importance_table(
    estimator: BaseEstimator,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Extract sorted tree-based feature importances from an estimator or Pipeline."""
    model = estimator
    selected_cols = list(feature_columns)

    if isinstance(estimator, Pipeline):
        if "select" in estimator.named_steps:
            support = estimator.named_steps["select"].get_support()
            selected_cols = [c for c, keep in zip(feature_columns, support) if keep]
        model = estimator.named_steps["model"]

    if not hasattr(model, "feature_importances_"):
        raise ValueError("Estimator does not expose feature_importances_.")

    importances = np.asarray(model.feature_importances_, dtype=np.float64)
    df = pd.DataFrame(
        {
            "feature": selected_cols,
            "tree_importance": importances,
        }
    ).sort_values("tree_importance", ascending=False, kind="mergesort")
    df["rank"] = np.arange(1, len(df) + 1)
    return df[["rank", "feature", "tree_importance"]].reset_index(drop=True)


def compute_validation_permutation_importance(
    estimator: BaseEstimator,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_columns: Sequence[str],
    *,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute permutation importance (R^2 drop) on the validation split."""
    perm = permutation_importance(
        estimator,
        X_val,
        y_val,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )
    df = pd.DataFrame(
        {
            "feature": list(feature_columns),
            "importance_mean": perm.importances_mean,
            "importance_std": perm.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, kind="mergesort")
    df["rank"] = np.arange(1, len(df) + 1)
    return df[["rank", "feature", "importance_mean", "importance_std"]].reset_index(drop=True)


def _plot_train_vs_val_r2(
    comparison_df: pd.DataFrame,
    *,
    target_col: str,
    output_path: Path,
) -> None:
    """Render a horizontal Train R^2 vs Val R^2 comparison chart using Pillow."""
    sub = comparison_df[comparison_df["target"] == target_col].sort_values(
        "val_r2", ascending=False
    )
    width, height = 860, max(420, 70 + 36 * len(sub))
    pad_left, pad_right, pad_top = 240, 40, 60

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    plot_w = width - pad_left - pad_right

    draw.text((20, 18), f"{target_col}: Train R^2 (blue) vs Validation R^2 (green)", fill=(20, 24, 30))

    for idx, (_, row) in enumerate(sub.iterrows()):
        y = pad_top + idx * 36
        name = str(row["model_name"])
        tr_r2 = max(0.0, min(1.0, float(row["train_r2"])))
        va_r2 = max(0.0, min(1.0, float(row["val_r2"])))

        draw.text((16, y + 6), name[:28], fill=(40, 45, 55))
        # Train bar
        draw.rectangle([pad_left, y + 2, pad_left + int(tr_r2 * plot_w), y + 13], fill=(90, 145, 210))
        # Val bar
        draw.rectangle([pad_left, y + 16, pad_left + int(va_r2 * plot_w), y + 27], fill=(46, 154, 110))
        draw.text(
            (pad_left + int(max(tr_r2, va_r2) * plot_w) + 6, y + 8),
            f"{float(row['val_r2']):.3f}",
            fill=(40, 45, 55),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def run_improvement_experiments(
    config: ImprovementConfig | None = None,
) -> dict[str, Any]:
    """Run Step 3 regularization/pipeline experiments, feature importance, and test eval."""
    cfg = config or ImprovementConfig()
    cfg.improvement_dir.mkdir(parents=True, exist_ok=True)

    split_ids: dict[str, list[int]] = json.loads(
        (cfg.baseline_models_dir / "split_song_ids.json").read_text(encoding="utf-8")
    )
    baseline_eval: dict[str, Any] = json.loads(
        (cfg.baseline_models_dir / "evaluation" / "final_evaluation.json").read_text(
            encoding="utf-8"
        )
    )
    feature_cols: list[str] = json.loads(
        (cfg.baseline_models_dir / "feature_columns.json").read_text(encoding="utf-8")
    )

    df, loaded_cols = load_and_validate_modeling_dataset(
        cfg.dataset_path,
        non_feature_columns=cfg.non_feature_columns,
        expected_feature_count=len(feature_cols),
        expected_row_count=cfg.expected_row_count,
    )
    if loaded_cols != feature_cols:
        raise ValueError("Feature column order mismatch against baseline feature_columns.json.")

    train_df = df.set_index("song_id").loc[split_ids["train"]].reset_index()
    val_df = df.set_index("song_id").loc[split_ids["val"]].reset_index()
    test_df = df.set_index("song_id").loc[split_ids["test"]].reset_index()

    X_train = train_df[feature_cols]
    X_val = val_df[feature_cols]
    X_test = test_df[feature_cols]

    candidates = build_improvement_candidates(
        n_features=len(feature_cols),
        n_train_samples=len(X_train),
        random_state=cfg.random_state,
    )

    comparison_rows: list[dict[str, Any]] = []
    cv_details: dict[str, dict[str, list[float]]] = {}
    selected_summary: dict[str, Any] = {}
    final_eval_targets: dict[str, Any] = {}

    for target_col in cfg.target_columns:
        short_target = target_col.replace("_normalized", "")
        y_train = train_df[target_col].to_numpy(dtype=np.float64)
        y_val = val_df[target_col].to_numpy(dtype=np.float64)
        y_test = test_df[target_col].to_numpy(dtype=np.float64)

        cv_details[target_col] = {}
        best_name: str | None = None
        best_family: str | None = None
        best_model: BaseEstimator | None = None
        best_metrics: dict[str, Any] | None = None
        best_val_rmse = float("inf")

        best_tree_name: str | None = None
        best_tree_model: BaseEstimator | None = None
        best_tree_val_rmse = float("inf")

        for model_name, (family, factory) in candidates.items():
            LOGGER.info("Evaluating [%s] %s for %s", family, model_name, target_col)
            fitted, metrics, fold_scores = evaluate_candidate_with_cv(
                factory,
                X_train,
                y_train,
                X_val,
                y_val,
                cv_folds=cfg.cv_folds,
                random_state=cfg.random_state,
            )
            cv_details[target_col][model_name] = fold_scores
            comparison_rows.append(
                {
                    "target": target_col,
                    "experiment_family": family,
                    "model_name": model_name,
                    **metrics,
                }
            )

            if metrics["val_rmse"] < best_val_rmse:
                best_val_rmse = metrics["val_rmse"]
                best_name = model_name
                best_family = family
                best_model = fitted
                best_metrics = metrics

            if family in {"baseline", "regularized_tree"} and model_name != "baseline_dummy_mean":
                if metrics["val_rmse"] < best_tree_val_rmse:
                    best_tree_val_rmse = metrics["val_rmse"]
                    best_tree_name = model_name
                    best_tree_model = fitted

        assert best_name is not None and best_model is not None and best_metrics is not None
        assert best_tree_model is not None

        model_out = cfg.improvement_dir / f"{short_target}_improved_model.joblib"
        joblib.dump(best_model, model_out)

        # Feature importance: tree-based (exploratory) + validation permutation importance
        tree_imp_df = compute_tree_feature_importance_table(best_tree_model, feature_cols)
        tree_imp_path = cfg.improvement_dir / f"{short_target}_tree_feature_importance.csv"
        tree_imp_df.to_csv(tree_imp_path, index=False)

        perm_imp_df = compute_validation_permutation_importance(
            best_model,
            X_val,
            y_val,
            feature_cols,
            n_repeats=cfg.permutation_repeats,
            random_state=cfg.random_state,
        )
        perm_imp_path = cfg.improvement_dir / f"{short_target}_permutation_importance_val.csv"
        perm_imp_df.to_csv(perm_imp_path, index=False)

        # Evaluate selected model once on the previously evaluated holdout test set
        test_pred = best_model.predict(X_test).astype(np.float64)
        test_metrics = compute_regression_metrics(y_test, test_pred)
        res_summary = compute_residual_summary(y_test - test_pred)

        scatter_path = cfg.improvement_dir / f"{short_target}_actual_vs_predicted.png"
        _plot_actual_vs_predicted(
            y_test,
            test_pred,
            title=f"{short_target.title()} Improved ({best_name}): Actual vs Predicted",
            metrics=test_metrics,
            output_path=scatter_path,
        )

        base_target_eval = baseline_eval["targets"][target_col]
        base_val_r2 = float(base_target_eval["validation_metrics"]["r2"])
        base_test_r2 = float(base_target_eval["test_metrics"]["r2"])

        selected_summary[target_col] = {
            "selected_model_name": best_name,
            "experiment_family": best_family,
            "model_path": str(model_out),
            "tree_importance_source_model": best_tree_name,
            "tree_feature_importance_csv": str(tree_imp_path),
            "permutation_importance_val_csv": str(perm_imp_path),
            "top_5_tree_features": tree_imp_df.head(5)["feature"].tolist(),
            "top_5_val_permutation_features": perm_imp_df.head(5)["feature"].tolist(),
            "metrics_train_cv_val": best_metrics,
        }

        final_eval_targets[target_col] = {
            "baseline_model": base_target_eval["selected_model"],
            "baseline_validation_metrics": base_target_eval["validation_metrics"],
            "baseline_test_metrics": base_target_eval["test_metrics"],
            "improved_model": best_name,
            "improved_validation_metrics": {
                "mae": best_metrics["val_mae"],
                "rmse": best_metrics["val_rmse"],
                "r2": best_metrics["val_r2"],
            },
            "improved_cv_r2": {
                "mean": best_metrics["cv_r2_mean"],
                "std": best_metrics["cv_r2_std"],
            },
            "improved_train_val_r2_gap": best_metrics["r2_train_val_gap"],
            "improved_test_metrics": test_metrics,
            "improved_test_residual_summary": res_summary,
            "delta_val_r2": best_metrics["val_r2"] - base_val_r2,
            "delta_test_r2": test_metrics["r2"] - base_test_r2,
            "actual_vs_predicted_plot": str(scatter_path),
        }

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = cfg.improvement_dir / "candidate_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    for target_col in cfg.target_columns:
        short_target = target_col.replace("_normalized", "")
        _plot_train_vs_val_r2(
            comparison_df,
            target_col=target_col,
            output_path=cfg.improvement_dir / f"{short_target}_model_comparison.png",
        )

    cv_path = cfg.improvement_dir / "cv_results.json"
    cv_path.write_text(json.dumps(cv_details, indent=2), encoding="utf-8")

    metadata = {
        "dataset_path": str(cfg.dataset_path),
        "split_song_ids_source": str(cfg.baseline_models_dir / "split_song_ids.json"),
        "split_counts": {k: len(v) for k, v in split_ids.items()},
        "cv_folds": cfg.cv_folds,
        "random_state": cfg.random_state,
        "selection_criterion": "lowest_validation_rmse",
        "selected_models": selected_summary,
        "feature_importance_limitations": (
            "Acoustic features in DEAM are highly collinear; tree and permutation importances "
            "are exploratory only and do not establish musical or psychological causation."
        ),
    }
    meta_path = cfg.improvement_dir / "improvement_training_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    final_eval = {
        "holdout_integrity_note": (
            "The 271-song test split is the same held-out test set evaluated once in Step 2 "
            "(not a newly untouched test set). All model selection and hyperparameter choices "
            "were made strictly using training CV and validation metrics."
        ),
        "n_test_samples": len(test_df),
        "targets": final_eval_targets,
    }
    eval_path = cfg.improvement_dir / "final_improvement_evaluation.json"
    eval_path.write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    LOGGER.info("Step 3 improvement experiments complete. Report: %s", eval_path)
    return final_eval


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 5 Step 3 model improvement & generalization experiments."
    )
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--baseline-models-dir", type=Path, default=None)
    parser.add_argument("--improvement-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    default_cfg = ImprovementConfig()
    cfg = ImprovementConfig(
        dataset_path=args.dataset_path or default_cfg.dataset_path,
        baseline_models_dir=args.baseline_models_dir or default_cfg.baseline_models_dir,
        improvement_dir=args.improvement_dir or default_cfg.improvement_dir,
    )
    report = run_improvement_experiments(cfg)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
