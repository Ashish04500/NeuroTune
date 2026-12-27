"""Independent test-set evaluation and visualization for DEAM emotion models."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from ml.music_emotion.model_config import MusicEmotionTrainingConfig
from ml.music_emotion.train import (
    compute_regression_metrics,
    load_and_validate_modeling_dataset,
)

LOGGER = logging.getLogger(__name__)


def compute_residual_summary(residuals: np.ndarray) -> dict[str, float]:
    """Compute descriptive statistics for prediction residuals (actual - predicted)."""
    return {
        "mean": float(np.mean(residuals)),
        "std": float(np.std(residuals, ddof=0)),
        "min": float(np.min(residuals)),
        "q25": float(np.percentile(residuals, 25)),
        "median": float(np.median(residuals)),
        "q75": float(np.percentile(residuals, 75)),
        "max": float(np.max(residuals)),
        "abs_max": float(np.max(np.abs(residuals))),
    }


def _plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str,
    metrics: dict[str, float],
    output_path: Path,
) -> None:
    """Render an actual vs. predicted scatter plot PNG using Pillow."""
    width, height = 720, 640
    pad_left, pad_right, pad_top, pad_bottom = 80, 40, 70, 80
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    min_val = float(min(np.min(y_true), np.min(y_pred), -1.0))
    max_val = float(max(np.max(y_true), np.max(y_pred), 1.0))
    span = max(max_val - min_val, 1e-6)

    def to_px(x_val: float, y_val: float) -> tuple[int, int]:
        px = pad_left + int(((x_val - min_val) / span) * plot_w)
        py = pad_top + plot_h - int(((y_val - min_val) / span) * plot_h)
        return px, py

    # Grid & axes
    for tick in (-1.0, -0.5, 0.0, 0.5, 1.0):
        if min_val <= tick <= max_val:
            gx, gy = to_px(tick, tick)
            draw.line([(gx, pad_top), (gx, pad_top + plot_h)], fill=(235, 238, 242), width=1)
            draw.line([(pad_left, gy), (pad_left + plot_w, gy)], fill=(235, 238, 242), width=1)
            draw.text((gx - 12, pad_top + plot_h + 10), f"{tick:.1f}", fill=(70, 75, 85))
            draw.text((pad_left - 42, gy - 6), f"{tick:.1f}", fill=(70, 75, 85))

    draw.rectangle(
        [pad_left, pad_top, pad_left + plot_w, pad_top + plot_h],
        outline=(60, 65, 75),
        width=2,
    )

    # Ideal y = x diagonal
    p0 = to_px(min_val, min_val)
    p1 = to_px(max_val, max_val)
    draw.line([p0, p1], fill=(200, 60, 60), width=2)

    # Points
    for yt, yp in zip(y_true, y_pred):
        px, py = to_px(float(yt), float(yp))
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(42, 108, 178))

    # Labels
    draw.text((pad_left, 20), title, fill=(20, 24, 30))
    draw.text(
        (
            pad_left,
            42,
        ),
        f"MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R2={metrics['r2']:.4f}",
        fill=(60, 65, 75),
    )
    draw.text((pad_left + plot_w // 2 - 40, height - 35), "Actual Value", fill=(30, 35, 45))
    draw.text((12, pad_top + plot_h // 2), "Predicted", fill=(30, 35, 45))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def _plot_residuals_histogram(
    residuals: np.ndarray,
    *,
    title: str,
    summary: dict[str, float],
    output_path: Path,
    bins: int = 24,
) -> None:
    """Render a residual distribution histogram PNG using Pillow."""
    width, height = 720, 520
    pad_left, pad_right, pad_top, pad_bottom = 75, 40, 70, 75
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    counts, edges = np.histogram(residuals, bins=bins)
    max_count = max(int(counts.max()), 1)
    min_edge = float(edges[0])
    max_edge = float(edges[-1])
    span = max(max_edge - min_edge, 1e-6)

    draw.rectangle(
        [pad_left, pad_top, pad_left + plot_w, pad_top + plot_h],
        outline=(60, 65, 75),
        width=2,
    )

    for idx, count in enumerate(counts):
        x0 = pad_left + int(((float(edges[idx]) - min_edge) / span) * plot_w)
        x1 = pad_left + int(((float(edges[idx + 1]) - min_edge) / span) * plot_w)
        bar_h = int((int(count) / max_count) * (plot_h - 10))
        y0 = pad_top + plot_h - bar_h
        y1 = pad_top + plot_h
        draw.rectangle([x0 + 1, y0, max(x1 - 1, x0 + 2), y1], fill=(56, 142, 128), outline=(255, 255, 255))

    if min_edge <= 0.0 <= max_edge:
        zero_x = pad_left + int(((0.0 - min_edge) / span) * plot_w)
        draw.line([(zero_x, pad_top), (zero_x, pad_top + plot_h)], fill=(200, 60, 60), width=2)

    draw.text((pad_left, 20), title, fill=(20, 24, 30))
    draw.text(
        (pad_left, 42),
        f"Mean={summary['mean']:.4f}  Std={summary['std']:.4f}  Median={summary['median']:.4f}",
        fill=(60, 65, 75),
    )
    draw.text((pad_left, pad_top + plot_h + 12), f"{min_edge:.2f}", fill=(70, 75, 85))
    draw.text((pad_left + plot_w - 32, pad_top + plot_h + 12), f"{max_edge:.2f}", fill=(70, 75, 85))
    draw.text((pad_left + plot_w // 2 - 70, height - 30), "Residual (Actual - Predicted)", fill=(30, 35, 45))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def evaluate_music_emotion_models(
    config: MusicEmotionTrainingConfig | None = None,
) -> dict[str, Any]:
    """Load saved best models and evaluate once on the untouched test split."""
    cfg = config or MusicEmotionTrainingConfig()
    models_dir = cfg.models_dir
    eval_dir = models_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    feature_cols: list[str] = json.loads(
        (models_dir / "feature_columns.json").read_text(encoding="utf-8")
    )
    split_ids: dict[str, list[int]] = json.loads(
        (models_dir / "split_song_ids.json").read_text(encoding="utf-8")
    )
    training_metadata: dict[str, Any] = json.loads(
        (models_dir / "training_metadata.json").read_text(encoding="utf-8")
    )

    df, _ = load_and_validate_modeling_dataset(
        cfg.dataset_path,
        non_feature_columns=cfg.non_feature_columns,
        expected_feature_count=len(feature_cols),
        expected_row_count=cfg.expected_row_count,
    )

    test_id_set = set(split_ids["test"])
    test_df = (
        df[df["song_id"].isin(test_id_set)]
        .sort_values("song_id", kind="mergesort")
        .reset_index(drop=True)
    )
    if len(test_df) != len(split_ids["test"]):
        raise ValueError("Test split song_id count mismatch against modeling dataset.")

    X_test = test_df[feature_cols]
    preds_df = pd.DataFrame({"song_id": test_df["song_id"].astype(np.int64)})

    test_results: dict[str, Any] = {}
    residual_summaries: dict[str, Any] = {}
    plot_paths: dict[str, str] = {}

    for target_col in cfg.target_columns:
        short_target = target_col.replace("_normalized", "")
        model_path = models_dir / f"{short_target}_best_model.joblib"
        estimator = joblib.load(model_path)

        y_true = test_df[target_col].to_numpy(dtype=np.float64)
        y_pred = estimator.predict(X_test).astype(np.float64)
        residuals = y_true - y_pred

        metrics = compute_regression_metrics(y_true, y_pred)
        res_summary = compute_residual_summary(residuals)

        preds_df[f"{short_target}_actual"] = y_true
        preds_df[f"{short_target}_predicted"] = y_pred
        preds_df[f"{short_target}_residual"] = residuals

        scatter_path = eval_dir / f"{short_target}_actual_vs_predicted.png"
        hist_path = eval_dir / f"{short_target}_residuals_hist.png"

        _plot_actual_vs_predicted(
            y_true,
            y_pred,
            title=f"{short_target.title()} (Test Set): Actual vs Predicted",
            metrics=metrics,
            output_path=scatter_path,
        )
        _plot_residuals_histogram(
            residuals,
            title=f"{short_target.title()} (Test Set): Residual Distribution",
            summary=res_summary,
            output_path=hist_path,
        )

        best_info = training_metadata["best_models"][target_col]
        test_results[target_col] = {
            "selected_model": best_info["best_model_name"],
            "train_metrics": best_info["train_metrics"],
            "validation_metrics": best_info["validation_metrics"],
            "test_metrics": metrics,
            "r2_train_val_gap": best_info["r2_train_val_gap"],
            "negative_r2_note": (
                "R2 is negative, meaning predictions perform worse than predicting the test-set mean."
                if metrics["r2"] < 0
                else None
            ),
        }
        residual_summaries[target_col] = res_summary
        plot_paths[f"{short_target}_actual_vs_predicted"] = str(scatter_path)
        plot_paths[f"{short_target}_residuals_hist"] = str(hist_path)

    preds_path = eval_dir / "test_predictions_and_residuals.csv"
    preds_df.to_csv(preds_path, index=False)

    res_summary_path = eval_dir / "residual_summary.json"
    res_summary_path.write_text(json.dumps(residual_summaries, indent=2), encoding="utf-8")

    final_eval: dict[str, Any] = {
        "n_test_samples": int(len(test_df)),
        "targets": test_results,
        "residual_summary_path": str(res_summary_path),
        "test_predictions_and_residuals_csv": str(preds_path),
        "visualizations": plot_paths,
    }
    final_eval_path = eval_dir / "final_evaluation.json"
    final_eval_path.write_text(json.dumps(final_eval, indent=2), encoding="utf-8")

    LOGGER.info("Evaluation complete. Report written to %s", final_eval_path)
    return final_eval


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate saved DEAM music emotion models on the held-out test set."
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
    report = evaluate_music_emotion_models(cfg)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
