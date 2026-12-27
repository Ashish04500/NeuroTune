"""Validation suite for the Phase 5 Step 4 DEAM music recommendation engine."""

from __future__ import annotations

import argparse
import json
import logging
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ml.music_emotion.catalog import load_music_catalog
from ml.music_emotion.recommend import recommend_music
from ml.music_emotion.recommendation_config import (
    DEFAULT_MODELS_DIR,
    MusicRecommendationConfig,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_VALIDATION_DIR = DEFAULT_MODELS_DIR / "recommendation_validation"

QUADRANT_PROFILES: dict[str, tuple[float, float]] = {
    "pos_pos": (0.6, 0.6),
    "pos_neg": (0.6, -0.6),
    "neg_pos": (-0.6, 0.6),
    "neg_neg": (-0.6, -0.6),
}

DIVERSITY_STRENGTHS: tuple[float, ...] = (0.0, 0.2, 0.5, 1.0)


def compute_average_pairwise_l1_distance(recommendations: Sequence[dict[str, Any]]) -> float:
    """Compute mean pairwise L1 distance in predicted (valence, arousal) space."""
    if len(recommendations) < 2:
        return 0.0
    distances = [
        abs(float(a["predicted_valence"]) - float(b["predicted_valence"]))
        + abs(float(a["predicted_arousal"]) - float(b["predicted_arousal"]))
        for a, b in combinations(recommendations, 2)
    ]
    return float(np.mean(distances))


def validate_target_sensitivity(
    catalog_df: pd.DataFrame,
    *,
    top_n: int = 10,
    profiles: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate top-N recommendations across four quadrant target profiles."""
    target_profiles = profiles or QUADRANT_PROFILES
    rows: list[dict[str, Any]] = []
    profile_song_sets: dict[str, set[int]] = {}
    profile_summaries: dict[str, dict[str, Any]] = {}

    for name, (tv, ta) in target_profiles.items():
        res = recommend_music(
            target_valence=tv,
            target_arousal=ta,
            mode="match",
            top_n=top_n,
            catalog_df=catalog_df,
        )
        recs = res["recommendations"]
        ids = [int(r["song_id"]) for r in recs]
        profile_song_sets[name] = set(ids)
        profile_summaries[name] = {
            "target_valence": tv,
            "target_arousal": ta,
            "song_ids": ids,
            "mean_predicted_valence": float(np.mean([r["predicted_valence"] for r in recs])),
            "mean_predicted_arousal": float(np.mean([r["predicted_arousal"] for r in recs])),
            "mean_emotional_distance": float(np.mean([r["emotional_distance"] for r in recs])),
            "mean_relevance_score": float(np.mean([r["relevance_score"] for r in recs])),
        }
        for rec in recs:
            rows.append(
                {
                    "profile": name,
                    "target_valence": tv,
                    "target_arousal": ta,
                    "rank": rec["rank"],
                    "song_id": rec["song_id"],
                    "predicted_valence": rec["predicted_valence"],
                    "predicted_arousal": rec["predicted_arousal"],
                    "emotional_distance": rec["emotional_distance"],
                    "relevance_score": rec["relevance_score"],
                }
            )

    pairwise_overlap: dict[str, dict[str, Any]] = {}
    for p1, p2 in combinations(target_profiles.keys(), 2):
        overlap = sorted(profile_song_sets[p1] & profile_song_sets[p2])
        union = profile_song_sets[p1] | profile_song_sets[p2]
        pairwise_overlap[f"{p1}__vs__{p2}"] = {
            "overlap_count": len(overlap),
            "overlap_song_ids": overlap,
            "jaccard_similarity": len(overlap) / len(union) if union else 0.0,
        }

    return pd.DataFrame(rows), {
        "profiles": profile_summaries,
        "pairwise_overlap": pairwise_overlap,
    }


def verify_ranking_correctness(
    catalog_df: pd.DataFrame,
    *,
    target_valence: float = 0.35,
    target_arousal: float = -0.25,
    valence_weight: float = 0.5,
    arousal_weight: float = 0.5,
    top_n: int = 10,
) -> dict[str, Any]:
    """Independently verify distance/relevance math, sorting, bounds, and determinism."""
    res1 = recommend_music(
        target_valence=target_valence,
        target_arousal=target_arousal,
        valence_weight=valence_weight,
        arousal_weight=arousal_weight,
        top_n=top_n,
        diversity_strength=0.0,
        catalog_df=catalog_df,
    )
    res2 = recommend_music(
        target_valence=target_valence,
        target_arousal=target_arousal,
        valence_weight=valence_weight,
        arousal_weight=arousal_weight,
        top_n=top_n,
        diversity_strength=0.0,
        catalog_df=catalog_df,
    )

    recs = res1["recommendations"]
    deterministic = res1 == res2

    cat_indexed = catalog_df.set_index("song_id")
    max_dist_err = 0.0
    max_rel_err = 0.0
    for rec in recs:
        sid = int(rec["song_id"])
        pv = float(cat_indexed.loc[sid, "predicted_valence"])
        pa = float(cat_indexed.loc[sid, "predicted_arousal"])
        expected_dist = valence_weight * abs(pv - target_valence) + arousal_weight * abs(
            pa - target_arousal
        )
        expected_rel = max(0.0, min(1.0, 1.0 - expected_dist / 2.0))
        max_dist_err = max(max_dist_err, abs(expected_dist - float(rec["emotional_distance"])))
        max_rel_err = max(max_rel_err, abs(expected_rel - float(rec["relevance_score"])))

    song_ids = [int(r["song_id"]) for r in recs]
    relevances = [float(r["relevance_score"]) for r in recs]
    sorted_correctly = all(
        relevances[i] >= relevances[i + 1] for i in range(len(relevances) - 1)
    )
    relevance_in_bounds = all(0.0 <= r <= 1.0 for r in relevances)
    coords_in_bounds = all(
        -1.0 <= float(r["predicted_valence"]) <= 1.0
        and -1.0 <= float(r["predicted_arousal"]) <= 1.0
        for r in recs
    )

    return {
        "deterministic": deterministic,
        "no_duplicate_song_ids": len(song_ids) == len(set(song_ids)),
        "sorted_correctly": sorted_correctly,
        "relevance_in_bounds": relevance_in_bounds,
        "coords_in_bounds": coords_in_bounds,
        "max_distance_rounding_error": max_dist_err,
        "max_relevance_rounding_error": max_rel_err,
        "all_checks_passed": bool(
            deterministic
            and len(song_ids) == len(set(song_ids))
            and sorted_correctly
            and relevance_in_bounds
            and coords_in_bounds
            and max_dist_err < 1e-3
            and max_rel_err < 1e-3
        ),
    }


def validate_diversity_tradeoff(
    catalog_df: pd.DataFrame,
    *,
    top_n: int = 10,
    diversity_strengths: Sequence[float] = DIVERSITY_STRENGTHS,
    profiles: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Measure pairwise L1 diversity vs. target relevance across diversity strengths."""
    eval_profiles = profiles or {"representative": (0.35, -0.25), **QUADRANT_PROFILES}
    rows: list[dict[str, Any]] = []

    for profile_name, (tv, ta) in eval_profiles.items():
        baseline_rel: float | None = None
        for strength in diversity_strengths:
            res = recommend_music(
                target_valence=tv,
                target_arousal=ta,
                mode="match",
                top_n=top_n,
                diversity_strength=strength,
                catalog_df=catalog_df,
            )
            recs = res["recommendations"]
            avg_pairwise_l1 = compute_average_pairwise_l1_distance(recs)
            avg_target_dist = float(np.mean([r["emotional_distance"] for r in recs]))
            avg_rel = float(np.mean([r["relevance_score"] for r in recs]))
            if baseline_rel is None:
                baseline_rel = avg_rel

            rows.append(
                {
                    "profile": profile_name,
                    "target_valence": tv,
                    "target_arousal": ta,
                    "diversity_strength": strength,
                    "avg_pairwise_l1_distance": avg_pairwise_l1,
                    "avg_emotional_distance_from_target": avg_target_dist,
                    "avg_relevance_score": avg_rel,
                    "relevance_change_vs_0": avg_rel - baseline_rel,
                }
            )

    df = pd.DataFrame(rows)
    by_strength = (
        df.groupby("diversity_strength", as_index=False)[
            [
                "avg_pairwise_l1_distance",
                "avg_emotional_distance_from_target",
                "avg_relevance_score",
                "relevance_change_vs_0",
            ]
        ]
        .mean()
        .to_dict(orient="records")
    )
    return df, {"mean_across_profiles_by_strength": by_strength}


def run_recommendation_validation(
    *,
    catalog_path: Path | None = None,
    output_dir: Path | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """Execute full Step 5 recommendation validation and persist reports."""
    cfg = MusicRecommendationConfig()
    cat_df = load_music_catalog(catalog_path or cfg.catalog_path)
    out_dir = output_dir or DEFAULT_VALIDATION_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    target_df, target_summary = validate_target_sensitivity(cat_df, top_n=top_n)
    ranking_check = verify_ranking_correctness(cat_df, top_n=top_n)
    diversity_df, diversity_summary = validate_diversity_tradeoff(cat_df, top_n=top_n)

    target_csv = out_dir / "target_profile_comparison.csv"
    diversity_csv = out_dir / "diversity_comparison.csv"
    report_json = out_dir / "validation_report.json"

    target_df.to_csv(target_csv, index=False)
    diversity_df.to_csv(diversity_csv, index=False)

    report = {
        "catalog_size": int(len(cat_df)),
        "top_n": top_n,
        "ranking_correctness": ranking_check,
        "target_sensitivity": target_summary,
        "diversity_tradeoff": diversity_summary,
        "artifacts": {
            "target_profile_comparison_csv": str(target_csv),
            "diversity_comparison_csv": str(diversity_csv),
        },
    }
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("Recommendation validation complete. Report written to %s", report_json)
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate DEAM music recommendation engine behavior and trade-offs."
    )
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-n", type=int, default=10)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = _build_arg_parser().parse_args(argv)
    report = run_recommendation_validation(
        catalog_path=args.catalog_path,
        output_dir=args.output_dir,
        top_n=args.top_n,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
