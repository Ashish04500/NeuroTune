"""Distance-based music recommendation engine with optional diversity."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ml.music_emotion.catalog import load_music_catalog
from ml.music_emotion.recommendation_config import MusicRecommendationConfig

RECOMMENDATION_ENGINE_VERSION = "1.0.0"
SHIFT_PROXIMITY_ALPHA = 0.65
ZERO_VECTOR_TOL = 1e-12

RECOMMENDATION_LIMITATIONS: list[str] = [
    "Predicted valence and arousal reflect perceived emotional characteristics of music tracks, not a listener's internal emotional state.",
    "Core ranking operates on track IDs and emotion coordinates from the configured catalogue; metadata and audio playback depend on catalogue enrichment.",
    "This engine does not diagnose mental-health conditions or promise therapeutic or clinical outcomes.",
]


def validate_target_coordinate(value: float, name: str) -> float:
    """Validate that a normalized emotion coordinate is finite and in [-1.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value in [-1.0, 1.0], got {value!r}.")
    val = float(value)
    if not math.isfinite(val) or val < -1.0 or val > 1.0:
        raise ValueError(f"{name} must be finite and within [-1.0, 1.0], got {value!r}.")
    return val


def validate_emotion_weights(valence_weight: float, arousal_weight: float) -> tuple[float, float]:
    """Validate that valence and arousal weights are non-negative and sum to 1.0."""
    for name, w in (("valence_weight", valence_weight), ("arousal_weight", arousal_weight)):
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
            raise ValueError(f"{name} must be a finite number.")
        if float(w) < 0.0:
            raise ValueError(f"{name} must be non-negative, got {w}.")
    vw = float(valence_weight)
    aw = float(arousal_weight)
    if abs((vw + aw) - 1.0) > 1e-9:
        raise ValueError(
            f"valence_weight + arousal_weight must sum to 1.0, got {vw + aw}."
        )
    return vw, aw


def validate_mode(mode: str) -> str:
    """Validate recommendation mode ('match' or 'shift')."""
    if mode not in ("match", "shift"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'match' or 'shift'.")
    return mode


def validate_top_n(top_n: int, catalog_size: int) -> int:
    """Validate requested recommendation count."""
    if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
        raise ValueError(f"top_n must be a positive integer, got {top_n!r}.")
    if top_n > catalog_size:
        raise ValueError(
            f"top_n ({top_n}) cannot exceed catalogue size ({catalog_size})."
        )
    return top_n


def validate_diversity_strength(diversity_strength: float) -> float:
    """Validate optional diversity strength in [0.0, 1.0]."""
    if isinstance(diversity_strength, bool) or not isinstance(diversity_strength, (int, float)):
        raise ValueError("diversity_strength must be a float in [0.0, 1.0].")
    val = float(diversity_strength)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"diversity_strength must be in [0.0, 1.0], got {diversity_strength!r}.")
    return val


def _compute_directional_alignment(
    pred_valence: np.ndarray,
    pred_arousal: np.ndarray,
    *,
    current_v: float,
    current_a: float,
    target_v: float,
    target_a: float,
    tol: float = ZERO_VECTOR_TOL,
) -> tuple[np.ndarray, bool]:
    """Compute normalized directional alignment in [0.0, 1.0] for shift mode.

    Returns ``(direction_scores, has_nonzero_transition)``. When the requested
    transition vector ``T - C`` has norm <= ``tol``, returns neutral ``0.5``
    scores with ``has_nonzero_transition=False``. Candidates located at ``C``
    (zero candidate displacement) receive a neutral ``0.5`` directional score.
    """
    dv = float(target_v - current_v)
    da = float(target_a - current_a)
    d_norm = math.hypot(dv, da)
    if d_norm <= tol:
        return np.full(len(pred_valence), 0.5, dtype=np.float64), False

    pv = np.asarray(pred_valence, dtype=np.float64) - float(current_v)
    pa = np.asarray(pred_arousal, dtype=np.float64) - float(current_a)
    p_norm = np.hypot(pv, pa)

    dot = dv * pv + da * pa
    cosine = np.zeros(len(pv), dtype=np.float64)
    nonzero_mask = p_norm > tol
    cosine[nonzero_mask] = np.clip(
        dot[nonzero_mask] / (d_norm * p_norm[nonzero_mask]),
        -1.0,
        1.0,
    )
    direction_score = np.clip((1.0 + cosine) / 2.0, 0.0, 1.0)
    return direction_score, True


def _compute_shift_relevance(
    target_score: np.ndarray,
    direction_score: np.ndarray,
    *,
    alpha: float = SHIFT_PROXIMITY_ALPHA,
) -> np.ndarray:
    """Blend target proximity and directional alignment in [0.0, 1.0]."""
    blended = alpha * np.asarray(target_score, dtype=np.float64) + (
        1.0 - alpha
    ) * np.asarray(direction_score, dtype=np.float64)
    return np.clip(blended, 0.0, 1.0)


def _build_explanation(
    *,
    song_id: int,
    mode: str,
    pred_v: float,
    pred_a: float,
    target_v: float,
    target_a: float,
    combined_distance: float,
    relevance_score: float,
    current_v: float | None,
    current_a: float | None,
    shift_direction_active: bool = False,
) -> str:
    if mode == "shift" and current_v is not None and current_a is not None:
        if shift_direction_active:
            return (
                f"Track #{song_id} has predicted valence {pred_v:+.2f} and arousal {pred_a:+.2f}, "
                f"aligning with your requested shift from ({current_v:+.2f}, {current_a:+.2f}) "
                f"toward ({target_v:+.2f}, {target_a:+.2f}) "
                f"(distance {combined_distance:.3f}, relevance {relevance_score:.3f})."
            )
        return (
            f"Track #{song_id} has predicted valence {pred_v:+.2f} and arousal {pred_a:+.2f}, "
            f"ranked by target proximity at ({target_v:+.2f}, {target_a:+.2f}) because "
            f"current and target coordinates are identical "
            f"(distance {combined_distance:.3f}, relevance {relevance_score:.3f})."
        )
    if mode == "shift":
        return (
            f"Track #{song_id} has predicted valence {pred_v:+.2f} and arousal {pred_a:+.2f}, "
            f"close to your requested shift target ({target_v:+.2f}, {target_a:+.2f}) "
            f"(directional ranking unavailable: explicit current coordinates not provided; "
            f"distance {combined_distance:.3f}, relevance {relevance_score:.3f})."
        )
    return (
        f"Track #{song_id} has predicted valence {pred_v:+.2f} and arousal {pred_a:+.2f}, "
        f"close to your target profile ({target_v:+.2f}, {target_a:+.2f}) "
        f"(distance {combined_distance:.3f}, relevance {relevance_score:.3f})."
    )


def recommend_music(
    *,
    target_valence: float,
    target_arousal: float,
    mode: str = "match",
    top_n: int = 5,
    valence_weight: float = 0.5,
    arousal_weight: float = 0.5,
    diversity_strength: float = 0.0,
    current_valence: float | None = None,
    current_arousal: float | None = None,
    catalog_df: pd.DataFrame | None = None,
    catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Recommend catalogue song IDs by distance to an explicit normalized valence/arousal target."""
    tv = validate_target_coordinate(target_valence, "target_valence")
    ta = validate_target_coordinate(target_arousal, "target_arousal")
    validated_mode = validate_mode(mode)
    vw, aw = validate_emotion_weights(valence_weight, arousal_weight)
    div = validate_diversity_strength(diversity_strength)

    cv = (
        validate_target_coordinate(current_valence, "current_valence")
        if current_valence is not None
        else None
    )
    ca = (
        validate_target_coordinate(current_arousal, "current_arousal")
        if current_arousal is not None
        else None
    )

    df = catalog_df.copy() if catalog_df is not None else load_music_catalog(catalog_path)
    n = validate_top_n(top_n, len(df))

    df["valence_distance"] = (df["predicted_valence"] - tv).abs()
    df["arousal_distance"] = (df["predicted_arousal"] - ta).abs()
    df["emotional_distance"] = vw * df["valence_distance"] + aw * df["arousal_distance"]
    target_score = (1.0 - (df["emotional_distance"] / 2.0)).clip(lower=0.0, upper=1.0)

    shift_direction_active = False
    if validated_mode == "shift" and cv is not None and ca is not None:
        dir_score, has_nonzero_transition = _compute_directional_alignment(
            df["predicted_valence"].to_numpy(dtype=np.float64),
            df["predicted_arousal"].to_numpy(dtype=np.float64),
            current_v=cv,
            current_a=ca,
            target_v=tv,
            target_a=ta,
        )
        if has_nonzero_transition:
            shift_direction_active = True
            df["relevance_score"] = _compute_shift_relevance(
                target_score.to_numpy(dtype=np.float64),
                dir_score,
            )
        else:
            df["relevance_score"] = target_score
    else:
        df["relevance_score"] = target_score

    # Deterministic baseline ordering: highest relevance, lowest distance, lowest song_id
    candidates = (
        df.sort_values(
            by=["relevance_score", "emotional_distance", "song_id"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    if div == 0.0:
        selected_rows = [candidates.iloc[i] for i in range(n)]
    else:
        selected_rows = [candidates.iloc[0]]
        selected_indices = {0}
        # Consider top pool for efficiency while preserving deterministic tie-breaking
        pool_limit = min(len(candidates), max(n * 10, 50))
        while len(selected_rows) < n:
            best_idx = -1
            best_mmr = -float("inf")
            for idx in range(pool_limit):
                if idx in selected_indices:
                    continue
                cand = candidates.iloc[idx]
                rel = float(cand["relevance_score"])
                min_pair_dist = min(
                    (
                        abs(float(cand["predicted_valence"]) - float(sel["predicted_valence"]))
                        + abs(float(cand["predicted_arousal"]) - float(sel["predicted_arousal"]))
                    )
                    / 4.0
                    for sel in selected_rows
                )
                mmr_score = (1.0 - div) * rel + div * min_pair_dist
                if mmr_score > best_mmr + 1e-12:
                    best_mmr = mmr_score
                    best_idx = idx
            if best_idx == -1:
                for idx in range(len(candidates)):
                    if idx not in selected_indices:
                        best_idx = idx
                        break
            selected_indices.add(best_idx)
            selected_rows.append(candidates.iloc[best_idx])

    items: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for rank, row in enumerate(selected_rows, start=1):
        sid = int(row["song_id"])
        assert sid not in seen_ids
        seen_ids.add(sid)
        pv = float(row["predicted_valence"])
        pa = float(row["predicted_arousal"])
        vd = float(row["valence_distance"])
        ad = float(row["arousal_distance"])
        dist = float(row["emotional_distance"])
        rel = float(row["relevance_score"])
        items.append(
            {
                "rank": rank,
                "song_id": sid,
                "label": f"Track #{sid}",
                "predicted_valence": round(pv, 4),
                "predicted_arousal": round(pa, 4),
                "valence_distance": round(vd, 4),
                "arousal_distance": round(ad, 4),
                "emotional_distance": round(dist, 4),
                "relevance_score": round(rel, 4),
                "explanation": _build_explanation(
                    song_id=sid,
                    mode=validated_mode,
                    pred_v=pv,
                    pred_a=pa,
                    target_v=tv,
                    target_a=ta,
                    combined_distance=dist,
                    relevance_score=rel,
                    current_v=cv,
                    current_a=ca,
                    shift_direction_active=shift_direction_active,
                ),
            }
        )

    return {
        "recommendation_engine_version": RECOMMENDATION_ENGINE_VERSION,
        "mode": validated_mode,
        "target_profile": {"valence": tv, "arousal": ta},
        "current_profile": (
            {"valence": cv, "arousal": ca} if cv is not None and ca is not None else None
        ),
        "weights": {"valence_weight": vw, "arousal_weight": aw},
        "diversity_strength": div,
        "top_n": n,
        "recommendations": items,
        "limitations": list(RECOMMENDATION_LIMITATIONS),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate music recommendations for a target valence/arousal."
    )
    parser.add_argument("--target-valence", type=float, required=True)
    parser.add_argument("--target-arousal", type=float, required=True)
    parser.add_argument("--mode", choices=["match", "shift"], default="match")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--valence-weight", type=float, default=0.5)
    parser.add_argument("--arousal-weight", type=float, default=0.5)
    parser.add_argument("--diversity-strength", type=float, default=0.0)
    parser.add_argument("--current-valence", type=float, default=None)
    parser.add_argument("--current-arousal", type=float, default=None)
    parser.add_argument("--catalog-path", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    result = recommend_music(
        target_valence=args.target_valence,
        target_arousal=args.target_arousal,
        mode=args.mode,
        top_n=args.top_n,
        valence_weight=args.valence_weight,
        arousal_weight=args.arousal_weight,
        diversity_strength=args.diversity_strength,
        current_valence=args.current_valence,
        current_arousal=args.current_arousal,
        catalog_path=args.catalog_path or MusicRecommendationConfig().catalog_path,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
