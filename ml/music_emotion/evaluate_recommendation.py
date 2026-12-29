"""Reproducible synthetic evaluation of Phase 5 MATCH and SHIFT music ranking."""

from __future__ import annotations

from itertools import combinations
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ml.music_emotion.recommend import ZERO_VECTOR_TOL, recommend_music

EVALUATION_SCENARIOS: tuple[dict[str, Any], ...] = (
    {
        "name": "Positive valence transition",
        "current": (-0.6, 0.0),
        "target": (0.6, 0.0),
    },
    {
        "name": "Negative valence transition",
        "current": (0.6, 0.0),
        "target": (-0.6, 0.0),
    },
    {
        "name": "Increasing arousal",
        "current": (0.0, -0.6),
        "target": (0.0, 0.6),
    },
    {
        "name": "Decreasing arousal",
        "current": (0.0, 0.6),
        "target": (0.0, -0.6),
    },
    {
        "name": "Diagonal transition",
        "current": (-0.5, -0.5),
        "target": (0.5, 0.5),
    },
    {
        "name": "No emotional transition",
        "current": (0.2, 0.3),
        "target": (0.2, 0.3),
    },
)

WEIGHT_CONFIGS: tuple[tuple[str, float, float], ...] = (
    ("equal (0.5/0.5)", 0.5, 0.5),
    ("valence-heavy (0.8/0.2)", 0.8, 0.2),
    ("arousal-heavy (0.2/0.8)", 0.2, 0.8),
)


def build_synthetic_evaluation_catalog() -> pd.DataFrame:
    """Return a deterministic 20-track synthetic catalogue spanning all quadrants."""
    rows = [
        # Low V / Low A
        {"song_id": 101, "predicted_valence": -0.75, "predicted_arousal": -0.70},
        {"song_id": 102, "predicted_valence": -0.55, "predicted_arousal": -0.50},
        {"song_id": 103, "predicted_valence": -0.35, "predicted_arousal": -0.45},
        # Low V / High A
        {"song_id": 104, "predicted_valence": -0.70, "predicted_arousal": 0.70},
        {"song_id": 105, "predicted_valence": -0.45, "predicted_arousal": 0.55},
        {"song_id": 106, "predicted_valence": -0.20, "predicted_arousal": 0.65},
        # High V / Low A
        {"song_id": 107, "predicted_valence": 0.70, "predicted_arousal": -0.65},
        {"song_id": 108, "predicted_valence": 0.45, "predicted_arousal": -0.45},
        {"song_id": 109, "predicted_valence": 0.25, "predicted_arousal": -0.35},
        # High V / High A
        {"song_id": 110, "predicted_valence": 0.75, "predicted_arousal": 0.75},
        {"song_id": 111, "predicted_valence": 0.55, "predicted_arousal": 0.55},
        {"song_id": 112, "predicted_valence": 0.35, "predicted_arousal": 0.45},
        # Neutral & intermediate / asymmetric directional points
        {"song_id": 113, "predicted_valence": 0.00, "predicted_arousal": 0.00},
        {"song_id": 114, "predicted_valence": 0.20, "predicted_arousal": 0.30},
        {"song_id": 115, "predicted_valence": 0.60, "predicted_arousal": 0.16},
        {"song_id": 116, "predicted_valence": 0.78, "predicted_arousal": 0.00},
        {"song_id": 117, "predicted_valence": -0.60, "predicted_arousal": 0.16},
        {"song_id": 118, "predicted_valence": -0.78, "predicted_arousal": 0.00},
        {"song_id": 119, "predicted_valence": 0.16, "predicted_arousal": 0.60},
        {"song_id": 120, "predicted_valence": 0.00, "predicted_arousal": 0.78},
    ]
    return pd.DataFrame(rows)


def compute_mean_target_distance(recommendations: Sequence[dict[str, Any]]) -> float:
    """Arithmetic mean of returned weighted emotional_distance values."""
    if not recommendations:
        return 0.0
    return float(np.mean([float(r["emotional_distance"]) for r in recommendations]))


def compute_mean_target_proximity(recommendations: Sequence[dict[str, Any]]) -> float:
    """Independent mean of clip(1 - emotional_distance / 2, 0, 1)."""
    if not recommendations:
        return 0.0
    proximities = [
        min(1.0, max(0.0, 1.0 - float(r["emotional_distance"]) / 2.0))
        for r in recommendations
    ]
    return float(np.mean(proximities))


def compute_mean_directional_alignment(
    recommendations: Sequence[dict[str, Any]],
    *,
    current_v: float,
    current_a: float,
    target_v: float,
    target_a: float,
    tol: float = ZERO_VECTOR_TOL,
) -> float | None:
    """Mean normalized cosine alignment in [0, 1], or None for zero transition."""
    dv = float(target_v - current_v)
    da = float(target_a - current_a)
    d_norm = math.hypot(dv, da)
    if d_norm <= tol or not recommendations:
        return None

    alignments: list[float] = []
    for rec in recommendations:
        pv = float(rec["predicted_valence"]) - float(current_v)
        pa = float(rec["predicted_arousal"]) - float(current_a)
        p_norm = math.hypot(pv, pa)
        if p_norm <= tol:
            alignments.append(0.5)
        else:
            cos_val = max(-1.0, min(1.0, (dv * pv + da * pa) / (d_norm * p_norm)))
            alignments.append((1.0 + cos_val) / 2.0)
    return float(np.mean(alignments))


def compute_emotional_diversity(recommendations: Sequence[dict[str, Any]]) -> float | None:
    """Mean normalized pairwise Euclidean distance in [0, 1], or None if < 2 tracks."""
    if len(recommendations) < 2:
        return None
    max_diag = 2.0 * math.sqrt(2.0)
    pair_dists = [
        math.hypot(
            float(a["predicted_valence"]) - float(b["predicted_valence"]),
            float(a["predicted_arousal"]) - float(b["predicted_arousal"]),
        )
        / max_diag
        for a, b in combinations(recommendations, 2)
    ]
    return float(np.mean(pair_dists))


def compare_rankings(
    match_recs: Sequence[dict[str, Any]],
    shift_recs: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare ordered song_ids between MATCH and SHIFT outputs."""
    m_ids = [int(r["song_id"]) for r in match_recs]
    s_ids = [int(r["song_id"]) for r in shift_recs]
    diff_positions = sum(1 for a, b in zip(m_ids, s_ids) if a != b) + abs(len(m_ids) - len(s_ids))
    top1_changed = (m_ids[0] != s_ids[0]) if (m_ids and s_ids) else False
    top_k_overlap = len(set(m_ids) & set(s_ids))
    return {
        "match_ids": m_ids,
        "shift_ids": s_ids,
        "diff_positions": diff_positions,
        "top1_changed": top1_changed,
        "top_k_overlap": top_k_overlap,
    }


def run_evaluation(top_n: int = 5) -> dict[str, Any]:
    """Run all four controlled synthetic evaluation experiments."""
    cat = build_synthetic_evaluation_catalog()

    # Experiment 1: MATCH vs SHIFT across 6 scenarios (equal weights, diversity=0.0)
    exp1_rows: list[dict[str, Any]] = []
    determinism_ok = True
    uniqueness_ok = True
    for sc in EVALUATION_SCENARIOS:
        cv, ca = sc["current"]
        tv, ta = sc["target"]
        m_runs = [
            recommend_music(
                target_valence=tv,
                target_arousal=ta,
                current_valence=cv,
                current_arousal=ca,
                mode="match",
                top_n=top_n,
                diversity_strength=0.0,
                catalog_df=cat,
            )
            for _ in range(3)
        ]
        s_runs = [
            recommend_music(
                target_valence=tv,
                target_arousal=ta,
                current_valence=cv,
                current_arousal=ca,
                mode="shift",
                top_n=top_n,
                diversity_strength=0.0,
                catalog_df=cat,
            )
            for _ in range(3)
        ]
        if not (m_runs[0] == m_runs[1] == m_runs[2]) or not (s_runs[0] == s_runs[1] == s_runs[2]):
            determinism_ok = False
        m_recs = m_runs[0]["recommendations"]
        s_recs = s_runs[0]["recommendations"]
        if len({r["song_id"] for r in m_recs}) != len(m_recs) or len({r["song_id"] for r in s_recs}) != len(s_recs):
            uniqueness_ok = False

        cmp_info = compare_rankings(m_recs, s_recs)
        exp1_rows.append(
            {
                "scenario": sc["name"],
                "match_dist": round(compute_mean_target_distance(m_recs), 4),
                "shift_dist": round(compute_mean_target_distance(s_recs), 4),
                "match_align": compute_mean_directional_alignment(
                    m_recs, current_v=cv, current_a=ca, target_v=tv, target_a=ta
                ),
                "shift_align": compute_mean_directional_alignment(
                    s_recs, current_v=cv, current_a=ca, target_v=tv, target_a=ta
                ),
                **cmp_info,
            }
        )

    # Experiment 2: Diversity sensitivity (0.0, 0.5, 1.0) on Positive valence & Diagonal
    exp2_rows: list[dict[str, Any]] = []
    for sc in (EVALUATION_SCENARIOS[0], EVALUATION_SCENARIOS[4]):
        cv, ca = sc["current"]
        tv, ta = sc["target"]
        for mode in ("match", "shift"):
            for div in (0.0, 0.5, 1.0):
                res = recommend_music(
                    target_valence=tv,
                    target_arousal=ta,
                    current_valence=cv,
                    current_arousal=ca,
                    mode=mode,
                    top_n=top_n,
                    diversity_strength=div,
                    catalog_df=cat,
                )
                recs = res["recommendations"]
                exp2_rows.append(
                    {
                        "scenario": sc["name"],
                        "mode": mode,
                        "diversity_strength": div,
                        "mean_dist": round(compute_mean_target_distance(recs), 4),
                        "mean_prox": round(compute_mean_target_proximity(recs), 4),
                        "diversity": compute_emotional_diversity(recs),
                        "song_ids": [r["song_id"] for r in recs],
                    }
                )

    # Experiment 3: Weight sensitivity on Positive valence & Diagonal
    exp3_rows: list[dict[str, Any]] = []
    for sc in (EVALUATION_SCENARIOS[0], EVALUATION_SCENARIOS[4]):
        cv, ca = sc["current"]
        tv, ta = sc["target"]
        for w_label, vw, aw in WEIGHT_CONFIGS:
            for mode in ("match", "shift"):
                res = recommend_music(
                    target_valence=tv,
                    target_arousal=ta,
                    current_valence=cv,
                    current_arousal=ca,
                    valence_weight=vw,
                    arousal_weight=aw,
                    mode=mode,
                    top_n=top_n,
                    diversity_strength=0.0,
                    catalog_df=cat,
                )
                recs = res["recommendations"]
                exp3_rows.append(
                    {
                        "scenario": sc["name"],
                        "weights": w_label,
                        "mode": mode,
                        "mean_dist": round(compute_mean_target_distance(recs), 4),
                        "mean_align": compute_mean_directional_alignment(
                            recs, current_v=cv, current_a=ca, target_v=tv, target_a=ta
                        ),
                        "song_ids": [r["song_id"] for r in recs],
                    }
                )

    # Experiment 4: Fallback verification
    exp4_rows: list[dict[str, Any]] = []
    for tv, ta in ((0.6, 0.0), (0.2, 0.3)):
        m_ref = recommend_music(target_valence=tv, target_arousal=ta, mode="match", top_n=top_n, catalog_df=cat)
        s_missing = recommend_music(target_valence=tv, target_arousal=ta, mode="shift", top_n=top_n, catalog_df=cat)
        s_equal = recommend_music(
            target_valence=tv,
            target_arousal=ta,
            current_valence=tv,
            current_arousal=ta,
            mode="shift",
            top_n=top_n,
            catalog_df=cat,
        )
        m_ids = [r["song_id"] for r in m_ref["recommendations"]]
        sm_ids = [r["song_id"] for r in s_missing["recommendations"]]
        se_ids = [r["song_id"] for r in s_equal["recommendations"]]
        exp4_rows.append(
            {
                "target": (tv, ta),
                "match_ids": m_ids,
                "shift_missing_current_matches": sm_ids == m_ids,
                "shift_equal_current_matches": se_ids == m_ids,
                "prox_equal": (
                    round(compute_mean_target_proximity(m_ref["recommendations"]), 6)
                    == round(compute_mean_target_proximity(s_missing["recommendations"]), 6)
                    == round(compute_mean_target_proximity(s_equal["recommendations"]), 6)
                ),
            }
        )

    return {
        "catalog_size": len(cat),
        "top_n": top_n,
        "determinism_ok": determinism_ok,
        "uniqueness_ok": uniqueness_ok,
        "experiment_1_match_vs_shift": exp1_rows,
        "experiment_2_diversity": exp2_rows,
        "experiment_3_weights": exp3_rows,
        "experiment_4_fallback": exp4_rows,
    }


def _fmt(val: float | None) -> str:
    return "N/A" if val is None else f"{val:.4f}"


def main() -> int:
    report = run_evaluation(top_n=5)
    print(
        f"Synthetic Evaluation (tracks={report['catalog_size']}, top_n={report['top_n']}, "
        f"determinism={'PASS' if report['determinism_ok'] else 'FAIL'}, "
        f"uniqueness={'PASS' if report['uniqueness_ok'] else 'FAIL'})"
    )
    print("\n=== Experiment 1: MATCH vs SHIFT (div=0.0, weights=0.5/0.5) ===")
    for r in report["experiment_1_match_vs_shift"]:
        print(
            f"{r['scenario']:<28} | m_dist={r['match_dist']:.4f} s_dist={r['shift_dist']:.4f} "
            f"| m_align={_fmt(r['match_align'])} s_align={_fmt(r['shift_align'])} "
            f"| diff_pos={r['diff_positions']} top1_chg={r['top1_changed']} overlap={r['top_k_overlap']} "
            f"| M={r['match_ids']} S={r['shift_ids']}"
        )

    print("\n=== Experiment 2: Diversity Sensitivity ===")
    for r in report["experiment_2_diversity"]:
        print(
            f"{r['scenario']:<28} | {r['mode']:<5} div={r['diversity_strength']:.1f} "
            f"| dist={r['mean_dist']:.4f} prox={r['mean_prox']:.4f} ediv={_fmt(r['diversity'])} "
            f"| ids={r['song_ids']}"
        )

    print("\n=== Experiment 3: Weight Sensitivity ===")
    for r in report["experiment_3_weights"]:
        print(
            f"{r['scenario']:<28} | {r['weights']:<23} | {r['mode']:<5} "
            f"| dist={r['mean_dist']:.4f} align={_fmt(r['mean_align'])} | ids={r['song_ids']}"
        )

    print("\n=== Experiment 4: Fallback Verification ===")
    for r in report["experiment_4_fallback"]:
        print(
            f"target={r['target']} | match_ids={r['match_ids']} "
            f"| missing_cur_eq={r['shift_missing_current_matches']} "
            f"| equal_cur_eq={r['shift_equal_current_matches']} | prox_eq={r['prox_equal']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
