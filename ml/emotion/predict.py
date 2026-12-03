"""Deterministic psychometric emotional profiling engine (Phase 2)."""

from __future__ import annotations

from typing import Any

from ml.emotion.preprocessing import validate_and_preprocess_assessment
from ml.questionnaires import evaluate_safety_flags, score_instrument

PROFILE_VERSION = "1.0.0"
ASSESSMENT_METHOD = "psychometric_rule_based"

DOMAIN_INSTRUMENT_MAP = (
    ("stress", "PSS-10"),
    ("anxiety", "GAD-7"),
    ("depressive_symptoms", "PHQ-9"),
    ("fatigue", "PROMIS Fatigue 4a"),
    ("sleep_disturbance", "PROMIS Sleep Disturbance 4a"),
)

LIMITATIONS = [
    "This is a rule-based psychometric prototype, not a trained ML model or clinical diagnostic system.",
    "Normalized scores represent relative instrument scores (raw_score / maximum_score * 100), not probabilities of mental illness or danger.",
    "Different instruments are not combined into an arbitrary overall mental health score.",
    "PSS-10, PROMIS Fatigue 4a, PROMIS Sleep Disturbance 4a, and ASQ candidate remain disabled placeholders.",
    "This engine does not provide medical diagnoses, treatment prescriptions, or automated emergency notifications.",
    "Contextual items and preferences do not infer clinical emotional conditions.",
]


def _build_domain_entry(
    instrument_name: str,
    responses: dict[str, Any],
    questionnaire: dict[str, Any],
    scoring_config: dict[str, Any],
) -> dict[str, Any]:
    inst_cfg = scoring_config["instruments"][instrument_name]
    if inst_cfg["implementation_status"] != "active":
        return {
            "instrument": instrument_name,
            "assessment_status": "unavailable",
            "raw_score": None,
            "maximum_score": None,
            "normalized_score": None,
            "severity_band": None,
        }

    max_score = inst_cfg["total_range"][1]
    score_result = score_instrument(
        instrument_name,
        responses,
        questionnaire,
        scoring_config,
    )

    if score_result["status"] != "complete":
        return {
            "instrument": instrument_name,
            "assessment_status": "incomplete",
            "raw_score": None,
            "maximum_score": max_score,
            "normalized_score": None,
            "severity_band": None,
        }

    raw_score = score_result["total_score"]
    normalized = round((raw_score / max_score) * 100, 2)
    return {
        "instrument": instrument_name,
        "assessment_status": "complete",
        "raw_score": raw_score,
        "maximum_score": max_score,
        "normalized_score": normalized,
        "severity_band": score_result["severity_band"],
    }


def _determine_overall_status(counts: dict[str, Any]) -> str:
    answered = counts["active_items_answered"]
    total = counts["active_items_total"]
    if answered == 0:
        return "empty"
    if answered == total:
        return "complete"
    return "partial"


def predict_emotional_profile(assessment_data: dict[str, Any]) -> dict[str, Any]:
    """Transform validated questionnaire responses into a structured emotional profile."""
    preprocessed = validate_and_preprocess_assessment(assessment_data)
    questionnaire = preprocessed["questionnaire"]
    scoring_config = preprocessed["scoring_config"]
    responses = preprocessed["responses"]
    counts = preprocessed["counts"]

    emotional_profile: dict[str, dict[str, Any]] = {}
    instrument_statuses: dict[str, str] = {}

    for domain_key, instrument_name in DOMAIN_INSTRUMENT_MAP:
        domain_entry = _build_domain_entry(
            instrument_name,
            responses,
            questionnaire,
            scoring_config,
        )
        emotional_profile[domain_key] = domain_entry
        instrument_statuses[instrument_name] = domain_entry["assessment_status"]

    safety_flags = evaluate_safety_flags(
        responses,
        questionnaire,
        scoring_config,
    )

    overall_status = _determine_overall_status(counts)

    return {
        "status": overall_status,
        "questionnaire_version": preprocessed["questionnaire_version"],
        "profile_version": PROFILE_VERSION,
        "assessment_method": ASSESSMENT_METHOD,
        "emotional_profile": emotional_profile,
        "context": preprocessed["context"],
        "preferences": preprocessed["preferences"],
        "assessment_completeness": {
            "active_items_total": counts["active_items_total"],
            "active_items_answered": counts["active_items_answered"],
            "active_items_substantive": counts["active_items_substantive"],
            "active_items_declined": counts["active_items_declined"],
            "active_items_missing": counts["active_items_missing"],
            "declined_question_ids": counts["declined_question_ids"],
            "missing_question_ids": counts["missing_question_ids"],
            "instrument_statuses": instrument_statuses,
        },
        "safety_flags": safety_flags,
        "limitations": list(LIMITATIONS),
    }
