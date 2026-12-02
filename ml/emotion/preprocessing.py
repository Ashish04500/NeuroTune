"""Preprocessing and validation for NeuroTune Phase 2 emotional profiling."""

from __future__ import annotations

from typing import Any

from ml.questionnaires import (
    load_questionnaire,
    load_scoring_config,
    validate_responses,
)

SUPPORTED_QUESTIONNAIRE_VERSIONS = ("v1",)
DECLINED_RESPONSE_VALUES = frozenset({"Prefer not to answer"})


def _is_declined_response(value: Any) -> bool:
    if isinstance(value, str):
        return value in DECLINED_RESPONSE_VALUES
    if isinstance(value, list):
        return len(value) == 1 and value[0] in DECLINED_RESPONSE_VALUES
    return False


def validate_and_preprocess_assessment(
    assessment_data: dict[str, Any],
) -> dict[str, Any]:
    """Validate assessment payload against Phase 1 questionnaire definitions.

    Raises ValueError for malformed payloads, unsupported questionnaire versions,
    invalid options, disabled placeholder inputs, or mutually exclusive conflicts.
    """
    if not isinstance(assessment_data, dict):
        raise ValueError("assessment_data must be a dictionary.")

    version = assessment_data.get("questionnaire_version")
    if (
        not isinstance(version, str)
        or version not in SUPPORTED_QUESTIONNAIRE_VERSIONS
    ):
        raise ValueError(
            f"Unsupported questionnaire_version: {version!r}. "
            f"Supported versions: {SUPPORTED_QUESTIONNAIRE_VERSIONS}."
        )

    if "responses" not in assessment_data or not isinstance(
        assessment_data["responses"], dict
    ):
        raise ValueError("assessment_data['responses'] must be a dictionary.")

    responses = assessment_data["responses"]
    questionnaire = load_questionnaire()
    scoring_config = load_scoring_config()
    validated = validate_responses(responses, questionnaire)

    items = validated["items"]
    answered_ids = validated["answered_question_ids"]
    missing_ids = validated["missing_question_ids"]

    declined_ids = [
        qid for qid in answered_ids if _is_declined_response(items[qid]["value"])
    ]
    substantive_ids = [qid for qid in answered_ids if qid not in declined_ids]

    context = {
        "current_mood": items["CTX_01"]["value"],
        "stress_sources": items["CTX_02"]["value"],
        "academic_functioning": items["CTX_03"]["value"],
        "perceived_social_support": items["CTX_04"]["value"],
    }

    preferences = {
        "relaxation_activities": items["PREF_01"]["value"],
        "music_preferences": items["PREF_02"]["value"],
        "preferred_duration_minutes": items["PREF_03"]["value"],
    }

    return {
        "questionnaire_version": version,
        "questionnaire": questionnaire,
        "scoring_config": scoring_config,
        "responses": responses,
        "validated": validated,
        "context": context,
        "preferences": preferences,
        "counts": {
            "active_items_total": len(answered_ids) + len(missing_ids),
            "active_items_answered": len(answered_ids),
            "active_items_substantive": len(substantive_ids),
            "active_items_declined": len(declined_ids),
            "active_items_missing": len(missing_ids),
            "declined_question_ids": declined_ids,
            "missing_question_ids": missing_ids,
        },
    }
