
from typing import Any, Callable


class SafetyAdapterError(Exception):
    """Raised when safety assessment or validation fails."""


REQUIRED_SAFETY_FIELDS = {
    "support_level",
    "screening_status",
    "professional_support_recommended",
    "urgent_support_required",
    "reason_codes",
}


def validate_safety_assessment(
    safety_assessment: dict[str, Any],
) -> None:
    """
    Validate the structure of an ML safety assessment.

    This validates the response contract only.
    It does not make clinical safety decisions.
    """

    if not isinstance(safety_assessment, dict):
        raise SafetyAdapterError(
            "Safety assessment must be a dictionary."
        )

    missing_fields = REQUIRED_SAFETY_FIELDS - safety_assessment.keys()

    if missing_fields:
        raise SafetyAdapterError(
            f"Missing safety fields: {sorted(missing_fields)}"
        )

    support_level = safety_assessment.get("support_level")

    if (
        not isinstance(support_level, str)
        or not support_level.strip()
    ):
        raise SafetyAdapterError(
            "Missing or invalid support_level."
        )

    screening_status = safety_assessment.get("screening_status")

    if (
        not isinstance(screening_status, str)
        or not screening_status.strip()
    ):
        raise SafetyAdapterError(
            "Missing or invalid screening_status."
        )

    professional_support = safety_assessment.get(
        "professional_support_recommended"
    )

    if not isinstance(professional_support, bool):
        raise SafetyAdapterError(
            "professional_support_recommended must be a boolean."
        )

    urgent_support = safety_assessment.get(
        "urgent_support_required"
    )

    if not isinstance(urgent_support, bool):
        raise SafetyAdapterError(
            "urgent_support_required must be a boolean."
        )

    reason_codes = safety_assessment.get("reason_codes")

    if not isinstance(reason_codes, list):
        raise SafetyAdapterError(
            "reason_codes must be a list."
        )

    if any(
        not isinstance(code, str) or not code.strip()
        for code in reason_codes
    ):
        raise SafetyAdapterError(
            "Every reason code must be a non-empty string."
        )


def assess_safety(
    emotional_profile: dict[str, Any],
    safety_responses: dict[str, Any],
    predictor: Callable[
        [dict[str, Any], dict[str, Any]],
        dict[str, Any]
    ] | None = None,
) -> dict[str, Any]:
    """
    Generate and validate a safety assessment.

    The actual ML safety function is supplied through predictor
    when it becomes available.

    No mock safety result is returned.
    """

    if not isinstance(emotional_profile, dict) or not emotional_profile:
        raise SafetyAdapterError(
            "Emotional profile must be a non-empty dictionary."
        )

    if not isinstance(safety_responses, dict) or not safety_responses:
        raise SafetyAdapterError(
            "Safety responses must be a non-empty dictionary."
        )

    if predictor is None:
        raise SafetyAdapterError(
            "Safety assessment ML function is not connected yet."
        )

    try:
        safety_assessment = predictor(
            emotional_profile,
            safety_responses,
        )

        validate_safety_assessment(safety_assessment)

        return safety_assessment

    except SafetyAdapterError:
        raise

    except Exception as exc:
        raise SafetyAdapterError(
            "Safety assessment generation failed."
        ) from exc
