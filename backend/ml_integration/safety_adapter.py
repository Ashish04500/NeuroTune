from typing import Any, Callable

from ml.safety import assess_safety as run_safety_engine


class SafetyAdapterError(Exception):
    """Raised when safety assessment or validation fails."""


REQUIRED_SAFETY_FIELDS = {
    "assessment_status",
    "questionnaire_completeness",
    "support_level",
    "safety_screening_status",
    "requires_safety_follow_up",
    "professional_support_recommended",
    "urgent_support_required",
    "overall_safety_determined",
    "reason_codes",
    "user_facing_guidance",
    "automatic_contact_notification",
    "limitations",
    "safety_policy_version",
}


KNOWN_SUPPORT_LEVELS = frozenset(
    {
        "urgent_support",
        "professional_support",
        "guided_support",
        "self_care",
        "undetermined",
    }
)


def _nullable_bool(value: Any) -> bool:
    return value is None or isinstance(value, bool)


def validate_safety_assessment(safety_assessment: Any) -> None:
    if not isinstance(safety_assessment, dict):
        raise SafetyAdapterError(
            "Safety assessment must be a dictionary."
        )

    missing = REQUIRED_SAFETY_FIELDS - safety_assessment.keys()
    if missing:
        raise SafetyAdapterError(
            f"Missing safety fields: {sorted(missing)}"
        )

    for field in (
        "assessment_status",
        "questionnaire_completeness",
        "support_level",
        "safety_screening_status",
        "safety_policy_version",
        "user_facing_guidance",
    ):
        value = safety_assessment[field]
        if not isinstance(value, str) or not value.strip():
            raise SafetyAdapterError(f"Invalid {field}.")

    if safety_assessment["support_level"] not in KNOWN_SUPPORT_LEVELS:
        raise SafetyAdapterError("Invalid support_level.")

    for field in (
        "requires_safety_follow_up",
        "professional_support_recommended",
        "urgent_support_required",
    ):
        if not _nullable_bool(safety_assessment[field]):
            raise SafetyAdapterError(
                f"{field} must be a boolean or None."
            )

    if safety_assessment["overall_safety_determined"] is not False:
        raise SafetyAdapterError(
            "overall_safety_determined must remain False."
        )

    if safety_assessment["automatic_contact_notification"] is not False:
        raise SafetyAdapterError(
            "automatic_contact_notification must remain False."
        )

    reason_codes = safety_assessment["reason_codes"]
    if not isinstance(reason_codes, list) or any(
        not isinstance(code, str) or not code.strip()
        for code in reason_codes
    ):
        raise SafetyAdapterError(
            "reason_codes must be a list of non-empty strings."
        )

    limitations = safety_assessment["limitations"]
    if not isinstance(limitations, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in limitations
    ):
        raise SafetyAdapterError(
            "limitations must be a list of non-empty strings."
        )


def assess_safety(
    emotional_profile: dict[str, Any],
    safety_responses: dict[str, Any] | None = None,
    predictor: Callable | None = None,
) -> dict[str, Any]:
    if not isinstance(emotional_profile, dict) or not emotional_profile:
        raise SafetyAdapterError(
            "Emotional profile must be a non-empty dictionary."
        )

    if safety_responses is not None and not isinstance(safety_responses, dict):
        raise SafetyAdapterError(
            "Safety responses must be a dictionary or None."
        )

    try:
        engine = predictor or run_safety_engine
        result = engine(emotional_profile, safety_responses)
        validate_safety_assessment(result)
        return result

    except SafetyAdapterError:
        raise
    except Exception as exc:
        raise SafetyAdapterError(
            f"Safety assessment generation failed: {exc}"
        ) from exc
