import math
from typing import Any, Callable

from ml.emotion.predict import (
    predict_emotional_profile as run_emotion_engine,
)


class EmotionAdapterError(Exception):
    """Raised when emotional profile generation or validation fails."""


REQUIRED_PROFILE_DOMAINS = {
    "stress",
    "anxiety",
    "depressive_symptoms",
    "fatigue",
    "sleep_disturbance",
}


def validate_emotional_profile(profile: Any) -> None:
    if not isinstance(profile, dict):
        raise EmotionAdapterError("Emotional profile must be a dictionary.")

    required_fields = {
        "status",
        "questionnaire_version",
        "profile_version",
        "assessment_method",
        "emotional_profile",
        "context",
        "preferences",
        "assessment_completeness",
        "safety_flags",
        "limitations",
    }

    missing = required_fields - profile.keys()
    if missing:
        raise EmotionAdapterError(
            f"Missing profile fields: {sorted(missing)}"
        )

    for field in (
        "status",
        "questionnaire_version",
        "profile_version",
        "assessment_method",
    ):
        if not isinstance(profile[field], str) or not profile[field].strip():
            raise EmotionAdapterError(f"Invalid profile field: {field}")

    domains = profile["emotional_profile"]
    if not isinstance(domains, dict):
        raise EmotionAdapterError("'emotional_profile' must be a dictionary.")

    missing_domains = REQUIRED_PROFILE_DOMAINS - domains.keys()
    if missing_domains:
        raise EmotionAdapterError(
            f"Missing emotional domains: {sorted(missing_domains)}"
        )

    required_domain_fields = {
        "instrument",
        "assessment_status",
        "raw_score",
        "maximum_score",
        "normalized_score",
        "severity_band",
    }

    for domain_name, domain in domains.items():
        if not isinstance(domain, dict):
            raise EmotionAdapterError(
                f"Invalid domain structure: {domain_name}"
            )

        missing_domain_fields = required_domain_fields - domain.keys()
        if missing_domain_fields:
            raise EmotionAdapterError(
                f"Domain {domain_name} is missing fields: "
                f"{sorted(missing_domain_fields)}"
            )

        if not isinstance(domain["instrument"], str):
            raise EmotionAdapterError(
                f"Invalid instrument for domain {domain_name}."
            )

        if not isinstance(domain["assessment_status"], str):
            raise EmotionAdapterError(
                f"Invalid assessment status for domain {domain_name}."
            )

        for score_field in (
            "raw_score",
            "maximum_score",
            "normalized_score",
        ):
            value = domain[score_field]
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise EmotionAdapterError(
                    f"Invalid {score_field} for domain {domain_name}."
                )

        if domain["normalized_score"] is not None:
            if not 0 <= domain["normalized_score"] <= 100:
                raise EmotionAdapterError(
                    f"Normalized score out of range for {domain_name}."
                )

    for field in ("context", "preferences", "assessment_completeness"):
        if not isinstance(profile[field], dict):
            raise EmotionAdapterError(f"'{field}' must be a dictionary.")

    if not isinstance(profile["limitations"], list) or not all(
        isinstance(item, str) and item.strip()
        for item in profile["limitations"]
    ):
        raise EmotionAdapterError("'limitations' must be a list of strings.")


def predict_emotional_profile(
    assessment_data: dict[str, Any],
    predictor: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not isinstance(assessment_data, dict) or not assessment_data:
        raise EmotionAdapterError(
            "Assessment data must be a non-empty dictionary."
        )

    questionnaire_version = assessment_data.get("questionnaire_version")
    if not isinstance(questionnaire_version, str) or not questionnaire_version.strip():
        raise EmotionAdapterError(
            "Missing or invalid questionnaire_version."
        )

    responses = assessment_data.get("responses")
    if not isinstance(responses, dict) or not responses:
        raise EmotionAdapterError("Missing or invalid responses.")

    if any(
        not isinstance(question_id, str) or not question_id.strip()
        for question_id in responses
    ):
        raise EmotionAdapterError("Invalid question ID in responses.")

    try:
        engine = predictor or run_emotion_engine
        profile = engine(assessment_data)
        validate_emotional_profile(profile)
        return profile

    except EmotionAdapterError:
        raise
    except Exception as exc:
        raise EmotionAdapterError(
            f"Emotional profile generation failed: {exc}"
        ) from exc
