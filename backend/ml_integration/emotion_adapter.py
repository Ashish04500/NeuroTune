
from typing import Any


REQUIRED_PROFILE_DOMAINS = {
    "stress",
    "anxiety",
    "depressive_symptoms",
    "fatigue",
    "sleep_disturbance",
}


class EmotionAdapterError(Exception):
    """Raised when emotional profile generation or validation fails."""


def validate_emotional_profile(profile: dict[str, Any]) -> None:
    """Validate the basic structure of an ML emotional profile."""

    if not isinstance(profile, dict):
        raise EmotionAdapterError("Emotional profile must be a dictionary.")

    scores = profile.get("symptom_scores")

    if not isinstance(scores, dict):
        raise EmotionAdapterError("Missing or invalid symptom_scores.")

    missing_domains = REQUIRED_PROFILE_DOMAINS - scores.keys()

    if missing_domains:
        raise EmotionAdapterError(
            f"Missing emotional domains: {sorted(missing_domains)}"
        )

    for domain, score_data in scores.items():
        if not isinstance(score_data, dict):
            raise EmotionAdapterError(
                f"Invalid score structure for {domain}."
            )

        score = score_data.get("score")
        severity = score_data.get("severity")

        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not 0 <= score <= 100
        ):
            raise EmotionAdapterError(
                f"Invalid score for {domain}. Expected 0–100."
            )

        if not isinstance(severity, str) or not severity.strip():
            raise EmotionAdapterError(
                f"Invalid severity category for {domain}."
            )

    if not isinstance(profile.get("current_mood"), str):
        raise EmotionAdapterError("Missing or invalid current_mood.")

    for field in (
        "questionnaire_version",
        "model_version",
        "assessment_method",
    ):
        if not isinstance(profile.get(field), str) or not profile[field].strip():
            raise EmotionAdapterError(f"Missing or invalid {field}.")


def _mock_predict_emotional_profile(
    assessment_data: dict[str, Any],
) -> dict[str, Any]:
    """Temporary mock response. Replace with the actual ML function."""

    return {
        "symptom_scores": {
            "stress": {"score": 40, "severity": "moderate"},
            "anxiety": {"score": 30, "severity": "mild"},
            "depressive_symptoms": {"score": 20, "severity": "mild"},
            "fatigue": {"score": 50, "severity": "moderate"},
            "sleep_disturbance": {"score": 35, "severity": "mild"},
        },
        "current_mood": "neutral",
        "questionnaire_version": assessment_data["questionnaire_version"],
        "model_version": "mock-v1",
        "assessment_method": "mock",
    }


def predict_emotional_profile(
    assessment_data: dict[str, Any],
) -> dict[str, Any]:
    """Generate and validate an emotional profile using the ML module."""

    if not isinstance(assessment_data, dict):
        raise EmotionAdapterError("Assessment data must be a dictionary.")

    if not assessment_data:
        raise EmotionAdapterError("Assessment data cannot be empty.")

    if not isinstance(assessment_data.get("questionnaire_version"), str):
        raise EmotionAdapterError("Missing questionnaire_version.")

    if not isinstance(assessment_data.get("responses"), dict):
        raise EmotionAdapterError("Missing or invalid responses.")

    try:
        profile = _mock_predict_emotional_profile(assessment_data)
        validate_emotional_profile(profile)
        return profile
    except EmotionAdapterError:
        raise
    except Exception as exc:
        raise EmotionAdapterError(
            "Emotional profile generation failed."
        ) from exc
