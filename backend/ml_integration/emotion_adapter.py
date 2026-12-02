
import math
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
    """
    Validate the structure and values of an ML emotional profile.
    """

    if not isinstance(profile, dict):
        raise EmotionAdapterError(
            "Emotional profile must be a dictionary."
        )

    scores = profile.get("symptom_scores")

    if not isinstance(scores, dict):
        raise EmotionAdapterError(
            "Missing or invalid symptom_scores."
        )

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
            or not math.isfinite(score)
            or not 0 <= score <= 100
        ):
            raise EmotionAdapterError(
                f"Invalid score for {domain}. Expected 0 to 100."
            )

        if (
            not isinstance(severity, str)
            or not severity.strip()
        ):
            raise EmotionAdapterError(
                f"Invalid severity category for {domain}."
            )

    current_mood = profile.get("current_mood")

    if (
        not isinstance(current_mood, str)
        or not current_mood.strip()
    ):
        raise EmotionAdapterError(
            "Missing or invalid current_mood."
        )

    for field in (
        "questionnaire_version",
        "model_version",
        "assessment_method",
    ):
        value = profile.get(field)

        if not isinstance(value, str) or not value.strip():
            raise EmotionAdapterError(
                f"Missing or invalid {field}."
            )


def _mock_predict_emotional_profile(
    assessment_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Temporary mock ML response.

    Replace this function with the actual ML teammate's
    predict_emotional_profile() function during integration.
    """

    return {
        "symptom_scores": {
            "stress": {
                "score": 40,
                "severity": "moderate",
            },
            "anxiety": {
                "score": 30,
                "severity": "mild",
            },
            "depressive_symptoms": {
                "score": 20,
                "severity": "mild",
            },
            "fatigue": {
                "score": 50,
                "severity": "moderate",
            },
            "sleep_disturbance": {
                "score": 35,
                "severity": "mild",
            },
        },
        "current_mood": "neutral",
        "questionnaire_version": assessment_data["questionnaire_version"],
        "model_version": "mock-v1",
        "assessment_method": "mock",
    }


def predict_emotional_profile(
    assessment_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate and validate an emotional profile.

    Currently uses a mock ML implementation.
    The actual ML function will be connected later.
    """

    if not isinstance(assessment_data, dict):
        raise EmotionAdapterError(
            "Assessment data must be a dictionary."
        )

    if not assessment_data:
        raise EmotionAdapterError(
            "Assessment data cannot be empty."
        )

    questionnaire_version = assessment_data.get(
        "questionnaire_version"
    )

    if (
        not isinstance(questionnaire_version, str)
        or not questionnaire_version.strip()
    ):
        raise EmotionAdapterError(
            "Missing or invalid questionnaire_version."
        )

    responses = assessment_data.get("responses")

    if not isinstance(responses, dict) or not responses:
        raise EmotionAdapterError(
            "Missing or invalid responses."
        )

    if any(
        not isinstance(question_id, str)
        or not question_id.strip()
        for question_id in responses
    ):
        raise EmotionAdapterError(
            "Invalid question ID in responses."
        )

    try:
        profile = _mock_predict_emotional_profile(
            assessment_data
        )

        validate_emotional_profile(profile)

        return profile

    except EmotionAdapterError:
        raise

    except Exception as exc:
        raise EmotionAdapterError(
            "Emotional profile generation failed."
        ) from exc
def test_empty_responses_rejected():
    data = {
        "questionnaire_version": "v1",
        "responses": {},
    }

    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(data)


def test_blank_questionnaire_version_rejected():
    data = {
        "questionnaire_version": "   ",
        "responses": {"Q1": 2},
    }

    with pytest.raises(EmotionAdapterError):
        predict_emotional_profile(data)