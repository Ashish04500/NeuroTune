
import math
from typing import Any, Callable


class RecommendationAdapterError(Exception):
    """Raised when recommendation input or output is invalid."""


REQUIRED_RECOMMENDATION_FIELDS = {
    "recommendation_id",
    "category",
    "title",
    "ranking_score",
    "duration",
    "target_domains",
    "resource_id",
    "reason",
}


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_recommendation(recommendation: Any) -> None:
    """Validate one recommendation returned by the ML component."""

    if not isinstance(recommendation, dict):
        raise RecommendationAdapterError(
            "Each recommendation must be a dictionary."
        )

    missing_fields = REQUIRED_RECOMMENDATION_FIELDS - recommendation.keys()

    if missing_fields:
        raise RecommendationAdapterError(
            f"Recommendation is missing fields: {sorted(missing_fields)}"
        )

    string_fields = (
        "recommendation_id",
        "category",
        "title",
        "resource_id",
        "reason",
    )

    for field in string_fields:
        if not _is_non_empty_string(recommendation[field]):
            raise RecommendationAdapterError(
                f"'{field}' must be a non-empty string."
            )

    score = recommendation["ranking_score"]

    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
    ):
        raise RecommendationAdapterError(
            "'ranking_score' must be a finite number."
        )

    duration = recommendation["duration"]

    if isinstance(duration, bool):
        raise RecommendationAdapterError(
            "'duration' must be a positive number or non-empty string."
        )

    if isinstance(duration, (int, float)):
        if not math.isfinite(duration) or duration <= 0:
            raise RecommendationAdapterError(
                "'duration' must be a positive number."
            )
    elif not _is_non_empty_string(duration):
        raise RecommendationAdapterError(
            "'duration' must be a positive number or non-empty string."
        )

    target_domains = recommendation["target_domains"]

    if not isinstance(target_domains, list) or not target_domains:
        raise RecommendationAdapterError(
            "'target_domains' must be a non-empty list."
        )

    if not all(_is_non_empty_string(domain) for domain in target_domains):
        raise RecommendationAdapterError(
            "Every target domain must be a non-empty string."
        )


def validate_recommendation_result(result: Any, top_k: int) -> None:
    """Validate the complete result returned by the ML component."""

    if not isinstance(result, dict):
        raise RecommendationAdapterError(
            "Recommendation result must be a dictionary."
        )

    if "recommendations" not in result:
        raise RecommendationAdapterError(
            "Recommendation result must contain 'recommendations'."
        )

    recommendations = result["recommendations"]

    if not isinstance(recommendations, list):
        raise RecommendationAdapterError(
            "'recommendations' must be a list."
        )

    if len(recommendations) > top_k:
        raise RecommendationAdapterError(
            f"ML component returned more than the requested {top_k} recommendations."
        )

    for recommendation in recommendations:
        validate_recommendation(recommendation)


def generate_recommendations(
    emotional_profile: dict,
    safety_assessment: dict,
    preferences: dict | None = None,
    top_k: int = 5,
    predictor: Callable | None = None,
) -> dict:
    """
    Pass inputs to the ML recommendation function and validate its result.

    The actual ML predictor must be supplied through the predictor argument.
    This adapter does not create mock recommendations or apply clinical policy.
    """

    if not isinstance(emotional_profile, dict) or not emotional_profile:
        raise RecommendationAdapterError(
            "emotional_profile must be a non-empty dictionary."
        )

    if not isinstance(safety_assessment, dict) or not safety_assessment:
        raise RecommendationAdapterError(
            "safety_assessment must be a non-empty dictionary."
        )

    if preferences is not None and not isinstance(preferences, dict):
        raise RecommendationAdapterError(
            "preferences must be a dictionary or None."
        )

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise RecommendationAdapterError(
            "top_k must be a positive integer."
        )

    if predictor is None:
        raise RecommendationAdapterError(
            "Recommendation ML function is not connected yet."
        )

    try:
        result = predictor(
            emotional_profile,
            safety_assessment,
            preferences,
            top_k,
        )
    except Exception as exc:
        raise RecommendationAdapterError(
            f"Recommendation prediction failed: {exc}"
        ) from exc

    validate_recommendation_result(result, top_k)

    return result
