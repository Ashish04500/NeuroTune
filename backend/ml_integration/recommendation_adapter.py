import math
from typing import Any, Callable

from ml.recommendation import (
    generate_recommendations as run_recommendation_engine,
)


class RecommendationAdapterError(Exception):
    """Raised when recommendation input or output is invalid."""


REQUIRED_RECOMMENDATION_FIELDS = {
    "recommendation_id",
    "rank",
    "category",
    "title",
    "description",
    "ranking_score",
    "score_breakdown",
    "duration_minutes",
    "target_domains",
    "reason",
    "resource_id",
    "relevant_safety_limitations",
}


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_recommendation(recommendation: Any) -> None:
    if not isinstance(recommendation, dict):
        raise RecommendationAdapterError(
            "Each recommendation must be a dictionary."
        )

    missing = REQUIRED_RECOMMENDATION_FIELDS - recommendation.keys()
    if missing:
        raise RecommendationAdapterError(
            f"Recommendation is missing fields: {sorted(missing)}"
        )

    for field in (
        "recommendation_id",
        "category",
        "title",
        "description",
        "reason",
    ):
        if not _is_non_empty_string(recommendation[field]):
            raise RecommendationAdapterError(
                f"'{field}' must be a non-empty string."
            )

    resource_id = recommendation["resource_id"]
    if resource_id is not None and not _is_non_empty_string(resource_id):
        raise RecommendationAdapterError(
            "'resource_id' must be a non-empty string or None."
        )

    rank = recommendation["rank"]
    if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1:
        raise RecommendationAdapterError("'rank' must be a positive integer.")

    score = recommendation["ranking_score"]
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(score)
    ):
        raise RecommendationAdapterError(
            "'ranking_score' must be a finite number."
        )

    duration = recommendation["duration_minutes"]
    if (
        isinstance(duration, bool)
        or not isinstance(duration, (int, float))
        or not math.isfinite(duration)
        or duration <= 0
    ):
        raise RecommendationAdapterError(
            "'duration_minutes' must be a positive number."
        )

    if not isinstance(recommendation["score_breakdown"], dict):
        raise RecommendationAdapterError(
            "'score_breakdown' must be a dictionary."
        )

    domains = recommendation["target_domains"]
    if not isinstance(domains, list) or any(
        not _is_non_empty_string(domain) for domain in domains
    ):
        raise RecommendationAdapterError(
            "'target_domains' must be a list of non-empty strings."
        )

    limitations = recommendation["relevant_safety_limitations"]
    if not isinstance(limitations, list) or any(
        not isinstance(item, str) or not item.strip()
        for item in limitations
    ):
        raise RecommendationAdapterError(
            "'relevant_safety_limitations' must be a list of strings."
        )


def validate_recommendation_result(result: Any, top_k: int) -> None:
    if not isinstance(result, dict):
        raise RecommendationAdapterError(
            "Recommendation result must be a dictionary."
        )

    required_fields = {
        "status",
        "recommendation_engine_version",
        "support_level",
        "routine_activities_suspended",
        "default_duration_used",
        "mandatory_safety_guidance",
        "recommendations",
        "limitations",
    }

    missing = required_fields - result.keys()
    if missing:
        raise RecommendationAdapterError(
            f"Recommendation result is missing fields: {sorted(missing)}"
        )

    for field in (
        "status",
        "recommendation_engine_version",
        "support_level",
    ):
        if not _is_non_empty_string(result[field]):
            raise RecommendationAdapterError(
                f"'{field}' must be a non-empty string."
            )

    if not isinstance(result["routine_activities_suspended"], bool):
        raise RecommendationAdapterError(
            "'routine_activities_suspended' must be a boolean."
        )

    if not isinstance(result["default_duration_used"], bool):
        raise RecommendationAdapterError(
            "'default_duration_used' must be a boolean."
        )

    mandatory_guidance = result["mandatory_safety_guidance"]
    if not isinstance(mandatory_guidance, list):
        raise RecommendationAdapterError(
            "'mandatory_safety_guidance' must be a list."
        )

    for guidance_item in mandatory_guidance:
        validate_recommendation(guidance_item)

    limitations = result["limitations"]
    if not isinstance(limitations, list) or any(
        not _is_non_empty_string(item) for item in limitations
    ):
        raise RecommendationAdapterError(
            "'limitations' must be a list of non-empty strings."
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

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= 14
    ):
        raise RecommendationAdapterError(
            "top_k must be an integer between 1 and 14."
        )

    try:
        engine = predictor or run_recommendation_engine
        result = engine(
            emotional_profile,
            safety_assessment,
            preferences,
            top_k,
        )
        validate_recommendation_result(result, top_k)
        return result

    except RecommendationAdapterError:
        raise
    except Exception as exc:
        raise RecommendationAdapterError(
            f"Recommendation prediction failed: {exc}"
        ) from exc
