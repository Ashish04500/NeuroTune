
from typing import Any, Callable

from backend.ml_integration.recommendation_adapter import (
    RecommendationAdapterError,
    generate_recommendations as run_recommendation_adapter,
)


class RecommendationServiceError(Exception):
    """Raised when recommendation service execution fails."""


def generate_music_recommendations(
    emotional_profile: dict,
    safety_assessment: dict,
    preferences: dict | None = None,
    top_k: int = 5,
    predictor: Callable | None = None,
) -> dict[str, Any]:
    """
    Generate validated music recommendations using the ML adapter.

    The predictor is injected so the actual ML implementation can be
    connected later without changing this service's public interface.
    """

    try:
        result = run_recommendation_adapter(
            emotional_profile=emotional_profile,
            safety_assessment=safety_assessment,
            preferences=preferences,
            top_k=top_k,
            predictor=predictor,
        )

        return result

    except RecommendationAdapterError as exc:
        raise RecommendationServiceError(str(exc)) from exc

    except Exception as exc:
        raise RecommendationServiceError(
            f"Recommendation service failed: {exc}"
        ) from exc
