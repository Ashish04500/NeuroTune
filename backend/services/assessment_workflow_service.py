import logging
from typing import Any

from backend.ml_integration.emotion_adapter import (
    EmotionAdapterError,
    predict_emotional_profile,
)
from backend.ml_integration.safety_adapter import (
    SafetyAdapterError,
    assess_safety,
)
from backend.ml_integration.recommendation_adapter import (
    RecommendationAdapterError,
    generate_recommendations,
)
from ml.emotion.cluster_predict import DISCLAIMER, predict_cluster_profile


logger = logging.getLogger(__name__)


class AssessmentWorkflowError(Exception):
    """Raised when the complete assessment workflow fails."""


def run_assessment_workflow(
    assessment_data: dict[str, Any],
    safety_responses: dict[str, Any] | None = None,
    preferences: dict[str, Any] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    try:
        # Existing psychometric profile remains the input to safety and recommendations.
        emotional_profile = predict_emotional_profile(assessment_data)

        safety_assessment = assess_safety(
            emotional_profile=emotional_profile,
            safety_responses=safety_responses,
        )

        effective_preferences = (
            preferences
            if preferences is not None
            else emotional_profile.get("preferences")
        )

        recommendation_result = generate_recommendations(
            emotional_profile=emotional_profile,
            safety_assessment=safety_assessment,
            preferences=effective_preferences,
            top_k=top_k,
        )

        # Run exploratory ML only after safety and recommendations are complete.
        # The cluster result cannot influence either engine.
        try:
            cluster_profile = predict_cluster_profile(assessment_data)
        except Exception:
            logger.exception(
                "Exploratory clustering failed; preserving other assessment results."
            )
            cluster_profile = {
                "status": "unavailable",
                "reason": (
                    "The exploratory clustering model is unavailable. "
                    "Other assessment results are unaffected."
                ),
                "disclaimer": DISCLAIMER,
            }

        emotional_profile["ml_cluster_profile"] = cluster_profile

        return {
            "emotional_profile": emotional_profile,
            "safety_assessment": safety_assessment,
            "recommendation_result": recommendation_result,
        }

    except (
        EmotionAdapterError,
        SafetyAdapterError,
        RecommendationAdapterError,
    ) as exc:
        raise AssessmentWorkflowError(str(exc)) from exc
    except Exception as exc:
        raise AssessmentWorkflowError(
            f"Assessment workflow failed: {exc}"
        ) from exc
