from __future__ import annotations
from typing import Any
from ml.yoga.recommendation_engine import recommend_yoga

def get_yoga_recommendations(record: Any, top_k: int = 6) -> dict[str, Any]:
    return recommend_yoga(
        assessment_data=record.questionnaire_data,
        emotional_profile=record.emotional_profile,
        safety_assessment=record.safety_assessment,
        recommendation_result=record.recommendation_result,
        top_k=top_k,
    )
