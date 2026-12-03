import pytest

from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations


@pytest.fixture
def assessment_data():
    responses = {
        **{f"ANX_{i:02d}": "Not at all" for i in range(1, 8)},
        **{f"DEP_{i:02d}": "Not at all" for i in range(1, 10)},
        "CTX_01": "Neutral",
        "CTX_02": ["Academic workload"],
        "CTX_03": "Moderately",
        "CTX_04": "Moderately supported",
        "PREF_01": ["Music", "Meditation"],
        "PREF_02": ["Instrumental", "Lo-fi"],
        "PREF_03": "10",
    }

    return {
        "questionnaire_version": "v1",
        "responses": responses,
    }


@pytest.fixture
def emotional_profile(assessment_data):
    return predict_emotional_profile(assessment_data)


@pytest.fixture
def safety_assessment(emotional_profile):
    return assess_safety(emotional_profile, None)


@pytest.fixture
def valid_recommendation_result(
    emotional_profile,
    safety_assessment,
):
    return generate_recommendations(
        emotional_profile,
        safety_assessment,
        emotional_profile.get("preferences"),
        5,
    )
