import os

# Dedicated test-only signing key; never use this outside tests.
os.environ["JWT_SECRET_KEY"] = "NEUROTUNE_TEST_ONLY_SECRET_CHANGE_ME_2026_123456789"
os.environ["JWT_ALGORITHM"] = "HS256"

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.db import Base, get_db
from backend.database import models
from backend.main import app

from ml.emotion.predict import predict_emotional_profile
from ml.safety import assess_safety
from ml.recommendation import generate_recommendations


@pytest.fixture
def isolated_test_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    client = TestClient(app)

    try:
        registration = client.post(
            "/api/auth/register",
            json={
                "full_name": "Test Student",
                "email": "test.student@neurotune.test",
                "password": "TestPassword123!",
                "college_name": "Test College",
                "department": "Computer Science",
                "course": "B.Tech",
                "academic_year": "3rd Year",
            },
        )

        assert registration.status_code == 201, registration.text

        token = registration.json()["access_token"]
        client.headers.update({
            "Authorization": f"Bearer {token}"
        })

        yield client

    finally:
        client.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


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
