
import pytest

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.db import Base
from backend.database.models import EmotionalAssessment
from backend.services.emotion_service import (
    create_emotional_assessment,
    get_assessment_by_id,
    get_user_assessments,
)


@pytest.fixture
def db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    TestSession = sessionmaker(bind=engine, expire_on_commit=False)
    session = TestSession()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


def test_create_emotional_assessment(db):
    assessment = create_emotional_assessment(
        db,
        user_id="user_001",
        reported_mood="Stressed",
        mood_intensity=8,
        emotional_goal="Relaxation",
    )

    assert assessment.id is not None
    assert assessment.reported_mood == "stressed"
    assert assessment.mood_intensity == 8
    assert assessment.emotional_goal == "Relaxation"


def test_get_assessment_by_id(db):
    created = create_emotional_assessment(
        db,
        user_id="user_001",
        reported_mood="happy",
        mood_intensity=5,
    )

    saved = get_assessment_by_id(db, created.id)

    assert saved is not None
    assert saved.user_id == "user_001"


def test_get_nonexistent_assessment(db):
    assert get_assessment_by_id(db, 999) is None


def test_get_user_assessments(db):
    create_emotional_assessment(
        db, "user_001", "happy", 5
    )
    create_emotional_assessment(
        db, "user_001", "stressed", 8
    )
    create_emotional_assessment(
        db, "user_002", "sad", 7
    )

    results = get_user_assessments(db, "user_001")

    assert len(results) == 2
    assert all(item.user_id == "user_001" for item in results)


def test_invalid_mood_intensity(db):
    with pytest.raises(ValueError):
        create_emotional_assessment(
            db, "user_001", "stressed", 11
        )


def test_empty_user_id(db):
    with pytest.raises(ValueError):
        create_emotional_assessment(
            db, "   ", "happy", 5
        )


def test_empty_reported_mood(db):
    with pytest.raises(ValueError):
        create_emotional_assessment(
            db, "user_001", "   ", 5
        )
