
import pytest

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.db import Base
from backend.database.models import EmotionalAssessment, MusicSession
from backend.services.feedback_service import (
    create_feedback,
    get_feedback_by_session,
    get_average_rating,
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

    TestSession = sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )

    session = TestSession()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(engine)
        engine.dispose()


def create_test_music_session(db):
    assessment = EmotionalAssessment(
        user_id="pytest_user",
        reported_mood="stressed",
        mood_intensity=8,
        emotional_goal="relaxation",
    )

    db.add(assessment)
    db.flush()

    music_session = MusicSession(
        assessment_id=assessment.id,
        track_name="Test Track",
        artist_name="Test Artist",
    )

    db.add(music_session)
    db.commit()

    return music_session


def test_create_feedback(db):
    music_session = create_test_music_session(db)

    feedback = create_feedback(
        db,
        session_id=music_session.id,
        rating=5,
        mood_after="calm",
        comments="Feeling better",
    )

    assert feedback.rating == 5
    assert feedback.mood_after == "calm"


def test_get_feedback_by_session(db):
    music_session = create_test_music_session(db)

    create_feedback(
        db,
        session_id=music_session.id,
        rating=4,
        mood_after="happy",
    )

    feedback = get_feedback_by_session(db, music_session.id)

    assert feedback is not None
    assert feedback.rating == 4


def test_invalid_rating_is_rejected(db):
    music_session = create_test_music_session(db)

    with pytest.raises(ValueError, match="Rating must be between 1 and 5"):
        create_feedback(db, music_session.id, rating=6)


def test_duplicate_feedback_is_rejected(db):
    music_session = create_test_music_session(db)

    create_feedback(db, music_session.id, rating=5)

    with pytest.raises(ValueError, match="Feedback already exists"):
        create_feedback(db, music_session.id, rating=4)


def test_average_rating(db):
    first_session = create_test_music_session(db)
    second_session = create_test_music_session(db)

    create_feedback(db, first_session.id, rating=4)
    create_feedback(db, second_session.id, rating=2)

    assert get_average_rating(db) == 3.0


def test_average_rating_when_no_feedback(db):
    assert get_average_rating(db) is None
