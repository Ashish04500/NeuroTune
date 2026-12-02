import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.database.db import Base
from backend.database.models import EmotionalAssessment
from backend.services.music_session_service import (
    create_music_session,
    end_music_session,
    get_music_session_by_id,
)


@pytest.fixture
def db_session():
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

    db = TestingSessionLocal()

    yield db

    db.close()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture
def assessment(db_session):
    record = EmotionalAssessment(
        user_id="test_user",
        reported_mood="stressed",
        mood_intensity=7,
        emotional_goal="relaxation",
    )

    db_session.add(record)
    db_session.commit()
    db_session.refresh(record)

    return record


def test_create_music_session(db_session, assessment):
    session = create_music_session(
        db=db_session,
        assessment_id=assessment.id,
        track_name="Relaxing Piano",
        artist_name="Demo Artist",
        duration_seconds=240,
    )

    assert session.id is not None
    assert session.assessment_id == assessment.id
    assert session.track_name == "Relaxing Piano"
    assert session.artist_name == "Demo Artist"
    assert session.duration_seconds == 240
    assert session.started_at is not None
    assert session.ended_at is None


def test_create_music_session_without_optional_fields(
    db_session,
    assessment,
):
    session = create_music_session(
        db=db_session,
        assessment_id=assessment.id,
        track_name="Ambient Music",
    )

    assert session.artist_name is None
    assert session.duration_seconds is None


def test_create_session_with_nonexistent_assessment(db_session):
    with pytest.raises(
        ValueError,
        match="Emotional assessment does not exist",
    ):
        create_music_session(
            db=db_session,
            assessment_id=999,
            track_name="Relaxing Piano",
        )


def test_create_session_with_invalid_track_name(
    db_session,
    assessment,
):
    with pytest.raises(
        ValueError,
        match="Track name cannot be empty",
    ):
        create_music_session(
            db=db_session,
            assessment_id=assessment.id,
            track_name="   ",
        )


def test_create_session_with_invalid_duration(
    db_session,
    assessment,
):
    with pytest.raises(
        ValueError,
        match="Duration must be positive",
    ):
        create_music_session(
            db=db_session,
            assessment_id=assessment.id,
            track_name="Relaxing Piano",
            duration_seconds=0,
        )


def test_get_music_session_by_id(db_session, assessment):
    created = create_music_session(
        db=db_session,
        assessment_id=assessment.id,
        track_name="Relaxing Piano",
    )

    retrieved = get_music_session_by_id(
        db_session,
        created.id,
    )

    assert retrieved is not None
    assert retrieved.id == created.id
    assert retrieved.assessment_id == assessment.id


def test_get_nonexistent_music_session(db_session):
    result = get_music_session_by_id(db_session, 999)

    assert result is None


def test_end_music_session(db_session, assessment):
    session = create_music_session(
        db=db_session,
        assessment_id=assessment.id,
        track_name="Relaxing Piano",
    )

    ended_session = end_music_session(
        db_session,
        session.id,
    )

    assert ended_session.ended_at is not None


def test_end_nonexistent_music_session(db_session):
    with pytest.raises(
        ValueError,
        match="Music session does not exist",
    ):
        end_music_session(db_session, 999)


def test_end_music_session_twice(db_session, assessment):
    session = create_music_session(
        db=db_session,
        assessment_id=assessment.id,
        track_name="Relaxing Piano",
    )

    end_music_session(db_session, session.id)

    with pytest.raises(
        ValueError,
        match="Music session has already ended",
    ):
        end_music_session(db_session, session.id)
