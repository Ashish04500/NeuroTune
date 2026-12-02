from sqlalchemy.orm import Session

from backend.database.models import (
    EmotionalAssessment,
    MusicSession,
    utc_now,
)


def create_music_session(
    db: Session,
    assessment_id: int,
    track_name: str,
    artist_name: str | None = None,
    duration_seconds: int | None = None,
) -> MusicSession:
    """Create a music session linked to an existing assessment."""

    if assessment_id <= 0:
        raise ValueError("Assessment ID must be positive.")

    if not track_name or not track_name.strip():
        raise ValueError("Track name cannot be empty.")

    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("Duration must be positive.")

    assessment = db.get(EmotionalAssessment, assessment_id)

    if assessment is None:
        raise ValueError("Emotional assessment does not exist.")

    session = MusicSession(
        assessment_id=assessment_id,
        track_name=track_name.strip(),
        artist_name=artist_name.strip() if artist_name and artist_name.strip() else None,
        duration_seconds=duration_seconds,
    )

    db.add(session)
    db.commit()
    db.refresh(session)

    return session


def get_music_session_by_id(
    db: Session,
    session_id: int,
) -> MusicSession | None:
    """Retrieve a music session by its ID."""

    return db.get(MusicSession, session_id)


def end_music_session(
    db: Session,
    session_id: int,
) -> MusicSession:
    """End an active music session by recording its end time."""

    if session_id <= 0:
        raise ValueError("Session ID must be positive.")

    session = db.get(MusicSession, session_id)

    if session is None:
        raise ValueError("Music session does not exist.")

    if session.ended_at is not None:
        raise ValueError("Music session has already ended.")

    session.ended_at = utc_now()

    db.commit()
    db.refresh(session)

    return session
