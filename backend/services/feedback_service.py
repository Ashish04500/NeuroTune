
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.database.models import MusicSession, UserFeedback


def create_feedback(
    db: Session,
    session_id: int,
    rating: int,
    mood_after: str | None = None,
    comments: str | None = None,
) -> UserFeedback:
    """Save feedback for a music session."""

    if not 1 <= rating <= 5:
        raise ValueError("Rating must be between 1 and 5.")

    music_session = db.get(MusicSession, session_id)

    if music_session is None:
        raise ValueError("Music session does not exist.")

    existing_feedback = db.scalar(
        select(UserFeedback).where(
            UserFeedback.session_id == session_id
        )
    )

    if existing_feedback is not None:
        raise ValueError("Feedback already exists for this session.")

    feedback = UserFeedback(
        session_id=session_id,
        rating=rating,
        mood_after=mood_after,
        comments=comments,
    )

    try:
        db.add(feedback)
        db.commit()
        db.refresh(feedback)
        return feedback

    except IntegrityError as exc:
        db.rollback()
        raise ValueError(
            "Feedback already exists or violates a database constraint."
        ) from exc


def get_feedback_by_session(
    db: Session,
    session_id: int,
) -> UserFeedback | None:
    """Retrieve feedback for a specific music session."""

    statement = select(UserFeedback).where(
        UserFeedback.session_id == session_id
    )

    return db.scalar(statement)


def get_average_rating(db: Session) -> float | None:
    """Calculate the average rating across all feedback."""

    statement = select(func.avg(UserFeedback.rating))
    result = db.scalar(statement)

    return float(result) if result is not None else None
