
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database.models import EmotionalAssessment


def create_emotional_assessment(
    db: Session,
    user_id: str,
    reported_mood: str,
    mood_intensity: int,
    emotional_goal: str | None = None,
) -> EmotionalAssessment:
    """Save a user's self-reported emotional assessment."""

    if not user_id.strip():
        raise ValueError("User ID cannot be empty.")

    if not reported_mood.strip():
        raise ValueError("Reported mood cannot be empty.")

    if not 1 <= mood_intensity <= 10:
        raise ValueError("Mood intensity must be between 1 and 10.")

    assessment = EmotionalAssessment(
        user_id=user_id.strip(),
        reported_mood=reported_mood.strip().lower(),
        mood_intensity=mood_intensity,
        emotional_goal=(
            emotional_goal.strip() or None
            if emotional_goal is not None
            else None
        ),
    )

    db.add(assessment)
    db.commit()
    db.refresh(assessment)

    return assessment


def get_assessment_by_id(
    db: Session,
    assessment_id: int,
) -> EmotionalAssessment | None:
    """Retrieve an assessment using its ID."""

    statement = select(EmotionalAssessment).where(
        EmotionalAssessment.id == assessment_id
    )

    return db.scalar(statement)


def get_user_assessments(
    db: Session,
    user_id: str,
) -> list[EmotionalAssessment]:
    """Retrieve all assessments belonging to a user."""

    statement = (
        select(EmotionalAssessment)
        .where(EmotionalAssessment.user_id == user_id)
        .order_by(EmotionalAssessment.created_at.desc())
    )

    return list(db.scalars(statement).all())
