
from datetime import date, datetime, timezone

from sqlalchemy import (
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    Boolean,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database.db import Base


def utc_now():
    return datetime.now(timezone.utc)


class EmotionalAssessment(Base):
    __tablename__ = "emotional_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    reported_mood: Mapped[str] = mapped_column(String(50), nullable=False)
    mood_intensity: Mapped[int] = mapped_column(Integer, nullable=False)
    emotional_goal: Mapped[str | None] = mapped_column(String(100), nullable=True)
    predicted_emotion: Mapped[str | None] = mapped_column(String(50), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    music_sessions: Mapped[list["MusicSession"]] = relationship(
        back_populates="assessment",
        cascade="all, delete-orphan",
    )


class MusicSession(Base):
    __tablename__ = "music_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    assessment_id: Mapped[int] = mapped_column(
        ForeignKey("emotional_assessments.id", ondelete="CASCADE"),
        nullable=False,
    )
    track_name: Mapped[str] = mapped_column(String(200), nullable=False)
    artist_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )
    ended_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    assessment: Mapped["EmotionalAssessment"] = relationship(
        back_populates="music_sessions"
    )
    feedback: Mapped["UserFeedback | None"] = relationship(
        back_populates="music_session",
        cascade="all, delete-orphan",
        uselist=False,
    )


class UserFeedback(Base):
    __tablename__ = "user_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("music_sessions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    mood_after: Mapped[str | None] = mapped_column(String(50), nullable=True)
    comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    music_session: Mapped["MusicSession"] = relationship(
        back_populates="feedback"
    )
from sqlalchemy import UniqueConstraint


class College(Base):
    __tablename__ = "colleges"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False, unique=True)

    departments: Mapped[list["Department"]] = relationship(
        back_populates="college",
    )
    students: Mapped[list["Student"]] = relationship(
        back_populates="college",
    )


class Department(Base):
    __tablename__ = "departments"
    __table_args__ = (
        UniqueConstraint("college_id", "name", name="uq_department_college_name"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    college_id: Mapped[int] = mapped_column(
        ForeignKey("colleges.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    name: Mapped[str] = mapped_column(String(150), nullable=False)

    college: Mapped["College"] = relationship(
        back_populates="departments",
    )
    students: Mapped[list["Student"]] = relationship(
        back_populates="department",
    )


class Student(Base):
    __tablename__ = "students"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    full_name: Mapped[str] = mapped_column(String(150), nullable=False)
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        unique=True,
        index=True,
    )
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)

    college_id: Mapped[int] = mapped_column(
        ForeignKey("colleges.id"),
        nullable=False,
    )
    department_id: Mapped[int] = mapped_column(
        ForeignKey("departments.id"),
        nullable=False,
    )

    course: Mapped[str] = mapped_column(String(100), nullable=False)
    academic_year: Mapped[str] = mapped_column(String(50), nullable=False)
    # Nullable for compatibility with accounts created before DOB was introduced.
    # New registrations must provide a valid DOB through the registration API.
    date_of_birth: Mapped[date | None] = mapped_column(Date, nullable=True)

    is_active: Mapped[bool] = mapped_column(default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

    college: Mapped["College"] = relationship(
        back_populates="students",
    )
    department: Mapped["Department"] = relationship(
        back_populates="students",
    )


class CompletedAssessment(Base):
    __tablename__ = "completed_assessments"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(
        ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    questionnaire_data: Mapped[dict] = mapped_column(JSON, nullable=False)
    emotional_profile: Mapped[dict] = mapped_column(JSON, nullable=False)
    safety_assessment: Mapped[dict] = mapped_column(JSON, nullable=False)
    recommendation_result: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )


class SupportContact(Base):
    __tablename__ = "support_contacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    college_id: Mapped[int] = mapped_column(
        ForeignKey("colleges.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    department_id: Mapped[int | None] = mapped_column(
        ForeignKey("departments.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    contact_name: Mapped[str] = mapped_column(String(150), nullable=False)
    role: Mapped[str] = mapped_column(String(100), nullable=False)
    email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    phone: Mapped[str | None] = mapped_column(String(30), nullable=True)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)



class YogaSessionFeedback(Base):
    __tablename__ = "yoga_session_feedback"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    student_id: Mapped[int] = mapped_column(
        ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    assessment_id: Mapped[int] = mapped_column(
        ForeignKey("completed_assessments.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    activity_id: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    completed: Mapped[bool] = mapped_column(
        Boolean, nullable=False
    )
    comfort_rating: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    helpfulness_rating: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    would_repeat: Mapped[bool] = mapped_column(
        Boolean, nullable=False
    )
    comments: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False
    )


class MoodJournalEntry(Base):
    __tablename__ = "mood_journal_entries"
    __table_args__ = (
        UniqueConstraint("student_id", "entry_date", name="uq_mood_journal_student_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(
        ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    entry_date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    mood: Mapped[str] = mapped_column(String(30), nullable=False)
    note: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

class QuickResetSession(Base):
    """A student's self-reported check-in around a guided Quick Reset session."""
    __tablename__ = "quick_reset_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    student_id: Mapped[int] = mapped_column(
        ForeignKey("students.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    before_mood: Mapped[str] = mapped_column(String(30), nullable=False)
    before_stress: Mapped[int] = mapped_column(Integer, nullable=False)
    after_mood: Mapped[str] = mapped_column(String(30), nullable=False)
    after_stress: Mapped[int] = mapped_column(Integer, nullable=False)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    completed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utc_now,
        nullable=False,
    )

